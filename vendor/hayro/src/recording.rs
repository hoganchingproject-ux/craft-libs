//! Craft patch: a page read once and drawn many times.
//!
//! Most of the time a heavy drawing takes is spent reading its content (inflating it and turning
//! its text into numbers), and none of that depends on the zoom or on which tile is drawn. A
//! [`Layer`] keeps what the content paints: paths, their transforms, styles and bounds,
//! clips and groups, in page space at a scale of 1. Any region at any scale is then drawn from it
//! through the same [`Renderer`] calls the content itself would have made, leaving out the paths
//! that cannot reach the region.
//!
//! Images are kept decoded, and a tiling pattern's cell as a recording of its own. What cannot be
//! kept (soft masks, some knockout groups, images decoded for the size they are drawn at) makes [`record_page`] return
//! [`NotRecorded`], and the page is drawn from its content as before.

mod packed;
mod stored;

use crate::RenderCache;
use hayro_interpret::color::{AlphaColor, Color};
use hayro_interpret::font::Glyph;
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::pattern::{Pattern, RecordedCell, RecordedTiling, ShadingPattern};
use hayro_interpret::util::TransformExt;
use hayro_interpret::{
    BlendMode, CacheKey, ClipPath, CmykGroup, Context, Device, FillRule, GlyphDrawMode, Image, ImageData, InterpreterSettings, LumaData, Paint, Part, PathDrawMode,
    SoftMask, StrokeProps, interpret_page,
};
use kurbo::{Affine, BezPath, PathEl, Point, Rect};
use packed::{Carried, Kind, Source, State};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Largest slack `may_paint_canvas` and rounding of the bounds to `f32` need, in device pixels.
const MARGIN: f64 = 4.0;

/// What a page paints, independent of scale. See the module documentation.
#[derive(Clone)]
pub struct PageRecording {
    content: Arc<Layer>,
    annotations: Arc<Layer>,
}

impl PageRecording {
    /// Annotations over content recorded from another copy of the page
    /// ([`page_content_key`](hayro_interpret::page_content_key) tells whether it is the same).
    pub fn new(content: Arc<Layer>, annotations: Arc<Layer>) -> Self {
        Self { content, annotations }
    }

    /// The page's own content.
    pub fn content(&self) -> &Arc<Layer> {
        &self.content
    }

    /// The memory it holds, in bytes.
    pub fn bytes(&self) -> usize {
        self.content.bytes() + self.annotations.bytes()
    }

    /// Whether its annotations have text to read, shown or not.
    pub fn annotations_have_text(&self) -> bool {
        self.annotations.text
    }

    /// What its annotations paint.
    pub(crate) fn annotations(&self) -> &Layer {
        &self.annotations
    }
}

/// The painting operations of a page's content or of its annotations.
pub struct Layer {
    steps: Vec<Step>,
    /// The draws, one after another ([`packed`]), and how many there are.
    draws: Vec<u8>,
    count: u32,
    places: Vec<Place>,
    /// Outlines drawn more than once, and where each starts.
    outlines: Vec<u8>,
    outline_starts: Vec<u32>,
    /// Transforms without their translation, which each draw has for itself: a page moves about more
    /// than it turns or scales.
    linears: Vec<[f64; 4]>,
    styles: Vec<Style>,
    clips: Vec<ClipPath>,
    images: Vec<DecodedImage>,
    text: bool,
    /// Forms read side by side ([`record_layer_on`]), as [`Step::Part`] says.
    parts: Vec<Self>,
}

/// An image or stencil mask and the size in samples it declares.
struct DecodedImage {
    size: (u32, u32),
    samples: Samples,
}

enum Samples {
    Image(ImageData, Option<LumaData>),
    Stencil(LumaData),
}

impl DecodedImage {
    fn bytes(&self) -> usize {
        match &self.samples {
            Samples::Image(image, alpha) => {
                let image = match image {
                    ImageData::Rgb(d) => d.data.len(),
                    ImageData::Luma(d) => d.data.len(),
                };
                image + alpha.as_ref().map_or(0, |a| a.data.len())
            }
            Samples::Stencil(stencil) => stencil.data.len(),
        }
    }
}

#[derive(Clone, Copy)]
enum Step {
    /// Consecutive draws.
    Draws(u32, u32),
    Blend(BlendMode),
    PushClip(u32),
    PopClip,
    PushGroup {
        opacity: f32,
        blend: BlendMode,
        knockout: bool,
    },
    PopGroup,
    Annotations(bool),
    Type3(bool),
    /// All of another layer.
    Part(u32),
}

/// Where a draw reaches and where it is stored. One for each: a drawing's paths follow each other all over the
/// sheet and some are thousands of segments long, so that a tile must not read those it doesn't show.
struct Place {
    bounds: Bounds,
    start: u32,
}

enum Ink {
    /// The draw's own.
    Color,
    Shading(Box<ShadingPattern>),
    Tiling(Box<RecordedTiling>),
}

impl Ink {
    fn paint<'a>(&self, color: [u8; 4], to_device: Affine) -> Paint<'a> {
        match self {
            Self::Color => {
                let [r, g, b, a] = color;
                Paint::Color(Color::from_rgba(AlphaColor::from_rgba8(r, g, b, a)))
            }
            Self::Shading(shading) => Paint::Pattern(Box::new(Pattern::Shading(shading.transformed(to_device)))),
            Self::Tiling(tiling) => Paint::Pattern(Box::new(tiling.pattern(to_device))),
        }
    }
}

/// How paths are painted, but for the draw's own colour and stroke width.
struct Style {
    ink: Ink,
    mode: PathDrawMode,
    /// How far a stroke widened to one device pixel reaches, in device pixels.
    thin_reach: f32,
}

#[derive(Clone, Copy)]
struct Bounds {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thin_reach: f32,
}

impl Bounds {
    const EVERYWHERE: Self = Self { x0: f32::NEG_INFINITY, y0: f32::NEG_INFINITY, x1: f32::INFINITY, y1: f32::INFINITY, thin_reach: 0.0 };

    fn reaches(&self, view: &View) -> bool {
        let grow = f64::from(self.thin_reach) + MARGIN;
        let (gx, gy) = (grow / view.scale.0, grow / view.scale.1);
        f64::from(self.x1) + gx >= view.area.x0
            && f64::from(self.x0) - gx <= view.area.x1
            && f64::from(self.y1) + gy >= view.area.y0
            && f64::from(self.y0) - gy <= view.area.y1
    }
}

/// The region being drawn: its place in page space, and device pixels per page unit.
struct View {
    area: Rect,
    scale: (f64, f64),
}

/// A draw as it was recorded. Its path is the [`Player`]'s.
struct Draw<'l> {
    kind: Kind,
    state: State,
    style: &'l Style,
    /// To page space.
    transform: Affine,
    image: Option<&'l DecodedImage>,
}

/// What drawing a layer needs from one draw to the next.
#[derive(Default)]
struct Player {
    carried: Carried,
    path: BezPath,
    /// The style last drawn in, with the draw's width.
    mode: Option<(u32, PathDrawMode)>,
}

impl Default for Layer {
    /// A layer that paints nothing.
    fn default() -> Self {
        Self::new()
    }
}

impl Layer {
    /// The memory it holds, in bytes.
    pub fn bytes(&self) -> usize {
        size_of_val(self.steps.as_slice())
            + self.draws.len()
            + size_of_val(self.places.as_slice())
            + self.outlines.len()
            + size_of_val(self.outline_starts.as_slice())
            + size_of_val(self.linears.as_slice())
            + size_of_val(self.styles.as_slice())
            + self.images.iter().map(DecodedImage::bytes).sum::<usize>()
            + self.clips.iter().map(|c| size_of::<ClipPath>() + size_of_val(c.path.elements())).sum::<usize>()
            + self.parts.iter().map(Self::bytes).sum::<usize>()
    }

    /// Paint what reaches `canvas` (everything without one), in the pixels of `device`. `to_device`
    /// scales and translates.
    pub(crate) fn play<'a, D: Device<'a> + ?Sized>(&self, device: &mut D, to_device: Affine, canvas: Option<Rect>, stop: &dyn Fn() -> bool) {
        let [sx, _, _, sy, _, _] = to_device.as_coeffs();
        let everywhere = Rect::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
        let area = canvas.map_or(everywhere, |canvas| to_device.inverse().transform_rect_bbox(canvas));
        let view = View { area, scale: (sx.abs(), sy.abs()) };
        self.play_in(device, to_device, &view, stop, &mut Vec::new());
    }

    /// Clips and groups are opened only once something is painted in them, as most hold nothing that
    /// reaches a tile: `unopened` are those around this layer and in it, each with the layer it is of.
    fn play_in<'l, 'a, D: Device<'a> + ?Sized>(
        &'l self,
        device: &mut D,
        to_device: Affine,
        view: &View,
        stop: &dyn Fn() -> bool,
        unopened: &mut Vec<(&'l Self, Step)>,
    ) {
        let mut player = Player::default();
        for step in &self.steps {
            match *step {
                Step::Draws(start, end) => {
                    for (n, place) in self.places.get(start as usize..end as usize).unwrap_or_default().iter().enumerate() {
                        if n.is_multiple_of(4096) && stop() {
                            return;
                        }
                        if !place.bounds.reaches(view) {
                            continue;
                        }
                        let Some(draw) = self.read(place, &mut player) else { continue };
                        for (layer, step) in unopened.drain(..) {
                            layer.open(step, device, to_device);
                        }
                        self.draw(&draw, device, to_device, &player);
                    }
                }
                Step::PushClip(_) | Step::PushGroup { .. } => unopened.push((self, *step)),
                Step::PopClip => {
                    if unopened.pop().is_none() {
                        device.pop_clip_path();
                    }
                }
                Step::PopGroup => {
                    if unopened.pop().is_none() {
                        device.pop_transparency_group();
                    }
                }
                Step::Blend(mode) => device.set_blend_mode(mode),
                Step::Annotations(true) => device.begin_annotations(),
                Step::Annotations(false) => device.end_annotations(),
                Step::Type3(on) => device.set_in_type3_glyph(on),
                Step::Part(n) => {
                    if let Some(part) = self.parts.get(n as usize) {
                        part.play_in(device, to_device, view, stop, unopened);
                    }
                    if stop() {
                        return;
                    }
                }
            }
        }
    }

    fn open<'a, D: Device<'a> + ?Sized>(&self, step: Step, device: &mut D, to_device: Affine) {
        match step {
            Step::PushClip(clip) => {
                if let Some(clip) = self.clips.get(clip as usize) {
                    device.push_clip_path(&ClipPath { path: to_device * clip.path.clone(), fill: clip.fill });
                }
            }
            Step::PushGroup { opacity, blend, knockout } => {
                device.push_transparency_group(opacity, None, blend);
                if knockout {
                    device.set_knockout();
                }
            }
            _ => {}
        }
    }

    /// Read the draw at `place`, making its path and mode the player's.
    fn read(&self, place: &Place, player: &mut Player) -> Option<Draw<'_>> {
        let mut at = place.start as usize;
        player.carried = Carried::default();
        let (kind, stored) = packed::read(&self.draws, &mut at, &mut player.carried, &mut player.path)?;
        let state = player.carried.state;
        let style = self.styles.get(state.style as usize)?;
        let transform = player.carried.transform(*self.linears.get(state.linear as usize)?);
        let mut image = None;
        if let Some(place) = stored {
            if kind == Kind::Image {
                let stored = self.images.get(place as usize)?;
                let (w, h) = stored.size;
                player.path.truncate(0);
                player.path.extend([PathEl::MoveTo(Point::ZERO), PathEl::LineTo(Point::new(f64::from(w), f64::from(h)))]);
                image = Some(stored);
            } else {
                packed::read_outline(&self.outlines, *self.outline_starts.get(place as usize)? as usize, &mut player.path)?;
            }
        }
        if player.mode.as_ref().is_none_or(|(loaded, _)| *loaded != state.style) {
            player.mode = Some((state.style, style.mode.clone()));
        }
        if let Some((_, PathDrawMode::Stroke(stroke))) = &mut player.mode {
            stroke.line_width = state.width;
        }
        Some(Draw { kind, state, style, transform, image })
    }

    /// Paint the player's path, as `draw` says.
    fn draw<'a, D: Device<'a> + ?Sized>(&self, draw: &Draw<'_>, device: &mut D, to_device: Affine, player: &Player) {
        let Some((_, mode)) = &player.mode else { return };
        let transform = to_device * draw.transform;
        let (path, paint) = (&player.path, &draw.style.ink.paint(draw.state.color, to_device));
        match draw.kind {
            Kind::Path => device.draw_path(path, transform, paint, mode),
            Kind::Rect => {
                if let [PathEl::MoveTo(a), PathEl::LineTo(b)] = path.elements() {
                    device.draw_rect(&Rect::new(a.x, a.y, b.x, b.y), transform, paint, mode);
                }
            }
            Kind::Text => device.draw_text_path(path, transform, paint, mode),
            Kind::WithoutArea => hayro_interpret::fill_without_area(path, transform, paint, device),
            Kind::Image => match draw.image {
                Some(DecodedImage { size, samples: Samples::Image(image, alpha) }) => device.draw_decoded_image(*size, image, alpha.as_ref(), transform),
                Some(DecodedImage { size, samples: Samples::Stencil(stencil) }) => device.draw_decoded_stencil(*size, stencil, paint, transform),
                None => {}
            },
        }
    }

    fn new() -> Self {
        Self {
            steps: Vec::new(),
            draws: Vec::new(),
            count: 0,
            places: Vec::new(),
            outlines: Vec::new(),
            outline_starts: Vec::new(),
            linears: Vec::new(),
            styles: Vec::new(),
            clips: Vec::new(),
            images: Vec::new(),
            text: false,
            parts: Vec::new(),
        }
    }

    fn finish(mut self) -> Self {
        self.draws.shrink_to_fit();
        self.places.shrink_to_fit();
        self.outlines.shrink_to_fit();
        self.outline_starts.shrink_to_fit();
        self.styles.shrink_to_fit();
        self.linears.shrink_to_fit();
        self
    }
}

/// A tiling pattern's cell, in pattern space.
impl RecordedCell for Layer {
    fn play<'a>(&self, device: &mut dyn Device<'a>, initial_transform: Affine) {
        Self::play(self, device, initial_transform, None, &|| false);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Why a page has no recording. It is drawn from its content instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotRecorded {
    /// It draws an image that can't be decoded, or whose decode depends on the size it is drawn at.
    Image,
    /// It uses a soft mask.
    SoftMask,
    /// It has a group inside a knockout group, a knockout group with several blend modes, or a group
    /// blended in CMYK.
    Group,
    /// It clips to a path with no area, which keeps whole pixels of the scale it is drawn at.
    ClipWithoutArea,
    /// It is larger than the recording may be.
    Size,
    /// The render is for its inks (`InterpreterSettings::plate` or `ink_sink`).
    Inks,
    /// Reading it was cancelled.
    Cancelled,
}

/// Read `page` into a recording of at most about `max_bytes`. Warnings go to the settings' sinks as
/// the page is read, also when it cannot be recorded.
pub fn record_page<'a>(page: &'a Page<'a>, cache: &RenderCache<'a>, settings: &InterpreterSettings, max_bytes: usize) -> Result<PageRecording, NotRecorded> {
    let content = record_layer(page, cache, settings, true, max_bytes)?;
    let annotations = record_layer(page, cache, settings, false, max_bytes.saturating_sub(content.bytes()))?;
    Ok(PageRecording::new(Arc::new(content), Arc::new(annotations)))
}

/// [`record_page`] for the page's own content or for its annotations.
pub fn record_layer<'a>(
    page: &'a Page<'a>,
    cache: &RenderCache<'a>,
    settings: &InterpreterSettings,
    content: bool,
    max_bytes: usize,
) -> Result<Layer, NotRecorded> {
    if settings.plate.is_some() || settings.ink_sink.is_some() {
        return Err(NotRecorded::Inks);
    }
    let settings = InterpreterSettings {
        render_content: content && settings.render_content,
        render_annotations: !content && settings.render_annotations,
        ..settings.clone()
    };
    read_with(page, cache, &settings, Recorder::new(max_bytes))
}

/// [`record_layer`] of the page's content by `threads` readings of it side by side, for a page that is
/// mostly large forms drawn one after another. Each walks through the page and takes the forms no other
/// has taken, so everything outside them is read by all; the recording draws the same.
pub fn record_layer_on(page: &Page<'_>, settings: &InterpreterSettings, max_bytes: usize, threads: usize) -> Result<Layer, NotRecorded> {
    if settings.plate.is_some() || settings.ink_sink.is_some() {
        return Err(NotRecorded::Inks);
    }
    let settings = InterpreterSettings { render_annotations: false, ..settings.clone() };
    let shared = Arc::new(Shared::default());
    let read = || {
        let cache = RenderCache::new();
        let result = read_with(page, &cache, &settings, Recorder { shared: Some(shared.clone()), ..Recorder::new(max_bytes) });
        if result.is_err() {
            shared.failed.store(true, Ordering::Relaxed);
        }
        result
    };
    let mut results = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(&read)).collect();
        let mut results = vec![read()];
        results.extend(others.into_iter().map(|other| other.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))));
        results
    });
    // One that fails ends the others, which then have less to say.
    if let Some(reason) = results.iter().filter_map(|r| r.as_ref().err()).min_by_key(|reason| **reason == NotRecorded::Cancelled) {
        return Err(*reason);
    }
    let mut layer = results.swap_remove(0)?;
    let mut parts = std::mem::take(&mut *lock(&shared.parts));
    parts.sort_unstable_by_key(|(n, _)| *n);
    if !parts.iter().map(|(n, _)| *n).eq(0..shared.taken.load(Ordering::Relaxed)) {
        return Err(NotRecorded::Cancelled);
    }
    layer.parts = parts.into_iter().map(|(_, part)| part).collect();
    layer.text |= layer.parts.iter().any(|part| part.text);
    if layer.bytes() > max_bytes { Err(NotRecorded::Size) } else { Ok(layer) }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What readings of a page side by side know of each other.
#[derive(Default)]
struct Shared {
    /// How many of the page's parts are taken: each by the reading that meets it first, and all meet
    /// them in the same order.
    taken: AtomicU32,
    parts: Mutex<Vec<(u32, Layer)>>,
    /// The bytes of the parts.
    bytes: AtomicUsize,
    failed: AtomicBool,
}

/// A form stored in fewer bytes than this is read by every reading: it takes no time.
const PART: usize = 128 << 10;

fn read_with<'a>(page: &'a Page<'a>, cache: &RenderCache<'a>, settings: &InterpreterSettings, mut recorder: Recorder) -> Result<Layer, NotRecorded> {
    let (width, height) = page.render_dimensions();
    // A little past the page: at some scales its last pixel row or column reaches over the edge.
    let area = Rect::new(0.0, 0.0, f64::from(width), f64::from(height)).inflate(8.0, 8.0);
    let mut state = Context::new(page.initial_transform(true).to_kurbo(), area, &cache.interpreter_cache, page.xref(), settings.clone());
    // Annotations follow whatever the content left set.
    recorder.blend = None;
    interpret_page(page, &mut state, &mut recorder);
    let cancelled = settings.cancelled.as_ref().is_some_and(|c| c.load(Ordering::Relaxed));
    if let Some(reason) = recorder.failed {
        return Err(reason);
    }
    if cancelled {
        return Err(NotRecorded::Cancelled);
    }
    Ok(recorder.recording.finish())
}

type StyleKey = Vec<u32>;

/// The device that writes a [`Layer`].
struct Recorder {
    recording: Layer,
    /// What the last draw left for the next.
    carried: Carried,
    max_bytes: usize,
    /// The clips, images and pattern cells, which are too many to add up at each draw.
    other_bytes: usize,
    /// The blend mode last set, unless a knockout group has changed what it means since.
    blend: Option<BlendMode>,
    /// Whether each open group is a knockout group.
    knockout: Vec<bool>,
    style_index: HashMap<StyleKey, u32>,
    last_style: Option<(PathDrawMode, u32)>,
    /// Cells already kept, by the pattern's setting and what they are drawn in.
    cells: HashMap<(u64, Option<[u8; 4]>), Arc<Layer>>,
    /// Images already kept, by their decoded samples and whether they are a stencil.
    images: HashMap<(u128, bool), u32>,
    /// Outlines already stored, by glyph.
    glyphs: HashMap<u128, u32>,
    /// The other readings of the page, when there are.
    shared: Option<Arc<Shared>>,
    /// The parts met.
    met: u32,
    /// What is recorded around the part being read.
    around: Option<Box<Self>>,
    /// Why the page can't be recorded, once that is known.
    failed: Option<NotRecorded>,
}

impl Recorder {
    fn new(max_bytes: usize) -> Self {
        Self {
            recording: Layer::new(),
            carried: Carried::default(),
            max_bytes,
            other_bytes: 0,
            blend: Some(BlendMode::Normal),
            knockout: Vec::new(),
            style_index: HashMap::new(),
            last_style: None,
            cells: HashMap::new(),
            images: HashMap::new(),
            glyphs: HashMap::new(),
            shared: None,
            met: 0,
            around: None,
            failed: None,
        }
    }

    fn pattern_style(&mut self, pattern: &Pattern<'_>, mode: &PathDrawMode) -> Option<u32> {
        let ink = match pattern {
            Pattern::Shading(shading) => Ink::Shading(Box::new(shading.clone())),
            Pattern::Tiling(tiling) => {
                let stroke = matches!(mode, PathDrawMode::Stroke(_));
                let key = (tiling.instance(), tiling.cell_colour(stroke));
                let cell = match self.cells.get(&key) {
                    Some(cell) => cell.clone(),
                    None => {
                        let mut recorder = Self::new(self.max_bytes.saturating_sub(self.bytes()));
                        tiling.interpret(&mut recorder, Affine::IDENTITY, stroke);
                        if let Some(reason) = recorder.failed {
                            self.fail(reason);
                            return None;
                        }
                        let cell = Arc::new(recorder.recording.finish());
                        self.other_bytes += cell.bytes() + recorder.other_bytes + size_of::<Layer>();
                        self.cells.insert(key, cell.clone());
                        cell
                    }
                };
                Ink::Tiling(Box::new(tiling.record(cell)))
            }
        };
        let thin_reach = match mode {
            PathDrawMode::Fill(_) => 0.0,
            PathDrawMode::Stroke(s) => 0.5 * miter_factor(s),
        };
        let index = u32::try_from(self.recording.styles.len()).ok()?;
        self.other_bytes += size_of::<Style>() + size_of::<ShadingPattern>();
        self.recording.styles.push(Style { ink, mode: mode.clone(), thin_reach });
        Some(index)
    }

    /// Keep an image drawn at `transform`, decoded by `decode` unless the page has drawn it before.
    fn image(&mut self, key: Option<(u128, bool)>, size: (u32, u32), transform: Affine, paint: &Paint<'_>, decode: impl FnOnce() -> Option<Samples>) {
        let known = key.and_then(|key| self.images.get(&key).copied());
        let index = match known {
            Some(index) => index,
            None => {
                // Left out here it would be missing at every scale, but a decode can fail for what
                // the page's other images took of an allowance, which a tile showing fewer doesn't.
                let Some(samples) = decode() else { return self.fail(NotRecorded::Image) };
                let image = DecodedImage { size, samples };
                self.other_bytes += image.bytes() + size_of::<DecodedImage>();
                let index = self.recording.images.len() as u32;
                self.recording.images.push(image);
                if let Some(key) = key {
                    self.images.insert(key, index);
                }
                index
            }
        };
        let (w, h) = (f64::from(size.0), f64::from(size.1));
        let corners = [PathEl::MoveTo(Point::ZERO), PathEl::LineTo(Point::new(w, h))];
        self.add(Kind::Image, &corners, Some(index), transform, paint, &PathDrawMode::Fill(FillRule::NonZero));
    }

    fn bytes(&self) -> usize {
        let r = &self.recording;
        r.draws.len()
            + size_of_val(r.places.as_slice())
            + r.outlines.len()
            + size_of_val(r.outline_starts.as_slice())
            + size_of_val(r.steps.as_slice())
            + size_of_val(r.linears.as_slice())
            + self.other_bytes
    }

    fn fail(&mut self, reason: NotRecorded) {
        self.failed.get_or_insert(reason);
    }

    fn push_step(&mut self, step: Step) {
        if self.failed.is_none() {
            self.recording.steps.push(step);
        }
    }

    /// The style `mode` paints in, whatever its colour and width.
    fn style(&mut self, mode: &PathDrawMode) -> Option<u32> {
        if let Some((last, index)) = &self.last_style
            && same_style(last, mode)
        {
            return Some(*index);
        }
        let mut key: StyleKey = Vec::with_capacity(8);
        let thin_reach = match mode {
            PathDrawMode::Fill(rule) => {
                key.push(u32::from(*rule == FillRule::EvenOdd));
                0.0
            }
            PathDrawMode::Stroke(s) => {
                key.extend([2 + s.line_cap as u32 * 8 + s.line_join as u32, s.miter_limit.to_bits(), s.dash_offset.to_bits()]);
                key.extend(s.dash_array.iter().map(|d| d.to_bits()));
                0.5 * miter_factor(s)
            }
        };
        let index = if let Some(index) = self.style_index.get(&key) {
            *index
        } else {
            let index = u32::try_from(self.recording.styles.len()).ok()?;
            self.other_bytes += size_of::<Style>();
            self.recording.styles.push(Style { ink: Ink::Color, mode: mode.clone(), thin_reach });
            self.style_index.insert(key, index);
            index
        };
        self.last_style = Some((mode.clone(), index));
        Some(index)
    }

    /// What a draw is painted with: the same as the one before, more often than not.
    fn state(&mut self, transform: Affine, style: u32, color: [u8; 4], width: f32) -> Option<State> {
        let [a, b, c, d, _, _] = transform.as_coeffs();
        let linear = recent_or_new(&mut self.recording.linears, [a, b, c, d])?;
        Some(State { linear, style, color, width })
    }

    /// Keep a draw. Its path is `elements`, or the image or outline `stored`.
    fn add(&mut self, kind: Kind, elements: &[PathEl], stored: Option<u32>, transform: Affine, paint: &Paint<'_>, mode: &PathDrawMode) {
        if self.failed.is_none() && self.try_add(kind, elements, stored, transform, paint, mode).is_none() {
            self.fail(NotRecorded::Size);
        }
    }

    fn try_add(&mut self, kind: Kind, elements: &[PathEl], stored: Option<u32>, transform: Affine, paint: &Paint<'_>, mode: &PathDrawMode) -> Option<()> {
        let (style, color) = match paint {
            Paint::Color(color) => (self.style(mode)?, color.to_rgba().to_rgba8()),
            Paint::Pattern(pattern) => (self.pattern_style(pattern, mode)?, [0; 4]),
        };
        let width = if let PathDrawMode::Stroke(s) = mode { Some(s.line_width) } else { None };
        let state = self.state(transform, style, color, width.unwrap_or(0.0))?;
        let r = &mut self.recording;
        let index = r.count;
        r.count = index.checked_add(1)?;
        let bounds = bounds(elements, transform, width, r.styles.get(style as usize)?);
        r.places.push(Place { bounds, start: u32::try_from(r.draws.len()).ok()? });
        self.carried = Carried::default();
        let path = stored.map_or(Source::Path(elements), Source::Stored);
        packed::write(&mut r.draws, &mut self.carried, kind, state, transform, &path);
        if let Some(Step::Draws(_, end)) = r.steps.last_mut()
            && *end == index
        {
            *end = index.checked_add(1)?;
        } else {
            r.steps.push(Step::Draws(index, index.checked_add(1)?));
        }
        (self.bytes() <= self.max_bytes).then_some(())
    }

    /// The place of a glyph's outline among those kept, which it joins the first time.
    fn outline(&mut self, id: u128, path: &BezPath) -> Option<u32> {
        if let Some(place) = self.glyphs.get(&id) {
            return Some(*place);
        }
        let r = &mut self.recording;
        let place = u32::try_from(r.outline_starts.len()).ok()?;
        r.outline_starts.push(u32::try_from(r.outlines.len()).ok()?);
        packed::write_outline(&mut r.outlines, path.elements());
        self.glyphs.insert(id, place);
        Some(place)
    }
}

/// The place of `value` in `kept`, where it joins unless it is among the last few: a drawing goes
/// back and forth between a handful, and looking further would take longer than it saves.
fn recent_or_new<T: PartialEq>(kept: &mut Vec<T>, value: T) -> Option<u32> {
    let place = match kept.iter().rev().take(8).position(|k| *k == value) {
        Some(back) => kept.len() - 1 - back,
        None => {
            kept.push(value);
            kept.len() - 1
        }
    };
    u32::try_from(place).ok()
}

/// Whether two modes differ in nothing but a stroke's width.
fn same_style(a: &PathDrawMode, b: &PathDrawMode) -> bool {
    match (a, b) {
        (PathDrawMode::Fill(a), PathDrawMode::Fill(b)) => a == b,
        (PathDrawMode::Stroke(a), PathDrawMode::Stroke(b)) => {
            (a.line_cap, a.line_join, a.miter_limit.to_bits(), a.dash_offset.to_bits())
                == (b.line_cap, b.line_join, b.miter_limit.to_bits(), b.dash_offset.to_bits())
                && a.dash_array.iter().map(|d| d.to_bits()).eq(b.dash_array.iter().map(|d| d.to_bits()))
        }
        _ => false,
    }
}

/// How far a stroke reaches, in half widths: a miter join as far as its limit, a square cap √2.
fn miter_factor(props: &StrokeProps) -> f32 {
    let miter = props.miter_limit.abs();
    if miter.is_finite() { miter.max(std::f32::consts::SQRT_2) } else { f32::INFINITY }
}

/// The bounds in page space of a path stroked `width` wide, or filled.
fn bounds(elements: &[PathEl], transform: Affine, width: Option<f32>, style: &Style) -> Bounds {
    let thin_reach = style.thin_reach;
    let mut points = Rect::new(f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in elements.iter().flat_map(packed::points) {
        points = points.union_pt(p);
    }
    // `may_paint_canvas` grows the path by the same reach, in user space.
    // The style's thin reach is half its miter factor.
    let reach = width.map_or(0.0, |width| f64::from(width.max(0.01)) * f64::from(thin_reach));
    let grow = reach + crate::renderer::DRAW_SLACK;
    let page = transform.transform_rect_bbox(points.inflate(grow, grow));
    if page.is_finite() && thin_reach.is_finite() {
        Bounds { x0: page.x0 as f32, y0: page.y0 as f32, x1: page.x1 as f32, y1: page.y1 as f32, thin_reach }
    } else {
        Bounds::EVERYWHERE
    }
}

impl<'a> Device<'a> for Recorder {
    fn actual_text(&mut self, _: &[u8]) {
        self.recording.text = true;
    }

    fn finished(&self) -> bool {
        self.failed.is_some() || self.shared.as_ref().is_some_and(|shared| shared.failed.load(Ordering::Relaxed))
    }

    fn begin_part(&mut self, stored: usize) -> Part {
        let Some(shared) = self.shared.clone().filter(|_| stored >= PART && self.around.is_none() && self.failed.is_none() && !self.knockout.contains(&true))
        else {
            return Part::Within;
        };
        let part = self.met;
        self.met += 1;
        self.push_step(Step::Part(part));
        // Whatever it leaves set.
        self.blend = None;
        if shared.taken.compare_exchange(part, self.met, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return Part::Skipped;
        }
        let inside = Self { shared: Some(shared), blend: None, ..Self::new(self.max_bytes) };
        let around = std::mem::replace(self, inside);
        self.around = Some(Box::new(around));
        Part::Taken
    }

    fn end_part(&mut self) {
        let Some(around) = self.around.take() else { return };
        let read = std::mem::replace(self, *around);
        if let Some(reason) = read.failed {
            return self.fail(reason);
        }
        let Some(shared) = &self.shared else { return };
        let layer = read.recording.finish();
        let bytes = shared.bytes.fetch_add(layer.bytes(), Ordering::Relaxed).saturating_add(layer.bytes());
        lock(&shared.parts).push((self.met - 1, layer));
        if bytes > self.max_bytes {
            self.fail(NotRecorded::Size);
        }
    }

    fn set_soft_mask(&mut self, mask: Option<SoftMask<'a>>) {
        if mask.is_some() {
            self.fail(NotRecorded::SoftMask);
        }
    }

    fn set_blend_mode(&mut self, blend_mode: BlendMode) {
        if self.blend != Some(blend_mode) {
            self.blend = Some(blend_mode);
            self.push_step(Step::Blend(blend_mode));
        }
    }

    fn draw_path(&mut self, path: &BezPath, transform: Affine, paint: &Paint<'a>, draw_mode: &PathDrawMode) {
        self.add(Kind::Path, path.elements(), None, transform, paint, draw_mode);
    }

    fn draw_rect(&mut self, rect: &Rect, transform: Affine, paint: &Paint<'a>, draw_mode: &PathDrawMode) {
        let corners = [PathEl::MoveTo(Point::new(rect.x0, rect.y0)), PathEl::LineTo(Point::new(rect.x1, rect.y1))];
        self.add(Kind::Rect, &corners, None, transform, paint, draw_mode);
    }

    fn fill_without_area(&mut self, path: &BezPath, transform: Affine, paint: &Paint<'a>) -> bool {
        self.add(Kind::WithoutArea, path.elements(), None, transform, paint, &PathDrawMode::Fill(FillRule::NonZero));
        true
    }

    fn clip_without_area(&mut self) {
        self.fail(NotRecorded::ClipWithoutArea);
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        if self.failed.is_some() {
            return;
        }
        self.other_bytes += size_of::<ClipPath>() + size_of_val(clip_path.path.elements());
        self.recording.clips.push(clip_path.clone());
        self.push_step(Step::PushClip((self.recording.clips.len() - 1) as u32));
    }

    fn pop_clip_path(&mut self) {
        self.push_step(Step::PopClip);
    }

    fn push_transparency_group(&mut self, opacity: f32, mask: Option<SoftMask<'a>>, blend_mode: BlendMode) {
        if mask.is_some() {
            self.fail(NotRecorded::SoftMask);
        }
        self.knockout.push(false);
        self.push_step(Step::PushGroup { opacity, blend: blend_mode, knockout: false });
    }

    fn pop_transparency_group(&mut self) {
        self.push_step(Step::PopGroup);
        if self.knockout.pop() == Some(true) {
            self.blend = None;
        }
    }

    fn draw_glyph(&mut self, glyph: &Glyph<'a>, transform: Affine, glyph_transform: Affine, paint: &Paint<'a>, draw_mode: &GlyphDrawMode) {
        self.recording.text = true;
        match (glyph, draw_mode) {
            (_, GlyphDrawMode::Clip | GlyphDrawMode::Invisible) => {}
            (Glyph::Outline(outline), GlyphDrawMode::Fill) => {
                let id = outline.identifier().cache_key();
                let path = outline.outline();
                let Some(place) = self.outline(id, &path) else { return self.fail(NotRecorded::Size) };
                self.add(Kind::Text, path.elements(), Some(place), transform * glyph_transform, paint, &PathDrawMode::Fill(FillRule::NonZero));
            }
            (Glyph::Outline(outline), GlyphDrawMode::Stroke(props)) => {
                let path = glyph_transform * outline.outline();
                self.add(Kind::Text, path.elements(), None, transform, paint, &PathDrawMode::Stroke(props.clone()));
            }
            (Glyph::Type3(glyph), GlyphDrawMode::Fill) => {
                self.push_step(Step::Type3(true));
                glyph.interpret(self, transform, glyph_transform, paint);
                self.push_step(Step::Type3(false));
            }
            (Glyph::Type3(glyph), GlyphDrawMode::Stroke(_)) => glyph.interpret(self, transform, glyph_transform, paint),
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, transform: Affine) {
        if self.failed.is_some() {
            return;
        }
        let size = (image.width(), image.height());
        // Far more than a page's pictures come to; refused before it is decoded.
        if u64::from(size.0) * u64::from(size.1) > self.max_bytes as u64 {
            return self.fail(NotRecorded::Size);
        }
        let unpainted = Paint::Color(Color::from_rgba(AlphaColor::from_rgba8(0, 0, 0, 255)));
        match image {
            Image::Raster(r) => {
                if r.decode_depends_on_size() {
                    return self.fail(NotRecorded::Image);
                }
                self.image(r.decoded_key().map(|key| (key, false)), size, transform, &unpainted, || {
                    let mut decoded = None;
                    r.with_rgba(|image, alpha| decoded = Some(Samples::Image(image, alpha)), None);
                    decoded
                });
            }
            Image::Stencil(s) => {
                if s.decode_depends_on_size() {
                    return self.fail(NotRecorded::Image);
                }
                self.image(s.decoded_key().map(|key| (key, true)), size, transform, s.paint(), || {
                    let mut decoded = None;
                    s.with_stencil(|stencil, _| decoded = Some(Samples::Stencil(stencil)), None);
                    decoded
                });
            }
        }
    }

    fn knockout_image(&mut self, _image: &hayro_interpret::RasterImage<'_>, _transform: Affine) {
        if self.in_knockout_group() {
            self.fail(NotRecorded::Group);
        }
    }

    fn begin_annotations(&mut self) {
        self.push_step(Step::Annotations(true));
    }

    fn end_annotations(&mut self) {
        self.push_step(Step::Annotations(false));
    }

    fn set_knockout(&mut self) {
        let (Some(open), Some(Step::PushGroup { knockout, .. })) = (self.knockout.last_mut(), self.recording.steps.last_mut()) else {
            return self.fail(NotRecorded::Group);
        };
        *open = true;
        *knockout = true;
        self.blend = None;
    }

    fn in_knockout_group(&mut self) -> bool {
        self.knockout.last() == Some(&true)
    }

    // A group or an image inside a knockout group, and one drawn in passes: a fill and stroke in
    // one operator, the knockout group nearly every page has, needs none of it.
    fn knockout_erase_wanted(&mut self) -> bool {
        if self.in_knockout_group() {
            self.fail(NotRecorded::Group);
        }
        false
    }

    fn knockout_shape(&mut self, _shape: &BezPath) {
        if self.in_knockout_group() {
            self.fail(NotRecorded::Group);
        }
    }

    fn begin_knockout_pass(&mut self, _mode: BlendMode) {
        self.fail(NotRecorded::Group);
    }

    fn draw_isolated_cmyk_group(&mut self, _group: &CmykGroup<'a, '_>) -> bool {
        self.fail(NotRecorded::Group);
        true
    }
}
