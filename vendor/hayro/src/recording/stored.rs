//! A [`Layer`] as bytes, to keep it in a file for the next time the document is opened.
//!
//! The bytes are for the build that wrote them: whoever keeps them must tell versions apart
//! ([`Layer::FORMAT`]) and notice damage. Bytes that don't read back give `None`, never a panic or
//! more memory than they take.

use super::{Bounds, DecodedImage, Ink, Layer, Place, Samples, Step, Style};
use hayro_interpret::pattern::{RecordedTiling, TilingParts};
use hayro_interpret::{BlendMode, ClipPath, FillRule, ImageData, LumaData, PathDrawMode, RgbData, StrokeProps};
use kurbo::{Affine, BezPath, Cap, Join, PathEl, Point, Rect};
use std::sync::Arc;

const BLEND_MODES: [BlendMode; 16] = [
    BlendMode::Normal,
    BlendMode::Multiply,
    BlendMode::Screen,
    BlendMode::Overlay,
    BlendMode::Darken,
    BlendMode::Lighten,
    BlendMode::ColorDodge,
    BlendMode::ColorBurn,
    BlendMode::HardLight,
    BlendMode::SoftLight,
    BlendMode::Difference,
    BlendMode::Exclusion,
    BlendMode::Hue,
    BlendMode::Saturation,
    BlendMode::Color,
    BlendMode::Luminosity,
];
const CAPS: [Cap; 3] = [Cap::Butt, Cap::Square, Cap::Round];
const JOINS: [Join; 3] = [Join::Bevel, Join::Miter, Join::Round];

/// Cells inside cells followed at most; the interpreter stops sooner.
const DEEPEST: u8 = 16;

impl Layer {
    /// Changes whenever the bytes, or what a recording holds, mean something else.
    pub const FORMAT: u32 = 2;

    /// The layer as bytes. `None` for one that paints a shading, which has none.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut out = Out(Vec::with_capacity(self.bytes().saturating_add(4096)));
        out.layer(self, 0)?;
        Some(out.0)
    }

    /// The layer [`Self::to_bytes`] gave `bytes` for.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut input = In(bytes);
        let layer = input.layer(0)?;
        input.0.is_empty().then_some(layer)
    }
}

struct Out(Vec<u8>);

impl Out {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    fn f64s(&mut self, all: &[f64]) {
        for v in all {
            self.0.extend(v.to_bits().to_le_bytes());
        }
    }

    fn len(&mut self, len: usize) {
        self.0.extend((len as u64).to_le_bytes());
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.len(bytes.len());
        self.0.extend_from_slice(bytes);
    }

    fn layer(&mut self, layer: &Layer, depth: u8) -> Option<()> {
        if depth > DEEPEST {
            return None;
        }
        self.len(layer.steps.len());
        for step in &layer.steps {
            self.step(*step)?;
        }
        self.bytes(&layer.draws);
        self.u32(layer.count);
        self.len(layer.places.len());
        for Place { bounds: b, start } in &layer.places {
            for v in [b.x0, b.y0, b.x1, b.y1, b.thin_reach] {
                self.f32(v);
            }
            self.u32(*start);
        }
        self.bytes(&layer.outlines);
        self.len(layer.outline_starts.len());
        for start in &layer.outline_starts {
            self.u32(*start);
        }
        self.len(layer.linears.len());
        for linear in &layer.linears {
            self.f64s(linear);
        }
        self.len(layer.styles.len());
        // Patterns painted before in this layer, by their instance, and their cells.
        let mut instances: Vec<u64> = Vec::new();
        let mut cells: Vec<*const Layer> = Vec::new();
        for style in &layer.styles {
            self.mode(&style.mode)?;
            self.f32(style.thin_reach);
            match &style.ink {
                Ink::Color => self.u8(0),
                Ink::Shading(_) => return None,
                Ink::Tiling(tiling) => {
                    self.u8(1);
                    let (parts, cell) = tiling.parts();
                    self.0.extend(parts.cache_key.to_le_bytes());
                    self.f64s(&[parts.bbox.x0, parts.bbox.y0, parts.bbox.x1, parts.bbox.y1]);
                    self.f32(parts.step.0);
                    self.f32(parts.step.1);
                    self.f64s(&parts.matrix.as_coeffs());
                    self.u8(u8::from(parts.is_color));
                    self.place(&mut instances, tiling.instance())?;
                    let cell = cell.as_any().downcast_ref::<Layer>()?;
                    if self.place(&mut cells, std::ptr::from_ref(cell))? {
                        self.layer(cell, depth + 1)?;
                    }
                }
            }
        }
        self.len(layer.clips.len());
        for clip in &layer.clips {
            self.u8(u8::from(clip.fill == FillRule::EvenOdd));
            self.path(&clip.path);
        }
        self.len(layer.images.len());
        for image in &layer.images {
            self.u32(image.size.0);
            self.u32(image.size.1);
            match &image.samples {
                Samples::Image(ImageData::Rgb(d), alpha) => {
                    self.u8(0);
                    self.samples(&d.data, [d.width, d.height], (d.interpolate, d.one_bit), d.scale_factors);
                    self.alpha(alpha.as_ref());
                }
                Samples::Image(ImageData::Luma(d), alpha) => {
                    self.u8(1);
                    self.luma(d);
                    self.alpha(alpha.as_ref());
                }
                Samples::Stencil(d) => {
                    self.u8(2);
                    self.luma(d);
                }
            }
        }
        self.u8(u8::from(layer.text));
        self.len(layer.parts.len());
        for part in &layer.parts {
            self.layer(part, depth + 1)?;
        }
        Some(())
    }

    /// Write the place of `value` among `known`, which it joins; whether it is new.
    fn place<T: PartialEq>(&mut self, known: &mut Vec<T>, value: T) -> Option<bool> {
        // The last few first: a pattern is used many times in a row.
        let at = known.iter().rposition(|k| *k == value);
        self.u32(u32::try_from(at.unwrap_or(known.len())).ok()?);
        if at.is_none() {
            known.push(value);
        }
        Some(at.is_none())
    }

    fn step(&mut self, step: Step) -> Option<()> {
        match step {
            Step::Draws(from, to) => {
                self.u8(0);
                self.u32(from);
                self.u32(to);
            }
            Step::Blend(mode) => {
                self.u8(1);
                self.blend(mode)?;
            }
            Step::PushClip(clip) => {
                self.u8(2);
                self.u32(clip);
            }
            Step::PopClip => self.u8(3),
            Step::PushGroup { opacity, blend, knockout } => {
                self.u8(4);
                self.f32(opacity);
                self.blend(blend)?;
                self.u8(u8::from(knockout));
            }
            Step::PopGroup => self.u8(5),
            Step::Annotations(on) => {
                self.u8(6);
                self.u8(u8::from(on));
            }
            Step::Type3(on) => {
                self.u8(7);
                self.u8(u8::from(on));
            }
            Step::Part(n) => {
                self.u8(8);
                self.u32(n);
            }
        }
        Some(())
    }

    fn blend(&mut self, mode: BlendMode) -> Option<()> {
        self.u8(BLEND_MODES.iter().position(|m| *m == mode)? as u8);
        Some(())
    }

    fn mode(&mut self, mode: &PathDrawMode) -> Option<()> {
        match mode {
            PathDrawMode::Fill(rule) => self.u8(u8::from(*rule == FillRule::EvenOdd)),
            PathDrawMode::Stroke(s) => {
                self.u8(2);
                self.f32(s.line_width);
                self.u8(CAPS.iter().position(|c| *c == s.line_cap)? as u8);
                self.u8(JOINS.iter().position(|j| *j == s.line_join)? as u8);
                self.f32(s.miter_limit);
                self.f32(s.dash_offset);
                self.len(s.dash_array.len());
                for dash in &s.dash_array {
                    self.f32(*dash);
                }
            }
        }
        Some(())
    }

    fn path(&mut self, path: &BezPath) {
        self.len(path.elements().len());
        for el in path.elements() {
            let (verb, points): (u8, &[Point]) = match el {
                PathEl::MoveTo(a) => (0, &[*a]),
                PathEl::LineTo(a) => (1, &[*a]),
                PathEl::QuadTo(a, b) => (2, &[*a, *b]),
                PathEl::CurveTo(a, b, c) => (3, &[*a, *b, *c]),
                PathEl::ClosePath => (4, &[]),
            };
            self.u8(verb);
            for p in points {
                self.f64s(&[p.x, p.y]);
            }
        }
    }

    fn samples(&mut self, data: &[u8], size: [u32; 2], (interpolate, one_bit): (bool, bool), scale: (f32, f32)) {
        self.u32(size[0]);
        self.u32(size[1]);
        self.u8(u8::from(interpolate) | u8::from(one_bit) << 1);
        self.f32(scale.0);
        self.f32(scale.1);
        self.bytes(data);
    }

    fn luma(&mut self, d: &LumaData) {
        self.samples(&d.data, [d.width, d.height], (d.interpolate, d.one_bit), d.scale_factors);
    }

    fn alpha(&mut self, alpha: Option<&LumaData>) {
        self.u8(u8::from(alpha.is_some()));
        if let Some(alpha) = alpha {
            self.luma(alpha);
        }
    }
}

struct In<'b>(&'b [u8]);

impl<'b> In<'b> {
    fn take(&mut self, len: usize) -> Option<&'b [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|[b]| b)
    }

    fn flag(&mut self) -> Option<bool> {
        self.u8().map(|b| b != 0)
    }

    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn f32(&mut self) -> Option<f32> {
        self.u32().map(f32::from_bits)
    }

    fn f64(&mut self) -> Option<f64> {
        self.array().map(|b| f64::from_bits(u64::from_le_bytes(b)))
    }

    fn f64s<const N: usize>(&mut self) -> Option<[f64; N]> {
        let mut all = [0.0; N];
        for v in &mut all {
            *v = self.f64()?;
        }
        Some(all)
    }

    fn bytes(&mut self) -> Option<Vec<u8>> {
        let len = usize::try_from(u64::from_le_bytes(self.array()?)).ok()?;
        self.take(len).map(<[u8]>::to_vec)
    }

    /// As many values as were written, of which each took `least` bytes or more.
    fn all<T>(&mut self, least: usize, mut one: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let len = usize::try_from(u64::from_le_bytes(self.array()?)).ok()?;
        if len.checked_mul(least)? > self.0.len() {
            return None;
        }
        let mut all = Vec::with_capacity(len);
        for _ in 0..len {
            all.push(one(self)?);
        }
        Some(all)
    }

    fn layer(&mut self, depth: u8) -> Option<Layer> {
        if depth > DEEPEST {
            return None;
        }
        let steps = self.all(1, Self::step)?;
        let draws = self.bytes()?;
        let count = self.u32()?;
        let places = self.all(24, |i| {
            let [x0, y0, x1, y1, thin_reach] = [i.f32()?, i.f32()?, i.f32()?, i.f32()?, i.f32()?];
            Some(Place { bounds: Bounds { x0, y0, x1, y1, thin_reach }, start: i.u32()? })
        })?;
        let outlines = self.bytes()?;
        let outline_starts = self.all(4, Self::u32)?;
        let linears = self.all(32, Self::f64s::<4>)?;
        let mut instances: Vec<u64> = Vec::new();
        let mut cells: Vec<Arc<Layer>> = Vec::new();
        let styles = self.all(6, |i| {
            let mode = i.mode()?;
            let thin_reach = i.f32()?;
            let ink = if i.flag()? { Ink::Tiling(Box::new(i.tiling(&mut instances, &mut cells, depth)?)) } else { Ink::Color };
            Some(Style { ink, mode, thin_reach })
        })?;
        let clips = self.all(9, |i| {
            let fill = if i.flag()? { FillRule::EvenOdd } else { FillRule::NonZero };
            Some(ClipPath { path: i.path()?, fill })
        })?;
        let images = self.all(34, |i| {
            let size = (i.u32()?, i.u32()?);
            let samples = match i.u8()? {
                0 => {
                    let (data, [width, height], (interpolate, one_bit), scale_factors) = i.samples(3)?;
                    let image = RgbData { data, width, height, interpolate, one_bit, scale_factors };
                    Samples::Image(ImageData::Rgb(image), i.alpha()?)
                }
                1 => Samples::Image(ImageData::Luma(i.luma()?), i.alpha()?),
                2 => Samples::Stencil(i.luma()?),
                _ => return None,
            };
            Some(DecodedImage { size, samples })
        })?;
        let text = self.flag()?;
        let parts = self.all(1, |i| i.layer(depth + 1))?;
        Some(Layer { steps, draws, count, places, outlines, outline_starts, linears, styles, clips, images, text, parts })
    }

    fn tiling(&mut self, instances: &mut Vec<u64>, cells: &mut Vec<Arc<Layer>>, depth: u8) -> Option<RecordedTiling> {
        let cache_key = u128::from_le_bytes(self.array()?);
        let [x0, y0, x1, y1] = self.f64s()?;
        let step = (self.f32()?, self.f32()?);
        let matrix = Affine::new(self.f64s()?);
        let is_color = self.flag()?;
        let instance = self.u32()? as usize;
        let cell = self.u32()? as usize;
        if cell == cells.len() {
            cells.push(Arc::new(self.layer(depth + 1)?));
        }
        let parts = TilingParts { cache_key, bbox: Rect::new(x0, y0, x1, y1), step, matrix, is_color };
        let tiling = RecordedTiling::from_parts(parts, cells.get(cell)?.clone(), instances.get(instance).copied());
        if instance == instances.len() {
            instances.push(tiling.instance());
        }
        (instance < instances.len()).then_some(tiling)
    }

    fn step(&mut self) -> Option<Step> {
        Some(match self.u8()? {
            0 => Step::Draws(self.u32()?, self.u32()?),
            1 => Step::Blend(self.blend()?),
            2 => Step::PushClip(self.u32()?),
            3 => Step::PopClip,
            4 => Step::PushGroup { opacity: self.f32()?, blend: self.blend()?, knockout: self.flag()? },
            5 => Step::PopGroup,
            6 => Step::Annotations(self.flag()?),
            7 => Step::Type3(self.flag()?),
            8 => Step::Part(self.u32()?),
            _ => return None,
        })
    }

    fn blend(&mut self) -> Option<BlendMode> {
        BLEND_MODES.get(usize::from(self.u8()?)).copied()
    }

    fn mode(&mut self) -> Option<PathDrawMode> {
        Some(match self.u8()? {
            0 => PathDrawMode::Fill(FillRule::NonZero),
            1 => PathDrawMode::Fill(FillRule::EvenOdd),
            2 => PathDrawMode::Stroke(StrokeProps {
                line_width: self.f32()?,
                line_cap: *CAPS.get(usize::from(self.u8()?))?,
                line_join: *JOINS.get(usize::from(self.u8()?))?,
                miter_limit: self.f32()?,
                dash_offset: self.f32()?,
                dash_array: self.all(4, Self::f32)?.into(),
            }),
            _ => return None,
        })
    }

    fn path(&mut self) -> Option<BezPath> {
        let point = |i: &mut Self| i.f64s().map(|[x, y]| Point::new(x, y));
        let elements = self.all(1, |i| {
            Some(match i.u8()? {
                0 => PathEl::MoveTo(point(i)?),
                1 => PathEl::LineTo(point(i)?),
                2 => PathEl::QuadTo(point(i)?, point(i)?),
                3 => PathEl::CurveTo(point(i)?, point(i)?, point(i)?),
                4 => PathEl::ClosePath,
                _ => return None,
            })
        })?;
        // A path starts with a move, which `from_vec` insists on.
        matches!(elements.first(), None | Some(PathEl::MoveTo(_))).then(|| BezPath::from_vec(elements))
    }

    #[allow(clippy::type_complexity)]
    fn samples(&mut self, channels: usize) -> Option<(Vec<u8>, [u32; 2], (bool, bool), (f32, f32))> {
        let size = [self.u32()?, self.u32()?];
        let flags = self.u8()?;
        let scale = (self.f32()?, self.f32()?);
        let data = self.bytes()?;
        let expected = (size[0] as usize).checked_mul(size[1] as usize)?.checked_mul(channels)?;
        (data.len() == expected).then_some((data, size, (flags & 1 != 0, flags & 2 != 0), scale))
    }

    fn luma(&mut self) -> Option<LumaData> {
        let (data, [width, height], (interpolate, one_bit), scale_factors) = self.samples(1)?;
        Some(LumaData { data, width, height, interpolate, one_bit, scale_factors })
    }

    fn alpha(&mut self) -> Option<Option<LumaData>> {
        if self.flag()? { self.luma().map(Some) } else { Some(None) }
    }
}
