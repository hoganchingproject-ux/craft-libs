//! Bounded, premultiplied RGBA8 raster output, with explicit viewport and background.

use crate::{
    interpret::{InterpreterSettings, InterpreterWarning},
    syntax::page::Page,
};
use flate2::{Compression, read::DeflateDecoder, write::DeflateEncoder};
pub use hayro::{ColorReplacement, Layer, NotRecorded, PageRecording, RenderCache};
use std::io::{Read as _, Write as _};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

/// Hard bounds on output allocation. These do not bound every backend scratch allocation.
pub const MAX_SIDE: u32 = 8192;
/// Largest output area in pixels. Together with [`MAX_SIDE`] it bounds the output buffer.
pub const MAX_PIXELS: u64 = 64_000_000;

/// Geometry and colour options for one render.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Device pixels per page unit (x, y). Both must be finite and above 0.
    pub scale: [f32; 2],
    /// Explicit device-pixel viewport. When absent the scaled page size is floored, with
    /// at least one pixel per side. Callers that need edge coverage can supply a rounded-up size.
    pub size: Option<[u32; 2]>,
    /// Top-left viewport origin in device pixels of the scaled page.
    pub offset: [f32; 2],
    /// Straight-alpha sRGB bytes; output pixels are always premultiplied.
    pub background: [u8; 4],
    /// Generic solid-colour mapping; reading presets and print bypass policy belong to callers.
    /// It also maps a plate's gray film (`InterpreterSettings::plate`), so a plate render that
    /// must keep its tints leaves it `None`. Knockout clears are never mapped.
    pub color_replacement: Option<ColorReplacement>,
    /// Maximum coverage (alpha) values the rasterizer keeps for the page; paths past it are
    /// omitted while preserving what already fitted, and `Diagnostics::content_truncated` is set
    /// alongside `InterpreterWarning::ContentTruncated`. `None` keeps up to `2^31` values.
    pub max_coverage: Option<usize>,
    /// Extra threads for a page with many paths; the output is the same with any number. They need
    /// the `raster-threads` feature. 0 (the default) renders on the calling thread alone.
    pub threads: u16,
}

impl Default for Options {
    fn default() -> Self {
        Self { scale: [1.0, 1.0], size: None, offset: [0.0, 0.0], background: [0; 4], color_replacement: None, max_coverage: None, threads: 0 }
    }
}

/// Warnings the backend reported during a render.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Diagnostics {
    /// An image could not be decoded and is missing from the output.
    pub image_decode_failed: bool,
    /// Reserved by the backend, which currently does not emit this warning.
    pub unsupported_font: bool,
    /// The backend reported omitted, failed, or budget-limited content.
    pub content_truncated: bool,
}

impl Diagnostics {
    /// `true` when no warning was reported.
    pub fn is_empty(self) -> bool {
        !self.image_decode_failed && !self.unsupported_font && !self.content_truncated
    }
}

/// Why a render failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("PDF page has an empty or non-finite crop box")]
    #[allow(missing_docs)]
    InvalidPage,
    #[error("PDF raster scale or viewport offset is invalid")]
    #[allow(missing_docs)]
    InvalidOptions,
    #[error("PDF raster exceeds the output size limit")]
    #[allow(missing_docs)]
    OutputLimit,
    #[error("PDF raster buffer length does not match its dimensions")]
    #[allow(missing_docs)]
    BufferLength,
    #[error("PDF raster buffer could not be allocated")]
    #[allow(missing_docs)]
    Allocation,
    #[error("PDF rendering was cancelled")]
    #[allow(missing_docs)]
    Cancelled,
    /// After this error callers must discard the document parser and render cache.
    #[error("PDF renderer failed internally")]
    BackendPanic,
}

/// Validate geometry before converting sizes or allocating. A zero-size output is rejected.
pub fn dimensions(page: &Page<'_>, options: &Options) -> Result<[u32; 2], Error> {
    let (w, h) = page.render_dimensions();
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(Error::InvalidPage);
    }
    if options.scale.iter().any(|s| !s.is_finite() || *s <= 0.0) || options.offset.iter().any(|s| !s.is_finite()) {
        return Err(Error::InvalidOptions);
    }
    let size = if let Some(size) = options.size {
        size
    } else {
        let scaled = [w * options.scale[0], h * options.scale[1]];
        if scaled.iter().any(|s| !s.is_finite() || *s > MAX_SIDE as f32) {
            return Err(Error::OutputLimit);
        }
        [scaled[0].floor().max(1.0) as u32, scaled[1].floor().max(1.0) as u32]
    };
    if size.iter().any(|s| *s == 0 || *s > MAX_SIDE) || u64::from(size[0]) * u64::from(size[1]) > MAX_PIXELS {
        return Err(Error::OutputLimit);
    }
    Ok(size)
}

/// Render directly into a caller-owned buffer. The buffer must be discarded after any error.
/// Settings preserve caller fonts, annotation policy, OCG identities, cancellation and warning
/// callbacks. Diagnostics report only warnings the backend actually emits, not all fidelity loss.
pub fn render_into<'a>(
    page: &'a Page<'a>,
    cache: &RenderCache<'a>,
    settings: &InterpreterSettings,
    options: &Options,
    buffer: &mut [u8],
) -> Result<Diagnostics, Error> {
    render_source(page, None, cache, settings, options, buffer)
}

/// Read `page` once into a recording of at most about `max_bytes`, which [`render_recording_into`]
/// then draws at any scale and offset without reading the page again. The inner error says what
/// a recording cannot keep of the page, which is then drawn with [`render_into`].
/// Warnings go to the sinks of `settings` as the page is read, also when nothing is recorded.
pub fn record<'a>(
    page: &'a Page<'a>,
    cache: &RenderCache<'a>,
    settings: &InterpreterSettings,
    max_bytes: usize,
) -> Result<Result<PageRecording, NotRecorded>, Error> {
    catch_unwind(AssertUnwindSafe(|| hayro::record_page(page, cache, settings, max_bytes))).map_err(|_| Error::BackendPanic)
}

/// [`record`] for the page's own content, or for its annotations alone. The two make a
/// [`PageRecording`], and the content of a page whose annotations alone changed can be used again
/// ([`crate::interpret::page_content_key`]).
pub fn record_layer<'a>(
    page: &'a Page<'a>,
    cache: &RenderCache<'a>,
    settings: &InterpreterSettings,
    content: bool,
    max_bytes: usize,
) -> Result<Result<Layer, NotRecorded>, Error> {
    catch_unwind(AssertUnwindSafe(|| hayro::record_layer(page, cache, settings, content, max_bytes))).map_err(|_| Error::BackendPanic)
}

/// [`record_layer`] of the page's content by `threads` readings of it side by side: sooner for a page that is
/// mostly large forms, and as much more work for what is outside them.
pub fn record_layer_on(
    page: &Page<'_>,
    settings: &InterpreterSettings,
    max_bytes: usize,
    threads: usize,
) -> Result<Result<Layer, NotRecorded>, Error> {
    catch_unwind(AssertUnwindSafe(|| hayro::record_layer_on(page, settings, max_bytes, threads))).map_err(|_| Error::BackendPanic)
}

/// How [`render_recording_into`] draws a recording.
pub struct Recorded<'r> {
    /// What of the page to draw.
    pub part: RecordedPart<'r>,
    /// Asked now and then while drawing, on any of its threads: once it says so the picture is no
    /// longer wanted, and drawing ends with [`Error::Cancelled`].
    pub stop: &'r (dyn Fn() -> bool + Sync),
}

/// What of a page [`render_recording_into`] draws.
#[derive(Clone, Copy)]
pub enum RecordedPart<'r> {
    /// All of it.
    Whole,
    /// Its own content without its annotations, only to make a [`ContentPicture`] of.
    Content,
    /// The page as [`Self::Whole`] draws it, with its content taken from a picture drawn with the
    /// same options.
    Over(&'r ContentPicture),
}

/// What a page's own content looks like, without its annotations: when they alone change, only they
/// are drawn again. Runs of one pixel are kept once, as most of a drawing is empty, and the rest is
/// deflated.
pub struct ContentPicture {
    size: [u32; 2],
    /// Words, deflated: a length, with [`Self::RUN`] set before the one pixel of a run, or before
    /// that many pixels.
    words: Vec<u8>,
    /// How many words there are.
    count: usize,
}

impl ContentPicture {
    const RUN: u32 = 1 << 31;

    /// Keep the pixels that [`RecordedPart::Content`] drew. `None` if there are too many or too few.
    pub fn new([width, height]: [u32; 2], pixels: &[u8]) -> Option<Self> {
        let count = usize::try_from(u64::from(width) * u64::from(height)).ok()?;
        if pixels.len() != count.checked_mul(4)? || count >= Self::RUN as usize {
            return None;
        }
        let pixels: &[[u8; 4]] = bytemuck::try_cast_slice(pixels).ok()?;
        let mut words = Vec::new();
        let mut plain: Vec<u32> = Vec::new();
        let flush = |plain: &mut Vec<u32>, words: &mut Vec<u32>| {
            if !plain.is_empty() {
                words.push(plain.len() as u32);
                words.append(plain);
            }
        };
        for run in pixels.chunk_by(|a, b| a == b) {
            let pixel = u32::from_ne_bytes(*run.first()?);
            if run.len() < 4 {
                plain.extend(run.iter().map(|_| pixel));
            } else {
                flush(&mut plain, &mut words);
                words.extend([Self::RUN | run.len() as u32, pixel]);
            }
        }
        flush(&mut plain, &mut words);
        let mut deflated = DeflateEncoder::new(Vec::new(), Compression::fast());
        deflated.write_all(bytemuck::cast_slice(&words)).ok()?;
        let count = words.len();
        let mut words = deflated.finish().ok()?;
        words.shrink_to_fit();
        Some(Self { size: [width, height], words, count })
    }

    /// The memory it holds, in bytes.
    pub fn bytes(&self) -> usize {
        self.words.len()
    }

    /// The picture as bytes, to keep it in a file for this same build ([`Layer::FORMAT`]).
    pub fn to_bytes(&self) -> Vec<u8> {
        let head = [u64::from(self.size[0]), u64::from(self.size[1]), self.count as u64];
        let mut bytes: Vec<u8> = head.iter().flat_map(|n| n.to_le_bytes()).collect();
        bytes.extend_from_slice(&self.words);
        bytes
    }

    /// The picture [`Self::to_bytes`] gave `bytes` for.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (head, words) = bytes.split_at_checked(24)?;
        let mut head = head.chunks_exact(8).filter_map(|n| n.try_into().ok().map(u64::from_le_bytes));
        let size = [u32::try_from(head.next()?).ok()?, u32::try_from(head.next()?).ok()?];
        let count = usize::try_from(head.next()?).ok()?;
        // Never more words than two for each pixel.
        let most = u64::from(size[0]).checked_mul(u64::from(size[1]))?.checked_mul(2)?;
        (count as u64 <= most).then(|| Self { size, words: words.to_vec(), count })
    }

    fn pixmap(&self, width: u32, height: u32) -> Option<hayro::vello_cpu::Pixmap> {
        if self.size != [width, height] {
            return None;
        }
        let (width, height) = (u16::try_from(width).ok()?, u16::try_from(height).ok()?);
        let count = usize::from(width) * usize::from(height);
        let mut pixels: Vec<[u8; 4]> = Vec::new();
        pixels.try_reserve_exact(count).ok()?;
        let mut inflated = vec![0_u32; self.count];
        DeflateDecoder::new(self.words.as_slice()).read_exact(bytemuck::cast_slice_mut(&mut inflated)).ok()?;
        let mut words = inflated.as_slice();
        while let Some((&head, rest)) = words.split_first() {
            let len = (head & !Self::RUN) as usize;
            let used = if head & Self::RUN == 0 {
                pixels.extend_from_slice(bytemuck::cast_slice(rest.get(..len)?));
                len
            } else {
                pixels.resize(pixels.len().checked_add(len)?, rest.first()?.to_ne_bytes());
                1
            };
            words = rest.get(used..)?;
        }
        (pixels.len() == count).then(|| hayro::vello_cpu::Pixmap::from_parts(bytemuck::cast_vec(pixels), width, height))
    }
}

/// [`render_into`] from a recording of the same page with the same settings. Diagnostics are those
/// of drawing it; what reading the page reported went to the settings' sinks in [`record`].
pub fn render_recording_into<'a>(
    page: &'a Page<'a>,
    recording: &PageRecording,
    from: &Recorded<'_>,
    cache: &RenderCache<'a>,
    settings: &InterpreterSettings,
    options: &Options,
    buffer: &mut [u8],
) -> Result<Diagnostics, Error> {
    render_source(page, Some((recording, from)), cache, settings, options, buffer)
}

fn render_source<'a>(
    page: &'a Page<'a>,
    recording: Option<(&PageRecording, &Recorded<'_>)>,
    cache: &RenderCache<'a>,
    settings: &InterpreterSettings,
    options: &Options,
    buffer: &mut [u8],
) -> Result<Diagnostics, Error> {
    let [width, height] = dimensions(page, options)?;
    let expected = u64::from(width) * u64::from(height) * 4;
    if u64::try_from(buffer.len()).ok() != Some(expected) {
        return Err(Error::BufferLength);
    }
    let cancelled = || settings.cancelled.as_ref().is_some_and(|c| c.load(Ordering::Relaxed));
    if cancelled() {
        return Err(Error::Cancelled);
    }
    let warnings = Arc::new(AtomicU8::new(0));
    let sink = warnings.clone();
    let original = settings.warning_sink.clone();
    let settings = InterpreterSettings {
        warning_sink: Arc::new(move |warning| {
            let bit = match warning {
                InterpreterWarning::ImageDecodeFailure => 1,
                InterpreterWarning::UnsupportedFont => 2,
                InterpreterWarning::ContentTruncated => 4,
            };
            sink.fetch_or(bit, Ordering::Relaxed);
            original(warning);
        }),
        ..settings.clone()
    };
    let rs = hayro::RenderSettings {
        color_replacement: options.color_replacement,
        max_coverage: options.max_coverage,
        threads: options.threads,
        x_scale: options.scale[0],
        y_scale: options.scale[1],
        width: Some(width as u16),
        height: Some(height as u16),
        x_offset: options.offset[0],
        y_offset: options.offset[1],
        bg_color: hayro::vello_cpu::color::AlphaColor::from_rgba8(
            options.background[0],
            options.background[1],
            options.background[2],
            options.background[3],
        ),
    };
    catch_unwind(AssertUnwindSafe(|| match recording {
        Some((recording, from)) => {
            let part = match from.part {
                RecordedPart::Whole => hayro::Part::Whole,
                RecordedPart::Content => hayro::Part::Content,
                RecordedPart::Over(content) => match content.pixmap(width, height) {
                    Some(pixmap) => hayro::Part::Over(Arc::new(pixmap)),
                    None => hayro::Part::Whole,
                },
            };
            hayro::render_recording_into(page, recording, &part, from.stop, &settings, &rs, buffer);
        }
        None => hayro::render_into(page, cache, &settings, &rs, buffer),
    }))
    .map_err(|_| Error::BackendPanic)?;
    if cancelled() || recording.is_some_and(|(_, from)| (from.stop)()) {
        return Err(Error::Cancelled);
    }
    let bits = warnings.load(Ordering::Relaxed);
    Ok(Diagnostics { image_decode_failed: bits & 1 != 0, unsupported_font: bits & 2 != 0, content_truncated: bits & 4 != 0 })
}

/// Pixel-word aligned premultiplied RGBA8 output; no GUI or image encoding dependency.
#[derive(Debug)]
pub struct Raster {
    /// Width in device pixels.
    pub width: u32,
    /// Height in device pixels.
    pub height: u32,
    words: Vec<u32>,
    /// Warnings reported while rendering.
    pub diagnostics: Diagnostics,
}
impl Raster {
    /// The pixels as RGBA8 bytes, row by row, `width * height * 4` long.
    pub fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.words)
    }
    /// Consumes the raster and returns the pixels as one `u32` per pixel (the RGBA8 bytes in memory
    /// order).
    pub fn into_words(self) -> Vec<u32> {
        self.words
    }
}

/// Renders `page` into a newly allocated raster.
///
/// Fails with the same errors as [`render_into`] except [`Error::BufferLength`].
pub fn render<'a>(page: &'a Page<'a>, cache: &RenderCache<'a>, settings: &InterpreterSettings, options: &Options) -> Result<Raster, Error> {
    let [width, height] = dimensions(page, options)?;
    let count = usize::try_from(u64::from(width) * u64::from(height)).map_err(|_| Error::OutputLimit)?;
    let mut words = Vec::new();
    words.try_reserve_exact(count).map_err(|_| Error::Allocation)?;
    words.resize(count, 0u32);
    let diagnostics = render_into(page, cache, settings, options, bytemuck::cast_slice_mut(&mut words))?;
    Ok(Raster { width, height, words, diagnostics })
}
