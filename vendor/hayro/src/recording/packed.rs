//! The draws of a recording as bytes. A heavy drawing has a million, most of them a stroke of two
//! points painted like the one before and starting near it, so each holds only what is new: about
//! ten bytes instead of the fifty that its parts take.
//!
//! What is read back is exactly what was written, to the last bit of every coordinate.

use kurbo::{Affine, BezPath, PathEl, Point};

/// What a draw is. Kept in the low bits of its first byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Path,
    /// A path of two points: opposite corners.
    Rect,
    /// A glyph's outline.
    Text,
    /// A fill with no area, which marks whole device pixels (see `Device::fill_without_area`).
    WithoutArea,
    /// An image, or a stencil mask painted in its style's colour.
    Image,
}

const KINDS: [Kind; 5] = [Kind::Path, Kind::Rect, Kind::Text, Kind::WithoutArea, Kind::Image];
const KIND: u8 = 0b111;
/// The rest of the first byte, each for a part that follows, in this order.
const STATE: u8 = 1 << 3;
const ORIGIN: u8 = 1 << 4;
/// The path is kept elsewhere: only its place follows.
const STORED: u8 = 1 << 5;
const FORMAT: u8 = 1 << 6;
/// Verbs. Without them the path is a line from one point to another.
const VERBS: u8 = 1 << 7;

/// How a path's points are kept: up to five as whole numbers of 10⁻ⁿ, each as its difference from
/// the point before. Coordinates come from decimals in the page's content, nearly always short.
type Format = u8;
const SINGLE: Format = 6;
const DOUBLE: Format = 7;
const UNITS: [f64; 6] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5];
/// Whole numbers past this are not all different as an `f64`.
const MOST: f64 = 9_007_199_254_740_992.0;

/// `value` as a whole number of `unit`s, if it can be had back from it.
fn whole(value: f64, unit: f64) -> Option<i64> {
    let n = (value * unit).round();
    // Through the whole number, which has no negative zero.
    let n = (n.abs() < MOST).then_some(n as i64)?;
    ((n as f64 / unit).to_bits() == value.to_bits()).then_some(n)
}

/// What a draw is painted with: the places of its transform's linear part and of its style, the
/// colour without a pattern, and the stroke's width.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub(super) struct State {
    pub(super) linear: u32,
    pub(super) style: u32,
    pub(super) color: [u8; 4],
    pub(super) width: f32,
}

/// What a draw takes from the ones before it. Each block starts anew, so it can be read alone.
#[derive(Clone, Default)]
pub(super) struct Carried {
    started: bool,
    pub(super) state: State,
    origin: (f64, f64),
    format: Format,
    /// The last point, in units of `format`.
    last: [i64; 2],
}

impl Carried {
    /// The linear part `linear` with the translation carried.
    pub(super) fn transform(&self, [a, b, c, d]: [f64; 4]) -> Affine {
        Affine::new([a, b, c, d, self.origin.0, self.origin.1])
    }

    /// Go on in `format`, near the same point.
    fn switch(&mut self, format: Format) {
        let from = UNITS.get(usize::from(self.format)).copied();
        let to = UNITS.get(usize::from(format)).copied();
        self.last = match (from, to) {
            (Some(from), Some(to)) => self.last.map(|n| (n as f64 / from * to).round() as i64),
            _ => [0; 2],
        };
        self.format = format;
    }
}

pub(super) enum Source<'p> {
    /// The path itself.
    Path(&'p [PathEl]),
    /// Its place among the outlines or images.
    Stored(u32),
}

/// Write a draw painted in `state` after moving to the translation of `transform`.
pub(super) fn write(out: &mut Vec<u8>, carried: &mut Carried, kind: Kind, state: State, transform: Affine, path: &Source<'_>) {
    let [_, _, _, _, x, y] = transform.as_coeffs();
    let mut head = kind as u8;
    let at = out.len();
    out.push(0);
    if !carried.started || carried.state != state {
        head |= STATE;
        write_number(out, u64::from(state.linear));
        write_number(out, u64::from(state.style));
        out.extend_from_slice(&state.color);
        out.extend_from_slice(&state.width.to_le_bytes());
        carried.state = state;
    }
    if !carried.started || (carried.origin.0.to_bits(), carried.origin.1.to_bits()) != (x.to_bits(), y.to_bits()) {
        head |= ORIGIN;
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        carried.origin = (x, y);
    }
    carried.started = true;
    match path {
        Source::Stored(place) => {
            head |= STORED;
            write_number(out, u64::from(*place));
        }
        Source::Path(elements) => head |= write_path(out, carried, elements),
    }
    if let Some(first) = out.get_mut(at) {
        *first = head;
    }
}

/// Read the draw at `at` of what [`write`] wrote, its path into `path`. The kind, and the place of a
/// path kept elsewhere. `None` past the end.
#[inline]
pub(super) fn read(bytes: &[u8], at: &mut usize, carried: &mut Carried, path: &mut BezPath) -> Option<(Kind, Option<u32>)> {
    let head = *bytes.get(*at)?;
    *at += 1;
    if head & STATE != 0 {
        carried.state = State {
            linear: read_number(bytes, at)? as u32,
            style: read_number(bytes, at)? as u32,
            color: take(bytes, at)?,
            width: f32::from_le_bytes(take(bytes, at)?),
        };
    }
    if head & ORIGIN != 0 {
        carried.origin = (f64::from_le_bytes(take(bytes, at)?), f64::from_le_bytes(take(bytes, at)?));
    }
    let kind = *KINDS.get(usize::from(head & KIND))?;
    if head & STORED != 0 {
        return Some((kind, Some(read_number(bytes, at)? as u32)));
    }
    read_path(bytes, at, head, carried, path)?;
    Some((kind, None))
}

/// Write an outline that draws refer to, on its own.
pub(super) fn write_outline(out: &mut Vec<u8>, elements: &[PathEl]) {
    write(out, &mut Carried { started: true, ..Carried::default() }, Kind::Path, State::default(), Affine::IDENTITY, &Source::Path(elements));
}

/// Read the outline at `at` into `path`.
pub(super) fn read_outline(bytes: &[u8], mut at: usize, path: &mut BezPath) -> Option<()> {
    read(bytes, &mut at, &mut Carried::default(), path).map(|_| ())
}

fn write_path(out: &mut Vec<u8>, carried: &mut Carried, elements: &[PathEl]) -> u8 {
    let fits = |unit: &f64| elements.iter().flat_map(points).all(|p| whole(p.x, *unit).is_some() && whole(p.y, *unit).is_some());
    let single = |v: f64| f64::from(v as f32).to_bits() == v.to_bits();
    let format = match UNITS.iter().position(fits) {
        Some(format) => format as Format,
        None if elements.iter().flat_map(points).all(|p| single(p.x) && single(p.y)) => SINGLE,
        None => DOUBLE,
    };
    let mut head = 0;
    if format != carried.format {
        head |= FORMAT;
        out.push(format);
        carried.switch(format);
    }
    if !matches!(elements, [PathEl::MoveTo(_), PathEl::LineTo(_)]) {
        head |= VERBS;
        write_number(out, elements.len() as u64);
        for pair in elements.chunks(2) {
            let [first, second] = [pair.first(), pair.get(1)].map(|el| el.map_or(0, verb));
            out.push(first | second << 4);
        }
    }
    let unit = UNITS.get(usize::from(format)).copied();
    for p in elements.iter().flat_map(points) {
        for (v, last) in [p.x, p.y].into_iter().zip(&mut carried.last) {
            match unit.and_then(|unit| whole(v, unit)) {
                Some(n) => {
                    let step = n - *last;
                    write_number(out, ((step << 1) ^ (step >> 63)) as u64);
                    *last = n;
                }
                None if format == SINGLE => out.extend_from_slice(&(v as f32).to_le_bytes()),
                None => out.extend_from_slice(&v.to_le_bytes()),
            }
        }
    }
    head
}

#[inline]
fn read_path(bytes: &[u8], at: &mut usize, head: u8, carried: &mut Carried, path: &mut BezPath) -> Option<()> {
    path.truncate(0);
    if head & FORMAT != 0 {
        let format = *bytes.get(*at)?;
        *at += 1;
        carried.switch(format);
    }
    let format = carried.format;
    let unit = UNITS.get(usize::from(format)).copied();
    let last = &mut carried.last;
    let mut verbs = *at;
    let len = if head & VERBS != 0 {
        let len = read_number(bytes, at)? as usize;
        verbs = *at;
        *at = at.checked_add(len.div_ceil(2))?;
        Some(len)
    } else {
        None
    };
    let mut value = |axis: &mut i64| -> Option<f64> {
        if let Some(unit) = unit {
            let step = read_number(bytes, at)?;
            *axis = axis.wrapping_add((step >> 1) as i64 ^ -((step & 1) as i64));
            Some(*axis as f64 / unit)
        } else if format == SINGLE {
            Some(f64::from(f32::from_le_bytes(take(bytes, at)?)))
        } else {
            Some(f64::from_le_bytes(take(bytes, at)?))
        }
    };
    let mut point = || -> Option<Point> {
        let [x, y] = &mut *last;
        Some(Point::new(value(x)?, value(y)?))
    };
    let Some(len) = len else {
        path.push(PathEl::MoveTo(point()?));
        path.push(PathEl::LineTo(point()?));
        return Some(());
    };
    for i in 0..len {
        let pair = *bytes.get(verbs + i / 2)?;
        path.push(match if i % 2 == 0 { pair & 15 } else { pair >> 4 } {
            0 => PathEl::MoveTo(point()?),
            1 => PathEl::LineTo(point()?),
            2 => PathEl::QuadTo(point()?, point()?),
            3 => PathEl::CurveTo(point()?, point()?, point()?),
            _ => PathEl::ClosePath,
        });
    }
    Some(())
}

/// Seven bits to a byte, the lowest first; the top bit says that more follow.
fn write_number(out: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

#[inline]
fn read_number(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let (mut n, mut shift) = (0, 0);
    loop {
        let byte = *bytes.get(*at)?;
        *at += 1;
        n |= u64::from(byte & 127) << shift;
        if byte < 128 {
            return Some(n);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}

#[inline]
fn take<const N: usize>(bytes: &[u8], at: &mut usize) -> Option<[u8; N]> {
    let part = bytes.get(*at..)?.first_chunk()?;
    *at += N;
    Some(*part)
}

fn verb(el: &PathEl) -> u8 {
    match el {
        PathEl::MoveTo(_) => 0,
        PathEl::LineTo(_) => 1,
        PathEl::QuadTo(..) => 2,
        PathEl::CurveTo(..) => 3,
        PathEl::ClosePath => 4,
    }
}

pub(super) fn points(el: &PathEl) -> impl Iterator<Item = Point> {
    let points = match *el {
        PathEl::MoveTo(p) | PathEl::LineTo(p) => [Some(p), None, None],
        PathEl::QuadTo(a, p) => [Some(a), Some(p), None],
        PathEl::CurveTo(a, b, p) => [Some(a), Some(b), Some(p)],
        PathEl::ClosePath => [None; 3],
    };
    points.into_iter().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(values: &[f64]) -> Vec<PathEl> {
        let mut els = vec![PathEl::MoveTo(Point::new(values[0], -values[0]))];
        els.extend(values.iter().map(|v| PathEl::LineTo(Point::new(*v, 7.0))));
        els
    }

    fn bits(els: &[PathEl]) -> Vec<(u8, Vec<(u64, u64)>)> {
        els.iter().map(|e| (verb(e), points(e).map(|p| (p.x.to_bits(), p.y.to_bits())).collect())).collect()
    }

    /// A packed point must be the very number the content had, or a tile would differ from a page
    /// drawn from it.
    #[test]
    fn draws_come_back_exactly_as_they_were_kept() {
        let paths = [
            (lines(&[12.0, 40.0]), 0),
            (lines(&[0.1, 12.345, -3370.98765]), 5),
            (lines(&[123_456.7, 0.2]), 1),
            (lines(&[12_345_678_901.25, 1.0]), 2),
            (lines(&[f64::from(0.1_f32), 1.152_921_504_606_847e18]), SINGLE),
            (lines(&[0.123_456_7, 3.0e18]), DOUBLE),
            (lines(&[-0.0, 0.1]), DOUBLE),
            (lines(&[f64::NAN]), SINGLE),
            (lines(&[f64::MAX, f64::MIN_POSITIVE]), DOUBLE),
            (lines(&[f64::INFINITY, 0.5]), SINGLE),
            (vec![PathEl::MoveTo(Point::new(1.25, -2.5)), PathEl::LineTo(Point::new(1.26, 900.0))], 2),
            (vec![], 0),
            (
                vec![
                    PathEl::MoveTo(Point::new(1.5, 2.5)),
                    PathEl::QuadTo(Point::new(1.1, 2.2), Point::new(3.3, 4.4)),
                    PathEl::CurveTo(Point::new(5.5, 6.6), Point::new(7.7, 8.8), Point::new(9.9, 0.0)),
                    PathEl::ClosePath,
                ],
                1,
            ),
        ];
        let state = |i: usize| State { linear: i as u32, style: 300, color: [i as u8; 4], width: 0.1 };
        let moved = |i: usize| Affine::new([2.0, 0.0, 0.0, 3.0, (i / 3) as f64 * 0.1, 1.0]);
        let (mut out, mut carried) = (Vec::new(), Carried::default());
        // Every path after every other, as a path is written from where the last one ended.
        let order: Vec<usize> = (0..paths.len()).flat_map(|a| (0..paths.len()).flat_map(move |b| [a, b])).collect();
        for (n, &i) in order.iter().enumerate() {
            write(&mut out, &mut carried, KINDS[n % 4], state(n / 5), moved(n), &Source::Path(&paths[i].0));
            assert_eq!(carried.format, paths[i].1, "{:?}", paths[i].0);
            if n % 7 == 0 {
                write(&mut out, &mut carried, Kind::Image, state(9), moved(n), &Source::Stored(n as u32 * 1000));
            }
        }
        let (mut at, mut read_carried, mut path) = (0, Carried::default(), BezPath::new());
        for (n, &i) in order.iter().enumerate() {
            assert_eq!(read(&out, &mut at, &mut read_carried, &mut path), Some((KINDS[n % 4], None)));
            assert_eq!((read_carried.state, read_carried.transform([2.0, 0.0, 0.0, 3.0])), (state(n / 5), moved(n)));
            assert_eq!(bits(path.elements()), bits(&paths[i].0));
            if n % 7 == 0 {
                assert_eq!(read(&out, &mut at, &mut read_carried, &mut path), Some((Kind::Image, Some(n as u32 * 1000))));
                assert_eq!(read_carried.state, state(9));
            }
        }
        assert_eq!(at, out.len());
        assert_eq!(read(&out, &mut at, &mut read_carried, &mut path), None);
        for (els, _) in &paths {
            let start = out.len();
            write_outline(&mut out, els);
            read_outline(&out, start, &mut path).unwrap();
            assert_eq!(bits(path.elements()), bits(els));
        }
    }

    #[test]
    fn a_stroke_like_the_one_before_takes_a_few_bytes() {
        let (mut out, mut carried) = (Vec::new(), Carried::default());
        for i in 0..100 {
            let x = 1200.5 + f64::from(i) * 1.5;
            let path = [PathEl::MoveTo(Point::new(x, 800.0)), PathEl::LineTo(Point::new(x + 12.3, 804.1))];
            write(&mut out, &mut carried, Kind::Path, State::default(), Affine::IDENTITY, &Source::Path(&path));
        }
        assert!(out.len() < 800, "{} bytes", out.len());
    }
}
