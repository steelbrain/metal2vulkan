//! Vertex descriptors drawn by lot: what each attribute of a vertex function fetches.
//!
//! - `vertex-layouts-drawn-by-lot`: twenty-four rows of six draws in one encoder. Every second draw
//!   takes a new vertex descriptor: its attributes lie in one buffer or in up to four, at slots
//!   anywhere below 28, in a chance order with gaps between them, each of one of the formats its type
//!   reads (whole numbers of 8, 16 and 32 bits, normalized ones, halves, floats and the packed
//!   words), of fewer lanes than the function declares, as many, or more. A buffer steps by vertices,
//!   by instances at a rate of 1 to 3, or not at all, and is bound at an offset; in every third row
//!   the encoder states the strides. A draw takes its vertices in a row or by indices of 16 bits or
//!   of 32, from a base vertex and a base instance, and its counts from the call or from a buffer.
//!
//! The function writes a hash of each attribute's lanes. A normalized number is a whole one over a
//! scale, and a half or a float here is a multiple of an eighth, so every lane is a whole number once
//! it is multiplied and rounded, whatever the last bit of a device's own conversion is.
//!
//! Beside the device the case works each fetch out by Metal's documented rules; a row whose words
//! are others shows the right ones at `expected`, which Metal's recording has no place of.
//!
//! # Why this family is safe
//!
//! Rasterization is off. A draw has at most 6 vertices and 3 instances, every element a draw reaches
//! lies inside its buffer, every word it writes inside the output, and the functions' one loop turns
//! four times.

use super::by_lot::Lot;
use super::frame_targets::pass;
use crate::attribute_coding::{shape, Coding, Shape};
use crate::case::{Abort, Handle};
use crate::render::{
    PassColor, RenderPipelineSpec, RenderStep, StageFunction, TargetSpec, VertexAttribute,
    VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    IndexType, PixelFormat, PrimitiveType, VertexFormat, VertexStepFunction,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("vertex-layouts-drawn-by-lot", layouts)]
}

const FIXTURE: &str = "shader_programs/vertex_layouts";
const ROWS: u32 = 24;
const DRAWS: u32 = 6;
/// The slots of the words written, the draw's place among them, and the attributes' scales.
const OUT: u32 = 28;
const PLACE: u32 = 29;
const SCALES: u32 = 30;
/// The elements each vertex buffer holds, which no draw reaches past.
const ELEMENTS: u32 = 24;
/// The words of a vertex.
const WORDS: u32 = 8;
/// The bytes of a draw's five arguments.
const ARGUMENTS: u64 = 20;

/// The type an attribute is declared with.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Whole { signed: bool, bytes: usize },
    Float,
    Half,
}

impl Kind {
    /// Whether an attribute of this type reads a format of `shape` with no conversion between
    /// whole numbers and others.
    fn reads(self, shape: &Shape) -> bool {
        match (self, shape.coding) {
            (
                Kind::Whole { signed, bytes },
                Coding::Integer {
                    bytes: held,
                    signed: s,
                },
            ) => signed == s && held <= bytes,
            (Kind::Whole { .. }, _) | (_, Coding::Integer { .. }) => false,
            (Kind::Float, _) => true,
            (Kind::Half, coding) => {
                matches!(coding, Coding::Half | Coding::Normalized { bytes: 1, .. })
            }
        }
    }
}

/// An attribute of a function: its index, type and lanes.
type Declared = (u32, Kind, usize);

const UINT: Kind = Kind::Whole {
    signed: false,
    bytes: 4,
};
const INT: Kind = Kind::Whole {
    signed: true,
    bytes: 4,
};
const USHORT: Kind = Kind::Whole {
    signed: false,
    bytes: 2,
};
const SHORT: Kind = Kind::Whole {
    signed: true,
    bytes: 2,
};

/// The functions, with the attributes they declare and how many of these they write the hashes of,
/// in order: the last one's fourth is declared and unread.
const FUNCTIONS: [(&str, &[Declared], usize); 3] = [
    (
        "fetch_whole",
        &[
            (0, UINT, 4),
            (1, INT, 4),
            (2, UINT, 2),
            (3, INT, 1),
            (4, Kind::Float, 4),
            (5, Kind::Float, 4),
            (6, Kind::Float, 3),
            (7, Kind::Float, 2),
        ],
        8,
    ),
    (
        "fetch_mixed",
        &[
            (0, USHORT, 4),
            (3, SHORT, 2),
            (5, Kind::Half, 4),
            (6, Kind::Float, 2),
            (9, UINT, 3),
            (17, INT, 3),
            (20, Kind::Half, 2),
            (30, Kind::Float, 1),
        ],
        8,
    ),
    (
        "fetch_few",
        &[
            (1, Kind::Float, 4),
            (2, UINT, 1),
            (11, SHORT, 4),
            (4, Kind::Float, 3),
        ],
        3,
    ),
];

/// The formats an attribute of `kind` reads, in Metal's order.
fn formats(kind: Kind) -> Vec<(VertexFormat, Shape)> {
    let shapes = VertexFormat::ALL
        .iter()
        .filter_map(|format| Some((*format, shape(format.name())?)));
    shapes.filter(|(_, shape)| kind.reads(shape)).collect()
}

/// The number a lane of a normalized format multiplies to its code by, and of any other that is not
/// whole: eight.
fn scale(shape: &Shape) -> f32 {
    match shape.coding {
        Coding::Normalized { bytes, signed } => {
            ((1u32 << (8 * bytes as u32 - u32::from(signed))) - 1) as f32
        }
        Coding::Packed1010102 { signed } => [1023.0, 511.0][usize::from(signed)],
        Coding::Integer { .. } => 1.0,
        _ => 8.0,
    }
}

/// `code` of `bits` bits as the number a normalized format reads, over its greatest.
fn normalized(code: u32, bits: u32, signed: bool) -> i32 {
    if signed {
        let most = (1i32 << (bits - 1)) - 1;
        (((code << (32 - bits)) as i32) >> (32 - bits)).max(-most)
    } else {
        code as i32
    }
}

/// The bits of `eighths / 8` as a binary16 number; `eighths` is below 2048 in size.
fn half(eighths: i32) -> u16 {
    let sign = u16::from(eighths < 0) << 15;
    let size = eighths.unsigned_abs();
    if size == 0 {
        return 0;
    }
    let top = 31 - size.leading_zeros();
    sign | ((top + 12) << 10) as u16 | ((size << (10 - top)) & 0x3ff) as u16
}

/// One element of `shape` drawn from `lot`: its bytes, and its four lanes as whole numbers over
/// [`scale`], those the format lacks being 0, 0, 0 and one.
fn element(lot: &mut Lot, shape: &Shape) -> (Vec<u8>, [u32; 4]) {
    let mut lanes = [0, 0, 0, scale(shape) as u32];
    let mut bytes = Vec::new();
    let word = |lot: &mut Lot| lot.below(1 << 16) << 16 | lot.below(1 << 16);
    match shape.coding {
        Coding::Integer { bytes: of, signed } => {
            for lane in lanes.iter_mut().take(shape.components) {
                let code = word(lot) >> (32 - 8 * of);
                bytes.extend(&code.to_le_bytes()[..of]);
                *lane = match signed {
                    true => ((code << (32 - 8 * of)) as i32 >> (32 - 8 * of)) as u32,
                    false => code,
                };
            }
        }
        Coding::Normalized { bytes: of, signed } => {
            for at in 0..shape.components {
                let code = word(lot) >> (32 - 8 * of);
                bytes.extend(&code.to_le_bytes()[..of]);
                let lane = if shape.bgra && at < 3 { 2 - at } else { at };
                lanes[lane] = normalized(code, 8 * of as u32, signed) as u32;
            }
        }
        Coding::Half | Coding::Single => {
            for lane in lanes.iter_mut().take(shape.components) {
                let eighths = lot.below(2048) as i32 - 1024;
                *lane = eighths as u32;
                match shape.coding {
                    Coding::Half => bytes.extend(half(eighths).to_le_bytes()),
                    _ => bytes.extend((eighths as f32 / 8.0).to_le_bytes()),
                }
            }
        }
        Coding::Packed1010102 { signed } => {
            let code = word(lot);
            for (at, lane) in lanes.iter_mut().enumerate().take(3) {
                *lane = normalized(code >> (10 * at) & 0x3ff, 10, signed) as u32;
            }
            let whole = if signed { 511 } else { 341 };
            lanes[3] = (normalized(code >> 30, 2, signed) * whole) as u32;
            bytes.extend(code.to_le_bytes());
        }
        Coding::PackedRG11B10 => {
            let [red, green, blue] = [lot.below(64), lot.below(64), lot.below(32)];
            let code = (18 << 6 | red) | (18 << 6 | green) << 11 | (17 << 5 | blue) << 22;
            lanes[..3].copy_from_slice(&[64 + red, 64 + green, 32 + blue]);
            bytes.extend(code.to_le_bytes());
        }
        Coding::PackedRGB9E5 => {
            let mut code = 21 << 27;
            for (at, lane) in lanes.iter_mut().enumerate().take(3) {
                *lane = lot.below(512);
                code |= *lane << (9 * at);
            }
            bytes.extend(code.to_le_bytes());
        }
    }
    (bytes, lanes)
}

/// What the fixture's function writes of an attribute.
fn hash(lanes: [u32; 4]) -> u32 {
    lanes.into_iter().fold(17, |all: u32, lane| {
        let all = (all ^ lane).wrapping_mul(0x9E37_79B1);
        all ^ all >> 15
    })
}

/// A vertex buffer of a descriptor.
struct Source {
    slot: u32,
    stride: u32,
    step: VertexStepFunction,
    rate: u32,
    /// Where it is bound from, and the bytes behind that place.
    offset: u32,
    bytes: Vec<u8>,
}

/// A function with a vertex descriptor for it and what its buffers hold.
struct Described {
    function: usize,
    sources: Vec<Source>,
    attributes: Vec<VertexAttribute>,
    /// The hash of each attribute the function writes, by its place there and by element, and the
    /// buffer it lies in.
    hashes: Vec<(usize, Vec<u32>)>,
    scales: [f32; 8],
}

impl Described {
    fn new(lot: &mut Lot) -> Described {
        let function = lot.below(FUNCTIONS.len() as u32) as usize;
        let (_, declared, written) = FUNCTIONS[function];
        let many = lot.below(4) as usize + 1;
        let mut slots: Vec<u32> = (0..OUT).collect();
        let steps = [
            (VertexStepFunction::PerVertex, 1),
            (VertexStepFunction::PerVertex, 1),
            (VertexStepFunction::PerInstance, lot.below(3) + 1),
            (VertexStepFunction::Constant, 0),
        ];
        // The attributes of each buffer, in a chance order.
        let mut order: Vec<usize> = (0..declared.len()).collect();
        for at in (1..order.len()).rev() {
            order.swap(at, lot.below(at as u32 + 1) as usize);
        }
        let mut described = Described {
            function,
            sources: Vec::new(),
            attributes: Vec::new(),
            hashes: vec![(0, Vec::new()); written],
            scales: [1.0; 8],
        };
        for buffer in 0..many {
            let slot = slots.swap_remove(lot.below(slots.len() as u32) as usize);
            let mut end = 4 * lot.below(3);
            let mut held = Vec::new();
            for &place in order.iter().skip(buffer).step_by(many) {
                let (index, kind, lanes) = declared[place];
                let all = formats(kind);
                let (format, shape) = all[lot.below(all.len() as u32) as usize];
                let width = shape.coding.width() as u32;
                end = end.next_multiple_of(width.max(if lot.one_in(2) { 4 } else { 1 }));
                (described.attributes).push(VertexAttribute::new(index, format, end, slot));
                if place < written {
                    described.scales[place] = scale(&shape);
                    described.hashes[place].0 = buffer;
                }
                held.push((place, shape, lanes, end));
                end += shape.size as u32 + 2 * lot.below(3);
            }
            let stride = (end.max(1) + 4 * lot.below(3)).next_multiple_of(4);
            let (step, rate) = lot.of(&steps);
            let mut bytes = vec![0xee; (stride * ELEMENTS) as usize];
            for at in 0..ELEMENTS {
                for &(place, shape, lanes, offset) in &held {
                    let (code, mut value) = element(lot, &shape);
                    let from = (at * stride + offset) as usize;
                    bytes[from..from + code.len()].copy_from_slice(&code);
                    value[lanes..].fill(0);
                    if place < written {
                        described.hashes[place].1.push(hash(value));
                    }
                }
            }
            described.sources.push(Source {
                slot,
                stride,
                step,
                rate,
                offset: 4 * lot.below(9),
                bytes,
            });
        }
        described
    }

    /// The pipeline, whose layouts leave their strides to the encoder where `stated` says so.
    fn pipeline(&self, b: &mut Bench<'_>, stated: bool) -> Result<Handle, Abort> {
        let layouts = self.sources.iter().map(|source| VertexBufferLayout {
            index: source.slot,
            stride: match stated && source.step != VertexStepFunction::Constant {
                true => VertexStride::Dynamic,
                false => VertexStride::Bytes(source.stride),
            },
            step: source.step,
            rate: source.rate,
        });
        let layouts: Vec<_> = layouts.collect();
        let function = StageFunction::named(FUNCTIONS[self.function].0);
        let layout = VertexLayout::new(&self.attributes, &layouts);
        b.pipeline(FIXTURE, &RenderPipelineSpec::converting(function, layout))
    }

    /// The setters of its buffers and scales.
    fn sets(&self, b: &mut Bench<'_>, stated: bool) -> Result<Vec<RenderStep>, Abort> {
        let mut steps = Vec::new();
        for source in &self.sources {
            let mut bytes = vec![0xdd; source.offset as usize];
            bytes.extend(&source.bytes);
            let buffer = b.buffer(&bytes)?;
            let (offset, index) = (u64::from(source.offset), source.slot);
            steps.push(
                match stated && source.step != VertexStepFunction::Constant {
                    true => RenderStep::VertexBufferWithStride {
                        buffer,
                        offset,
                        stride: u64::from(source.stride),
                        index,
                    },
                    false => RenderStep::VertexBuffer {
                        buffer,
                        offset,
                        index,
                    },
                },
            );
        }
        let scales = self.scales.iter().flat_map(|scale| scale.to_le_bytes());
        steps.push(RenderStep::VertexBytes {
            bytes: scales.collect(),
            index: SCALES,
        });
        Ok(steps)
    }

    /// The words of vertex `vertex` of instance `instance`, of a draw from `base`.
    fn words(&self, vertex: u32, instance: u32, base: u32) -> Vec<u32> {
        let words = self.hashes.iter().map(|(buffer, by_element)| {
            let source = &self.sources[*buffer];
            let at = match source.step {
                VertexStepFunction::PerVertex => vertex,
                VertexStepFunction::PerInstance => base + (instance - base) / source.rate,
                _ => 0,
            };
            by_element[at as usize]
        });
        let mut words: Vec<u32> = words.collect();
        words.resize(WORDS as usize, 0);
        words
    }
}

/// A draw: its vertices' places, and how the call names them.
struct Drawn {
    primitive: PrimitiveType,
    /// The vertex each index adds to, or the first of a row of them.
    base: i32,
    /// Its indices and whether they are of 32 bits; none for vertices in a row.
    indices: Option<(Vec<u32>, bool)>,
    count: u32,
    first_instance: u32,
    instances: u32,
    indirect: bool,
}

impl Drawn {
    fn new(lot: &mut Lot) -> Drawn {
        let (primitive, count) = lot.of(&[
            (PrimitiveType::Point, 1),
            (PrimitiveType::Point, 5),
            (PrimitiveType::Line, 4),
            (PrimitiveType::Triangle, 3),
            (PrimitiveType::Triangle, 6),
            (PrimitiveType::TriangleStrip, 5),
        ]);
        let indexed = lot.one_in(2);
        let base = lot.below(9) as i32 - if indexed { 4 } else { 0 };
        let indices = indexed.then(|| {
            let least = base.min(0).unsigned_abs();
            let all = (0..count).map(|_| least + lot.below(12)).collect();
            (all, lot.one_in(2))
        });
        Drawn {
            primitive,
            base: if indexed { base } else { base.abs() },
            indices,
            count,
            first_instance: lot.below(6),
            instances: lot.below(3) + 1,
            indirect: lot.one_in(3),
        }
    }

    /// The vertices it draws, each once.
    fn vertices(&self) -> Vec<u32> {
        let mut all: Vec<u32> = match &self.indices {
            Some((indices, _)) => (indices.iter())
                .map(|index| index.wrapping_add_signed(self.base))
                .collect(),
            None => (0..self.count).map(|at| self.base as u32 + at).collect(),
        };
        all.sort_unstable();
        all.dedup();
        all
    }

    /// The call.
    fn step(&self, b: &mut Bench<'_>) -> Result<RenderStep, Abort> {
        let (primitive, instances, count) = (self.primitive, self.instances, self.count);
        let Some((indices, wide)) = &self.indices else {
            let first = self.base as u32;
            return Ok(match self.indirect || self.first_instance > 0 {
                true => RenderStep::DrawIndirect {
                    primitive,
                    arguments: b.words(&[0, count, instances, first, self.first_instance])?,
                    offset: 4,
                },
                false => RenderStep::Draw {
                    primitive,
                    first,
                    count,
                    instances,
                },
            });
        };
        // Two indices no draw takes stand before the others.
        let all = [0, 0].iter().chain(indices);
        let (bytes, index_type): (Vec<u8>, _) = match wide {
            true => (
                all.flat_map(|at| at.to_le_bytes()).collect(),
                IndexType::UInt32,
            ),
            false => (
                all.flat_map(|at| (*at as u16).to_le_bytes()).collect(),
                IndexType::UInt16,
            ),
        };
        let width = if *wide { 4 } else { 2 };
        let indices = b.buffer(&bytes)?;
        Ok(match self.indirect {
            true => {
                let words = [count, instances, 1, self.base as u32, self.first_instance];
                let mut arguments = vec![0; ARGUMENTS as usize];
                arguments.extend(words.iter().flat_map(|word| word.to_le_bytes()));
                RenderStep::DrawIndexedIndirect {
                    primitive,
                    index_type,
                    indices,
                    index_offset: width,
                    arguments: b.buffer(&arguments)?,
                    offset: ARGUMENTS,
                }
            }
            false => RenderStep::DrawIndexed {
                primitive,
                count,
                index_type,
                indices,
                offset: 2 * width,
                instances,
                base_vertex: self.base,
                base_instance: self.first_instance,
            },
        })
    }
}

/// The rows, each its draws from one encoder.
fn layouts(b: &mut Bench<'_>) {
    for row in 0..ROWS {
        b.lone_row(&format!("row-{row}"), |b| drawn(b, row));
    }
}

fn drawn(b: &mut Bench<'_>, row: u32) -> Result<(), Abort> {
    let mut lot = Lot::of_row(row);
    let stated = row % 3 == 2;
    let described: Vec<Described> = (0..DRAWS / 2).map(|_| Described::new(&mut lot)).collect();
    let mut draws: Vec<Drawn> = (0..DRAWS).map(|_| Drawn::new(&mut lot)).collect();
    // `vertex-step-rate-instances` holds a base instance beside a rate above 1. Not every device
    // draws it, nor a draw whose base instance a buffer holds.
    for (at, draw) in draws.iter_mut().enumerate() {
        if described[at / 2].sources.iter().any(|one| one.rate > 1) {
            draw.first_instance = 0;
            draw.indirect = false;
        }
    }
    // A draw has room for every element's vertex in each instance.
    let room = |drawn: &Drawn| drawn.instances * ELEMENTS * WORDS;
    let length = draws.iter().map(room).sum::<u32>() as usize * 4;
    let out = b.buffer(&vec![0; length])?;
    let mut steps = vec![RenderStep::vertex_buffer(out, OUT)];
    let mut first = 0;
    for (at, draw) in draws.iter().enumerate() {
        let of = &described[at / 2];
        if at % 2 == 0 {
            steps.push(RenderStep::Pipeline(of.pipeline(b, stated)?));
            steps.extend(of.sets(b, stated)?);
        }
        let place = [first, draw.first_instance, ELEMENTS];
        steps.push(RenderStep::VertexBytes {
            bytes: place.iter().flat_map(|word| word.to_le_bytes()).collect(),
            index: PLACE,
        });
        steps.push(draw.step(b)?);
        first += room(draw);
    }
    // Metal makes no encoder of a pass without an attachment; nothing draws into it.
    let target = b.target(&TargetSpec::plain(PixelFormat::R8Unorm, [1, 1]))?;
    b.render(&[pass(
        vec![PassColor::cleared(target, [0.0; 4])],
        None,
        steps,
    )])?;
    let words = b.read(out, length)?;
    let mut first = 0;
    for (at, draw) in draws.iter().enumerate() {
        let (mut held, mut right) = (Vec::new(), Vec::new());
        for instance in 0..draw.instances {
            for vertex in draw.vertices() {
                let from = 4 * (first + (instance * ELEMENTS + vertex) * WORDS) as usize;
                held.extend(&words[from..from + 4 * WORDS as usize]);
                let all = draw.first_instance + instance;
                let expected = described[at / 2].words(vertex, all, draw.first_instance);
                right.extend(expected.iter().flat_map(|word| word.to_le_bytes()));
            }
        }
        let wrong = b.has_a_side() && held != right;
        b.shows(&format!("draw-{at}"), held, Element::U32, WORDS);
        if wrong {
            b.shows(&format!("expected-{at}"), right, Element::U32, WORDS);
        }
        first += room(draw);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The case draws every format some type reads, and each step of a buffer.
    #[test]
    fn every_format_is_drawn() {
        let mut drawn = Vec::new();
        let mut steps = Vec::new();
        for row in 0..ROWS {
            let mut lot = Lot::of_row(row);
            for _ in 0..DRAWS / 2 {
                let described = Described::new(&mut lot);
                drawn.extend(described.attributes.iter().map(|one| one.format));
                steps.extend(described.sources.iter().map(|one| (one.step, one.rate)));
            }
        }
        for kind in [UINT, INT, USHORT, SHORT, Kind::Float, Kind::Half] {
            for (format, _) in formats(kind) {
                assert!(drawn.contains(&format), "{format:?}");
            }
        }
        for rate in 1..=3 {
            assert!(steps.contains(&(VertexStepFunction::PerInstance, rate)));
        }
        assert!(steps.contains(&(VertexStepFunction::Constant, 0)));
    }

    #[test]
    fn a_half_is_its_eighths() {
        for (eighths, bits) in [
            (0, 0),
            (8, 0x3c00),
            (-8, 0xbc00),
            (1, 0x3000),
            (1023, 0x57fe),
        ] {
            assert_eq!(half(eighths), bits, "{eighths}");
        }
    }
}
