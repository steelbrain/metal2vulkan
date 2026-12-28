//! Each two options a program sets together, in one pass or one copy.
//!
//! - `option-pairs-render-FORMAT`: rows of one render pass each, two draws over an 8x8 target of that
//!   format, with what stands before the pass and what reads it behind it.
//! - `option-pairs-compute-READER`: rows of one dispatch each, a thread for each of 8x8 places, with
//!   what writes the words it reads and what reads the ones it writes.
//!
//! - `option-pairs-transfer-COPY`: rows of one copy each, or of one `generateMipmapsForTexture:`,
//!   with what writes the texels it reads and what reads the ones it writes.
//!
//! `option-pairs-render.tsv`, `option-pairs-compute.tsv` and `option-pairs-transfer.tsv`, beside the
//! crate's manifest, name the options (their `dimension` lines) and hold the rows: every two values
//! of two dimensions stand in one row at least, but for the pairs the `never` lines name and those
//! that leave a third dimension no value. A test of this file holds the tables to that, and `scripts/option-pairs/option_pairs.py` writes the rows. A row's name
//! is its values. Where a row differs between two devices, `conformance vary TABLE NUMBER` on each
//! runs it again with one value after another set back to the first of its dimension: the runs that
//! agree name the values the difference needs.
//!
//! Every channel of a colour is 0 or 1 and every edge of a draw lies on a pixel's edge, so no blend,
//! resolve, conversion or coverage rounds: what a row compares is order and state.
//!
//! # Why this family is safe
//!
//! Each draw covers at most 64 pixels and no function loops past 64 turns. Every offset and index
//! lies inside its resource. A row that reads what Metal leaves undefined, or that Metal's validation
//! refuses, is a `never` line.

mod compute;
mod render;
mod transfer;

use crate::case::{Abort, Handle};
use crate::compute_pass::{ComputeStep, Dispatching};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::heap_query::HeapSpec;
use crate::render::{
    BlitPass, BlitStep, BufferRows, Fenced, OverBuffer, Plane, Queued, ReadAt, RenderPass,
    RenderStep, RenderWork, TargetShape, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::texture_query::Storage;
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{
    DataType, PixelFormat, RenderStages, TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    let mut scenes = render::all();
    scenes.extend(compute::all());
    scenes.extend(transfer::all());
    scenes
}

const FIXTURE: &str = "forms/option_pairs";
/// The texels along each side of what a row draws, copies or writes.
const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE; 2];

/// A table of options and the rows over them.
struct Table {
    dimensions: Vec<(&'static str, Vec<&'static str>)>,
    never: Vec<Vec<(&'static str, &'static str)>>,
    /// A value for each dimension, in their order.
    rows: Vec<Vec<&'static str>>,
}

impl Table {
    /// The table of a file's `text`.
    fn read(text: &'static str) -> Self {
        let (mut dimensions, mut rows) = (Vec::new(), Vec::new());
        let mut never = Vec::new();
        let mut lines = text.lines().filter(|line| !line.starts_with('#'));
        for line in lines.by_ref().take_while(|line| *line != "rows") {
            let mut fields = line.split('\t');
            match fields.next() {
                Some("dimension") => {
                    let name = fields.next().expect("a dimension has a name");
                    dimensions.push((name, fields.collect()));
                }
                Some("never") => {
                    let mut values: Vec<&str> = fields.collect();
                    let why = values.pop();
                    assert!(why.is_some_and(|why| !why.contains('=')), "{line}");
                    assert!(matches!(values.len(), 2..=4), "{line}");
                    let value = |value: &'static str| value.split_once('=').expect(line);
                    never.push(values.into_iter().map(value).collect());
                }
                other => panic!("{other:?} begins a line of a table"),
            }
        }
        rows.extend(lines.map(|line| line.split('\t').collect::<Vec<_>>()));
        Self {
            dimensions,
            never,
            rows,
        }
    }

    /// The rows whose value of the dimension `name` is its number `at`, each under its number.
    fn rows_of(&self, name: &str, at: usize) -> impl Iterator<Item = Row<'_>> {
        let place = self.place(name);
        let value = self.dimensions[place].1[at];
        (self.rows.iter().enumerate())
            .filter(move |(_, row)| row[place] == value)
            .map(|(number, values)| Row {
                table: self,
                number,
                values: values.clone(),
            })
    }

    fn place(&self, dimension: &str) -> usize {
        (self.dimensions.iter())
            .position(|(name, _)| *name == dimension)
            .unwrap_or_else(|| panic!("no dimension is named {dimension}"))
    }
}

/// The rows of `table` whose number is `number`: the row itself, then the row with each of its values
/// set back to the first of its dimension, one at a time, where no `never` line sets that apart. Of a
/// row whose answer differs between two devices, those of these rows that agree name the values the
/// difference needs (`conformance vary`).
pub fn varied(b: &mut Bench<'_>, table: &str, number: usize) -> Result<(), String> {
    let (table, run): (&Table, Draws) = match table {
        "render" => (&render::TABLE, render::drawn),
        "compute" => (&compute::TABLE, compute::dispatched),
        "transfer" => (&transfer::TABLE, transfer::copied),
        other => return Err(format!("no table is named {other}")),
    };
    let values = table.rows.get(number).ok_or("the table has no such row")?;
    let row = |values: Vec<&'static str>| Row {
        table,
        number,
        values,
    };
    b.row("as-it-stands", |b| run(b, &row(values.clone())));
    for (at, (dimension, all)) in table.dimensions.iter().enumerate() {
        if values[at] == all[0] {
            continue;
        }
        let mut other = values.clone();
        other[at] = all[0];
        let other = row(other);
        let apart = (table.never.iter())
            .any(|values| (values.iter()).all(|(name, value)| other.of(name) == *value));
        if !apart {
            b.row(&format!("{dimension}={}", all[0]), |b| run(b, &other));
        }
    }
    Ok(())
}

/// The run of a table's row.
type Draws = fn(&mut Bench<'_>, &Row<'_>) -> Result<(), Abort>;

/// One row of a [`Table`].
struct Row<'a> {
    table: &'a Table,
    number: usize,
    values: Vec<&'static str>,
}

impl Row<'_> {
    /// Its value of `dimension`.
    fn of(&self, dimension: &str) -> &'static str {
        self.values[self.table.place(dimension)]
    }

    /// Whether its value of `dimension` is `value`, which is one of them.
    fn is(&self, dimension: &str, value: &str) -> bool {
        let (_, values) = &self.table.dimensions[self.table.place(dimension)];
        assert!(values.contains(&value), "no {dimension} is {value}");
        self.of(dimension) == value
    }

    /// Its number and its values.
    fn name(&self) -> String {
        format!("{:03}-{}", self.number, self.values.join("-"))
    }
}

/// A colour format of the tables, and the one a texture of it is made in where a view states it.
struct Class {
    format: PixelFormat,
    twin: PixelFormat,
    element: Element,
    lanes: u32,
    /// The texels along each side of a square whose texels share a code: the fixture's `grain`.
    grain: u32,
}

impl Class {
    fn named(name: &str) -> Self {
        use PixelFormat as F;
        let (format, twin, element, lanes) = match name {
            "rgba8" => (F::RGBA8Unorm, F::RGBA8UnormSRGB, Element::U8, 4),
            "srgb8" => (F::RGBA8UnormSRGB, F::BGRA8Unorm, Element::U8, 4),
            "rgb10" => (F::RGB10A2Unorm, F::R32Uint, Element::U32, 1),
            "half" => (F::RGBA16Float, F::RG32Uint, Element::U16, 4),
            "float32" => (F::R32Float, F::R32Uint, Element::U32, 1),
            "uint32" => (F::R32Uint, F::R32Float, Element::U32, 1),
            "rgb9e5" => (F::RGB9E5Float, F::R32Uint, Element::U32, 1),
            "b5g6r5" => (F::B5G6R5Unorm, F::R16Uint, Element::U16, 1),
            "xr10" => (F::BGR10XR, F::BGR10XRSRGB, Element::U32, 1),
            "depth32" => (F::Depth32Float, F::Depth32Float, Element::F32, 1),
            "stencil8" => (F::Stencil8, F::Stencil8, Element::U8, 1),
            "stencilof" => (
                F::Depth32FloatStencil8,
                F::Depth32FloatStencil8,
                Element::U8,
                1,
            ),
            // A block of 4x4 texels is 8 bytes: a row of blocks has 2 a texel.
            "bc1" => (F::BC1RGBA, F::BC1RGBASRGB, Element::U16, 1),
            other => panic!("no format is named {other}"),
        };
        Self {
            format,
            twin,
            element,
            lanes,
            grain: 1,
        }
    }

    /// The bytes of one texel, or those a row of blocks has for each texel along it.
    fn texel(&self) -> u32 {
        self.element.size() * self.lanes
    }

    /// The rows of texels one row of its bytes holds.
    fn block(&self) -> u32 {
        match self.format {
            PixelFormat::BC1RGBA => 4,
            _ => 1,
        }
    }

    /// Whether a shader reads and writes whole numbers of it.
    fn whole(&self) -> bool {
        self.format == PixelFormat::R32Uint || self.stencil()
    }

    /// Whether its texels are a stencil's.
    fn stencil(&self) -> bool {
        use PixelFormat as F;
        matches!(self.format, F::Stencil8 | F::Depth32FloatStencil8)
    }

    /// The bits of `texels` that hold a channel: a `BGR10_XR` word's two top bits hold none.
    fn channels(&self, mut texels: Vec<u8>) -> Vec<u8> {
        if self.format == PixelFormat::BGR10XR {
            let (words, _) = texels.as_chunks_mut::<4>();
            words.iter_mut().for_each(|word| word[3] &= 0x3f);
        }
        texels
    }

    /// The format a shader reads it through.
    fn read(&self) -> PixelFormat {
        match self.format {
            PixelFormat::Depth32FloatStencil8 => PixelFormat::X32Stencil8,
            format => format,
        }
    }

    /// The plane of it a copy to or from a buffer names.
    fn plane(&self) -> Plane {
        match self.format {
            PixelFormat::Depth32FloatStencil8 => Plane::Stencil,
            _ => Plane::Whole,
        }
    }

    /// The texel whose red, green, blue and alpha are the top four of `bits`, as `pair_color` of the
    /// fixture answers them, or `bits` themselves for whole numbers.
    fn code(&self, bits: u32) -> Vec<u8> {
        let [r, g, b, a] = [31, 30, 29, 28].map(|at| bits >> at & 1);
        let of = |ones: [u32; 4]| ones[0] * r + ones[1] * g + ones[2] * b + ones[3] * a;
        let word = match self.format {
            PixelFormat::RGBA8Unorm | PixelFormat::RGBA8UnormSRGB => {
                return [r, g, b, a].map(|on| 0xff * on as u8).to_vec();
            }
            PixelFormat::RGBA16Float => {
                let halves = [r, g, b, a].map(|on| (0x3c00 * on as u16).to_le_bytes());
                return halves.concat();
            }
            PixelFormat::B5G6R5Unorm => {
                return (of([0x1f << 11, 0x3f << 5, 0x1f, 0]) as u16)
                    .to_le_bytes()
                    .to_vec();
            }
            PixelFormat::RGB10A2Unorm => of([0x3ff, 0x3ff << 10, 0x3ff << 20, 3 << 30]),
            PixelFormat::R32Float | PixelFormat::Depth32Float => 0x3f80_0000 * r,
            PixelFormat::Stencil8 | PixelFormat::Depth32FloatStencil8 => {
                return vec![0xff * r as u8]
            }
            // One colour of two, which each texel of the block takes.
            PixelFormat::BC1RGBA => {
                let color = of([0x1f << 11, 0x3f << 5, 0x1f, 0]) as u16;
                return [&color.to_le_bytes()[..], &[0; 6]].concat();
            }
            PixelFormat::R32Uint => bits,
            // A mantissa of 256 at the exponent 16 is 1.
            PixelFormat::RGB9E5Float if r | g | b == 0 => 0,
            PixelFormat::RGB9E5Float => 16 << 27 | of([0x100, 0x100 << 9, 0x100 << 18, 0]),
            // 384 stands for 0 and 894 for 1.
            PixelFormat::BGR10XR => {
                384 * (1 | 1 << 10 | 1 << 20) + of([510 << 20, 510 << 10, 510, 0])
            }
            other => panic!("{other:?} has no code here"),
        };
        word.to_le_bytes().to_vec()
    }

    /// The rows of the texels `pair_bits` of the fixture names for `tag` and `word`, `pitch` bytes
    /// from one to the next, or of its blocks' rows, and then nothing up to [`SIDE`] rows.
    fn pattern(&self, tag: u32, word: u32, pitch: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        for y in 0..SIDE / self.block() {
            for x in 0..SIDE / self.block() {
                let at = [x / self.grain, y / self.grain];
                bytes.extend(self.code(pair_bits(at, tag, word)));
            }
            bytes.resize((pitch * (y + 1)) as usize, 0);
        }
        bytes.resize((pitch * SIDE) as usize, 0);
        bytes
    }
}

/// The fixture's `pair_bits`.
fn pair_bits(at: [u32; 2], tag: u32, word: u32) -> u32 {
    (at[0] + at[1] * SIDE + tag * 64)
        .wrapping_add(word)
        .wrapping_mul(2_654_435_761)
}

/// The first `size` texels of `bytes`, rows of `SIDE` texels `pitch` bytes apart.
fn cut(bytes: &[u8], pitch: u32, texel: u32, size: [u32; 2]) -> Vec<u8> {
    (bytes.chunks(pitch as usize).take(size[1] as usize))
        .flat_map(|row| &row[..(size[0] * texel) as usize])
        .copied()
        .collect()
}

/// `value` of the fixture's constant `index`, a `uint`.
fn uint_at(index: u32, value: u32) -> ConstantValue {
    ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::UInt,
        bytes: value.to_le_bytes().to_vec(),
    }
}

/// The values of a function that reads a texture, or the plane `plane` of a volume.
fn reading(plane: Option<u32>) -> [ConstantValue; 2] {
    [
        ConstantValue::bool_at(8, plane.is_some()),
        uint_at(9, plane.unwrap_or(0)),
    ]
}

/// Bytes a program's encoder copies, or a buffer holds, of `words`.
fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The bytes from one row of a texture over a buffer to the next.
const PITCH: u32 = 256;
/// Where a heap's texture lies in it, and the heap's bytes.
const IN_HEAP: u64 = 1 << 16;
const HEAP: u64 = 1 << 20;

/// The texture a row renders, copies or writes.
struct Target {
    class: Class,
    /// The format its memory is in, which a view of the row's format may stand over.
    held: PixelFormat,
    texture: Handle,
    /// What a pass attaches, and which part of it.
    attached: Handle,
    place: ReadAt,
    /// Each part of the texture a pass renders, as the texture itself names it.
    parts: Vec<ReadAt>,
    /// A view of each for a function to read, or the volume.
    read: Vec<Handle>,
    /// The part beside the one rendered, and a view of it.
    sibling: Option<(ReadAt, Handle)>,
    /// The buffer whose bytes the texels are.
    over: Option<Handle>,
    /// Whether the host and a card each keep the texels.
    managed: bool,
    volume: bool,
    /// The heap it lies in.
    heap: Option<Handle>,
    /// A texture at the target's place in its heap.
    alias: Option<Handle>,
}

impl Target {
    /// The plane of a volume that part `part` is.
    fn plane(&self, part: usize) -> Option<u32> {
        self.volume.then_some(self.parts[part].depth_plane)
    }
}

/// What a row asks of a texture, by the values the tables name.
struct Wanted {
    class: Class,
    memory: &'static str,
    place: &'static str,
    view: &'static str,
    samples: u32,
    /// The levels of its chain, where the row's own place asks for no more.
    levels: u32,
    /// Whether a pass renders it.
    rendered: bool,
    /// Whether a kernel writes it.
    written: bool,
    /// Whether what a heap holds is ordered by fences alone.
    fenced: bool,
    /// Whether a function reads the part beside the row's own.
    sibling: bool,
}

/// A view of `levels` and `slices` of `texture`, each the first and how many.
fn viewed(
    b: &mut Bench<'_>,
    texture: Handle,
    (call, (format, texture_type)): (ViewCall, (PixelFormat, TextureType)),
    levels: (u32, u32),
    slices: (u32, u32),
) -> Result<Handle, Abort> {
    b.view(
        texture,
        &ViewRequest {
            call,
            format,
            texture_type,
            first_level: levels.0.into(),
            level_count: levels.1.into(),
            first_slice: slices.0.into(),
            slice_count: slices.1.into(),
            swizzle: TextureSwizzleChannels::DEFAULT,
        },
    )
}

/// A 2D view of `levels` levels of `texture` as `format`, the first of them `at`.
fn flat(
    b: &mut Bench<'_>,
    (texture, format): (Handle, PixelFormat),
    samples: u32,
    at: ReadAt,
    levels: u32,
) -> Result<Handle, Abort> {
    let kind = match samples {
        1 => TextureType::Type2D,
        _ => TextureType::Type2DMultisample,
    };
    let call = (ViewCall::LevelsSlices, (format, kind));
    viewed(b, texture, call, (at.level, levels), (at.slice, 1))
}

fn target(b: &mut Bench<'_>, wanted: Wanted) -> Result<Target, Abort> {
    let class = wanted.class;
    let held = match wanted.view {
        "format" => class.twin,
        _ => class.format,
    };
    let part = wanted.view == "part";
    let mut size = SIZE;
    let two_levels = TargetShape::chain(2);
    let (shape, at) = match wanted.place {
        "base" if part && wanted.samples == 1 && wanted.memory != "buffer" => {
            (Some(two_levels), ReadAt::BASE)
        }
        "base" if part && wanted.samples > 1 => {
            let slices = TargetShape::multisample_array(3);
            (Some(slices), ReadAt::new(0, 1))
        }
        "base" => (None, ReadAt::BASE),
        "level" => {
            size = [2 * SIDE; 2];
            (Some(two_levels), ReadAt::new(1, 0))
        }
        "slice" if wanted.samples > 1 => {
            let slices = TargetShape::multisample_array(3);
            (Some(slices), ReadAt::new(0, 1))
        }
        "slice" => (Some(TargetShape::array(3)), ReadAt::new(0, 1)),
        "face" => {
            let cube = TargetShape {
                texture_type: TextureType::Cube,
                ..TargetShape::chain(1)
            };
            (Some(cube), ReadAt::new(0, 2))
        }
        "plane" => (Some(TargetShape::volume(4)), ReadAt::depth_plane(2)),
        _ if part => (Some(TargetShape::array(3)), ReadAt::new(0, 1)),
        _ => (Some(TargetShape::array(2)), ReadAt::BASE),
    };
    let shape = match wanted.levels {
        1 => shape,
        levels => Some(shape.unwrap_or(TargetShape::chain(1)).leveled(levels)),
    };
    let layered = wanted.place == "layers";
    let mut spec = TargetSpec::read(held, size).multisampled(wanted.samples);
    spec.shape = shape;
    spec.shader_write = wanted.written;
    if !wanted.rendered {
        spec = spec.unrendered();
    }
    spec.pixel_format_view = held != class.format || held != class.read();
    let (mut over, mut alias, mut held_by) = (None, None, None);
    match wanted.memory {
        "private" => {}
        "shared" => spec = spec.shared(),
        "managed" => spec = spec.managed(),
        "buffer" => {
            let buffer = b.zeroed((PITCH * SIDE) as usize)?;
            let row_bytes = SIDE * class.texel();
            over = Some(buffer);
            spec = spec.over_buffer(OverBuffer::new(buffer, 0, PITCH.into(), row_bytes.into()));
        }
        memory => {
            let storage = match memory {
                "sharedheap" => Storage::Shared,
                _ => Storage::Private,
            };
            let mut heap = HeapSpec::placement(HEAP, storage);
            heap.hazard = match wanted.fenced {
                true => HazardTrackingMode::Untracked,
                false => HazardTrackingMode::Tracked,
            };
            let heap = b.heap(&heap)?;
            held_by = Some(heap);
            if memory == "alias" {
                let other = TargetSpec::read(PixelFormat::R32Uint, SIZE);
                alias = Some(b.target(&other.placed(heap, IN_HEAP))?);
            }
            if storage == Storage::Shared {
                spec = spec.shared();
            }
            spec = spec.placed(heap, IN_HEAP);
        }
    }
    let texture = b.target(&spec)?;
    let one = match wanted.samples {
        1 => TextureType::Type2D,
        _ => TextureType::Type2DMultisample,
    };
    let whole_type = shape.map_or(one, |shape| shape.texture_type);
    let every_level = (0, shape.map_or(1, |shape| shape.levels));
    let every_slice = match whole_type {
        TextureType::Cube => (0, 6),
        _ => (0, shape.map_or(1, |shape| shape.array_length)),
    };
    let (attached, place) = match wanted.view {
        "own" => (texture, at),
        "format" => {
            let call = ViewCall::PixelFormat;
            let format = (class.format, whole_type);
            let view = viewed(b, texture, (call, format), every_level, every_slice)?;
            (view, at)
        }
        _ if layered => {
            let call = ViewCall::LevelsSlices;
            let format = (class.format, TextureType::Type2DArray);
            let view = viewed(b, texture, (call, format), (0, 1), (at.slice, 2))?;
            (view, ReadAt::BASE)
        }
        _ => {
            let view = flat(
                b,
                (texture, class.format),
                wanted.samples,
                at,
                wanted.levels,
            )?;
            (view, ReadAt::BASE)
        }
    };
    let read = |b: &mut Bench<'_>, at| flat(b, (texture, class.read()), wanted.samples, at, 1);
    let parts = match layered {
        true => vec![at, ReadAt::new(0, at.slice + 1)],
        false => vec![at],
    };
    let read_views = match (wanted.place, wanted.view) {
        ("base", "own") if class.read() == class.format => vec![texture],
        ("plane", _) => vec![attached],
        _ => (parts.iter())
            .map(|at| read(b, *at))
            .collect::<Result<_, _>>()?,
    };
    let sibling = match wanted.sibling {
        true => {
            let beside = match wanted.place {
                "level" => ReadAt::BASE,
                _ => ReadAt::new(0, 0),
            };
            Some((beside, read(b, beside)?))
        }
        false => None,
    };
    Ok(Target {
        class,
        held,
        texture,
        attached,
        place,
        parts,
        read: read_views,
        sibling,
        over,
        managed: wanted.memory == "managed",
        volume: wanted.place == "plane",
        heap: held_by,
        alias,
    })
}

/// A buffer in one of the tables' memories.
#[derive(Clone, Copy)]
struct Words {
    buffer: Handle,
    managed: bool,
    heap: Option<Handle>,
    /// A buffer at the same place of its heap.
    alias: Option<Handle>,
}

/// A buffer of `length` bytes in `memory`.
fn words_of(b: &mut Bench<'_>, memory: &str, length: u64, fenced: bool) -> Result<Words, Abort> {
    let mut made = Words {
        buffer: Handle(0),
        managed: memory == "managed",
        heap: None,
        alias: None,
    };
    let zeros = vec![0; length as usize];
    made.buffer = match memory {
        "private" => b.private(length as usize)?,
        "shared" => b.buffer(&zeros)?,
        "managed" => b.managed(&zeros)?,
        _ => {
            let storage = match memory {
                "sharedheap" => Storage::Shared,
                _ => Storage::Private,
            };
            let mut heap = HeapSpec::placement(HEAP, storage);
            heap.hazard = match fenced {
                true => HazardTrackingMode::Untracked,
                false => HazardTrackingMode::Tracked,
            };
            let heap = b.heap(&heap)?;
            made.heap = Some(heap);
            if memory == "alias" {
                made.alias = Some(b.heap_buffer(heap, IN_HEAP, length)?);
            }
            b.heap_buffer(heap, IN_HEAP, length)?
        }
    };
    Ok(made)
}

/// A shared buffer of the texels of `class` that stand for `word`, and the copy of them to `at` of
/// `texture`.
fn upload(
    b: &mut Bench<'_>,
    class: &Class,
    word: u32,
    (texture, at): (Handle, ReadAt),
) -> Result<BlitStep, Abort> {
    let row_pitch = SIDE * class.texel();
    Ok(BlitStep::In {
        from: BufferRows {
            buffer: b.buffer(&class.pattern(0, word, row_pitch))?,
            offset: 0,
            row_pitch,
        },
        size: SIZE,
        into: texture,
        into_place: TexelPlace::first(at),
        plane: class.plane(),
    })
}

/// A buffer's copy of `size` texels of `texel` bytes.
struct Copied {
    name: String,
    buffer: Handle,
    size: [u32; 2],
    element: Element,
    lanes: u32,
}

/// The copy of `size` texels of `plane` of `at` of `texture` into a shared buffer of its own.
fn copied_out(
    b: &mut Bench<'_>,
    name: String,
    (texture, at, plane): (Handle, ReadAt, Plane),
    size: [u32; 2],
    (element, lanes): (Element, u32),
) -> Result<(BlitStep, Copied), Abort> {
    let row_pitch = size[0] * lanes * element.size();
    let buffer = b.zeroed((row_pitch * size[1]) as usize)?;
    let step = BlitStep::Out {
        from: texture,
        from_place: TexelPlace::first(at),
        size,
        into: BufferRows {
            buffer,
            offset: 0,
            row_pitch,
        },
        plane,
    };
    let copied = Copied {
        name,
        buffer,
        size,
        element,
        lanes,
    };
    Ok((step, copied))
}

/// The work of a row, as it is put into encoders, command buffers and queues.
struct Flow {
    queued: Vec<Queued>,
    /// A fence for each stretch of work on one queue, where the row's encoders wait for and update
    /// one, and whether an encoder of this stretch has updated its own.
    fences: Option<([Handle; 4], bool)>,
    /// The event's value as of the last hand-over between the queues.
    event: u64,
    /// Two buffers of 16 bytes that nothing else of the row reaches.
    spare: [Handle; 2],
}

impl Flow {
    fn new(b: &mut Bench<'_>, fenced: bool) -> Result<Self, Abort> {
        let fences = match fenced {
            true => Some(([b.fence()?, b.fence()?, b.fence()?, b.fence()?], false)),
            false => None,
        };
        Ok(Self {
            queued: vec![Queued {
                other: false,
                work: Vec::new(),
            }],
            fences,
            event: 0,
            spare: [b.words(&[1, 2, 3, 4])?, b.zeroed(16)?],
        })
    }

    fn last(&mut self) -> &mut Queued {
        self.queued.last_mut().expect("a flow has a command buffer")
    }

    /// The fence an encoder waits for, and the one it updates.
    fn fence(&mut self) -> (Option<Handle>, Option<Handle>) {
        let event = self.event as usize;
        let Some((fences, updated)) = &mut self.fences else {
            return (None, None);
        };
        let fence = fences[event];
        let waits = std::mem::replace(updated, true).then_some(fence);
        (waits, Some(fence))
    }

    /// A call of the host, or an encoder beside no fence.
    fn put(&mut self, work: RenderWork) {
        self.last().work.push(work);
    }

    /// A render pass whose vertex functions, indices and indirect arguments are the host's.
    fn pass(&mut self, pass: RenderPass) {
        self.pass_waiting(pass, RenderStages::FRAGMENT);
    }

    /// A render pass that waits for the fence `before` its stages.
    fn pass_waiting(&mut self, mut pass: RenderPass, before: RenderStages) {
        let (waits, updates) = self.fence();
        if let Some(fence) = waits {
            pass.steps
                .insert(0, RenderStep::WaitForFence { fence, before });
        }
        if let Some(fence) = updates {
            let after = RenderStages::FRAGMENT;
            pass.steps.push(RenderStep::UpdateFence { fence, after });
        }
        self.put(RenderWork::Pass(pass));
    }

    /// A blit encoder of `steps`.
    fn blit(&mut self, steps: Vec<BlitStep>) {
        let (waits, updates) = self.fence();
        self.put(RenderWork::Blit(BlitPass {
            waits: waits.into_iter().collect(),
            steps,
            updates,
        }));
    }

    /// A compute encoder of one dispatch.
    fn dispatch(&mut self, dispatch: crate::render::Dispatch) {
        let command = RenderWork::Dispatch(dispatch);
        let (waits, updates) = self.fence();
        self.put(match updates {
            None => command,
            Some(fence) => RenderWork::Fenced(Fenced {
                fence,
                waits: waits.is_some(),
                updates: true,
                command: Box::new(command),
            }),
        });
    }

    /// A compute encoder of `steps`.
    fn compute(&mut self, dispatching: Dispatching, mut steps: Vec<ComputeStep>) {
        let (waits, updates) = self.fence();
        if let Some(fence) = waits {
            steps.insert(0, ComputeStep::WaitForFence { fence });
        }
        steps.extend(updates.map(|fence| ComputeStep::UpdateFence { fence }));
        self.put(RenderWork::Compute { dispatching, steps });
    }

    /// What stands between the work so far and the work behind it: `next`, the next encoder of the
    /// command buffer; `copying`, an encoder between that copies something else; `buffer`, the next
    /// command buffer; `queue`, a command buffer of the other queue, which waits for an event.
    fn relation(&mut self, relation: &str) {
        match relation {
            "next" => {}
            "copying" => {
                let [from, into] = self.spare;
                self.put(RenderWork::CopyBuffer {
                    from,
                    from_offset: 0,
                    into,
                    into_offset: 0,
                    length: 16,
                });
            }
            "buffer" => {
                let other = self.last().other;
                self.queued.push(Queued {
                    other,
                    work: Vec::new(),
                });
            }
            "queue" => {
                self.event += 1;
                let event = self.event;
                self.put(RenderWork::SignalEvent(event));
                let other = !self.last().other;
                self.queued.push(Queued {
                    other,
                    work: vec![RenderWork::WaitForEvent(event)],
                });
                if let Some((_, updated)) = &mut self.fences {
                    *updated = false;
                }
            }
            other => panic!("nothing stands between two pieces of work as {other}"),
        }
    }

    /// Commits it all and waits for it.
    fn run(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        b.render_on_queues(&self.queued)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    type Value = (&'static str, &'static str);

    /// The two values in the order the table lists their dimensions.
    fn pair(table: &Table, one: Value, two: Value) -> (Value, Value) {
        match table.place(one.0) < table.place(two.0) {
            true => (one, two),
            false => (two, one),
        }
    }

    /// Every two values of two dimensions, those no row may join, and those a row joins.
    type Pairs = [BTreeSet<(Value, Value)>; 3];

    fn pairs(table: &Table) -> Pairs {
        let mut every = BTreeSet::new();
        for (at, (one, values)) in table.dimensions.iter().enumerate() {
            for (two, others) in &table.dimensions[at + 1..] {
                for value in values {
                    every.extend(others.iter().map(|other| ((*one, *value), (*two, *other))));
                }
            }
        }
        let mut never = BTreeSet::new();
        for values in &table.never {
            let [one, two] = values[..] else { continue };
            let named = pair(table, one, two);
            assert!(every.contains(&named), "the table has no {named:?}");
            assert!(never.insert(named), "{named:?} is named twice");
        }
        // Two values that leave a third dimension none.
        loop {
            let more: Vec<_> = (every.difference(&never))
                .filter(|(one, two)| {
                    table.dimensions.iter().any(|(name, values)| {
                        *name != one.0
                            && *name != two.0
                            && values.iter().all(|value| {
                                [one, two].into_iter().any(|held| {
                                    never.contains(&pair(table, *held, (*name, *value)))
                                })
                            })
                    })
                })
                .copied()
                .collect();
            if more.is_empty() {
                break;
            }
            never.extend(more);
        }
        let mut joined = BTreeSet::new();
        for row in &table.rows {
            assert_eq!(row.len(), table.dimensions.len(), "{row:?}");
            let values: Vec<Value> = (table.dimensions.iter())
                .zip(row)
                .map(|((name, values), value)| {
                    assert!(values.contains(value), "no {name} is {value}");
                    (*name, *value)
                })
                .collect();
            let whole = |never: &&Vec<Value>| never.iter().all(|value| values.contains(value));
            let set_aside = table.never.iter().find(whole);
            assert!(set_aside.is_none(), "a row joins {set_aside:?}");
            for (at, one) in values.iter().enumerate() {
                joined.extend(values[at + 1..].iter().map(|two| (*one, *two)));
            }
        }
        [every, never, joined]
    }

    #[test]
    fn a_row_joins_every_pair_the_table_does_not_set_aside() {
        for table in [&*render::TABLE, &*compute::TABLE, &*transfer::TABLE] {
            let [every, never, joined] = pairs(table);
            let set_aside: Vec<_> = joined.intersection(&never).collect();
            assert!(set_aside.is_empty(), "a row joins {set_aside:?}");
            let missing: Vec<_> = (every.difference(&never))
                .filter(|pair| !joined.contains(*pair))
                .collect();
            assert!(missing.is_empty(), "no row joins {missing:?}");
        }
    }

    #[test]
    fn a_case_is_named_for_the_format_of_its_rows() {
        let names: Vec<&str> = render::all().iter().map(|scene| scene.name).collect();
        let formats = &render::TABLE.dimensions[render::TABLE.place("format")].1;
        let wanted = formats
            .iter()
            .map(|format| format!("option-pairs-render-{format}"));
        assert_eq!(names, wanted.collect::<Vec<_>>());
    }

    /// Of a `BGR10_XR` word the channels alone are recorded: its two top bits are no channel's.
    #[test]
    fn a_word_of_an_extended_range_is_recorded_without_its_padding() {
        let kept = |name| Class::named(name).channels(vec![0xff; 8]);
        assert_eq!(
            kept("xr10"),
            [0xff, 0xff, 0xff, 0x3f, 0xff, 0xff, 0xff, 0x3f]
        );
        assert_eq!(kept("rgb10"), [0xff; 8]);
    }

    /// The code of each format whose texel this family writes by hand, of a red and a blue of 1.
    #[test]
    fn a_code_is_the_texel_metal_names() {
        let code = |name| Class::named(name).code(0xa000_0000);
        assert_eq!(code("rgba8"), [0xff, 0, 0xff, 0]);
        assert_eq!(code("rgb10"), (0x3ff_u32 | 0x3ff << 20).to_le_bytes());
        assert_eq!(code("half"), [0, 0x3c, 0, 0, 0, 0x3c, 0, 0]);
        assert_eq!(code("b5g6r5"), (0xf81f_u16).to_le_bytes());
        assert_eq!(
            code("xr10"),
            (894_u32 << 20 | 384 << 10 | 894).to_le_bytes()
        );
        assert_eq!(
            code("rgb9e5"),
            (16_u32 << 27 | 256 << 18 | 256).to_le_bytes()
        );
    }
}
