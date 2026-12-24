//! Textures that a pass, a draw or a kernel uses in a way of their own: one made with a swizzle and
//! read as it is and through views, one of memoryless storage bound at a slot, one over a program's
//! own pages, one over a managed buffer reached through an argument buffer, a multisample one copied
//! into between two draws, and a cube array.
//!
//! | case | what it asks |
//! |---|---|
//! | `texture-uses-swizzled` | textures made with a swizzle, their texels copied in from a buffer: a blit copies them out as they lie; a kernel's read and a fragment function's sample of the texture see them swizzled; and so of four views of it: one that states no swizzle, one that states the identity, one that states another, and a view of that one. The three pairs of swizzles tell a view's swizzle composed over its texture's from one in its place: the recording holds the second, the runtime answers the first, as Apple documents it, and docs/API.md's accepted differences say so. The case takes either; that the runtime composes is held by its own test of Apple's example |
//! | `texture-uses-memoryless-views` | whether Metal makes a view of a memoryless texture, in its own format and in another, by each of its calls: nil of each |
//! | `texture-uses-memoryless-draw`, `texture-uses-memoryless-dispatch` | the status and the error of a command buffer whose draw or dispatch reads a memoryless texture at a texture slot, and that the next command buffer of the queue runs |
//! | `texture-uses-copy-between-draws` | a pass draws, a blit copies a buffer into every sample of a stencil texture, and a second pass draws with the first's pipeline state: both draws land |
//! | `texture-uses-host-pages` | a texture over a no-copy buffer's pages, made after the pages were written: the making leaves the bytes, a kernel reads them, and a draw into the texture changes its texels alone, the bytes between its rows kept |
//! | `texture-uses-managed-handle` | a texture over a managed buffer that a fragment function samples through an argument buffer, declared with `useResource:usage:`, after each of two copies into the buffer, each a command buffer of its own, waited for |
//! | `texture-uses-managed-in-turn` | two textures over one range of a managed buffer: a copy or a kernel writes the buffer whole, a copy or a loaded pass's draw then a part of one texture, and the other texture, a draw that samples the first and a copy of the buffer read what both wrote: in one command buffer, with the part in a second one, and with the reads in a second one |
//! | `texture-uses-wide-samples` | a stencil and a depth texture of four samples a texel, copied in from a no-copy buffer and out into another, their rows 8 KiB long and 12 KiB apart: every sample of every row arrives, and the bytes between the rows stay |
//! | `texture-uses-cube-array` | a cube array's second cube and a cube view of it, sampled on each face |
//!
//! Every channel a case writes is exact in its format, so nothing here rounds. The functions are
//! the owned fixtures `psb_reads`, `pph_accesses` (`pph_fragment`), `fpv_swizzled_reads`
//! (`fpv_swz_read`) and `unk_cube_grad_lod`,
//! whose six lanes sample a cube and a cube array's second cube at a point of a face each, with a
//! gradient that magnifies and so with the nearest texel.
//!
//! # Why it cannot fault a GPU
//!
//! One draw or one small dispatch at a time over 8 by 8 textures, no loop. The GPU never reaches a
//! memoryless texture on either side: Metal ends the command buffer for the draw or the dispatch
//! (`MTLCommandBufferErrorInvalidResource`), and the runtime records nothing for it.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{
    call, made, Abort, Answer, ArgumentSlot, Case, Handle, Input, MetalSource, Side,
};
use crate::degradation::Degradation;
use crate::host_pages::HostBufferSpec;
use crate::recording::ShaderRef;
use crate::render::{
    Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StepResource, TargetSpec,
};
use crate::texture::{Over, TextureRequest, Upload};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::{ByteLayout, Element, FloatWidth, Node, Observed, Sites, Value};
use metal2vulkan::metal::{
    PixelFormat, ResourceUsage, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
};

use super::extended_range_targets::{fixture_inputs, program, shader_refs};
use super::usage_flags::{
    colors, copied, drawn_from, first, library, positions, sampler, second, solids, step, texture,
    Results, FORMATS, HANDLES, HANDLE_FRAGMENT, HANDLE_NOTICES, HANDLE_VERTEX, KERNEL, KERNELS,
    READ, RECT, SAMPLE, SIDE, SOLID, TARGETS,
};

/// The fixture that samples a cube and a cube array, and its kernel.
const CUBES: &str = "unk_cube_grad_lod";

/// The format of every rendered texture, and the bytes of a texel.
const COLOR: (PixelFormat, u32) = FORMATS[0];

/// A swizzle of the four channels `sources`.
const fn channels(sources: [TextureSwizzle; 4]) -> TextureSwizzleChannels {
    let [red, green, blue, alpha] = sources;
    TextureSwizzleChannels {
        red,
        green,
        blue,
        alpha,
    }
}

/// The swizzles of [`Row::Swizzled`], by name: a texture's and that of a view of it. Of the first
/// pair the view composed over the texture and the view alone differ in every channel; the second
/// has both constants in both; the third is the example of Apple's page of
/// `newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:`.
const PAIRS: [(&str, TextureSwizzleChannels, TextureSwizzleChannels); 3] = {
    use TextureSwizzle::{Alpha, Blue, Green, One, Red, Zero};
    [
        (
            "every-channel",
            channels([Green, Blue, Alpha, Red]),
            channels([Alpha, Red, Green, Blue]),
        ),
        (
            "constants",
            channels([Zero, Red, One, Green]),
            channels([Green, One, Red, Zero]),
        ),
        (
            "documented",
            channels([Red, One, One, Green]),
            channels([Red, Green, Alpha, Blue]),
        ),
    ]
};

/// The usage of a texture rendered and read by functions.
const RENDERED: TextureUsage = TextureUsage::RENDER_TARGET.union(TextureUsage::SHADER_READ);

/// The samples of the stencil texture copied into between two draws.
const SAMPLES: u32 = 4;

/// The no-copy buffer: a page of every venue, the byte it starts as, where the texture's first row
/// lies in it, and the bytes between two rows' starts.
const PAGES: HostBufferSpec = HostBufferSpec::writable(16 * 1024, 0xc3);
const TEXTURE_AT: u64 = 4096;
const PITCH: u64 = 256;

/// The bytes the no-copy buffer holds before its texture is made: each 0 or 255, so that every
/// channel reads exactly, in an order of no period a row has.
fn page_bytes() -> Vec<u8> {
    (0..SPAN)
        .map(|at| {
            if (at * at + 3 * at) % 23 < 11 {
                0xff
            } else {
                0
            }
        })
        .collect()
}

/// The bytes the no-copy buffer's case reads: from the texture's first byte to the end of its last
/// row's pitch.
const SPAN: usize = PITCH as usize * SIDE as usize;

/// A side of a face of the cubes, and the cubes of the array.
const FACE: u32 = 4;
const CUBE_COUNT: u32 = 2;

/// Which case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    Swizzled,
    MemorylessViews,
    MemorylessDraw,
    MemorylessDispatch,
    CopyBetweenDraws,
    HostPages,
    ManagedHandle,
    ManagedInTurn,
    WideSamples,
    CubeArray,
}

/// One case of this module.
pub struct TextureUses(Row);

/// Every case of this module.
pub fn all() -> Vec<Box<dyn Case>> {
    [
        Row::Swizzled,
        Row::MemorylessViews,
        Row::MemorylessDraw,
        Row::MemorylessDispatch,
        Row::CopyBetweenDraws,
        Row::HostPages,
        Row::ManagedHandle,
        Row::ManagedInTurn,
        Row::WideSamples,
        Row::CubeArray,
    ]
    .into_iter()
    .map(|row| Box::new(TextureUses(row)) as Box<dyn Case>)
    .collect()
}

/// `length` bytes that count up with a period no power of two divides.
fn counting(length: usize) -> Vec<u8> {
    (0..length).map(|at| (at % 251) as u8).collect()
}

/// The texture made with `swizzle`.
fn swizzled(swizzle: TextureSwizzleChannels) -> TextureRequest<'static> {
    texture(COLOR.0, TextureUsage::SHADER_READ).swizzled(swizzle)
}

/// The texels copied into [`swizzled`], row by row, blue first: each holds one channel alone, so
/// that the first [`ONE_HOTS`] of a row show where a read takes each of its channels from.
fn texels() -> Vec<u8> {
    (0..SIDE * SIDE * COLOR.1)
        .map(|at| match at / COLOR.1 % ONE_HOTS == at % COLOR.1 {
            true => 0xff,
            false => 0,
        })
        .collect()
}

/// The texels a read of [`swizzled`] and its views compares.
const ONE_HOTS: u32 = 4;

/// The accepted difference of a view's swizzle over its texture's, by its slug.
const VIEW_SWIZZLES: &str =
    "a-view-made-with-a-swizzle-reads-through-it-over-its-texture-s-own-swizzle";

/// `over` composed over `own`, as the runtime reads a view and Apple documents it: each channel
/// `over` takes from a texel is that channel as `own` reads it.
fn composed(own: TextureSwizzleChannels, over: TextureSwizzleChannels) -> TextureSwizzleChannels {
    let of = |source| match source {
        TextureSwizzle::Red => own.red,
        TextureSwizzle::Green => own.green,
        TextureSwizzle::Blue => own.blue,
        TextureSwizzle::Alpha => own.alpha,
        constant => constant,
    };
    channels([of(over.red), of(over.green), of(over.blue), of(over.alpha)])
}

/// What a read through `swizzle` answers of the texel `at` of [`texels`]: each channel 0 or 1.
fn read_through(swizzle: TextureSwizzleChannels, at: u32) -> [bool; 4] {
    let of = |source| {
        source == TextureSwizzle::One
            || [
                TextureSwizzle::Blue,
                TextureSwizzle::Green,
                TextureSwizzle::Red,
                TextureSwizzle::Alpha,
            ]
            .get(at as usize)
                == Some(&source)
    };
    [
        of(swizzle.red),
        of(swizzle.green),
        of(swizzle.blue),
        of(swizzle.alpha),
    ]
}

/// The elements of a kernel's read of `texel`, and of the pixel `psb_sample` draws of it, its
/// channels in the target's order, blue first.
fn elements([red, green, blue, alpha]: [bool; 4]) -> ([Value; 4], [Value; 4]) {
    let float = |set: bool| Value::Float {
        bits: if set { 0x3f80_0000 } else { 0 },
        width: FloatWidth::Single,
    };
    let byte = |set: bool| Value::Uint(if set { 0xff } else { 0 });
    (
        [red, green, blue, alpha].map(float),
        [green, red, blue, true].map(byte),
    )
}

/// The runtime's composed answers, each element where Metal's recorded one is another.
fn swizzle_allowances() -> Vec<Allowance> {
    let mut each = Vec::new();
    for (pair, own, over) in PAIRS {
        let stated = composed(own, over);
        for (view, metal, ours) in [
            ("identity-view", TextureSwizzleChannels::DEFAULT, own),
            ("swizzled-view", over, stated),
            ("view-of-view", over, composed(stated, over)),
        ] {
            for texel in 0..ONE_HOTS {
                let metal = elements(read_through(metal, texel));
                let ours = elements(read_through(ours, texel));
                for (route, size, metal, ours) in
                    [("read", 4, metal.0, ours.0), ("sample", 1, metal.1, ours.1)]
                {
                    for (lane, (metal, ours)) in metal.into_iter().zip(ours).enumerate() {
                        if metal != ours {
                            let at = (texel * 4 + lane as u32) * size;
                            each.push(Allowance::new(
                                format!("case/{pair}/{view}-{route}/{at}"),
                                Loosening::AnyOf(vec![ours]),
                                Justification::accepted(VIEW_SWIZZLES),
                            ));
                        }
                    }
                }
            }
        }
    }
    each
}

/// The views of [`swizzled`], by the names of their sites: one through the call that states no
/// swizzle, and two through the call that states one, the identity and `swizzle`. The view of a view
/// is made of the last, by its own request again.
fn views(swizzle: TextureSwizzleChannels) -> [(&'static str, ViewRequest); 3] {
    let identity = TextureSwizzleChannels::DEFAULT;
    [
        ("view", swizzled_view(ViewCall::LevelsSlices, identity)),
        ("identity-view", swizzled_view(ViewCall::Swizzled, identity)),
        ("swizzled-view", swizzled_view(ViewCall::Swizzled, swizzle)),
    ]
}

/// The view of [`swizzled`] by `call`.
const fn swizzled_view(call: ViewCall, swizzle: TextureSwizzleChannels) -> ViewRequest {
    ViewRequest {
        call,
        format: COLOR.0,
        texture_type: TextureType::Type2D,
        first_level: 0,
        level_count: 1,
        first_slice: 0,
        slice_count: 1,
        swizzle,
    }
}

/// Every call that makes a view of a texture.
const VIEW_CALLS: [ViewCall; 4] = [
    ViewCall::PixelFormat,
    ViewCall::LevelsSlices,
    ViewCall::Swizzled,
    ViewCall::Descriptor,
];

/// The memoryless texture.
fn memoryless() -> TargetSpec {
    TargetSpec::read(COLOR.0, [SIDE; 2]).viewed().memoryless()
}

/// The stencil texture copied into between the draws.
fn sampled_stencil() -> TargetSpec {
    TargetSpec::read(PixelFormat::Stencil8, [SIDE; 2]).multisampled(SAMPLES)
}

/// The texture over the pages of `buffer`.
fn over_pages(buffer: Handle) -> TextureRequest<'static> {
    let mut request = TextureRequest::read_2d(COLOR.0.as_raw(), SIDE, SIDE).used(RENDERED);
    request.over = Some(Over::Buffer {
        buffer,
        offset: TEXTURE_AT,
        bytes_per_row: PITCH,
    });
    request
}

/// The bytes between the rows of the texture over the managed buffer: closer than some devices'
/// linear images lie.
const TIGHT_PITCH: u64 = 64;

/// The managed buffer's bytes, one row's pitch a row.
const MANAGED: usize = TIGHT_PITCH as usize * SIDE as usize;

/// The texture over the managed buffer `buffer`.
fn over_managed(buffer: Handle) -> TextureRequest<'static> {
    let mut request = TextureRequest::read_2d(COLOR.0.as_raw(), SIDE, SIDE);
    request.over = Some(Over::Buffer {
        buffer,
        offset: 0,
        bytes_per_row: TIGHT_PITCH,
    });
    request
}

/// The bytes of the copy `round` into the managed buffer: the second's are the first's inverted.
fn managed_bytes(round: usize) -> Vec<u8> {
    (page_bytes().into_iter().take(MANAGED))
        .map(|byte| if round == 0 { byte } else { !byte })
        .collect()
}

/// The bytes of the managed buffer of [`Row::ManagedInTurn`]: the textures' rows and as many past
/// them, all written by one run of the kernel, four floats a texel it reads.
const IN_TURN: u32 = SIDE * SIDE * 16;

/// The writes of [`Row::ManagedInTurn`]'s programs: how each writes the buffer, how a part of the
/// texture, and whether the part's write and the reads each begin a command buffer of their own.
const TURNS: [(&str, &str, [bool; 2]); 12] = {
    const TOGETHER: [bool; 2] = [false, false];
    const PART_APART: [bool; 2] = [true, false];
    const READS_APART: [bool; 2] = [false, true];
    [
        ("copy", "copy", TOGETHER),
        ("kernel", "copy", TOGETHER),
        ("copy", "draw", TOGETHER),
        ("kernel", "draw", TOGETHER),
        ("copy", "copy", PART_APART),
        ("kernel", "copy", PART_APART),
        ("copy", "draw", PART_APART),
        ("kernel", "draw", PART_APART),
        ("copy", "copy", READS_APART),
        ("kernel", "copy", READS_APART),
        ("copy", "draw", READS_APART),
        ("kernel", "draw", READS_APART),
    ]
};

/// Each of the two textures over the managed buffer `buffer` that [`Row::ManagedInTurn`] writes and
/// reads.
fn in_turn(buffer: Handle) -> TextureRequest<'static> {
    over_managed(buffer).used(RENDERED)
}

/// The bytes the copies of [`Row::ManagedInTurn`] write into its buffer, and the texels of the part
/// they write of the texture.
fn in_turn_bytes() -> [Vec<u8>; 2] {
    let bytes: Vec<u8> = page_bytes().into_iter().take(IN_TURN as usize).collect();
    let part = bytes.iter().map(|byte| !byte).collect();
    [bytes, part]
}

/// The formats of [`Row::WideSamples`]' textures, by name: each with the bytes of a sample. The copy
/// into a 32-bit float depth is one the runtime refuses (its README, Known gaps of blits), so the
/// depth is 16-bit.
const WIDE: [(&str, PixelFormat, u32); 2] = [
    ("stencil", PixelFormat::Stencil8, 1),
    ("depth", PixelFormat::Depth16Unorm, 2),
];

/// The rows of those textures, the bytes of one and the bytes between two rows' starts.
const WIDE_ROWS: u32 = 3;
const WIDE_ROW: u32 = 8 * 1024;
const WIDE_PITCH: u32 = 12 * 1024;

/// The no-copy buffers those textures are copied from and into: the first row lies past the first
/// 4 KiB, and the last row's pitch ends inside the last page.
const WIDE_PAGES: HostBufferSpec = HostBufferSpec::writable(48 * 1024, 0xc3);
const WIDE_AT: u64 = 4096;

/// The texture of [`WIDE_ROWS`] rows of [`WIDE_ROW`] bytes, `sample` bytes a sample.
fn wide_samples(format: PixelFormat, sample: u32) -> TargetSpec {
    let columns = WIDE_ROW / (sample * SAMPLES);
    TargetSpec::read(format, [columns, WIDE_ROWS]).multisampled(SAMPLES)
}

/// The bytes copied into the first of the two buffers, of samples of `sample` bytes: a depth's codes
/// are each 3 past the one before.
fn wide_bytes(sample: u32) -> Vec<u8> {
    let length = WIDE_PITCH * WIDE_ROWS;
    match sample {
        1 => counting(length as usize),
        _ => (0..length / 2)
            .flat_map(|at| (3 * at as u16).to_le_bytes())
            .collect(),
    }
}

/// The cube array of [`CUBE_COUNT`] cubes, with nothing loaded.
fn cube_array() -> TextureRequest<'static> {
    let mut request = TextureRequest::read_2d(PixelFormat::RGBA16Float.as_raw(), FACE, FACE);
    request.texture_type = TextureType::CubeArray;
    request.slices = CUBE_COUNT;
    request
}

/// The view of the array's second cube.
const SECOND_CUBE: ViewRequest = ViewRequest {
    call: ViewCall::LevelsSlices,
    format: PixelFormat::RGBA16Float,
    texture_type: TextureType::Cube,
    first_level: 0,
    level_count: 1,
    first_slice: 6,
    slice_count: 6,
    swizzle: TextureSwizzleChannels::DEFAULT,
};

/// The texels of slice `slice` of the cube array: red `(slice + 1) / 16`, which a `half` holds
/// exactly, in every texel.
fn face_bytes(slice: u32) -> Vec<u8> {
    // The bits of (slice + 1) / 16 as a half: a power of two's exponent and the fraction above it.
    let steps = slice + 1;
    let exponent = steps.ilog2();
    let fraction = (steps << (10 - exponent)) & 0x3ff;
    let red = (((exponent + 11) << 10) | fraction) as u16;
    [red, 0, 0, 0x3c00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<u8>>()
        .repeat((FACE * FACE) as usize)
}

/// What `unk_cube_grad_lod` reads: a direction through each face's middle, one off it, the six
/// axes of a gradient, and the gradient's length, short enough to magnify.
fn directions() -> Vec<u8> {
    const AXES: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let off = AXES.map(|axis| axis.map(|part| if part == 0.0 { 0.375 } else { part }));
    let length = [[1.0 / 1024.0, 0.0, 0.0]];
    AXES.iter()
        .chain(&off)
        .chain(&AXES)
        .chain(&length)
        .flat_map(|[x, y, z]| [*x, *y, *z, 0.0])
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// Whether the side made a texture: Metal's nil and the runtime's refusal its consumer answers nil
/// for are one fact, `false`. Any other failure is itself.
fn made_or_nil(answer: Answer<Handle>) -> Value {
    let failure = match answer {
        Ok(_) => return Value::ok(Value::Bool(true)),
        Err(failure) => failure.recorded(),
    };
    let nil = match &failure {
        Value::Variant { payload, .. } => matches!(&**payload,
            Value::Variant { name, .. } if name == "Nil" || name == "NewTextureWithDescriptor"),
        _ => false,
    };
    match nil {
        true => Value::ok(Value::Bool(false)),
        false => failure,
    }
}

/// `length` bytes of `buffer` from `offset`, as the site `name`.
fn bytes_site(
    side: &mut dyn Side,
    sites: &mut Sites,
    name: &str,
    (buffer, offset, length): (Handle, u64, usize),
    element: Element,
) -> Result<(), Abort> {
    let read = side.read_buffer(buffer, offset, length);
    let bytes = made(sites, &format!("{name}-read-back"), read)?;
    let layout = ByteLayout::buffer(0, length as u64, element);
    sites.push(Node::leaf(name, Observed::bytes(bytes, layout)));
    Ok(())
}

/// The kernel's read of every texel of `texture` into `out`.
fn kernel_read(pipeline: Handle, positions: Handle, texture: Handle, out: Handle) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: vec![(out, 0), (positions, 0)],
        textures: vec![texture],
        grid: [SIDE * SIDE, 1, 1],
        threads: [SIDE, 1, 1],
    })
}

/// The pipeline of [`KERNEL`] and its positions.
fn kernel(side: &mut dyn Side, sites: &mut Sites) -> Result<(Handle, Handle), Abort> {
    let kernels = library(side, sites, KERNELS)?;
    let kernel = side.compute_pipeline(kernels, KERNEL);
    let kernel = made(sites, "pipeline:kernel", kernel)?;
    Ok((kernel, made(sites, "positions", side.buffer(&positions()))?))
}

impl TextureUses {
    /// The fixtures the case reads and the functions of each.
    fn fixtures(&self) -> Vec<(&'static str, Vec<&'static str>)> {
        let targets = |rest: &[&'static str]| (TARGETS, [&[RECT, SOLID][..], rest].concat());
        let kernels = (KERNELS, vec![KERNEL]);
        match self.0 {
            Row::Swizzled => vec![(TARGETS, vec![RECT, SAMPLE]), kernels],
            Row::MemorylessViews | Row::WideSamples => Vec::new(),
            Row::MemorylessDraw => vec![(TARGETS, vec![RECT, READ])],
            Row::MemorylessDispatch => vec![kernels],
            Row::CopyBetweenDraws => vec![targets(&[])],
            Row::HostPages => vec![targets(&[]), kernels],
            Row::ManagedHandle => vec![(HANDLES, vec![HANDLE_VERTEX, HANDLE_FRAGMENT])],
            Row::ManagedInTurn => vec![targets(&[SAMPLE]), kernels],
            Row::CubeArray => vec![(CUBES, vec![CUBES])],
        }
    }

    fn swizzled(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let targets = library(side, sites, TARGETS)?;
        let out = colors(COLOR.0);
        let sample = side.render_pipeline(targets, &RenderPipelineSpec::new(RECT, SAMPLE, &out));
        let sample = made(sites, "pipeline:sample", sample)?;
        let (kernel, positions) = kernel(side, sites)?;
        let from = made(sites, "texels", side.buffer(&texels()))?;
        for (pair, own, over) in PAIRS {
            let source = side.texture(&swizzled(own));
            let source = made(sites, &format!("{pair}/made"), source)?;
            let mut textures = vec![("texture", source)];
            let mut last = source;
            for (name, request) in views(over) {
                let view = side.texture_view(source, &request);
                last = made(sites, &format!("{pair}/{name}-made"), view)?;
                textures.push((name, last));
            }
            let view = side.texture_view(last, &swizzled_view(ViewCall::Swizzled, over));
            let view = made(sites, &format!("{pair}/view-of-view-made"), view)?;
            textures.push(("view-of-view", view));
            let name = format!("{pair}/copied");
            let length = (SIDE * SIDE * COLOR.1) as usize;
            let copy = made(sites, &format!("{name}-buffer"), side.zeroed_buffer(length))?;
            let mut read_back = vec![(name, (copy, 0, length), Element::U8)];
            let mut work = vec![
                RenderWork::WriteTexture {
                    from,
                    offset: 0,
                    row_pitch: SIDE * COLOR.1,
                    size: [SIDE; 2],
                    texture: source,
                },
                copied(source, 0, COLOR.1, copy),
            ];
            for (name, texture_read) in textures {
                // Four floats a texel.
                let read = format!("{pair}/{name}-read");
                let into = side.zeroed_buffer((SIDE * SIDE * 16) as usize);
                let into = made(sites, &format!("{read}-buffer"), into)?;
                work.push(kernel_read(kernel, positions, texture_read, into));
                read_back.push((read, (into, 0, (ONE_HOTS * 16) as usize), Element::F32));
                let drawn = format!("{pair}/{name}-sample");
                let target = side.texture(&texture(COLOR.0, RENDERED));
                let target = made(sites, &format!("{drawn}-target"), target)?;
                let into = made(
                    sites,
                    &format!("{drawn}-buffer"),
                    side.zeroed_buffer(length),
                )?;
                work.push(drawn_from((sample, false), texture_read, target));
                work.push(copied(target, 0, COLOR.1, into));
                read_back.push((drawn, (into, 0, (ONE_HOTS * COLOR.1) as usize), Element::U8));
            }
            let outcome = made(sites, &format!("{pair}/render"), side.render(&work))?;
            program(sites, &format!("{pair}/program"), &outcome, &work);
            for (name, range, element) in read_back {
                bytes_site(side, sites, &name, range, element)?;
            }
        }
        Ok(())
    }

    fn memoryless_views(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let texture = made(sites, "texture", side.target(&memoryless()))?;
        for (name, format) in [("own", COLOR.0), ("other", PixelFormat::RGBA8Uint)] {
            let request = TextureRequest::read_2d(format.as_raw(), SIDE, SIDE).viewing(texture);
            sites.value(format!("view-in-{name}-format"), {
                let answer = side.texture(&request);
                made_or_nil(answer)
            });
            for call in VIEW_CALLS {
                let request = ViewRequest {
                    format,
                    ..swizzled_view(call, TextureSwizzleChannels::DEFAULT)
                };
                let answer = made_or_nil(side.texture_view(texture, &request));
                sites.value(format!("{name}/{}", call.selector()), answer);
            }
        }
        Ok(())
    }

    /// The command buffer that reads the memoryless texture, then one that fills nothing but copies
    /// a buffer, which the queue still runs.
    fn memoryless_use(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let source = made(sites, "memoryless", side.target(&memoryless()))?;
        let work = match self.0 {
            Row::MemorylessDraw => {
                let targets = library(side, sites, TARGETS)?;
                let out = colors(COLOR.0);
                let spec = RenderPipelineSpec::new(RECT, READ, &out);
                let pipeline = side.render_pipeline(targets, &spec);
                let pipeline = made(sites, "pipeline", pipeline)?;
                let target = made(sites, "target", side.texture(&texture(COLOR.0, RENDERED)))?;
                vec![drawn_from((pipeline, false), source, target)]
            }
            _ => {
                let (kernel, positions) = kernel(side, sites)?;
                let length = (SIDE * SIDE * 16) as usize;
                let out = made(sites, "out", side.zeroed_buffer(length))?;
                vec![kernel_read(kernel, positions, source, out)]
            }
        };
        let outcome = made(sites, "render", side.render(&work))?;
        program(sites, "used", &outcome, &work);
        let from = made(sites, "from", side.buffer(&counting(64)))?;
        let into = made(sites, "into", side.zeroed_buffer(64))?;
        let after = [RenderWork::CopyBuffer {
            from,
            from_offset: 0,
            into,
            into_offset: 0,
            length: 64,
        }];
        let outcome = made(sites, "after-render", side.render(&after))?;
        program(sites, "after", &outcome, &after);
        bytes_site(side, sites, "after-bytes", (into, 0, 64), Element::U8)
    }

    fn copy_between_draws(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let targets = library(side, sites, TARGETS)?;
        let solid = solids(side, sites, targets, &[COLOR])?[0];
        let target = made(sites, "target", side.texture(&texture(COLOR.0, RENDERED)))?;
        let stencil = made(sites, "stencil", side.target(&sampled_stencil()))?;
        let row_pitch = SIDE * SAMPLES;
        let bytes = counting((row_pitch * SIDE) as usize);
        let from = made(sites, "stencil-bytes", side.buffer(&bytes))?;
        let mut results = Results::default();
        let into = results.buffer(side, sites, "drawn".to_owned(), COLOR.1)?;
        let work = [
            first(solid, target, 0),
            RenderWork::WriteTexture {
                from,
                offset: 0,
                row_pitch,
                size: [SIDE; 2],
                texture: stencil,
            },
            second(solid, target, 0),
            copied(target, 0, COLOR.1, into),
        ];
        results.run(side, sites, "draws", &work)
    }

    fn host_pages(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let targets = library(side, sites, TARGETS)?;
        let solid = solids(side, sites, targets, &[COLOR])?[0];
        let (kernel, positions) = kernel(side, sites)?;
        let pages = made(sites, "pages", side.host_buffer(&PAGES))?;
        let from = made(sites, "bytes", side.buffer(&page_bytes()))?;
        let write = [RenderWork::CopyBuffer {
            from,
            from_offset: 0,
            into: pages,
            into_offset: TEXTURE_AT,
            length: SPAN as u64,
        }];
        let outcome = made(sites, "write", side.render(&write))?;
        program(sites, "written", &outcome, &write);
        let texture = made(sites, "texture", side.texture(&over_pages(pages)))?;
        let span = (pages, TEXTURE_AT, SPAN);
        bytes_site(side, sites, "pages-made", span, Element::U8)?;
        let length = (SIDE * SIDE * 16) as usize;
        let before = made(sites, "before", side.zeroed_buffer(length))?;
        let after = made(sites, "after", side.zeroed_buffer(length))?;
        let work = [
            kernel_read(kernel, positions, texture, before),
            second(solid, texture, 0),
            kernel_read(kernel, positions, texture, after),
        ];
        let outcome = made(sites, "render", side.render(&work))?;
        program(sites, "drawn", &outcome, &work);
        bytes_site(
            side,
            sites,
            "texels-made",
            (before, 0, length),
            Element::F32,
        )?;
        bytes_site(
            side,
            sites,
            "texels-drawn",
            (after, 0, length),
            Element::F32,
        )?;
        bytes_site(side, sites, "pages-drawn", span, Element::U8)
    }

    fn managed_handle(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let handles = library(side, sites, HANDLES)?;
        let out = colors(COLOR.0);
        let spec = RenderPipelineSpec::new(HANDLE_VERTEX, HANDLE_FRAGMENT, &out);
        let pipeline = made(sites, "pipeline", side.render_pipeline(handles, &spec))?;
        let sampler = made(sites, "sampler", side.sampler(&sampler()))?;
        let step = made(sites, "step", side.buffer(&step()))?;
        let buffer = made(sites, "managed", side.managed_buffer(MANAGED))?;
        let source = made(sites, "texture", side.texture(&over_managed(buffer)))?;
        let slots = [
            ArgumentSlot::Texture(source),
            ArgumentSlot::Texture(source),
            ArgumentSlot::Sampler(sampler),
        ];
        let arguments = made(sites, "argument-buffer", side.argument_buffer(&slots))?;
        for (round, name) in ["first", "second"].into_iter().enumerate() {
            let bytes = side.buffer(&managed_bytes(round));
            let from = made(sites, &format!("{name}-bytes"), bytes)?;
            let target = side.texture(&texture(COLOR.0, RENDERED));
            let target = made(sites, &format!("{name}-target"), target)?;
            let mut results = Results::default();
            let into = results.buffer(side, sites, name.to_owned(), COLOR.1)?;
            let steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::UseResource {
                    resource: StepResource::Texture(source),
                    usage: ResourceUsage::READ,
                },
                RenderStep::vertex_buffer(step, 0),
                RenderStep::fragment_buffer(arguments, 0),
                RenderStep::triangle(),
            ];
            let color = PassColor::cleared(target, [0.0; 4]);
            let copy = [RenderWork::CopyBuffer {
                from,
                from_offset: 0,
                into: buffer,
                into_offset: 0,
                length: MANAGED as u64,
            }];
            let outcome = made(sites, &format!("{name}-copy"), side.render(&copy))?;
            program(sites, &format!("{name}-copy-program"), &outcome, &copy);
            let work = [
                RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps)),
                copied(target, 0, COLOR.1, into),
            ];
            results.run(side, sites, name, &work)?;
        }
        Ok(())
    }

    fn managed_in_turn(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let targets = library(side, sites, TARGETS)?;
        let solid = solids(side, sites, targets, &[COLOR])?[0];
        let out = colors(COLOR.0);
        let sample = side.render_pipeline(targets, &RenderPipelineSpec::new(RECT, SAMPLE, &out));
        let sample = made(sites, "pipeline:sample", sample)?;
        let (kernel, positions) = kernel(side, sites)?;
        let buffer = made(sites, "managed", side.managed_buffer(IN_TURN as usize))?;
        let written = made(sites, "texture", side.texture(&in_turn(buffer)))?;
        let other = made(sites, "other", side.texture(&in_turn(buffer)))?;
        // What the kernel reads: texels of a texture of its own memory.
        let source = side.texture(&texture(COLOR.0, TextureUsage::SHADER_READ));
        let source = made(sites, "source", source)?;
        let [bytes, part] = in_turn_bytes();
        let bytes = made(sites, "bytes", side.buffer(&bytes))?;
        let part = made(sites, "part-bytes", side.buffer(&part))?;
        let texels = made(sites, "texels", side.buffer(&texels()))?;
        let write = |from, columns, texture| RenderWork::WriteTexture {
            from,
            offset: 0,
            row_pitch: SIDE * COLOR.1,
            size: [columns, SIDE],
            texture,
        };
        let load = [write(texels, SIDE, source)];
        let outcome = made(sites, "load", side.render(&load))?;
        program(sites, "loaded", &outcome, &load);
        for (writer, writes, splits) in TURNS {
            let order = match splits {
                [true, _] => "part-apart",
                [_, true] => "reads-apart",
                _ => "together",
            };
            let name = format!("{order}/{writer}-then-{writes}");
            let mut results = Results::default();
            let target = side.texture(&texture(COLOR.0, RENDERED));
            let target = made(sites, &format!("{name}/target"), target)?;
            let into = results.buffer(side, sites, format!("{name}/other"), COLOR.1)?;
            let sampled = results.buffer(side, sites, format!("{name}/sampled"), COLOR.1)?;
            let copy = side.zeroed_buffer(IN_TURN as usize);
            let copy = made(sites, &format!("{name}/buffer-copy"), copy)?;
            let whole = |from, into| RenderWork::CopyBuffer {
                from,
                from_offset: 0,
                into,
                into_offset: 0,
                length: u64::from(IN_TURN),
            };
            let mut work = vec![match writer {
                "copy" => whole(bytes, buffer),
                _ => kernel_read(kernel, positions, source, buffer),
            }];
            let mut apart = 0;
            let mut commit = |side: &mut dyn Side, sites: &mut Sites, work: &mut Vec<_>| {
                apart += 1;
                let at = format!("{name}/before-{apart}");
                let outcome = made(sites, &format!("{at}-render"), side.render(work))?;
                program(sites, &at, &outcome, work);
                work.clear();
                Ok(())
            };
            if splits[0] {
                commit(side, sites, &mut work)?;
            }
            work.push(match writes {
                "copy" => write(part, SIDE / 2, written),
                _ => second(solid, written, 0),
            });
            if splits[1] {
                commit(side, sites, &mut work)?;
            }
            work.extend([
                copied(other, 0, COLOR.1, into),
                drawn_from((sample, false), written, target),
                copied(target, 0, COLOR.1, sampled),
                whole(buffer, copy),
            ]);
            results.run(side, sites, &format!("{name}/reads"), &work)?;
            let range = (copy, 0, IN_TURN as usize);
            bytes_site(side, sites, &format!("{name}/buffer"), range, Element::U8)?;
        }
        Ok(())
    }

    fn wide_samples(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        for (name, format, sample) in WIDE {
            let spec = wide_samples(format, sample);
            let texture = made(sites, &format!("{name}-texture"), side.target(&spec))?;
            let bytes = wide_bytes(sample);
            let from = made(sites, &format!("{name}-bytes"), side.buffer(&bytes))?;
            let pages = made(
                sites,
                &format!("{name}-pages"),
                side.host_buffer(&WIDE_PAGES),
            )?;
            let into = side.host_buffer(&WIDE_PAGES);
            let into = made(sites, &format!("{name}-pages-into"), into)?;
            let size = [WIDE_ROW / (sample * SAMPLES), WIDE_ROWS];
            let work = [
                RenderWork::CopyBuffer {
                    from,
                    from_offset: 0,
                    into: pages,
                    into_offset: WIDE_AT,
                    length: bytes.len() as u64,
                },
                RenderWork::WriteTexture {
                    from: pages,
                    offset: WIDE_AT,
                    row_pitch: WIDE_PITCH,
                    size,
                    texture,
                },
                RenderWork::ReadTexture {
                    texture,
                    into,
                    offset: WIDE_AT,
                    row_pitch: WIDE_PITCH,
                    size,
                    plane: Plane::Whole,
                    at: ReadAt::new(0, 0),
                },
            ];
            let outcome = made(sites, &format!("{name}-render"), side.render(&work))?;
            program(sites, &format!("{name}-program"), &outcome, &work);
            let range = (into, WIDE_AT, bytes.len());
            bytes_site(side, sites, &format!("{name}-out"), range, Element::U8)?;
        }
        Ok(())
    }

    fn cube_array(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let cubes = library(side, sites, CUBES)?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(cubes, CUBES))?;
        let faces: Vec<Vec<u8>> = (0..6 * CUBE_COUNT).map(face_bytes).collect();
        let uploads: Vec<Upload<'_>> = (faces.iter().enumerate())
            .map(|(slice, bytes)| Upload {
                slice: slice as u32,
                ..Upload::level_0([FACE; 2], FACE * 8, FACE, bytes)
            })
            .collect();
        let array = made(
            sites,
            "cube-array",
            side.texture(&cube_array().loaded(&uploads)),
        )?;
        let cube = made(sites, "cube", side.texture_view(array, &SECOND_CUBE))?;
        let input = made(sites, "directions", side.buffer(&directions()))?;
        // Four floats a face.
        let length = 6 * 16;
        let out = made(sites, "out", side.zeroed_buffer(length))?;
        let work = [RenderWork::Dispatch(Dispatch {
            pipeline,
            buffers: vec![(input, 0), (out, 0)],
            textures: vec![cube, array],
            grid: [6, 1, 1],
            threads: [6, 1, 1],
        })];
        let outcome = call(sites, "sample", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        program(sites, "sampled", &outcome, &work);
        bytes_site(side, sites, "faces", (out, 0, length), Element::F32)
    }
}

impl Case for TextureUses {
    fn name(&self) -> &'static str {
        match self.0 {
            Row::Swizzled => "texture-uses-swizzled",
            Row::MemorylessViews => "texture-uses-memoryless-views",
            Row::MemorylessDraw => "texture-uses-memoryless-draw",
            Row::MemorylessDispatch => "texture-uses-memoryless-dispatch",
            Row::CopyBetweenDraws => "texture-uses-copy-between-draws",
            Row::HostPages => "texture-uses-host-pages",
            Row::ManagedHandle => "texture-uses-managed-handle",
            Row::ManagedInTurn => "texture-uses-managed-in-turn",
            Row::WideSamples => "texture-uses-wide-samples",
            Row::CubeArray => "texture-uses-cube-array",
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The cubes' fixture samples with a gradient, whose footprint is each device's own; every
        // value compares exactly, as each magnifies.
        match self.0 {
            // What a sampler in an argument buffer announces.
            Row::ManagedHandle => (HANDLE_NOTICES.iter())
                .map(|kind| crate::replay::notice_allowance(kind.code()))
                .collect(),
            Row::Swizzled => swizzle_allowances(),
            // The copy into a 16-bit depth is a draw of its codes.
            Row::WideSamples => vec![crate::replay::notice_allowance(
                Degradation::RoundedSampleDepthCopy.code(),
            )],
            Row::CubeArray => vec![crate::replay::notice_allowance(
                Degradation::CubeGradientFootprint.code(),
            )],
            _ => Vec::new(),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let each = (self.fixtures().into_iter())
            .map(|(fixture, functions)| shader_refs(fixture, &functions))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(each.concat())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (fixture, _) in self.fixtures() {
            inputs.extend(fixture_inputs(fixture, fixture)?);
        }
        let (solid, target) = (Handle(0), Handle(1));
        let mut passes = Vec::new();
        let target_words = texture(COLOR.0, RENDERED).words();
        match self.0 {
            Row::Swizzled => {
                inputs.push(Input::bytes("texels", &texels()));
                inputs.push(Input::bytes("target", &target_words));
                for (pair, own, over) in PAIRS {
                    let words = swizzled(own).words();
                    inputs.push(Input::bytes(format!("{pair}/texture"), &words));
                    for (name, request) in views(over) {
                        let words = request.words();
                        inputs.push(Input::bytes(format!("{pair}/{name}"), &words));
                    }
                }
                inputs.push(Input::bytes("positions", &positions()));
            }
            Row::MemorylessViews | Row::MemorylessDraw | Row::MemorylessDispatch => {
                inputs.push(Input::bytes("memoryless", &memoryless().words()));
                if self.0 == Row::MemorylessViews {
                    let calls = VIEW_CALLS.map(ViewCall::selector).join("\n");
                    inputs.push(Input::bytes("calls", calls.as_bytes()));
                }
                inputs.push(Input::bytes("target", &target_words));
                inputs.push(Input::bytes("positions", &positions()));
            }
            Row::CopyBetweenDraws => {
                inputs.push(Input::bytes("stencil", &sampled_stencil().words()));
                inputs.push(Input::bytes("target", &target_words));
                let bytes = counting((SIDE * SAMPLES * SIDE) as usize);
                inputs.push(Input::bytes("stencil-bytes", &bytes));
                passes = vec![first(solid, target, 0), second(solid, target, 0)];
            }
            Row::HostPages => {
                inputs.push(Input::bytes("pages", &PAGES.words()));
                inputs.push(Input::bytes("bytes", &page_bytes()));
                inputs.push(Input::bytes("texture", &over_pages(Handle(0)).words()));
                inputs.push(Input::bytes("positions", &positions()));
                passes = vec![second(solid, target, 0)];
            }
            Row::ManagedHandle => {
                inputs.push(Input::bytes("texture", &over_managed(Handle(0)).words()));
                inputs.push(Input::bytes("target", &target_words));
                for round in 0..2 {
                    let bytes = managed_bytes(round);
                    inputs.push(Input::bytes(format!("managed-bytes:{round}"), &bytes));
                }
                inputs.push(Input::bytes("step", &step()));
                inputs.push(Input::bytes("sampler", &sampler().words()));
            }
            Row::ManagedInTurn => {
                inputs.push(Input::bytes("texture", &in_turn(Handle(0)).words()));
                inputs.push(Input::bytes("target", &target_words));
                let [bytes, part] = in_turn_bytes();
                inputs.push(Input::bytes("managed-bytes", &bytes));
                inputs.push(Input::bytes("part-bytes", &part));
                inputs.push(Input::bytes("texels", &texels()));
                inputs.push(Input::bytes("positions", &positions()));
                let turns: Vec<_> = (TURNS.iter())
                    .map(|(writer, writes, splits)| format!("{writer} {writes} {splits:?}"))
                    .collect();
                inputs.push(Input::bytes("turns", turns.join("\n").as_bytes()));
                passes = vec![
                    second(solid, target, 0),
                    drawn_from((solid, false), Handle(2), target),
                ];
            }
            Row::WideSamples => {
                inputs.push(Input::bytes("pages", &WIDE_PAGES.words()));
                for (name, format, sample) in WIDE {
                    let words = wide_samples(format, sample).words();
                    inputs.push(Input::bytes(format!("{name}-texture"), &words));
                    inputs.push(Input::bytes(format!("{name}-bytes"), &wide_bytes(sample)));
                }
                let layout = [WIDE_AT as u32, WIDE_PITCH].map(u32::to_le_bytes).concat();
                inputs.push(Input::bytes("layout", &layout));
            }
            Row::CubeArray => {
                inputs.push(Input::bytes("cube-array", &cube_array().words()));
                inputs.push(Input::bytes("cube", &SECOND_CUBE.words()));
                inputs.push(Input::bytes("directions", &directions()));
                let faces: Vec<u8> = (0..6 * CUBE_COUNT).flat_map(face_bytes).collect();
                inputs.push(Input::bytes("faces", &faces));
            }
        }
        for (at, work) in passes.iter().enumerate() {
            if let RenderWork::Pass(pass) = work {
                inputs.push(Input::bytes(format!("pass:{at}"), &pass.words()));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match self.0 {
            Row::Swizzled => self.swizzled(side, sites),
            Row::MemorylessViews => self.memoryless_views(side, sites),
            Row::MemorylessDraw | Row::MemorylessDispatch => self.memoryless_use(side, sites),
            Row::CopyBetweenDraws => self.copy_between_draws(side, sites),
            Row::HostPages => self.host_pages(side, sites),
            Row::ManagedHandle => self.managed_handle(side, sites),
            Row::ManagedInTurn => self.managed_in_turn(side, sites),
            Row::WideSamples => self.wide_samples(side, sites),
            Row::CubeArray => self.cube_array(side, sites),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The composition is Apple's documented one: `[R, G, A, B]` over `[R, 1, 1, G]` is
    /// `[R, 1, G, 1]`. Every allowance names one element that Metal's recording answers otherwise.
    #[test]
    fn a_view_s_swizzle_composes_as_apple_documents_it() {
        use TextureSwizzle::{Green, One, Red};
        let (_, own, over) = PAIRS[2];
        assert_eq!(composed(own, over), channels([Red, One, Green, One]));
        for texel in 0..ONE_HOTS {
            let [red, green, blue, alpha] = read_through(TextureSwizzleChannels::DEFAULT, texel);
            assert_eq!(
                [blue, green, red, alpha],
                [0, 1, 2, 3].map(|at| at == texel)
            );
        }
        let mut paths: Vec<_> = (swizzle_allowances().into_iter().map(|each| each.path)).collect();
        let count = paths.len();
        paths.sort();
        paths.dedup();
        assert_eq!(paths.len(), count);
        assert!(count > 0);
    }

    /// Each face of the cube array holds its own red, (slice + 1) / 16, exactly.
    #[test]
    fn each_face_holds_its_own_sixteenths() {
        for (slice, bits) in [(0, 0x2c00u16), (2, 0x3200), (7, 0x3800), (11, 0x3a00)] {
            assert_eq!(face_bytes(slice)[..2], bits.to_le_bytes(), "slice {slice}");
        }
    }
}
