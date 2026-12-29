//! Textures of forms Metal makes that metal2vulkan-runtime builds in part: which of them it reads,
//! writes, copies and views as Metal does, a form a row, many rows to a case.
//!
//! | case | what it holds |
//! |---|---|
//! | [`READ`] | a kernel's `read()` of every texel of a 4:2:2 texture swizzled and of each usage beside a read, of a two-plane `RGB10A8_2P_XR10` texture through a swizzled view and through an sRGB one and of one over a buffer, and of a `420f` surface's texture swizzled and through a view; and what `getBytes:` gives of the surface's |
//! | [`BLOCKS`] | a kernel's `read()` of a block's texels through a BC4, BC5 and BC6H texture, signed and unsigned, and through the view of each in the other form |
//! | [`WRITTEN`] | a kernel's `write()` through a texture of an argument buffer, declared to the encoder, of each format a device may write only through another format's view |
//! | [`COPIED`] | blits: between a 1D and a 2D texture, of a compressed block a small level ends inside, the mip levels of a view in another format and of the extended-range formats, the samples of a multisample texture as bytes, and 1D and multisample textures viewed as arrays |
//! | [`LEVELS`] | the mip levels of a `BGRA10_XR_sRGB` texture; of a `BGR10_XR_sRGB` one of render-target usage alone and through a swizzled view; and of an `RGBA8Unorm` one through a swizzled `RGBA8Unorm_sRGB` view, which a blit of the image would average as codes |
//! | [`PLANE_LEVELS`] | the call for the mip levels of an `RGB10A8_2P_XR10` texture, which holds nothing: how the command buffer ends |
//!
//! Each row makes what it needs itself, and a call that does not answer is recorded at its row,
//! with the rest of the case after it: a form the runtime refuses is one row's difference.
//!
//! Nothing here can fault a GPU: every region lies inside its texture and its buffer, every
//! dispatch has a thread a texel, and nothing loops.

use crate::allowance::Allowance;
use crate::case::{
    made, probe, Abort, ArgumentSlot, Bindings, Case, Handle, Input, MetalSource, PlaneTexture,
    Side,
};
use crate::cases::compressed_moves::fingerprint;
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching, PassResource, USAGE_WRITE};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{PassColor, RenderPass, RenderWork};
use crate::texture::{Over, TextureRequest, Upload};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use crate::work::{Plane, Rect, Resource, Step, Storage, TextureKind, TextureSpec, Work};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureUsage};

/// The cases' names.
pub const READ: &str = "texture-forms-read";
pub const BLOCKS: &str = "texture-forms-read-blocks";
pub const WRITTEN: &str = "texture-forms-written-by-handle";
pub const COPIED: &str = "texture-forms-copied";
pub const LEVELS: &str = "texture-levels-of-encoded-values";
pub const PLANE_LEVELS: &str = "texture-levels-of-two-planes";

/// The kernel that reads a texel a thread, at positions a buffer gives.
const READER: Fixture = Fixture {
    name: "fpv_swizzled_reads",
    entry: "fpv_swz_read",
};

/// The kernel that writes a buffer's `float4` a thread through an argument buffer's texture.
const WRITER: Fixture = Fixture {
    name: "hsw_storage_writes",
    entry: "hsw_held",
};

/// The extent of every texture [`READ`] and [`WRITTEN`] make.
const W: u32 = 4;
const H: u32 = 2;
const TEXELS: usize = (W * H) as usize;

/// The bytes between two rows of a surface's planes and of a texture over a buffer.
const ROW: u32 = 256;

/// The byte a read-back holds before the call that fills it.
const BLANK: u8 = 0xab;

/// Red from blue, green one, blue from red and alpha from green.
const MIXED: TextureSwizzleChannels = TextureSwizzleChannels {
    red: TextureSwizzle::Blue,
    green: TextureSwizzle::One,
    blue: TextureSwizzle::Red,
    alpha: TextureSwizzle::Green,
};

const PLAIN: TextureSwizzleChannels = TextureSwizzleChannels::DEFAULT;

/// `length` bytes that count up with a period no power of two divides.
fn counting(length: usize) -> Vec<u8> {
    (0..length).map(|at| ((at * 37 + 5) % 251) as u8).collect()
}

/// Where a texture of [`READ`] has its texels from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum From {
    /// `replaceRegion:` of two bytes a texel.
    Host,
    /// A render pass that clears it to [`CLEAR`].
    Clear,
    /// The buffer's bytes it lies over.
    Buffer,
    /// The two planes of the `420f` surface it lies over.
    Surface,
    /// `replaceRegion:` of the one block it holds.
    Block(&'static [u8]),
}

/// The colour a texture of [`From::Clear`] is cleared to.
const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 0.5];

/// A texture of [`READ`], and the view of it that is read where there is one.
struct Read {
    at: &'static str,
    from: From,
    format: PixelFormat,
    usage: TextureUsage,
    swizzle: TextureSwizzleChannels,
    view: Option<(PixelFormat, TextureSwizzleChannels)>,
}

const fn read(at: &'static str, from: From, format: PixelFormat, usage: TextureUsage) -> Read {
    Read {
        at,
        from,
        format,
        usage,
        swizzle: PLAIN,
        view: None,
    }
}

impl Read {
    const fn swizzled(mut self) -> Self {
        self.swizzle = MIXED;
        self
    }

    const fn viewed(mut self, format: PixelFormat, swizzle: TextureSwizzleChannels) -> Self {
        self.view = Some((format, swizzle));
        self
    }
}

const READS: TextureUsage = TextureUsage::SHADER_READ;
const TARGET: TextureUsage = READS.union(TextureUsage::RENDER_TARGET);
const TWO_PLANES: PixelFormat = PixelFormat::RGB10A82PXR10;
const YCBCR: PixelFormat = PixelFormat::YCBCR84202P;

/// The rows of [`READ`].
const ROWS: [Read; 11] = [
    read("gbgr422-swizzled", From::Host, PixelFormat::GBGR422, READS).swizzled(),
    read("bgrg422-swizzled", From::Host, PixelFormat::BGRG422, READS).swizzled(),
    read(
        "gbgr422-may-be-written",
        From::Host,
        PixelFormat::GBGR422,
        READS.union(TextureUsage::SHADER_WRITE),
    ),
    read(
        "gbgr422-may-be-rendered",
        From::Host,
        PixelFormat::GBGR422,
        TARGET,
    ),
    read(
        "gbgr422-of-unknown-usage",
        From::Host,
        PixelFormat::GBGR422,
        TextureUsage::UNKNOWN,
    ),
    read("two-planes-view-swizzled", From::Clear, TWO_PLANES, TARGET).viewed(TWO_PLANES, MIXED),
    read(
        "two-planes-view-srgb",
        From::Clear,
        TWO_PLANES,
        TARGET.union(TextureUsage::PIXEL_FORMAT_VIEW),
    )
    .viewed(PixelFormat::RGB10A82PXR10SRGB, PLAIN),
    read("two-planes-over-a-buffer", From::Buffer, TWO_PLANES, READS),
    read("ycbcr-swizzled", From::Surface, YCBCR, READS).swizzled(),
    read("ycbcr-view", From::Surface, YCBCR, READS).viewed(YCBCR, PLAIN),
    read("ycbcr-view-srgb", From::Surface, YCBCR, READS)
        .viewed(PixelFormat::YCBCR84202PSRGB, PLAIN),
];

/// A block of one channel whose texels are its two ends by turns: 129 and 64 as codes, -127 and 64
/// as signed ones.
const ONE_CHANNEL: [u8; 8] = [0x81, 0x40, 0x08, 0x82, 0x20, 0x08, 0x82, 0x20];

/// Two such blocks, the second channel's ends 32 and 192, or 32 and -64.
const TWO_CHANNELS: [u8; 16] = [
    0x81, 0x40, 0x08, 0x82, 0x20, 0x08, 0x82, 0x20, 0x20, 0xc0, 0x08, 0x82, 0x20, 0x08, 0x82, 0x20,
];

/// A block of half floats of one region and two ends of 10 bits a channel, whose texels are the two
/// ends by turns. The top bit of three of the ends is set: as signed ends they are negative.
const HALVES: [u8; 16] = half_block([[0x100, 0x200, 0x3c0], [0x001, 0x17f, 0x2aa]]);

/// The BC6H block of mode 11 with these two ends, its indices 0 and 15 by turns.
const fn half_block(ends: [[u128; 3]; 2]) -> [u8; 16] {
    let (mut block, mut at) = (0b00011, 5);
    while at < 65 {
        let field = (at - 5) / 10;
        block |= ends[field / 3][field % 3] << at;
        at += 10;
    }
    // The first texel's index has three bits, the others' four.
    let mut texel = 1;
    while texel < 16 {
        block |= 15 << (64 + 4 * texel);
        texel += 2;
    }
    block.to_le_bytes()
}

const VIEWABLE: TextureUsage = READS.union(TextureUsage::PIXEL_FORMAT_VIEW);

/// A row of [`BLOCKS`].
const fn block(at: &'static str, format: PixelFormat, block: &'static [u8]) -> Read {
    read(at, From::Block(block), format, VIEWABLE)
}

/// The rows of [`BLOCKS`]: a texture of each format, and the view of it in the other form.
const BLOCK_ROWS: [Read; 12] = [
    block("bc4-unorm", PixelFormat::BC4RUnorm, &ONE_CHANNEL),
    block("bc4-unorm-as-snorm", PixelFormat::BC4RUnorm, &ONE_CHANNEL)
        .viewed(PixelFormat::BC4RSnorm, PLAIN),
    block("bc4-snorm", PixelFormat::BC4RSnorm, &ONE_CHANNEL),
    block("bc4-snorm-as-unorm", PixelFormat::BC4RSnorm, &ONE_CHANNEL)
        .viewed(PixelFormat::BC4RUnorm, PLAIN),
    block("bc5-unorm", PixelFormat::BC5RGUnorm, &TWO_CHANNELS),
    block("bc5-unorm-as-snorm", PixelFormat::BC5RGUnorm, &TWO_CHANNELS)
        .viewed(PixelFormat::BC5RGSnorm, PLAIN),
    block("bc5-snorm", PixelFormat::BC5RGSnorm, &TWO_CHANNELS),
    block("bc5-snorm-as-unorm", PixelFormat::BC5RGSnorm, &TWO_CHANNELS)
        .viewed(PixelFormat::BC5RGUnorm, PLAIN),
    block("bc6h-ufloat", PixelFormat::BC6HRGBUfloat, &HALVES),
    block("bc6h-ufloat-as-float", PixelFormat::BC6HRGBUfloat, &HALVES)
        .viewed(PixelFormat::BC6HRGBFloat, PLAIN),
    block("bc6h-float", PixelFormat::BC6HRGBFloat, &HALVES),
    block("bc6h-float-as-ufloat", PixelFormat::BC6HRGBFloat, &HALVES)
        .viewed(PixelFormat::BC6HRGBUfloat, PLAIN),
];

/// The texels a read-back holds: of a normalized block, whose two ends a device's decode may give a
/// little off Metal's (`PrecisionNote::CompressedTexelDecode`), each channel to the nearest 64th,
/// which tells the two forms' values apart; of any other texture its bytes.
fn compared(format: PixelFormat, mut texels: Vec<u8>) -> Vec<u8> {
    use PixelFormat as P;
    if matches!(
        format,
        P::BC4RUnorm | P::BC4RSnorm | P::BC5RGUnorm | P::BC5RGSnorm
    ) {
        for channel in texels.as_chunks_mut::<4>().0 {
            let value = f32::from_le_bytes(*channel);
            *channel = ((value * 64.0).round() / 64.0).to_le_bytes();
        }
    }
    texels
}

/// The bytes of the `420f` surface: [`H`] rows of luma, then one of chroma pairs.
fn surface_bytes() -> Vec<u8> {
    let mut bytes = counting((ROW * (H + 1)) as usize);
    for byte in &mut bytes {
        *byte = 16 + *byte % 200;
    }
    bytes
}

/// The surface's texture.
const fn planes(format: PixelFormat) -> PlaneTexture {
    PlaneTexture {
        ostype: Some(*b"420f"),
        format: format.as_raw(),
        size: [W, H],
        plane: 0,
        planes: [(0, ROW as u64), ((ROW * H) as u64, ROW as u64)],
        conversion: Some((YCbCrRange::Full, YCbCrMatrix::Bt601)),
    }
}

/// Each texel's position, as the reading kernel takes them.
fn positions() -> Vec<u8> {
    let texel = |at: u32| [at % W, at / W];
    (0..W * H)
        .flat_map(texel)
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The texture of `row`, its texels in it.
fn textured(side: &mut dyn Side, sites: &mut Sites, row: &Read) -> Option<Handle> {
    let at = |call: &str| format!("{}/{call}", row.at);
    let none = |_: &Handle| Value::Absent;
    let bytes = counting(2 * TEXELS);
    let whole = [match row.from {
        From::Block(block) => Upload::level_0([W, H], block.len() as u32, 1, block),
        _ => Upload::level_0([W, H], 2 * W, H, &bytes),
    }];
    let mut request = TextureRequest::read_2d(row.format.as_raw(), W, H);
    request.usage = row.usage;
    request.swizzle = row.swizzle;
    match row.from {
        From::Host | From::Block(_) => request.uploads = &whole,
        From::Clear => request.private = true,
        From::Buffer => {
            let bytes = counting((ROW * H) as usize);
            let buffer = probe(sites, &at("buffer"), side.buffer(&bytes), none)?;
            request.over = Some(Over::Buffer {
                buffer,
                offset: 0,
                bytes_per_row: ROW.into(),
            });
        }
        From::Surface => {
            let surface = probe(sites, &at("surface"), side.buffer(&surface_bytes()), none)?;
            let made = side.texture_over_planes(surface, &planes(row.format), READS, row.swizzle);
            return probe(sites, &at("texture"), made, none);
        }
    }
    let texture = probe(sites, &at("texture"), side.texture(&request), none)?;
    if row.from == From::Clear {
        let pass = RenderPass::clearing(vec![PassColor::cleared(texture, CLEAR)]);
        let done = side.render(&[RenderWork::Pass(pass)]);
        probe(sites, &at("clear"), done, |_| Value::Absent)?;
    }
    Some(texture)
}

/// Runs `pipeline`, a thread a texel, and records how the command buffer ended at `at`.
fn dispatched(
    side: &mut dyn Side,
    sites: &mut Sites,
    at: &str,
    pipeline: Handle,
    bound: (&Bindings<'_>, [u32; 3]),
) -> Option<()> {
    let (bindings, grid) = bound;
    let sent = side.dispatch_threads(pipeline, bindings, &[], grid, [W, 1, 1]);
    let sent = probe(sites, &format!("{at}/dispatch"), sent, |_| Value::Absent)?;
    let ended = side.wait(sent);
    probe(sites, &format!("{at}/status"), ended, Clone::clone).map(|_| ())
}

/// Reads every texel of `row`'s texture, or of the view of it.
fn read_row(
    side: &mut dyn Side,
    sites: &mut Sites,
    row: &Read,
    (pipeline, positions): (Handle, Handle),
) -> Option<()> {
    let at = |call: &str| format!("{}/{call}", row.at);
    let none = |_: &Handle| Value::Absent;
    let mut texture = textured(side, sites, row)?;
    if let Some((format, swizzle)) = row.view {
        let mut view = TextureRequest::read_2d(format.as_raw(), W, H).viewing(texture);
        view.swizzle = swizzle;
        texture = probe(sites, &at("view"), side.texture(&view), none)?;
    }
    let blank = vec![BLANK; 16 * TEXELS];
    let out = probe(sites, &at("out"), side.buffer(&blank), none)?;
    let (textures, buffers) = ([texture], [out, positions]);
    let bindings = Bindings::new(&textures, &buffers);
    let grid = [TEXELS as u32, 1, 1];
    dispatched(side, sites, row.at, pipeline, (&bindings, grid))?;
    let bytes = side.read_buffer(out, 0, 16 * TEXELS);
    let bytes = probe(sites, &at("read-back"), bytes, |_| Value::Absent)?;
    let layout = ByteLayout::rows(TEXELS as u32, Element::F32, 4, 16, Gaps::Ignored);
    let read = compared(row.view.map_or(row.format, |view| view.0), bytes);
    sites.push(Node::leaf(at("texels"), Observed::bytes(read, layout)));
    Some(())
}

/// What `getBytes:` gives of the surface's texture, its rows twice as far apart as its texels are
/// wide.
fn surface_get_bytes(side: &mut dyn Side, sites: &mut Sites) -> Option<()> {
    let row = read("ycbcr-get-bytes", From::Surface, YCBCR, READS);
    let texture = textured(side, sites, &row)?;
    let before = vec![BLANK; (4 * W * H) as usize];
    let got = side.read_texture_over(texture, [W, H], 4 * W, &before);
    let bytes = probe(sites, "ycbcr-get-bytes/call", got, |_| Value::Absent)?;
    let layout = ByteLayout::rows(H, Element::U8, 4 * W, 4 * W, Gaps::Compared);
    sites.push(Node::leaf(
        "ycbcr-get-bytes/bytes",
        Observed::bytes(bytes, layout),
    ));
    Some(())
}

/// The formats [`WRITTEN`] writes, each with its texel's bytes and the lanes a read-back compares.
const HANDLED: [(&str, PixelFormat, u32); 8] = [
    ("rgba8unorm-srgb", PixelFormat::RGBA8UnormSRGB, 4),
    ("bgra8unorm-srgb", PixelFormat::BGRA8UnormSRGB, 4),
    ("r8unorm-srgb", PixelFormat::R8UnormSRGB, 1),
    ("bgra8unorm", PixelFormat::BGRA8Unorm, 4),
    ("a8unorm", PixelFormat::A8Unorm, 1),
    ("bgr10a2unorm", PixelFormat::BGR10A2Unorm, 4),
    ("bgr10-xr", PixelFormat::BGR10XR, 4),
    ("bgra10-xr", PixelFormat::BGRA10XR, 8),
];

/// The values written, a `float4` a thread: 0 and 1 alone, each in its own order across the
/// channels, which every format here holds exactly.
fn values() -> Vec<u8> {
    let bits: [u32; TEXELS] = [
        0b0001, 0b0010, 0b0100, 0b1000, 0b1110, 0b1101, 0b1011, 0b0111,
    ];
    (bits.iter())
        .flat_map(|bits| (0..4).map(move |lane| (bits >> lane & 1) as f32))
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// A write of every texel of a texture of `format` through an argument buffer, and its bytes.
fn write_row(
    side: &mut dyn Side,
    sites: &mut Sites,
    (at, format, texel): (&str, PixelFormat, u32),
    (pipeline, values, width): (Handle, Handle, Handle),
) -> Option<()> {
    let none = |_: &Handle| Value::Absent;
    let mut request = TextureRequest::read_2d(format.as_raw(), W, H);
    request.usage = READS.union(TextureUsage::SHADER_WRITE);
    let filled = vec![0x55; (texel * W * H) as usize];
    let whole = [Upload::level_0([W, H], texel * W, H, &filled)];
    request.uploads = &whole;
    let made = side.texture(&request);
    let texture = probe(sites, &format!("{at}/texture"), made, none)?;
    let held = side.argument_buffer(&[ArgumentSlot::Texture(texture)]);
    let held = probe(sites, &format!("{at}/argument-buffer"), held, none)?;
    let mut steps = vec![ComputeStep::Pipeline(pipeline)];
    steps.extend((0..).zip([values, width, held]).map(|(index, buffer)| {
        let offset = 0;
        ComputeStep::Buffer {
            buffer,
            offset,
            index,
        }
    }));
    steps.push(ComputeStep::UseResource {
        resource: PassResource::Texture(texture),
        usage: USAGE_WRITE,
    });
    steps.push(ComputeStep::DispatchThreads {
        grid: [W, H, 1],
        threads: [W, 1, 1],
    });
    let ran = side.compute_pass(&ComputePass {
        dispatching: Dispatching::Serial,
        steps: &steps,
    });
    let ran = ran.and_then(|outcome| match outcome.first_refusal() {
        Some((_, refused)) => Err(refused.clone()),
        None => Ok(outcome.status),
    });
    probe(sites, &format!("{at}/dispatch"), ran, Clone::clone)?;
    let bytes = side.read_texture(texture, [W, H], texel * W);
    let bytes = probe(sites, &format!("{at}/read-back"), bytes, |_| Value::Absent)?;
    let layout = ByteLayout::rows(W * H, Element::U8, texel, texel, Gaps::Ignored);
    sites.push(Node::leaf(
        format!("{at}/texels"),
        Observed::bytes(bytes, layout),
    ));
    Some(())
}

/// Whole blits in and out, and the host's, of one program of [`COPIED`].
struct Blits {
    work: Work,
    /// The read-backs of the open command buffer: each one's buffer and length.
    taken: Vec<(usize, usize)>,
}

/// A place in a texture: its level, its slice and its origin.
#[derive(Clone, Copy, Default)]
struct At {
    level: u64,
    slice: u64,
    origin: [u64; 3],
}

/// Level `level` of slice `slice`, from its origin.
const fn level(level: u64, slice: u64) -> At {
    At {
        level,
        slice,
        origin: [0; 3],
    }
}

impl Blits {
    fn new() -> Self {
        Self {
            work: Work::new(),
            taken: Vec::new(),
        }
    }

    fn texture(&mut self, spec: TextureSpec) -> usize {
        self.work.add(Resource::Texture { spec })
    }

    /// Copies `bytes` into `size` texels of `texture` at `at`, `row` bytes to a row.
    fn put(&mut self, texture: usize, at: At, size: [u64; 3], row: u64, bytes: Vec<u8>) {
        let image = bytes.len() as u64 / size[2];
        let buffer = self.work.buffer(bytes);
        self.work.step(Step::CopyBufferToTexture {
            buffer,
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: image,
            size,
            texture,
            slice: at.slice,
            level: at.level,
            origin: at.origin,
            plane: Plane::Whole,
        });
    }

    /// Reads `size` texels of `texture` at `at` back, `rows` rows of `row` bytes to an image.
    fn take(&mut self, texture: usize, at: At, size: [u64; 3], [row, rows]: [u64; 2]) {
        let length = (row * rows * size[2]) as usize;
        let buffer = self.work.buffer(vec![BLANK; length]);
        self.work.step(Step::CopyTextureToBuffer {
            texture,
            slice: at.slice,
            level: at.level,
            origin: at.origin,
            size,
            buffer,
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: row * rows,
            plane: Plane::Whole,
        });
        self.taken.push((buffer, length));
    }

    fn copy(&mut self, (from, to): (usize, usize), [source, target]: [At; 2], size: [u64; 3]) {
        self.work.step(Step::CopyTextureToTexture {
            from,
            from_slice: source.slice,
            from_level: source.level,
            from_origin: source.origin,
            size,
            to,
            to_slice: target.slice,
            to_level: target.level,
            to_origin: target.origin,
        });
    }

    /// The command buffer's end, and the reads of what it read back.
    fn done(mut self) -> Work {
        self.work.step(Step::Commit);
        for (buffer, length) in self.taken {
            self.work.step(Step::ReadBuffer {
                buffer,
                offset: 0,
                length,
            });
        }
        self.work
    }
}

const RGBA8: u32 = PixelFormat::RGBA8Unorm.as_raw();
const DEPTH: u32 = PixelFormat::Depth32Float.as_raw();

/// Five texels of a row of a 1D texture into the second row of a 2D one.
fn line_to_plane() -> Work {
    let mut blits = Blits::new();
    let mut line = TextureSpec::texture_2d(RGBA8, 8, 1);
    line.kind = TextureKind::Type1D;
    let line = blits.texture(line);
    let plane = blits.texture(TextureSpec::texture_2d(RGBA8, 8, 2));
    let bytes = counting(96);
    blits.put(line, At::default(), [8, 1, 1], 32, bytes[..32].to_vec());
    blits.put(plane, At::default(), [8, 2, 1], 32, bytes[32..].to_vec());
    let mut at = [At::default(); 2];
    (at[0].origin, at[1].origin) = ([1, 0, 0], [2, 1, 0]);
    blits.copy((line, plane), at, [5, 1, 1]);
    blits.take(plane, At::default(), [8, 2, 1], [32, 2]);
    blits.done()
}

/// Five texels of the second row of a 2D texture into a 1D one.
fn plane_to_line() -> Work {
    let mut blits = Blits::new();
    let mut line = TextureSpec::texture_2d(RGBA8, 8, 1);
    line.kind = TextureKind::Type1D;
    let line = blits.texture(line);
    let plane = blits.texture(TextureSpec::texture_2d(RGBA8, 8, 2));
    let bytes = counting(96);
    blits.put(line, At::default(), [8, 1, 1], 32, bytes[..32].to_vec());
    blits.put(plane, At::default(), [8, 2, 1], 32, bytes[32..].to_vec());
    let mut at = [At::default(); 2];
    (at[0].origin, at[1].origin) = ([1, 1, 0], [2, 0, 0]);
    blits.copy((plane, line), at, [5, 1, 1]);
    blits.take(line, At::default(), [8, 1, 1], [32, 1]);
    blits.done()
}

/// The one block of a 4 by 2 level of a `BC1` texture into the last block of an 8 by 8 one.
fn block_past_the_edge() -> Work {
    const BC1: u32 = PixelFormat::BC1RGBA.as_raw();
    let mut blits = Blits::new();
    let from = blits.texture(TextureSpec::texture_2d(BC1, 8, 4).levels(2));
    let to = blits.texture(TextureSpec::texture_2d(BC1, 8, 8));
    let bytes = counting(40);
    blits.put(from, level(1, 0), [4, 2, 1], 8, bytes[..8].to_vec());
    blits.put(to, At::default(), [8, 8, 1], 16, bytes[8..].to_vec());
    let last = At {
        origin: [4, 4, 0],
        ..At::default()
    };
    blits.copy((from, to), [level(1, 0), last], [4, 4, 1]);
    blits.take(to, At::default(), [8, 8, 1], [16, 2]);
    blits.done()
}

/// Per face and channel of [`srgb_levels`], four `RGBA8Unorm_sRGB` codes whose mean, of the three
/// colors' linear values and of alpha's codes, is within 0.02 of a whole code: no answer rests on
/// how a device rounds.
const WHOLE_MEANS: [[[u8; 4]; 4]; 6] = [
    [
        [91, 246, 55, 229],
        [246, 117, 79, 58],
        [193, 229, 86, 123],
        [88, 24, 182, 42],
    ],
    [
        [108, 225, 24, 84],
        [245, 85, 130, 61],
        [196, 231, 248, 61],
        [228, 249, 69, 30],
    ],
    [
        [28, 76, 58, 94],
        [190, 220, 89, 122],
        [103, 69, 245, 119],
        [234, 155, 198, 21],
    ],
    [
        [217, 45, 108, 140],
        [69, 140, 184, 163],
        [127, 193, 39, 66],
        [141, 175, 216, 188],
    ],
    [
        [97, 67, 127, 28],
        [37, 23, 194, 119],
        [49, 112, 185, 61],
        [169, 129, 247, 83],
    ],
    [
        [205, 95, 56, 183],
        [54, 243, 190, 88],
        [218, 237, 79, 102],
        [68, 189, 248, 47],
    ],
];

/// The levels past the first of an `RGBA8Unorm` cube or 3D texture `spec` of three levels, 4 texels
/// a side, generated through a view of it as `RGBA8Unorm_sRGB`. Each block of texels under one of
/// level 1 is of one color of [`WHOLE_MEANS`]; a 3D texture's farther half has the nearer's colors
/// in another order.
fn srgb_levels(spec: TextureSpec, viewed: Viewed) -> Work {
    let mut bytes = Vec::new();
    for face in &WHOLE_MEANS[..spec.faces() as usize] {
        for z in 0..spec.depth as usize {
            for (y, x) in (0..4).flat_map(|y| (0..4).map(move |x| (y, x))) {
                let block = (x / 2 + y / 2 * 2 + z / 2) % 4;
                bytes.extend(face.map(|channel| channel[block]));
            }
        }
    }
    levels_from(spec, viewed, 4, bytes)
}

/// The levels past the first of a texture of an extended-range format, 4 by 4: each channel's codes such that the four texels
/// under every texel of both levels have a whole mean, so no answer rests on how a device rounds.
fn extended_levels(format: PixelFormat, usage: TextureUsage, viewed: Viewed) -> Work {
    let spec = TextureSpec::texture_2d(format.as_raw(), 4, 4).levels(3);
    let spec = spec.used(usage.as_raw());
    let codes = (0..4).flat_map(|y: usize| (0..4).map(move |x: usize| (x, y)));
    let codes = codes.map(|(x, y)| {
        let far = [-24, 24, 8, -8][x / 2 + y / 2 * 2] + [-40, 40, 13, -13][x % 2 + y % 2 * 2];
        [500, 560, 620, 700].map(|code: i64| (code + far) as u64)
    });
    match format {
        PixelFormat::BGR10XR | PixelFormat::BGR10XRSRGB => {
            let word = |[b, g, r, _]: [u64; 4]| (b | g << 10 | r << 20) as u32;
            let bytes = codes.flat_map(|codes| word(codes).to_le_bytes()).collect();
            levels_from(spec, viewed, 4, bytes)
        }
        _ => {
            let lane = |code: u64| ((code << 6) as u16).to_le_bytes();
            let bytes = codes.flatten().flat_map(lane).collect();
            levels_from(spec, viewed, 8, bytes)
        }
    }
}

/// The bits of `bytes` that `format` gives a channel: an extended-range texel's others hold
/// nothing a program may rely on.
fn channel_bits(at: &str, mut bytes: Vec<u8>) -> Vec<u8> {
    match at {
        "levels-of-bgr10-xr"
        | "levels-of-bgr10-xr-srgb"
        | "bgr10-xr-srgb-rendered-alone"
        | "bgr10-xr-srgb-swizzled" => {
            (bytes.as_chunks_mut::<4>().0.iter_mut()).for_each(|word| word[3] &= 0x3f)
        }
        "levels-of-bgra10-xr" | "bgra10-xr-srgb" | "bgra10-xr-srgb-swizzled" => {
            (bytes.as_chunks_mut::<2>().0.iter_mut()).for_each(|lane| lane[0] &= 0xc0)
        }
        _ => {}
    }
    bytes
}

/// The view a texture's levels are generated through: none, of a format, or of one through a
/// swizzle.
type Viewed = Option<(PixelFormat, Option<TextureSwizzleChannels>)>;

/// The levels past the first of a texture of `spec`, `texel` bytes a texel, generated through a view
/// of it in `viewed`, or in itself, level 0's slices the ones of `bytes`.
fn levels_from(spec: TextureSpec, viewed: Viewed, texel: u64, bytes: Vec<u8>) -> Work {
    let mut blits = Blits::new();
    let texture = blits.texture(spec);
    let size =
        |level: u64| [spec.width, spec.height, spec.depth].map(|side| (side >> level).max(1));
    let [width, height, depth] = size(0);
    let face = (width * height * depth * texel) as usize;
    for (slice, bytes) in (0..spec.faces()).zip(bytes.chunks_exact(face)) {
        let bytes = bytes.to_vec();
        blits.put(texture, level(0, slice), size(0), width * texel, bytes);
    }
    let made = match viewed {
        None => texture,
        Some((format, Some(swizzle))) => blits.work.add(Resource::Swizzled {
            texture,
            format: format.as_raw(),
            swizzle,
        }),
        Some((format, None)) => blits.work.add(Resource::View {
            texture,
            format: format.as_raw(),
            level: 0,
            level_count: spec.levels,
            slice: 0,
            slice_count: spec.faces(),
            kind: None,
        }),
    };
    blits.work.step(Step::GenerateMipmaps { texture: made });
    for slice in 0..spec.faces() {
        for at in 1..spec.levels {
            let size = size(at);
            blits.take(texture, level(at, slice), size, [size[0] * texel, size[1]]);
        }
    }
    blits.done()
}

/// The usage of a texture whose levels a view of another format makes.
const VIEWED: u32 = READS.union(TextureUsage::PIXEL_FORMAT_VIEW).as_raw();

/// The host's bytes of a Shared multisample texture, a row the four samples of each of its four
/// texels, in and out.
fn samples_by_the_host(format: u32, bytes: Vec<u8>) -> Work {
    let mut work = Work::new();
    let spec = TextureSpec::texture_2d(format, 4, 2)
        .multisample(4, 1)
        .used(TARGET.as_raw())
        .stored(Storage::Shared);
    let texture = work.add(Resource::Texture { spec });
    let region = Rect::new(0, 0, 4, 2);
    work.step(Step::ReplaceRegion {
        texture,
        level: 0,
        slice: 0,
        region,
        bytes,
        rows: 2,
        bytes_per_row: 64,
        bytes_per_image: 0,
    });
    work.step(Step::GetBytes {
        texture,
        level: 0,
        slice: 0,
        region,
        bytes_per_row: 64,
        bytes_per_image: 0,
        length: 128,
        before: BLANK,
    });
    work
}

/// The depths of the four samples of each of 4 by 2 texels, each its own.
fn depths() -> Vec<u8> {
    let depth = |at: u32| (at as f32 / 32.0).to_le_bytes();
    (0..32).flat_map(depth).collect()
}

/// A multisample depth texture of `usage`: every sample's depth in by a copy, and out by one.
fn depth_samples(usage: TextureUsage) -> Work {
    let mut blits = Blits::new();
    let spec = TextureSpec::texture_2d(DEPTH, 4, 2)
        .multisample(4, 1)
        .used(usage.as_raw());
    let texture = blits.texture(spec);
    blits.put(texture, At::default(), [4, 2, 1], 64, depths());
    blits.take(texture, At::default(), [4, 2, 1], [64, 2]);
    blits.done()
}

/// A 1D texture written through a view of it as an array of one.
fn line_as_an_array() -> Work {
    let mut blits = Blits::new();
    let mut line = TextureSpec::texture_2d(RGBA8, 8, 1);
    line.kind = TextureKind::Type1D;
    let line = blits.texture(line);
    let array = blits.work.add(Resource::View {
        texture: line,
        format: RGBA8,
        level: 0,
        level_count: 1,
        slice: 0,
        slice_count: 1,
        kind: Some(TextureKind::Type1DArray),
    });
    blits.put(array, At::default(), [8, 1, 1], 32, counting(32));
    blits.take(line, At::default(), [8, 1, 1], [32, 1]);
    blits.done()
}

/// A multisample texture copied into through a view of it as an array of one, and its samples.
fn samples_as_an_array() -> Work {
    let mut blits = Blits::new();
    let spec = TextureSpec::texture_2d(RGBA8, 4, 2).multisample(4, 1);
    let (from, to) = (blits.texture(spec), blits.texture(spec));
    let array = blits.work.add(Resource::View {
        texture: to,
        format: RGBA8,
        level: 0,
        level_count: 1,
        slice: 0,
        slice_count: 1,
        kind: Some(TextureKind::Type2DMultisampleArray),
    });
    blits.put(from, At::default(), [4, 2, 1], 64, counting(128));
    blits.copy((from, array), [At::default(); 2], [4, 2, 1]);
    blits.take(to, At::default(), [4, 2, 1], [64, 2]);
    blits.done()
}

/// The rows of [`COPIED`].
fn copies() -> Vec<(&'static str, Work)> {
    let square = TextureSpec::texture_2d(RGBA8, 4, 4).levels(3).used(VIEWED);
    vec![
        ("line-into-a-plane", line_to_plane()),
        ("plane-into-a-line", plane_to_line()),
        ("block-past-the-edge", block_past_the_edge()),
        (
            "levels-of-a-cube-as-srgb",
            srgb_levels(square.cube(4), AS_SRGB),
        ),
        (
            "levels-of-a-volume-as-srgb",
            srgb_levels(square.volume(4), AS_SRGB),
        ),
        (
            "levels-of-bgr10-xr",
            extended_levels(PixelFormat::BGR10XR, TARGET, None),
        ),
        (
            "levels-of-bgra10-xr",
            extended_levels(PixelFormat::BGRA10XR, TARGET, None),
        ),
        (
            "levels-of-bgr10-xr-srgb",
            extended_levels(PixelFormat::BGR10XRSRGB, TARGET, None),
        ),
        (
            "samples-by-the-host",
            samples_by_the_host(RGBA8, counting(128)),
        ),
        (
            "depth-samples-by-the-host",
            samples_by_the_host(DEPTH, depths()),
        ),
        ("depth-samples-never-rendered", depth_samples(READS)),
        (
            "depth-samples-never-read",
            depth_samples(TextureUsage::RENDER_TARGET),
        ),
        ("line-viewed-as-an-array", line_as_an_array()),
        ("samples-viewed-as-an-array", samples_as_an_array()),
    ]
}

/// The view of [`srgb_levels`]' textures.
const AS_SRGB: Viewed = Some((PixelFormat::RGBA8UnormSRGB, None));

/// The rows of [`LEVELS`].
fn encoded_levels() -> Vec<(&'static str, Work)> {
    let turned = Some(TextureSwizzleChannels {
        red: TextureSwizzle::Green,
        green: TextureSwizzle::One,
        blue: TextureSwizzle::Red,
        alpha: TextureSwizzle::Blue,
    });
    let (ten, sixteen) = (PixelFormat::BGR10XRSRGB, PixelFormat::BGRA10XRSRGB);
    let rendered = TextureUsage::RENDER_TARGET;
    let square = TextureSpec::texture_2d(RGBA8, 4, 4).levels(3).used(VIEWED);
    vec![
        ("bgra10-xr-srgb", extended_levels(sixteen, TARGET, None)),
        (
            "bgr10-xr-srgb-rendered-alone",
            extended_levels(ten, rendered, None),
        ),
        (
            "bgr10-xr-srgb-swizzled",
            extended_levels(ten, TARGET, Some((ten, turned))),
        ),
        (
            "bgra10-xr-srgb-swizzled",
            extended_levels(sixteen, TARGET, Some((sixteen, turned))),
        ),
        (
            "rgba8-as-srgb-swizzled",
            srgb_levels(square, Some((PixelFormat::RGBA8UnormSRGB, turned))),
        ),
    ]
}

/// The row of [`PLANE_LEVELS`].
fn plane_levels() -> Vec<(&'static str, Work)> {
    let spec = TextureSpec::texture_2d(TWO_PLANES.as_raw(), 4, 4)
        .levels(3)
        .used(TARGET.as_raw());
    let mut blits = Blits::new();
    let texture = blits.texture(spec);
    blits.work.step(Step::GenerateMipmaps { texture });
    vec![("rgb10a8-2p-xr10", blits.done())]
}

/// One of the five cases.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TextureForms {
    Read,
    Blocks,
    Written,
    Copied,
    Levels,
    PlaneLevels,
}

/// Every case of the family.
pub fn all() -> [TextureForms; 6] {
    [
        TextureForms::Read,
        TextureForms::Blocks,
        TextureForms::Written,
        TextureForms::Copied,
        TextureForms::Levels,
        TextureForms::PlaneLevels,
    ]
}

impl TextureForms {
    /// Its rows of blits, by name.
    fn works(&self) -> Vec<(&'static str, Work)> {
        match self {
            TextureForms::Copied => copies(),
            TextureForms::Levels => encoded_levels(),
            TextureForms::PlaneLevels => plane_levels(),
            TextureForms::Read | TextureForms::Blocks | TextureForms::Written => Vec::new(),
        }
    }
}

impl Case for TextureForms {
    fn name(&self) -> &'static str {
        match self {
            TextureForms::Read => READ,
            TextureForms::Blocks => BLOCKS,
            TextureForms::Written => WRITTEN,
            TextureForms::Copied => COPIED,
            TextureForms::Levels => LEVELS,
            TextureForms::PlaneLevels => PLANE_LEVELS,
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Metal announces nothing; each of these is a note the runtime states of a texture, at
        // the notices site alone.
        let notes: &[Degradation] = match self {
            TextureForms::Read => &[
                Degradation::BicubicFilterArithmetic,
                Degradation::PlaneSampleConversion,
            ],
            TextureForms::Blocks => &[Degradation::CompressedTexelDecode],
            TextureForms::Written | TextureForms::Levels | TextureForms::PlaneLevels => &[],
            TextureForms::Copied => &[
                Degradation::CompressedTexelDecode,
                Degradation::RestrictedDepthUpload,
            ],
        };
        (notes.iter())
            .map(|note| crate::replay::notice_allowance(note.code()))
            .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        match self {
            TextureForms::Read | TextureForms::Blocks => READER.shaders(&[READER.entry]),
            TextureForms::Written => WRITER.shaders(&[WRITER.entry]),
            TextureForms::Copied | TextureForms::Levels | TextureForms::PlaneLevels => {
                Ok(Vec::new())
            }
        }
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = match self {
            TextureForms::Read | TextureForms::Blocks => READER.inputs()?,
            TextureForms::Written => WRITER.inputs()?,
            TextureForms::Copied | TextureForms::Levels | TextureForms::PlaneLevels => Vec::new(),
        };
        match self {
            TextureForms::Read => {
                for row in &ROWS {
                    let view = row.view.unwrap_or((row.format, PLAIN));
                    let words = format!(
                        "{} {} {:?} {:?}",
                        row.format.as_raw(),
                        row.usage.as_raw(),
                        row.swizzle,
                        row.view.is_some().then_some((view.0.as_raw(), view.1)),
                    );
                    inputs.push(Input::bytes(row.at, words.as_bytes()));
                }
                inputs.push(Input::bytes("surface", &surface_bytes()));
                inputs.push(Input::bytes("bytes", &counting((ROW * H) as usize)));
            }
            TextureForms::Blocks => {
                for row in &BLOCK_ROWS {
                    let From::Block(block) = row.from else {
                        continue;
                    };
                    let view = row.view.map_or(row.format, |view| view.0);
                    let mut words = [row.format, view]
                        .map(|format| format.as_raw().to_le_bytes())
                        .concat();
                    words.extend(row.usage.as_raw().to_le_bytes());
                    words.extend(block);
                    inputs.push(Input::bytes(row.at, &words));
                }
            }
            TextureForms::Written => {
                for (at, format, _) in HANDLED {
                    inputs.push(Input::bytes(at, &format.as_raw().to_le_bytes()));
                }
                inputs.push(Input::bytes("values", &values()));
            }
            TextureForms::Copied | TextureForms::Levels | TextureForms::PlaneLevels => {
                for (at, work) in self.works() {
                    inputs.push(Input::bytes(at, &fingerprint(&work)));
                }
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match self {
            TextureForms::Read | TextureForms::Blocks => {
                let library = READER.library(side, sites, "library")?;
                let pipeline = side.compute_pipeline(library, READER.entry);
                let pipeline = made(sites, "pipeline", pipeline)?;
                let positions = made(sites, "positions", side.buffer(&positions()))?;
                let read = matches!(self, TextureForms::Read);
                let rows: &[Read] = if read { &ROWS } else { &BLOCK_ROWS };
                for row in rows {
                    let _ = read_row(side, sites, row, (pipeline, positions));
                }
                if read {
                    let _ = surface_get_bytes(side, sites);
                }
            }
            TextureForms::Written => {
                let library = WRITER.library(side, sites, "library")?;
                let pipeline = side.compute_pipeline(library, WRITER.entry);
                let pipeline = made(sites, "pipeline", pipeline)?;
                let values = made(sites, "values", side.buffer(&values()))?;
                let width = made(sites, "width", side.buffer(&W.to_le_bytes()))?;
                for row in HANDLED {
                    let _ = write_row(side, sites, row, (pipeline, values, width));
                }
            }
            TextureForms::Copied | TextureForms::Levels | TextureForms::PlaneLevels => {
                for (at, work) in self.works() {
                    let done = probe(sites, &format!("{at}/work"), side.work(&work), |_| {
                        Value::Absent
                    });
                    let Some(done) = done else { continue };
                    for (read, bytes) in done.reads.into_iter().enumerate() {
                        let bytes = channel_bits(at, bytes);
                        let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U8);
                        sites.push(Node::leaf(
                            format!("{at}/read-{read}"),
                            Observed::bytes(bytes, layout),
                        ));
                    }
                    sites.value(format!("{at}/statuses"), Value::Lines(done.statuses));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every row has a name of its own.
    #[test]
    fn every_row_has_a_name_of_its_own() {
        let mut names: Vec<_> = (ROWS.iter().chain(&BLOCK_ROWS)).map(|row| row.at).collect();
        names.extend(HANDLED.iter().map(|(at, ..)| *at));
        names.extend(all().iter().flat_map(TextureForms::works).map(|(at, _)| at));
        let distinct: BTreeSet<_> = names.iter().collect();
        assert_eq!(distinct.len(), names.len());
    }
}
