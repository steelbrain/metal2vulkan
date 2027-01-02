//! Textures over a surface's two YCbCr planes: views of one in the other formats of its planes, and
//! the copies of its bytes.
//!
//! | case | what it holds |
//! |---|---|
//! | [`VIEWS`] | a kernel's `read()` of every texel through a view of the converted format in its `_sRGB` twin and of the twin in it, of a `420f`, an `xf20` and a `444f` surface; and through a view of each of the surface's formats, in itself or in the converted one its `_sRGB` twin is of, as a 2D array of its slice, which reads the luma plane's codes alone |
//! | [`BYTES`] | of a texture of each surface, and of one that reads the codes: what `getBytes:` gives, and a blit into a buffer; what a kernel reads after `replaceRegion:` and after a blit out of a buffer; and what it reads of another such 4:2:0 texture after a blit between the two, of the whole texture and of some of its columns |
//!
//! Metal moves the chroma plane of a blit between two by the luma region's own bytes and rows, not
//! by the pairs that colour its texels: over a surface of one chroma pair a texel, or of 10-bit
//! codes, half of them, and of a region that starts below the first row those of other rows, or of
//! none. The regions here are every row of a 4:2:0 texture, from an even column: it moves the
//! chroma of an 8-bit one whole, and the ledger's rows hold the 10-bit one's.
//! docs/ACCEPTED-DIFFERENCES.md names the difference.
//!
//! Metal ends the process for a view of a converted texture in the format whose texels are the
//! codes ("not castable", macOS 27.0.1), so none is asked for. Nor is a 2D array in an `_sRGB`
//! format: its red is the luma code, not decoded, and its green and blue are stray values, others
//! in each run (three runs on an Apple M3 Max, macOS 27.0.1).
//!
//! Each row makes what it needs itself, and a call that does not answer is recorded at its row,
//! with the rest of the case after it.
//!
//! Nothing here can fault a GPU: every region lies inside its texture and its buffer, every
//! dispatch has a thread a texel, and nothing loops.

use super::extended_range_targets::fixture_inputs;
use crate::allowance::Allowance;
use crate::case::{
    made, probe, Abort, Bindings, Case, Handle, Input, MetalSource, PlaneTexture, Side, TextureBlit,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, TextureSwizzleChannels, TextureType, TextureUsage};

/// The cases' names.
pub const VIEWS: &str = "ycbcr-plane-views";
pub const BYTES: &str = "ycbcr-plane-bytes";

/// The kernel that reads a texel a thread, at positions a buffer gives.
const READER: Fixture = Fixture {
    name: "fpv_swizzled_reads",
    entry: "fpv_swz_read",
};

/// The kernel that reads a texel of a slice a thread.
const ARRAY_READER: Fixture = Fixture {
    name: "xr_two_plane_arrays",
    entry: "xr2pa_read_float",
};

/// The extent of every texture.
const W: u32 = 8;
const H: u32 = 4;
const TEXELS: usize = (W * H) as usize;

/// The bytes between two rows of a surface's planes.
const ROW: u32 = 256;

/// The bytes between two rows of a copy's buffer, more than any row holds.
const PITCH: u32 = 32;

/// The byte a read-back holds before the call that fills it.
const BLANK: u8 = 0xab;

/// A surface, by its planes' layout.
struct Planes {
    ostype: [u8; 4],
    /// The bytes of a luma code.
    code: u32,
    /// The chroma plane's rows.
    pairs: u32,
    /// The formats Metal makes of it: converted, converted and encoded, and the codes.
    formats: [(&'static str, PixelFormat); 3],
}

const SURFACES: [Planes; 3] = [
    Planes {
        ostype: *b"420f",
        code: 1,
        pairs: H / 2,
        formats: [
            ("ycbcr8-420", PixelFormat::YCBCR84202P),
            ("ycbcr8-420-srgb", PixelFormat::YCBCR84202PSRGB),
            ("rgb8-420", PixelFormat::RGB84202P),
        ],
    },
    Planes {
        ostype: *b"xf20",
        code: 2,
        pairs: H / 2,
        formats: [
            ("ycbcr10-420", PixelFormat::YCBCR104202P),
            ("ycbcr10-420-srgb", PixelFormat::YCBCR104202PSRGB),
            ("rgb10-420", PixelFormat::RGB104202P),
        ],
    },
    Planes {
        ostype: *b"444f",
        code: 1,
        pairs: H,
        formats: [
            ("ycbcr8-444", PixelFormat::YCBCR84442P),
            ("ycbcr8-444-srgb", PixelFormat::YCBCR84442PSRGB),
            ("rgb8-444", PixelFormat::RGB84442P),
        ],
    },
];

/// `length` bytes of codes from 16 to 215, those of `code` bytes in their words' high bits, which
/// count up from `seed` with a period no power of two divides.
fn codes(length: u32, code: u32, seed: u32) -> Vec<u8> {
    let value = |at: u32| 16 + (at * 37 + seed) % 251 % 200;
    let word = |at: u32| match code {
        1 => vec![value(at) as u8],
        _ => (((4 * value(at) + at % 4) << 6) as u16)
            .to_le_bytes()
            .to_vec(),
    };
    (0..length / code).flat_map(word).collect()
}

impl Planes {
    fn bytes(&self, seed: u32) -> Vec<u8> {
        codes(ROW * (H + self.pairs), self.code, seed)
    }

    const fn texture(&self, format: PixelFormat) -> PlaneTexture {
        PlaneTexture {
            ostype: Some(self.ostype),
            format: format.as_raw(),
            size: [W, H],
            plane: 0,
            planes: [(0, ROW as u64), ((ROW * H) as u64, ROW as u64)],
            conversion: Some((YCbCrRange::Full, YCbCrMatrix::Bt601)),
        }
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

/// What the rows of a case share: the reading kernel's pipeline and its positions.
#[derive(Clone, Copy)]
struct Reads {
    pipeline: Handle,
    positions: Handle,
}

const fn absent(_: &Handle) -> Value {
    Value::Absent
}

/// The usage of the textures [`BYTES`] copies, and of those [`VIEWS`] views in another format.
const READ: TextureUsage = TextureUsage::SHADER_READ;
const VIEWED: TextureUsage = TextureUsage::SHADER_READ.union(TextureUsage::PIXEL_FORMAT_VIEW);

/// A texture of `format` and `usage` over a surface of `planes` whose bytes count from `seed`.
fn textured(
    side: &mut dyn Side,
    sites: &mut Sites,
    at: &str,
    (planes, format, seed): (&Planes, PixelFormat, u32),
    usage: TextureUsage,
) -> Option<Handle> {
    let surface = side.buffer(&planes.bytes(seed));
    let surface = probe(sites, &format!("{at}/surface"), surface, absent)?;
    let plain = TextureSwizzleChannels::DEFAULT;
    let of = planes.texture(format);
    let made = side.texture_over_planes(surface, &of, usage, plain);
    probe(sites, &format!("{at}/texture"), made, absent)
}

/// Every texel of `texture`, as the kernel reads it.
fn read(
    side: &mut dyn Side,
    sites: &mut Sites,
    at: &str,
    texture: Handle,
    reads: Reads,
) -> Option<()> {
    let out = side.buffer(&vec![BLANK; 16 * TEXELS]);
    let out = probe(sites, &format!("{at}/out"), out, absent)?;
    let (textures, buffers) = ([texture], [out, reads.positions]);
    let bindings = Bindings::new(&textures, &buffers);
    let grid = [TEXELS as u32, 1, 1];
    let sent = side.dispatch_threads(reads.pipeline, &bindings, &[], grid, [W, 1, 1]);
    ended(side, sites, &format!("{at}/dispatch"), sent)?;
    texels(side, sites, at, out)
}

/// How the command buffer `sent` ended.
fn ended(
    side: &mut dyn Side,
    sites: &mut Sites,
    at: &str,
    sent: crate::case::Answer<Handle>,
) -> Option<()> {
    let sent = probe(sites, at, sent, absent)?;
    let ended = side.wait(sent);
    probe(sites, &format!("{at}-status"), ended, Clone::clone).map(|_| ())
}

/// `rows` rows of [`PITCH`] bytes, the bytes past a copy's texels compared too.
fn copied(sites: &mut Sites, at: String, bytes: Vec<u8>, rows: u32) {
    let layout = ByteLayout::rows(rows, Element::U8, PITCH, PITCH, Gaps::Compared);
    sites.push(Node::leaf(at, Observed::bytes(bytes, layout)));
}

/// A view in `view` of a texture in `format`, read.
fn view_row(
    side: &mut dyn Side,
    sites: &mut Sites,
    planes: &Planes,
    [format, view]: [(&str, PixelFormat); 2],
    reads: Reads,
) -> Option<()> {
    let at = format!("{}-as-{}", format.0, view.0);
    let texture = textured(side, sites, &at, (planes, format.1, 5), VIEWED)?;
    let request = TextureRequest::read_2d(view.1.as_raw(), W, H).viewing(texture);
    let view = probe(sites, &format!("{at}/view"), side.texture(&request), absent)?;
    read(side, sites, &at, view, reads)
}

/// The views of a surface's textures as a 2D array: each format's in itself, and the twin's in the
/// converted one.
fn array_formats(planes: &Planes) -> [[(&'static str, PixelFormat); 2]; 3] {
    let [converted, twin, coded] = planes.formats;
    [[converted, converted], [coded, coded], [twin, converted]]
}

/// A view in `view` of a texture in `format`, as a 2D array of its one slice, read by
/// [`ARRAY_READER`].
fn array_view(
    side: &mut dyn Side,
    sites: &mut Sites,
    planes: &Planes,
    [format, view]: [(&str, PixelFormat); 2],
    pipeline: Handle,
) -> Option<()> {
    let at = match format.0 == view.0 {
        true => format!("{}-as-an-array", format.0),
        false => format!("{}-as-an-array-of-{}", format.0, view.0),
    };
    let texture = textured(side, sites, &at, (planes, format.1, 5), VIEWED)?;
    let mut request = TextureRequest::read_2d(view.1.as_raw(), W, H).viewing(texture);
    request.texture_type = TextureType::Type2DArray;
    let view = probe(sites, &format!("{at}/view"), side.texture(&request), absent)?;
    let slice = probe(sites, &format!("{at}/slice"), side.buffer(&slice()), absent)?;
    let out = side.buffer(&vec![BLANK; 16 * TEXELS]);
    let out = probe(sites, &format!("{at}/out"), out, absent)?;
    let (textures, buffers) = ([view], [out, slice]);
    let bindings = Bindings::new(&textures, &buffers);
    let sent = side.dispatch_threads(pipeline, &bindings, &[], [W, H, 1], [W, 1, 1]);
    ended(side, sites, &format!("{at}/dispatch"), sent)?;
    texels(side, sites, &at, out)
}

/// What [`ARRAY_READER`] takes of the texture: its width and the slice it reads.
fn slice() -> Vec<u8> {
    [W, 0].into_iter().flat_map(u32::to_le_bytes).collect()
}

/// The texels a kernel wrote into `out`.
fn texels(side: &mut dyn Side, sites: &mut Sites, at: &str, out: Handle) -> Option<()> {
    let bytes = side.read_buffer(out, 0, 16 * TEXELS);
    let bytes = probe(sites, &format!("{at}/read-back"), bytes, |_| Value::Absent)?;
    let layout = ByteLayout::rows(TEXELS as u32, Element::F32, 4, 16, Gaps::Ignored);
    sites.push(Node::leaf(
        format!("{at}/texels"),
        Observed::bytes(bytes, layout),
    ));
    Some(())
}

/// The host's copies of the bytes of a texture of `format`, and a blit's between it and a buffer.
fn bytes_row(
    side: &mut dyn Side,
    sites: &mut Sites,
    planes: &Planes,
    (name, format): (&str, PixelFormat),
    reads: Reads,
) -> Option<()> {
    let texture = textured(side, sites, name, (planes, format, 5), READ)?;
    let blank = vec![BLANK; (PITCH * H) as usize];
    let got = side.read_texture_over(texture, [W, H], PITCH, &blank);
    if let Some(bytes) = probe(sites, &format!("{name}/get-bytes"), got, |_| Value::Absent) {
        copied(sites, format!("{name}/got"), bytes, H);
    }
    let into = probe(sites, &format!("{name}/blank"), side.buffer(&blank), absent)?;
    let sent = side.blit_textures(&[TextureBlit::ToBuffer {
        texture,
        origin: [1, 1],
        size: [5, 2],
        buffer: into,
        row: PITCH,
    }]);
    if ended(side, sites, &format!("{name}/to-buffer"), sent).is_some() {
        let bytes = side.read_buffer(into, 0, blank.len());
        let bytes = probe(sites, &format!("{name}/blitted"), bytes, |_| Value::Absent)?;
        copied(sites, format!("{name}/blitted-bytes"), bytes, H);
    }
    let codes = codes(W * H * planes.code, planes.code, 91);
    let put = side.replace_region(texture, [W, H], W * planes.code, &codes);
    if probe(sites, &format!("{name}/replace"), put, |()| Value::Absent).is_some() {
        read(side, sites, &format!("{name}/replaced"), texture, reads)?;
    }
    let from = self::codes(PITCH * H, planes.code, 143);
    let from = probe(sites, &format!("{name}/from"), side.buffer(&from), absent)?;
    let sent = side.blit_textures(&[TextureBlit::FromBuffer {
        buffer: from,
        row: PITCH,
        size: [3, 2],
        texture,
        origin: [3, 1],
    }]);
    ended(side, sites, &format!("{name}/from-buffer"), sent)?;
    read(side, sites, &format!("{name}/filled"), texture, reads)
}

/// The regions a blit between two textures copies: its origins in each and its size.
const REGIONS: [(&str, [[u32; 2]; 3]); 2] = [
    ("whole", [[0, 0], [0, 0], [W, H]]),
    ("columns", [[2, 0], [4, 0], [4, H]]),
];

/// Those of [`REGIONS`] a blit copies between two textures over `planes`: none of a 4:4:4
/// surface's, half of whose chroma Metal moves.
fn regions(planes: &Planes) -> &'static [(&'static str, [[u32; 2]; 3])] {
    match planes.pairs < H {
        true => &REGIONS,
        false => &[],
    }
}

/// A blit between two textures of `format`, and what the second reads after it.
fn between(
    side: &mut dyn Side,
    sites: &mut Sites,
    planes: &Planes,
    (name, format): (&str, PixelFormat),
    (region, [from_origin, to_origin, size]): (&str, [[u32; 2]; 3]),
    reads: Reads,
) -> Option<()> {
    let at = format!("{name}/{region}");
    let from = textured(
        side,
        sites,
        &format!("{at}/from"),
        (planes, format, 5),
        READ,
    )?;
    let to = textured(side, sites, &format!("{at}/to"), (planes, format, 91), READ)?;
    let sent = side.blit_textures(&[TextureBlit::ToTexture {
        from,
        from_origin,
        size,
        to,
        to_origin,
    }]);
    ended(side, sites, &format!("{at}/blit"), sent)?;
    read(side, sites, &at, to, reads)
}

/// One of the two cases.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum YCbCrBytes {
    Views,
    Bytes,
}

/// Every case of the family.
pub fn all() -> [YCbCrBytes; 2] {
    [YCbCrBytes::Views, YCbCrBytes::Bytes]
}

/// The formats of `planes` whose bytes [`BYTES`] copies: the converted one and the codes'.
const fn copied_formats(planes: &Planes) -> [(&'static str, PixelFormat); 2] {
    [planes.formats[0], planes.formats[2]]
}

impl Case for YCbCrBytes {
    fn name(&self) -> &'static str {
        match self {
            YCbCrBytes::Views => VIEWS,
            YCbCrBytes::Bytes => BYTES,
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The texture's static note, at the notices site alone.
        vec![crate::replay::notice_allowance(
            Degradation::PlaneSampleConversion.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = READER.shaders(&[READER.entry])?;
        if *self == YCbCrBytes::Views {
            shaders.extend(ARRAY_READER.shaders(&[ARRAY_READER.entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = READER.inputs()?;
        inputs.push(Input::bytes("positions", &positions()));
        if *self == YCbCrBytes::Views {
            let usage = VIEWED.as_raw().to_le_bytes();
            inputs.push(Input::bytes("usage", &usage));
            inputs.extend(fixture_inputs("array", ARRAY_READER.name)?);
            inputs.push(Input::bytes("slice", &slice()));
        }
        for planes in &SURFACES {
            let [at, ..] = planes.formats.map(|(at, _)| at);
            let formats = planes.formats.map(|(_, format)| format.as_raw());
            let formats: Vec<u8> = formats.into_iter().flat_map(u32::to_le_bytes).collect();
            inputs.push(Input::bytes(format!("{at}/formats"), &formats));
            inputs.push(Input::bytes(format!("{at}/ostype"), &planes.ostype));
            inputs.push(Input::bytes(format!("{at}/surface"), &planes.bytes(5)));
            if *self == YCbCrBytes::Bytes {
                inputs.push(Input::bytes(format!("{at}/to"), &planes.bytes(91)));
                let put = codes(W * H * planes.code, planes.code, 91);
                inputs.push(Input::bytes(format!("{at}/put"), &put));
                let from = codes(PITCH * H, planes.code, 143);
                inputs.push(Input::bytes(format!("{at}/from"), &from));
            }
        }
        if *self == YCbCrBytes::Bytes {
            for (at, places) in REGIONS {
                let words: Vec<u8> = (places.into_iter().flatten())
                    .flat_map(u32::to_le_bytes)
                    .collect();
                inputs.push(Input::bytes(at, &words));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = READER.library(side, sites, "library")?;
        let pipeline = side.compute_pipeline(library, READER.entry);
        let pipeline = made(sites, "pipeline", pipeline)?;
        let positions = made(sites, "positions", side.buffer(&positions()))?;
        let reads = Reads {
            pipeline,
            positions,
        };
        let arrays = match self {
            YCbCrBytes::Views => {
                let library = ARRAY_READER.library(side, sites, "array-library")?;
                let pipeline = side.compute_pipeline(library, ARRAY_READER.entry);
                Some(made(sites, "array-pipeline", pipeline)?)
            }
            YCbCrBytes::Bytes => None,
        };
        for planes in &SURFACES {
            match self {
                YCbCrBytes::Views => {
                    if let Some(pipeline) = arrays {
                        for formats in array_formats(planes) {
                            let _ = array_view(side, sites, planes, formats, pipeline);
                        }
                    }
                    let [converted, twin, _] = planes.formats;
                    for formats in [[converted, twin], [twin, converted]] {
                        let _ = view_row(side, sites, planes, formats, reads);
                    }
                }
                YCbCrBytes::Bytes => {
                    for format in copied_formats(planes) {
                        let _ = bytes_row(side, sites, planes, format, reads);
                        for region in regions(planes) {
                            let _ = between(side, sites, planes, format, *region, reads);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
