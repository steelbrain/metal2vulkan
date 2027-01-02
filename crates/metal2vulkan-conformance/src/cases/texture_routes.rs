//! A texture read, sampled and gathered through an argument buffer and at a slot: one answer, in
//! each format whose image a function decodes for itself.
//!
//! Through an argument buffer a function learns what a texture is from its resource ID alone, among
//! every other texture the same member may name. The two cases put the same accesses, points and
//! samplers to Metal through each route, so a route that takes a texture's stored words for its
//! colours answers another value at a named site.
//!
//! **The textures**, 4 by 4 of one level: the four extended-range formats, the two 4:2:2 ones,
//! `R8Unorm` and `RG8Unorm`, whose missing channels a border and a read outside answer, the two-plane
//! `YCBCR8_420_2P` over a `420v` and a `420f` surface, and a view
//! of a `BGRA8Unorm` texture through a swizzle that moves every channel. Each channel is 0 or 1 in a
//! pattern of its own, exact in every format; a 4:2:2 texel's red and blue lie between two pairs' as
//! Metal's rule has them (`chroma_pairs`), and a surface's texel is its codes' conversion
//! (`ycbcr_plane_samples`). **The kernels** are the owned fixture `pph_accesses`'
//! `pph_handle` and `pph_slot`, which run one function; the cases compare a read, a sample, a sample
//! at a level and at a gradient, a gather of red and one of green, a `half` sample and a sample in
//! pixel coordinates, every one a nearest one, so nothing here rounds: the fixture's three linear
//! accesses are left out. **The points** are 6 by 6, a quarter off a texel's centre, from outside
//! one edge to outside the other. **The samplers** are the nearest ones that clamp to the edge, to
//! a transparent border and to a white one; the extended-range textures are read through the first
//! alone, as docs/runtime/TEXTURE-GAPS.md names their borders a known gap, and a 4:2:2 texture's
//! reads are compared inside it alone, as docs/ACCEPTED-DIFFERENCES.md accepts another answer
//! outside.
//!
//! `texture-routes-planes-slots` and `texture-routes-planes-handles` ask the same of the two-plane
//! formats whose texels Metal converts, over surfaces of each `IOSurfaceYCbCrMatrix`: the three
//! `_sRGB` twins over full-range surfaces of BT.601, BT.709 and BT.2020, two of them over
//! video-range ones of BT.709, and the formats without the curve over BT.709 and BT.2020 ones
//! (`CONVERTED`). BT.601 is a surface with no matrix attached.
//!
//! `texture-routes-buffers` asks the same of texture buffers, of the three packed formats
//! `RGB10A2Unorm`, `RG11B10Float` and `RGB9E5Float`: the fixture `tb_word_formats` reads one texel a
//! thread, past the last ones too, at a slot (`tb_word_formats`) and through an argument buffer
//! (`tb_word_formats_args`), and writes one into a texture buffer of `RGBA32Float`.
//!
//! Nothing here can fault a GPU: one dispatch of 36 threads a row, a 4 by 4 read-only texture, no
//! loop. A read outside any other texture answers as MSL defines it.

use std::ops::Range;

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{
    made, Abort, ArgumentSlot, Bindings, Case, Failure, Handle, Input, MetalSource, PlaneTexture,
    SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::format::{
    ycbcr_format, ChromaSubsampling, YCbCrMatrix, YCbCrRange, YCbCrReads,
};
use metal2vulkan::metal::{
    PixelFormat, SamplerAddressMode as Edge, SamplerBorderColor as Border,
    SamplerMinMagFilter as Filter, TextureSwizzle, TextureSwizzleChannels, TextureType,
    TextureUsage,
};

use super::extended_range_targets::{fixture_inputs, shader_refs};
use super::padded_plane_handles::{declared, ACCESSES, FIXTURE};

/// Every texture's width and height.
const N: u32 = 4;
/// The points along an axis, and the threads of a dispatch, one a point.
const ALONG: u32 = 6;
const THREADS: u32 = ALONG * ALONG;
/// The byte an output buffer holds before a row runs.
const FILL: u8 = 0xab;
/// The bytes of one access's results, and of a row's.
const ACCESS_BYTES: usize = THREADS as usize * 16;
const OUTPUT_BYTES: usize = ACCESS_BYTES * ACCESSES.len();
/// The step of a `half` in `[0.5, 1)`, the widest below 1.
const HALF_STEP: f64 = 1.0 / 2048.0;
/// The accesses compared, of the fixture's: the nearest ones.
const COMPARED: [&str; 8] = [
    "read",
    "sample",
    "sample-level",
    "sample-gradient",
    "gather-red",
    "gather-green",
    "sample-half",
    "sample-pixel-nearest",
];

/// The swizzle of the view: every channel of a texel moves.
const SWIZZLE: TextureSwizzleChannels = TextureSwizzleChannels {
    red: TextureSwizzle::Green,
    green: TextureSwizzle::Blue,
    blue: TextureSwizzle::Alpha,
    alpha: TextureSwizzle::Red,
};

/// The textures, by the name of their sites; the last is read through the swizzled view.
const SOURCES: [(&str, PixelFormat); 11] = [
    ("bgr10-xr", PixelFormat::BGR10XR),
    ("bgr10-xr-srgb", PixelFormat::BGR10XRSRGB),
    ("bgra10-xr", PixelFormat::BGRA10XR),
    ("bgra10-xr-srgb", PixelFormat::BGRA10XRSRGB),
    ("gbgr422", PixelFormat::GBGR422),
    ("bgrg422", PixelFormat::BGRG422),
    ("r8", PixelFormat::R8Unorm),
    ("rg8", PixelFormat::RG8Unorm),
    (SURFACES[0].0, PixelFormat::YCBCR84202P),
    (SURFACES[1].0, PixelFormat::YCBCR84202P),
    (VIEWED, PixelFormat::BGRA8Unorm),
];
const VIEWED: &str = "swizzled-view";

/// A surface: the name of its sites, its OSType, the format it is read in, its range and its matrix.
type Surface = (&'static str, [u8; 4], PixelFormat, YCbCrRange, YCbCrMatrix);

/// The surfaces among [`SOURCES`].
const SURFACES: [Surface; 2] = {
    use PixelFormat::YCBCR84202P as F420;
    use YCbCrMatrix::Bt601;
    [
        ("420v", *b"420v", F420, YCbCrRange::Video, Bt601),
        ("420f", *b"420f", F420, YCbCrRange::Full, Bt601),
    ]
};

/// The surfaces of the `planes` cases: each converted format under each matrix.
const CONVERTED: [Surface; 16] = {
    use PixelFormat::{
        YCBCR104202P as TEN, YCBCR104202PSRGB as TEN_SRGB, YCBCR84202P as F420,
        YCBCR84202PSRGB as F420_SRGB, YCBCR84442P as F444, YCBCR84442PSRGB as F444_SRGB,
    };
    use YCbCrMatrix::{Bt2020, Bt601, Bt709};
    use YCbCrRange::{Full, Video};
    [
        ("420f-srgb-601", *b"420f", F420_SRGB, Full, Bt601),
        ("420f-srgb-709", *b"420f", F420_SRGB, Full, Bt709),
        ("420f-srgb-2020", *b"420f", F420_SRGB, Full, Bt2020),
        ("444f-srgb-601", *b"444f", F444_SRGB, Full, Bt601),
        ("444f-srgb-709", *b"444f", F444_SRGB, Full, Bt709),
        ("444f-srgb-2020", *b"444f", F444_SRGB, Full, Bt2020),
        ("xf20-srgb-601", *b"xf20", TEN_SRGB, Full, Bt601),
        ("xf20-srgb-709", *b"xf20", TEN_SRGB, Full, Bt709),
        ("xf20-srgb-2020", *b"xf20", TEN_SRGB, Full, Bt2020),
        ("420v-srgb-709", *b"420v", F420_SRGB, Video, Bt709),
        ("x420-srgb-709", *b"x420", TEN_SRGB, Video, Bt709),
        ("420f-709", *b"420f", F420, Full, Bt709),
        ("420f-2020", *b"420f", F420, Full, Bt2020),
        ("444f-709", *b"444f", F444, Full, Bt709),
        ("xf20-709", *b"xf20", TEN, Full, Bt709),
        ("420v-709", *b"420v", F420, Video, Bt709),
    ]
};

/// The surface of the texture whose sites are named `name`, where it is over one.
fn surface_of(name: &str) -> Option<Surface> {
    (SURFACES.into_iter().chain(CONVERTED)).find(|surface| surface.0 == name)
}

/// The bytes between rows of either plane of a surface, and the chroma plane's first byte.
const PLANE_ROW: u32 = 64;
const CHROMA_AT: u32 = PLANE_ROW * N;

/// The bytes of a surface read in `format`: each luma and chroma code a different one, those of a
/// 4:2:0 surface's bytes between the two ranges' ends. A 10-bit code stands in the high ten bits of
/// a 16-bit word: a byte's code four times, and the lowest two bits of its place.
fn surface_bytes(format: PixelFormat) -> Vec<u8> {
    let layout = ycbcr_format(format);
    let whole = layout.is_some_and(|f| f.subsampling == ChromaSubsampling::Chroma444);
    let ten = layout.is_some_and(|f| f.bits == 10);
    // The rows of the chroma plane, and the codes in one of them.
    let (rows, codes) = if whole { (N, 2 * N) } else { (N / 2, N) };
    let mut bytes = vec![0; (CHROMA_AT + PLANE_ROW * rows) as usize];
    let mut put = |plane: u32, [row, column]: [u32; 2], place: u32, code: u32| {
        let at = (plane + row * PLANE_ROW) as usize;
        let column = column as usize;
        if ten {
            let word = ((code & 255) << 2 | place & 3) << 6;
            bytes[at + 2 * column..][..2].copy_from_slice(&(word as u16).to_le_bytes());
        } else {
            bytes[at + column] = code as u8;
        }
    };
    for row in 0..N {
        for column in 0..N {
            let place = row * N + column;
            put(0, [row, column], place, 24 + 13 * place);
        }
    }
    for row in 0..rows {
        for column in 0..codes {
            let place = row * codes + column;
            put(CHROMA_AT, [row, column], place, 40 + 23 * place);
        }
    }
    bytes
}

/// The texture over `surface`.
fn over_surface((_, ostype, format, range, matrix): Surface) -> PlaneTexture {
    let row = u64::from(PLANE_ROW);
    PlaneTexture {
        ostype: Some(ostype),
        format: format.as_raw(),
        size: [N, N],
        plane: 0,
        planes: [(0, row), (u64::from(CHROMA_AT), row)],
        conversion: Some((range, matrix)),
    }
}

/// The texels of red, green, blue and alpha that hold 1, a bit each, row by row; the rest hold 0.
const ONES: [u16; 4] = [0x69c5, 0xa359, 0x3c96, 0xd12b];

/// The bytes of a texture of `format`, and those of a row.
fn texels(format: PixelFormat) -> (Vec<u8>, u32) {
    let ones = |i: u32| ONES.map(|ones| ones >> i & 1 == 1);
    // The codes of 0 and 1 of an extended-range channel.
    let code = |one: bool| if one { 894u32 } else { 384 };
    let byte = |one: bool| if one { 255u8 } else { 0 };
    let bytes: Vec<u8> = (0..N * N)
        .flat_map(|i| {
            let [red, green, blue, alpha] = ones(i);
            match format {
                PixelFormat::BGR10XR | PixelFormat::BGR10XRSRGB => {
                    let word = code(blue) | code(green) << 10 | code(red) << 20;
                    word.to_le_bytes().to_vec()
                }
                PixelFormat::BGRA10XR | PixelFormat::BGRA10XRSRGB => [blue, green, red, alpha]
                    .into_iter()
                    .flat_map(|one| ((code(one) << 6) as u16).to_le_bytes())
                    .collect(),
                // A pair's texel of even column carries its blue, of odd its red.
                PixelFormat::GBGR422 => {
                    vec![byte(green), byte(if i % 2 == 0 { blue } else { red })]
                }
                PixelFormat::BGRG422 => {
                    vec![byte(if i % 2 == 0 { blue } else { red }), byte(green)]
                }
                PixelFormat::R8Unorm => vec![byte(red)],
                PixelFormat::RG8Unorm => vec![byte(red), byte(green)],
                _ => [blue, green, red, alpha].map(byte).to_vec(),
            }
        })
        .collect();
    let row = bytes.len() as u32 / N;
    (bytes, row)
}

/// The view of [`VIEWED`]'s texture.
const fn view() -> ViewRequest {
    ViewRequest {
        call: ViewCall::Swizzled,
        format: PixelFormat::BGRA8Unorm,
        texture_type: TextureType::Type2D,
        first_level: 0,
        level_count: 1,
        first_slice: 0,
        slice_count: 1,
        swizzle: SWIZZLE,
    }
}

/// `(u, v, level, gradient)` a thread: a quarter of a texel past the centre of a texel of each row
/// and column, from the ones before the first to the ones past the last.
fn points() -> Vec<u8> {
    let at = |step: u32| (step as f32 - 0.25) / N as f32;
    (0..THREADS)
        .flat_map(|i| [at(i % ALONG), at(i / ALONG), 0.0, 1.0 / N as f32])
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The samplers, by the name of their sites.
fn samplers() -> [(&'static str, SamplerSpec); 3] {
    let nearest = |edge| {
        SamplerSpec::filtered(Filter::Nearest)
            .addressed(edge)
            .for_argument_buffer()
    };
    let border = |color| nearest(Edge::ClampToBorderColor).bordered(color);
    [
        ("clamped", nearest(Edge::ClampToEdge)),
        ("transparent", border(Border::TransparentBlack)),
        ("white", border(Border::OpaqueWhite)),
    ]
}

/// Those of `samplers`, in the order of [`samplers`], that a texture of `format` is read through. The
/// border of an extended-range texture is a known gap of the runtime
/// (docs/runtime/TEXTURE-GAPS.md), so such a one is read through the first alone, which clamps to
/// the edge.
fn sampled<T>(format: PixelFormat, samplers: &[T]) -> &[T] {
    match format {
        PixelFormat::BGR10XR
        | PixelFormat::BGR10XRSRGB
        | PixelFormat::BGRA10XR
        | PixelFormat::BGRA10XRSRGB => &samplers[..1],
        _ => samplers,
    }
}

/// The points along either axis whose results of `access` to a texture of `format` are compared:
/// all, or those inside the texture for a read of a 4:2:2 one, whose read outside is an accepted
/// difference (docs/ACCEPTED-DIFFERENCES.md).
fn steps(format: PixelFormat, access: &str) -> Range<u32> {
    match (format, access) {
        (PixelFormat::GBGR422 | PixelFormat::BGRG422, "read") => 1..N + 1,
        _ => 0..ALONG,
    }
}

/// How the kernel reaches the texture and the sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Slots,
    Handles,
}

/// The textures a case reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Set {
    /// [`SOURCES`].
    Formats,
    /// The textures over the surfaces of [`CONVERTED`].
    Planes,
}

/// One case of this module.
pub struct TextureRoutes(Set, Route);

/// Every case of this module.
pub fn all() -> Vec<Box<dyn Case>> {
    [Set::Formats, Set::Planes]
        .into_iter()
        .flat_map(|set| [Route::Slots, Route::Handles].map(|route| TextureRoutes(set, route)))
        .map(|case| Box::new(case) as Box<dyn Case>)
        .chain([Box::new(BufferRoutes) as Box<dyn Case>])
        .collect()
}

impl TextureRoutes {
    /// The textures, by the name of their sites, and the format each is read in.
    fn sources(&self) -> Vec<(&'static str, PixelFormat)> {
        match self.0 {
            Set::Formats => SOURCES.to_vec(),
            Set::Planes => CONVERTED.map(|surface| (surface.0, surface.2)).to_vec(),
        }
    }

    fn entry(&self) -> &'static str {
        match self.1 {
            Route::Slots => "pph_slot",
            Route::Handles => "pph_handle",
        }
    }

    /// The texture of `format`, or the view of it that a kernel reads.
    fn source(
        &self,
        side: &mut dyn Side,
        sites: &mut Sites,
        (name, format): (&str, PixelFormat),
    ) -> Result<Handle, Abort> {
        if let Some(surface) = surface_of(name) {
            let held = side.buffer(&surface_bytes(format));
            let held = made(sites, &format!("{name}/surface"), held)?;
            let texture = side.plane_texture(held, &over_surface(surface));
            return made(sites, &format!("{name}/texture"), texture);
        }
        let (bytes, row) = texels(format);
        let uploads = [Upload::level_0([N, N], row, N, &bytes)];
        let mut request = TextureRequest::read_2d(format.as_raw(), N, N).loaded(&uploads);
        if name == VIEWED {
            request = request.used(USAGE);
        }
        let texture = made(sites, &format!("{name}/texture"), side.texture(&request))?;
        if name != VIEWED {
            return Ok(texture);
        }
        let view = side.texture_view(texture, &view());
        made(sites, &format!("{name}/view"), view)
    }
}

/// The usage of the texture the view is of.
const USAGE: TextureUsage = TextureUsage::SHADER_READ.union(TextureUsage::PIXEL_FORMAT_VIEW);

impl Case for TextureRoutes {
    fn name(&self) -> &'static str {
        match (self.0, self.1) {
            (Set::Formats, Route::Slots) => "texture-routes-slots",
            (Set::Formats, Route::Handles) => "texture-routes-handles",
            (Set::Planes, Route::Slots) => "texture-routes-planes-slots",
            (Set::Planes, Route::Handles) => "texture-routes-planes-handles",
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        let mut allowances = declared(&[Degradation::PixelSamplerScaling]);
        // The taps' sum of a texture whose texels the function decodes, which no plane pair is.
        if self.0 == Set::Formats {
            allowances.extend(declared(&[Degradation::BicubicFilterArithmetic]));
        }
        if self.1 == Route::Handles {
            allowances.extend(declared(&[Degradation::ArgumentPixelSamplerScaling]));
        }
        // The two-plane textures' own note. Every value still compares exactly but a curved
        // texel's as a `half`, whose tie Metal rounds up and a device its own way.
        allowances.extend(declared(&[Degradation::PlaneSampleConversion]));
        for (surface, format) in self.sources() {
            if ycbcr_format(format).is_some_and(|planes| planes.reads == YCbCrReads::Srgb) {
                for (sampler, _) in sampled(format, &samplers()) {
                    allowances.push(Allowance::new(
                        format!("case/{surface}/{sampler}/sample-half"),
                        Loosening::Absolute(HALF_STEP),
                        Justification::notice(Degradation::PlaneSampleConversion),
                    ));
                }
            }
        }
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[self.entry()])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("kernel", FIXTURE)?;
        inputs.push(Input::bytes("entry", self.entry().as_bytes()));
        inputs.push(Input::bytes("points", &points()));
        inputs.push(Input::bytes("buffer:fill", &[FILL]));
        for (name, format) in self.sources() {
            let format_words = format.as_raw().to_le_bytes();
            inputs.push(Input::bytes(format!("format:{name}"), &format_words));
            match surface_of(name) {
                Some((_, ostype, _, _, matrix)) => {
                    let bytes = surface_bytes(format);
                    inputs.push(Input::bytes(format!("ostype:{name}"), &ostype));
                    inputs.push(Input::bytes(format!("surface:{name}"), &bytes));
                    if self.0 == Set::Planes {
                        let matrix = format!("{matrix:?}");
                        inputs.push(Input::bytes(format!("matrix:{name}"), matrix.as_bytes()));
                    }
                }
                None => {
                    inputs.push(Input::bytes(format!("texels:{name}"), &texels(format).0));
                }
            }
        }
        if self.0 == Set::Formats {
            inputs.push(Input::bytes("view", &view().words()));
        }
        for (name, spec) in samplers() {
            inputs.push(Input::bytes(format!("sampler:{name}"), &spec.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: self.entry(),
        };
        let library = fixture.library(side, sites, "library")?;
        let pipeline = side.compute_pipeline(library, fixture.entry);
        let pipeline = made(sites, "pipeline", pipeline)?;
        let at = made(sites, "points", side.buffer(&points()))?;
        let mut states = Vec::new();
        for (name, spec) in samplers() {
            let state = made(sites, &format!("sampler:{name}"), side.sampler(&spec))?;
            states.push((name, state));
        }
        for source in self.sources() {
            let texture = self.source(side, sites, source)?;
            for &(sampler, state) in sampled(source.1, &states) {
                let row = format!("{}/{sampler}", source.0);
                let site = |site: &str| format!("{row}/{site}");
                let output = side.buffer(&[FILL; OUTPUT_BYTES]);
                let output = made(sites, &site("output"), output)?;
                // The points stand at buffer 0 too where the kernel takes no argument buffer.
                let first = match self.1 {
                    Route::Slots => at,
                    Route::Handles => {
                        let slots = [
                            ArgumentSlot::Texture(texture),
                            ArgumentSlot::Texture(texture),
                            ArgumentSlot::Sampler(state),
                        ];
                        made(
                            sites,
                            &site("argument-buffer"),
                            side.argument_buffer(&slots),
                        )?
                    }
                };
                let buffers = [first, at, output];
                let (textures, held) = ([texture, texture], [state]);
                let bound = match self.1 {
                    Route::Slots => Bindings::new(&textures, &buffers).sampled(&held),
                    Route::Handles => Bindings::new(&[], &buffers),
                };
                let grid = [THREADS, 1, 1];
                let sent = side.dispatch_threads(pipeline, &bound, &[], grid, [ALONG, 1, 1]);
                let sent = made(sites, &site("dispatch"), sent)?;
                let status = made(sites, &site("status"), side.wait(sent))?;
                if status != Value::unit_variant("Completed") {
                    return Err(Abort {
                        at: site("status"),
                        failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
                    });
                }
                let read = side.read_buffer(output, 0, OUTPUT_BYTES);
                let read = made(sites, &site("read-back"), read)?;
                let mut node = Node::branch(row.clone(), Vec::new());
                let compared = (ACCESSES.into_iter().enumerate())
                    .filter(|(_, access)| COMPARED.contains(access));
                for (i, access) in compared {
                    let steps = steps(source.1, access);
                    let along = steps.len() as u32;
                    let results: Vec<u8> = (read.as_chunks::<16>().0.iter())
                        .skip(i)
                        .step_by(ACCESSES.len())
                        .zip(0..THREADS)
                        .filter(|(_, at)| {
                            [at % ALONG, at / ALONG]
                                .iter()
                                .all(|step| steps.contains(step))
                        })
                        .flat_map(|(result, _)| result)
                        .copied()
                        .collect();
                    let layout = ByteLayout::rows(
                        along,
                        Element::F32,
                        along * 4,
                        along * 16,
                        Gaps::Compared,
                    );
                    node = node.with(Node::leaf(access, Observed::bytes(results, layout)));
                }
                sites.push(node);
            }
        }
        Ok(())
    }
}

/// Texture buffers read at a slot and through an argument buffer.
struct BufferRoutes;

/// The fixture that reads and writes texture buffers, and its kernels by the name of their sites:
/// through slots and through an argument buffer.
const BUFFERS: &str = "tb_word_formats";
const KERNELS: [(&str, &str, Route); 2] = [
    ("slots", "tb_word_formats", Route::Slots),
    ("handles", "tb_word_formats_args", Route::Handles),
];

/// The formats of the texture buffers, each of four bytes a texel.
const PACKED: [(&str, PixelFormat); 3] = [
    ("rgb10a2", PixelFormat::RGB10A2Unorm),
    ("rg11b10", PixelFormat::RG11B10Float),
    ("rgb9e5", PixelFormat::RGB9E5Float),
];

/// The texels of each, and the threads: two read past them.
const TEXELS: u32 = 14;
const READS: u32 = TEXELS + 2;

/// The words of the texels of `format`: of `RGB10A2Unorm`, each texel's channels a pattern of its own
/// of 0 and 1, which every device converts alike; of the others, any words, with one bit of each
/// exponent of `RG11B10Float` clear, so that no field is an infinity or a NaN.
fn packed_words(format: PixelFormat) -> Vec<u8> {
    let ones = |at: u32| {
        [0x3ff, 0x3ff << 10, 0x3ff << 20, 3 << 30]
            .into_iter()
            .enumerate()
            .fold(0u32, |word, (bit, channel)| match at >> bit & 1 {
                1 => word | channel,
                _ => word,
            })
    };
    (0..TEXELS)
        .map(|at| match format {
            PixelFormat::RGB10A2Unorm => ones(at + 1),
            _ => 0x9e37_79b9u32.wrapping_mul(at * 2 + 1) & 0xbfef_ffbf,
        })
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The values the threads write: four floats each, exact.
fn written() -> Vec<u8> {
    (0..READS * 4)
        .flat_map(|at| (at as f32 * 0.25 - 3.0).to_le_bytes())
        .collect()
}

impl Case for BufferRoutes {
    fn name(&self) -> &'static str {
        "texture-routes-buffers"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(BUFFERS, &KERNELS.map(|(_, entry, _)| entry))
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("kernels", BUFFERS)?;
        inputs.push(Input::bytes("values", &written()));
        for (name, format) in PACKED {
            let words = format.as_raw().to_le_bytes();
            inputs.push(Input::bytes(format!("format:{name}"), &words));
            inputs.push(Input::bytes(
                format!("texels:{name}"),
                &packed_words(format),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let values = made(sites, "values", side.buffer(&written()))?;
        for (route, entry, how) in KERNELS {
            let fixture = Fixture {
                name: BUFFERS,
                entry,
            };
            let library = fixture.library(side, sites, &format!("library:{route}"))?;
            let pipeline = side.compute_pipeline(library, entry);
            let pipeline = made(sites, &format!("pipeline:{route}"), pipeline)?;
            for (name, format) in PACKED {
                let site = |site: &str| format!("{name}/{route}/{site}");
                let row = u64::from(TEXELS) * 4;
                let words = side.buffer(&packed_words(format));
                let words = made(sites, &site("texels"), words)?;
                let source = TextureRequest::texel_buffer(format.as_raw(), TEXELS, words, 0, row);
                let source = made(sites, &site("source"), side.texture(&source))?;
                let row = u64::from(TEXELS) * 16;
                let target = |side: &mut dyn Side, sites: &mut Sites, what: &str, usage| {
                    let held = side.buffer(&vec![FILL; row as usize]);
                    let held = made(sites, &site(&format!("{what}-buffer")), held)?;
                    let float = PixelFormat::RGBA32Float.as_raw();
                    let request = TextureRequest::texel_buffer(float, TEXELS, held, 0, row);
                    let texture = side.texture(&request.used(usage));
                    Ok::<_, Abort>((held, made(sites, &site(what), texture)?))
                };
                let (stored, into) = target(side, sites, "target", TextureUsage::SHADER_WRITE)?;
                let both = TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE);
                let (_, through) = target(side, sites, "read-write", both)?;
                let length = READS as usize * 16;
                let reads = made(sites, &site("reads"), side.buffer(&vec![FILL; length]))?;
                let other = made(sites, &site("other"), side.buffer(&vec![FILL; length]))?;
                let widths = made(sites, &site("widths"), side.buffer(&[FILL; 12]))?;
                let textures = [source, into, through];
                let slots = [ArgumentSlot::Texture(source), ArgumentSlot::Texture(into)];
                let arguments = made(
                    sites,
                    &site("argument-buffer"),
                    side.argument_buffer(&slots),
                )?;
                let buffers = [values, reads, other, widths, arguments];
                let bound = match how {
                    Route::Slots => Bindings::new(&textures, &buffers[..4]),
                    Route::Handles => Bindings::new(&[], &buffers),
                };
                let sent = side.dispatch_threads(pipeline, &bound, &[], [READS, 1, 1], [4, 1, 1]);
                let sent = made(sites, &site("dispatch"), sent)?;
                let status = made(sites, &site("status"), side.wait(sent))?;
                if status != Value::unit_variant("Completed") {
                    return Err(Abort {
                        at: site("status"),
                        failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
                    });
                }
                for (what, buffer, length, element) in [
                    ("read", reads, length, Element::F32),
                    ("written", stored, row as usize, Element::F32),
                    ("width", widths, 8, Element::U32),
                ] {
                    let held = side.read_buffer(buffer, 0, length);
                    let held = made(sites, &site(&format!("{what}-back")), held)?;
                    let layout = ByteLayout::buffer(0, length as u64, element);
                    sites.push(Node::leaf(site(what), Observed::bytes(held, layout)));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metal's recorded value of each compared access of each row of `case`.
    fn recorded(case: &TextureRoutes) -> Vec<(String, &'static str, Value)> {
        let name = case.name();
        let recording = crate::recording::read(name).unwrap_or_else(|why| panic!("{name}: {why}"));
        let outcome = &recording.answers[0].outcomes[0];
        let mut values = Vec::new();
        for (source, format) in case.sources() {
            for (sampler, _) in sampled(format, &samplers()) {
                let row = format!("{source}/{sampler}");
                let node = (outcome.transcript.root.child(&row))
                    .unwrap_or_else(|| panic!("{name}: {row}"));
                for access in COMPARED {
                    let leaf = (node.child(access)).unwrap_or_else(|| panic!("{row}: {access}"));
                    values.push((row.clone(), access, leaf.observed.value.clone()));
                }
            }
        }
        values
    }

    /// The two routes answer one value: Metal's recording of each case holds the other's bytes.
    #[test]
    fn metal_answers_the_two_routes_alike() {
        for set in [Set::Formats, Set::Planes] {
            let of = |route| recorded(&TextureRoutes(set, route));
            assert_eq!(of(Route::Slots), of(Route::Handles), "{set:?}");
        }
    }

    /// Each matrix answers texels of its own, so a surface read under another one is seen.
    #[test]
    fn metal_reads_each_matrix_as_its_own() {
        let recorded = recorded(&TextureRoutes(Set::Planes, Route::Slots));
        let read = |name: &str| {
            let row = format!("{name}/clamped");
            let found = recorded
                .iter()
                .find(|(at, access, _)| *at == row && *access == "read");
            found.unwrap_or_else(|| panic!("{row}")).2.clone()
        };
        for ostype in ["420f-srgb", "444f-srgb", "xf20-srgb"] {
            let of = ["601", "709", "2020"].map(|matrix| read(&format!("{ostype}-{matrix}")));
            assert!(
                of[0] != of[1] && of[1] != of[2] && of[0] != of[2],
                "{ostype}"
            );
        }
    }

    /// The bytes of each texture are its rows', none short.
    #[test]
    fn every_format_s_texels_fill_its_rows() {
        for (name, format) in SOURCES {
            let (bytes, row) = texels(format);
            assert_eq!(bytes.len() as u32, row * N, "{name}");
        }
    }
}
