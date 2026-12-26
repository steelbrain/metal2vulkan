//! Views of a texture over a surface's plane in the other formats of its texels' bytes.
//!
//! | case | what it holds |
//! |---|---|
//! | `surface-plane-views` | of a texture over each plane of the surfaces of [`super::surface_textures`], made for pixel format views and filled by `replaceRegion:`: a kernel's `read()` of every texel through a view in each format of [`FORMATS`] |
//! | `surface-plane-views-nvidia` | the same, the runtime's surfaces made by NVIDIA's decoder's route |
//!
//! Each byte is below `0x40`, so every 16-bit float is finite. No view is of an sRGB format, whose
//! decode is the device's own.
//!
//! Each row makes what it needs itself, and a call that does not answer is recorded at its row,
//! with the rest of the case after it. Nothing here can fault a GPU: every texel read lies inside
//! its texture, every dispatch has a thread a texel, and nothing loops.

use super::surface_textures::{one_plane, texels, two_plane};
use crate::case::{
    made, probe, Abort, Bindings, Case, Handle, Input, MetalSource, Side, SurfaceRoute,
    SurfaceTexture,
};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// The kernel that reads a texel a thread, at positions a buffer gives.
const READER: Fixture = Fixture {
    name: "fpv_swizzled_reads",
    entry: "fpv_swz_read",
};

/// The formats a texture of each plane's own is viewed in.
const FORMATS: [(PixelFormat, &[(&str, PixelFormat)]); 6] = {
    use PixelFormat as P;
    [
        (
            P::BGRA8Unorm,
            &[
                ("rgba8", P::RGBA8Unorm),
                ("rgba8-snorm", P::RGBA8Snorm),
                ("rgb10a2", P::RGB10A2Unorm),
                ("rg16-float", P::RG16Float),
            ],
        ),
        (P::RGBA16Float, &[("rgba16", P::RGBA16Unorm)]),
        (P::R8Unorm, &[("r8-snorm", P::R8Snorm)]),
        (
            P::RG8Unorm,
            &[("rg8-snorm", P::RG8Snorm), ("r16-float", P::R16Float)],
        ),
        (
            P::R16Unorm,
            &[("rg8", P::RG8Unorm), ("r16-float", P::R16Float)],
        ),
        (
            P::RG16Unorm,
            &[("rgba8", P::RGBA8Unorm), ("rg16-float", P::RG16Float)],
        ),
    ]
};

/// One case: every surface, made by `route` on the runtime's side.
pub struct SurfaceViews {
    name: &'static str,
    route: SurfaceRoute,
}

/// Every case of the family.
pub fn all() -> [SurfaceViews; 2] {
    [
        SurfaceViews {
            name: "surface-plane-views",
            route: SurfaceRoute::VaApi,
        },
        SurfaceViews {
            name: "surface-plane-views-nvidia",
            route: SurfaceRoute::Nvidia,
        },
    ]
}

/// The usage of each texture over a plane.
const VIEWED: TextureUsage = TextureUsage::SHADER_READ.union(TextureUsage::PIXEL_FORMAT_VIEW);

/// Each surface's plane, by name, its texture made for views in other formats.
fn surfaces(route: SurfaceRoute) -> Vec<(&'static str, SurfaceTexture)> {
    let v420 = [PixelFormat::R8Unorm, PixelFormat::RG8Unorm];
    let x420 = [PixelFormat::R16Unorm, PixelFormat::RG16Unorm];
    let planes = [
        ("bgra", one_plane(*b"BGRA", PixelFormat::BGRA8Unorm, 4, 256)),
        (
            "rgha",
            one_plane(*b"RGhA", PixelFormat::RGBA16Float, 8, 512),
        ),
        ("420v-luma", two_plane(*b"420v", v420, (1, 64), 0, route)),
        ("420v-chroma", two_plane(*b"420v", v420, (1, 64), 1, route)),
        ("x420-luma", two_plane(*b"x420", x420, (2, 128), 0, route)),
        ("x420-chroma", two_plane(*b"x420", x420, (2, 128), 1, route)),
    ];
    let viewed = |(name, surface)| {
        let surface = SurfaceTexture {
            rendered: false,
            viewed: true,
            route,
            ..surface
        };
        (name, surface)
    };
    planes.map(viewed).into()
}

/// Each texel's position in a texture of `size`, as the reading kernel takes them.
fn positions(size: [u32; 2]) -> Vec<u8> {
    let texel = |at: u32| [at % size[0], at / size[0]];
    (0..size[0] * size[1])
        .flat_map(texel)
        .flat_map(u32::to_le_bytes)
        .collect()
}

const fn absent(_: &Handle) -> Value {
    Value::Absent
}

/// Every texel of the texture over `surface`'s plane, through each of its views.
fn plane(
    side: &mut dyn Side,
    sites: &mut Sites,
    pipeline: Handle,
    (name, surface): (&str, &SurfaceTexture),
) -> Option<()> {
    let laid = surface.planes[surface.plane as usize];
    let [width, height] = laid.size;
    let threads = width * height;
    let texture = side.surface_texture(surface);
    let texture = probe(sites, &format!("{name}/texture"), texture, absent)?;
    let pitch = width * laid.texel as u32;
    let put = side.replace_region(texture, laid.size, pitch, &texels(&laid));
    probe(sites, &format!("{name}/replace"), put, |()| Value::Absent)?;
    let at = side.buffer(&positions(laid.size));
    let at = probe(sites, &format!("{name}/positions"), at, absent)?;
    for (view, format) in formats(laid.format) {
        let row = format!("{name}-as-{view}");
        let request = TextureRequest::read_2d(format.as_raw(), width, height).viewing(texture);
        let made = side.texture(&request);
        let Some(view) = probe(sites, &format!("{row}/view"), made, absent) else {
            continue;
        };
        let out = side.zeroed_buffer(16 * threads as usize);
        let out = probe(sites, &format!("{row}/out"), out, absent)?;
        let (textures, buffers) = ([view], [out, at]);
        let bindings = Bindings::new(&textures, &buffers);
        let sent = side.dispatch_threads(pipeline, &bindings, &[], [threads, 1, 1], [width, 1, 1]);
        let sent = probe(sites, &format!("{row}/dispatch"), sent, absent)?;
        let ended = side.wait(sent);
        probe(sites, &format!("{row}/status"), ended, Clone::clone)?;
        let bytes = side.read_buffer(out, 0, 16 * threads as usize);
        let bytes = probe(sites, &format!("{row}/read-back"), bytes, |_| Value::Absent)?;
        let layout = ByteLayout::rows(threads, Element::F32, 4, 16, Gaps::Ignored);
        sites.push(Node::leaf(
            format!("{row}/texels"),
            Observed::bytes(bytes, layout),
        ));
    }
    Some(())
}

/// The formats a texture of `of` is viewed in.
fn formats(of: PixelFormat) -> impl Iterator<Item = (&'static str, PixelFormat)> {
    (FORMATS.into_iter())
        .filter(move |(own, _)| *own == of)
        .flat_map(|(_, views)| views.iter().copied())
}

impl Case for SurfaceViews {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        READER.shaders(&[READER.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = READER.inputs()?;
        inputs.push(Input::bytes("usage", &VIEWED.as_raw().to_le_bytes()));
        for (name, surface) in surfaces(self.route) {
            let laid = surface.planes[surface.plane as usize];
            let words = |formats: &[PixelFormat]| -> Vec<u8> {
                (formats.iter())
                    .flat_map(|format| format.as_raw().to_le_bytes())
                    .collect()
            };
            let views: Vec<_> = formats(laid.format).map(|(_, format)| format).collect();
            inputs.push(Input::bytes(format!("{name}/ostype"), &surface.ostype));
            inputs.push(Input::bytes(format!("{name}/layout"), &surface.layout()));
            inputs.push(Input::bytes(format!("{name}/views"), &words(&views)));
            inputs.push(Input::bytes(format!("{name}/texels"), &texels(&laid)));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = READER.library(side, sites, "library")?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, READER.entry),
        )?;
        for (name, surface) in surfaces(self.route) {
            let _ = plane(side, sites, pipeline, (name, &surface));
        }
        Ok(())
    }
}
