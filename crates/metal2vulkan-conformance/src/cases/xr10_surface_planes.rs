//! `RGB10A8_2P_XR10` over a `b3a8` surface: what a kernel's `read()` of each texel and its
//! `gather()` of alpha answer of a texture of the format made over the surface's first plane.
//!
//! Metal makes such a texture over an IOSurface (`newTextureWithDescriptor:iosurface:plane:`) and
//! reads both of the surface's planes: the first holds a colour word a texel, `BGR10_XR`'s three
//! 10-bit codes, and the second an alpha byte a texel, both at the texture's size
//! (`metal_surface::planes_of`). The runtime makes it over a buffer standing for the surface
//! (`Buffer::new_ycbcr_texture`): its colour plane a texture over the first plane, and its alpha
//! plane an `R8Unorm` image over the second, the element of the second-plane array a function
//! lowered for the format reads its alpha from (`metal::format::second_plane`).
//!
//! The surface is 12 by 6 texels, each plane's rows 64 bytes apart, the alpha plane directly
//! below the colour words. Every code and alpha byte is noise; each colour word's top two bits are
//! zero.
//!
//! - [`READS`] reads every texel through `fpv_swz_read`: red, green and blue the codes' values,
//!   alpha the byte over 255.
//! - [`VIEWED`] reads every texel the same way through a view of the texture in its own format, which
//!   takes both planes as the texture does. Its codes and alpha bytes are those of 0 and 1 alone,
//!   which every device reads exactly.
//! - [`GATHERS`] gathers alpha through `fpv_swz_gather_w` at positions a third of a texel apart,
//!   from a texel before the texture to a texel past it, under a linear sampler state clamped to
//!   the edge: each of the footprint's four texels' alpha bytes, which the alpha plane's element
//!   holds in every lane.
//!
//! # Why it cannot fault a GPU
//!
//! One surface of 768 bytes, at most one sampler state and one dispatch of at most 1,008 threads,
//! with no loop.

use super::ycbcr_plane_samples::{
    layout, positions, texels, Random, BLANK, COLUMNS, FIXTURE, GATHER_ENTRIES, GROUP, H,
    READ_ENTRY, ROWS, W,
};
use crate::allowance::Allowance;
use crate::case::{
    made, Abort, Bindings, Case, Failure, Input, MetalSource, PlaneTexture, SamplerSpec, Side,
};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, SamplerAddressMode, SamplerMinMagFilter};

/// The reads case's name.
pub const READS: &str = "xr10-surface-planes";

/// The name of the case that reads through a view.
pub const VIEWED: &str = "xr10-surface-planes-view";

/// The alpha gathers case's name.
pub const GATHERS: &str = "xr10-surface-planes-gather-w";

/// The surface's OSType: CoreVideo's 10-bit RGB with an 8-bit alpha plane.
const OSTYPE: [u8; 4] = *b"b3a8";

/// The texture's format.
const FORMAT: PixelFormat = PixelFormat::RGB10A82PXR10;

/// The bytes between rows of either plane.
const ROW: u64 = 64;

/// The alpha plane's first byte.
const ALPHA_AT: u64 = ROW * H;

/// The surface buffer's length: the alpha plane's rows end it.
const LENGTH: u64 = ALPHA_AT + ROW * H;

/// The seed of the surface's codes and bytes.
const SEED: u64 = 11;

/// The range and matrix the runtime's make takes beside the surface, which a texture of the
/// format does not read.
const CONVERSION: (YCbCrRange, YCbCrMatrix) = (YCbCrRange::Full, YCbCrMatrix::Bt601);

/// One case: the reads, of the texture or of a view of it, or the alpha gathers.
pub struct Xr10SurfacePlanes {
    name: &'static str,
    gather: bool,
    view: bool,
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    [
        (READS, false, false),
        (GATHERS, true, false),
        (VIEWED, false, true),
    ]
    .map(|(name, gather, view)| Box::new(Xr10SurfacePlanes { name, gather, view }) as Box<dyn Case>)
    .into()
}

/// The view of the texture in its own format, over its one level and slice.
fn view() -> TextureRequest<'static> {
    TextureRequest::read_2d(FORMAT.as_raw(), W as u32, H as u32)
}

/// The bytes of the surface: each texel's colour word, little-endian, its red, green and blue
/// noise codes from bit 20, bit 10 and bit 0 and its top two bits zero, then each texel's alpha
/// byte, noise, every byte past a plane's texels `0xa5`.
fn surface_bytes() -> Vec<u8> {
    let mut random = Random(SEED);
    let mut code = || (u32::from(random.next()) << 2) | u32::from(random.next() >> 6);
    let mut bytes = vec![0xa5; LENGTH as usize];
    for y in 0..H {
        for x in 0..W {
            let word = (code() << 20) | (code() << 10) | code();
            let at = (y * ROW + 4 * x) as usize;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    for y in 0..H {
        for x in 0..W {
            bytes[(ALPHA_AT + y * ROW + x) as usize] = random.next();
        }
    }
    bytes
}

/// The bytes of the surface the view is of: as [`surface_bytes`], each code [`ZERO_CODE`]'s or
/// [`ONE_CODE`]'s and each alpha byte 0 or 255 by the noise's low bit.
fn exact_bytes() -> Vec<u8> {
    let mut bytes = surface_bytes();
    let code = |noise: u32| match noise & 1 {
        0 => ZERO_CODE,
        _ => ONE_CODE,
    };
    for y in 0..H {
        for x in 0..W {
            let at = (y * ROW + 4 * x) as usize;
            let word = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
            let exact = (code(word >> 22) << 20) | (code(word >> 12) << 10) | code(word >> 2);
            bytes[at..at + 4].copy_from_slice(&exact.to_le_bytes());
            let alpha = (ALPHA_AT + y * ROW + x) as usize;
            bytes[alpha] = if bytes[alpha] & 1 == 0 { 0 } else { 0xff };
        }
    }
    bytes
}

/// The `BGR10_XR` codes of 0 and 1.
const ZERO_CODE: u32 = 384;
const ONE_CODE: u32 = 894;

impl Xr10SurfacePlanes {
    /// The surface's bytes.
    fn surface(&self) -> Vec<u8> {
        match self.view {
            false => surface_bytes(),
            true => exact_bytes(),
        }
    }

    /// The kernel the case runs, and the columns and rows of its dispatch's results.
    fn dispatch(&self) -> (&'static str, u64, u64) {
        match self.gather {
            false => (READ_ENTRY, W, H),
            true => (GATHER_ENTRIES[3], COLUMNS, ROWS),
        }
    }

    /// The sampler state the gathers take.
    fn sampler(&self) -> Option<SamplerSpec> {
        self.gather.then(|| {
            SamplerSpec::filtered(SamplerMinMagFilter::Linear)
                .addressed(SamplerAddressMode::ClampToEdge)
        })
    }
}

impl Case for Xr10SurfacePlanes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // A sample through the fixture's runtime sampler slot announces `pixel-sampler-scaling`
        // (`crate::replay::pixel_sampler_scaling_notice` holds why), a declaration at the notices
        // site alone: every value still compares exactly.
        match self.gather {
            true => vec![crate::replay::pixel_sampler_scaling_notice()],
            false => Vec::new(),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let (entry, _, _) = self.dispatch();
        let fixture = Fixture {
            name: FIXTURE,
            entry,
        };
        fixture.shaders(&[entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let (entry, _, _) = self.dispatch();
        let fixture = Fixture {
            name: FIXTURE,
            entry,
        };
        let mut inputs = vec![
            Input {
                name: "air:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("ostype", &OSTYPE),
            Input::bytes("format", &FORMAT.as_raw().to_le_bytes()),
            Input::bytes("surface", &self.surface()),
        ];
        match self.sampler() {
            None => inputs.push(Input::bytes("texels", &texels())),
            Some(sampler) => {
                inputs.push(Input::bytes("sampler", &sampler.words()));
                inputs.push(Input::bytes("positions", &positions()));
            }
        }
        if self.view {
            inputs.push(Input::bytes("view", &view().words()));
        }
        inputs.push(Input::bytes("buffer:blank", &[BLANK]));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let (entry, columns, rows) = self.dispatch();
        let fixture = Fixture {
            name: FIXTURE,
            entry,
        };
        let library = fixture.library(side, sites, "library")?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, entry))?;
        let sampler = match &self.sampler() {
            None => None,
            Some(spec) => Some(made(sites, "sampler", side.sampler(spec))?),
        };
        let at = match self.gather {
            false => texels(),
            true => positions(),
        };
        let at = made(sites, "positions", side.buffer(&at))?;
        let surface = made(sites, "surface", side.buffer(&self.surface()))?;
        let texture = made(
            sites,
            "texture",
            side.plane_texture(
                surface,
                &PlaneTexture {
                    ostype: Some(OSTYPE),
                    format: FORMAT.as_raw(),
                    size: [W as u32, H as u32],
                    plane: 0,
                    planes: [(0, ROW), (ALPHA_AT, ROW)],
                    conversion: Some(CONVERSION),
                },
            ),
        )?;
        let texture = match self.view {
            false => texture,
            true => made(sites, "view", side.texture(&view().viewing(texture)))?,
        };
        let threads = columns * rows;
        let length = threads as usize * 16;
        let output = made(sites, "output", side.buffer(&vec![BLANK; length]))?;
        let textures = [texture];
        let buffers = [output, at];
        let samplers: Vec<_> = sampler.into_iter().collect();
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch_threads(
                pipeline,
                &Bindings::new(&textures, &buffers).sampled(&samplers),
                &[],
                [threads as u32, 1, 1],
                [GROUP, 1, 1],
            ),
        )?;
        let status = made(sites, "status", side.wait(command_buffer))?;
        if status != Value::unit_variant("Completed") {
            return Err(Abort {
                at: "status".to_owned(),
                failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
            });
        }
        let bytes = made(sites, "read-back", side.read_buffer(output, 0, length))?;
        sites.push(Node::leaf(
            "texels",
            Observed::bytes(bytes, layout(columns, rows)),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The surface holds each texel's colour word with its top bits zero, and its alpha byte,
    /// each plane within its rows, and nothing else but the fill.
    #[test]
    fn the_surface_holds_twelve_by_six_words_and_alpha_bytes() {
        let bytes = surface_bytes();
        assert_eq!(bytes.len() as u64, LENGTH);
        for y in 0..H {
            for x in 0..W {
                let at = (y * ROW + 4 * x) as usize;
                let word = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("a word"));
                assert_eq!(word >> 30, 0, "texel ({x}, {y})'s top bits");
            }
            for past in 4 * W..ROW {
                assert_eq!(bytes[(y * ROW + past) as usize], 0xa5);
            }
            for past in W..ROW {
                assert_eq!(bytes[(ALPHA_AT + y * ROW + past) as usize], 0xa5);
            }
        }
    }
}
