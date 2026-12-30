//! **`mesh-draws-beside-a-padded-plane`**: mesh draws that reach something through an argument buffer
//! while a padded 10-bit plane (`RG10Unorm_X12`) lives that nothing they reach names.
//!
//! No Vulkan format holds that format's ten significant bits, so a function that may read one
//! through a handle runs a content that decodes it, which a runtime that lowers a mesh state once
//! has none of: it refuses such a draw while a plane lives. These two reach no texture through a
//! handle that could be one, and draw what they draw without it:
//!
//! | row | through the argument buffer | beside the plane |
//! |---|---|---|
//! | `a-sampler` | a sampler of a border, for the texture at a slot | a texture of `BGR10_XR`, past whose edge such a sampler reads a border of its own |
//! | `a-texture-buffer` | a texture buffer read through a swizzle, by every stage | |
//!
//! Nothing here can fault a GPU: one triangle a pass, read-only textures and no loop. A read past
//! the texture buffers' width is one Metal defines.

use super::texel_swizzle_stages;
use crate::case::{Abort, ArgumentSlot, Case, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, RenderPass, RenderStep, RenderWork, StageFunction,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
};

const NAME: &str = "mesh-draws-beside-a-padded-plane";
const SAMPLER: &str = "a-sampler";

/// The side of every texture here, and of the target.
const SIDE: u32 = 4;
const TARGET: u32 = 8;

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    // The plane's own, which its texture carries, and the sampler's of an argument buffer.
    let scene = Scene::new(NAME, rows).announcing(&[
        Degradation::BicubicFilterArithmetic,
        Degradation::ArgumentPixelSamplerScaling,
    ]);
    vec![Box::new(scene)]
}

/// Whether channel `c` (red first) of texel `(x, y)` of the texture sampled is 1, not 0.
fn one(x: u32, y: u32, c: u32) -> bool {
    0x6b2d_95c3 >> ((x + 3 * y + 5 * c) % 32) & 1 == 1
}

/// A texture of `format`, 4 bytes a texel, that holds `bytes`.
fn texture(b: &mut Bench<'_>, format: PixelFormat, bytes: &[u8]) -> Result<Handle, Abort> {
    let uploads = [Upload::level_0([SIDE; 2], SIDE * 4, SIDE, bytes)];
    b.texture(&TextureRequest::read_2d(format.as_raw(), SIDE, SIDE).loaded(&uploads))
}

/// Textures of `formats`, held by an argument buffer no draw binds: they live, and a handle may
/// name them.
fn alive(b: &mut Bench<'_>, formats: &[PixelFormat]) -> Result<(), Abort> {
    let zeros = [0; (4 * SIDE * SIDE) as usize];
    let slots = (formats.iter())
        .map(|&format| Ok(ArgumentSlot::Texture(texture(b, format, &zeros)?)))
        .collect::<Result<Vec<_>, Abort>>()?;
    b.arguments(&slots).map(|_| ())
}

fn rows(b: &mut Bench<'_>) {
    b.row(SAMPLER, |b| {
        alive(b, &[PixelFormat::RG10UnormX12, PixelFormat::BGR10XR])?;
        let bytes: Vec<u8> = (0..SIDE * SIDE * 4)
            .map(|at| u8::from(one(at / 4 % SIDE, at / 4 / SIDE, at % 4)) * 255)
            .collect();
        let texture = texture(b, PixelFormat::RGBA8Unorm, &bytes)?;
        let border = SamplerSpec::filtered(SamplerMinMagFilter::Nearest)
            .addressed(SamplerAddressMode::ClampToBorderColor)
            .bordered(SamplerBorderColor::OpaqueWhite)
            .for_argument_buffer();
        let sampler = b.sampler(&border)?;
        let colors = [ColorState::new(PixelFormat::RGBA32Float)];
        let (meshes, fragments) = (
            b.library("mesh_depth_bias")?,
            b.library("sas_slot_argument_sampler")?,
        );
        let state = MeshPipelineSpec::new(
            StageFunction::of(meshes, "mesh_depth_bias_triangle"),
            StageFunction::of(fragments, "sas_fragment"),
            &colors,
        );
        let target = b.target(&TargetSpec::read(PixelFormat::RGBA32Float, [TARGET; 2]))?;
        let steps = vec![
            RenderStep::Pipeline(b.mesh_pipeline_of("mesh_depth_bias", &state)?),
            RenderStep::FragmentTexture { texture, index: 0 },
            RenderStep::fragment_buffer(b.arguments(&[ArgumentSlot::Sampler(sampler)])?, 0),
            RenderStep::DrawMeshThreadgroups {
                groups: [1; 3],
                mesh: [3, 1, 1],
            },
        ];
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.5; 4])]);
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        b.shows_texels("drawn", target, [TARGET; 2], Element::F32, 4)
    });
    b.row("a-texture-buffer", |b| {
        alive(b, &[PixelFormat::RG10UnormX12])?;
        texel_swizzle_stages::swizzled_mesh_draw(b)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Value;

    /// The fragment samples its own texture at the square of its position, or reads the border past
    /// the edge, whatever else lives.
    #[test]
    fn metals_draw_samples_its_own_texture() {
        let transcript = only_outcome(NAME);
        let site = (transcript.root.child(SAMPLER)).and_then(|row| row.child("drawn"));
        let Value::Bytes(drawn) = &site.expect("the site").observed.value else {
            panic!("no bytes");
        };
        let drawn: Vec<f32> = (drawn.as_chunks::<4>().0.iter())
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        // `sas_fragment`'s coordinate, a thirty-second of the square, in texels.
        let texel = |at: u32| ((at as f32 + 0.5).powi(2) / 32.0 * SIDE as f32) as u32;
        let model: Vec<f32> = (0..TARGET * TARGET)
            .flat_map(|at| {
                let (x, y) = (texel(at % TARGET), texel(at / TARGET));
                let inside = x < SIDE && y < SIDE;
                [0, 1, 2, 3].map(|c| f32::from(u8::from(!inside || one(x, y, c))))
            })
            .collect();
        assert_eq!(drawn, model);
        assert!(model.contains(&0.0), "a texel of the texture shows");
    }
}
