//! What a render pipeline's colour formats bake into its translated fragment module: the
//! fragment and vertex modules of two pipelines of the same functions that differ only in colour
//! format, word for word.
//!
//! - On the Radeon 780M's profile, at the default rounding (`TowardZero`), the fixture's `float4`
//!   and `half4` fills compiled for a `BGRA8Unorm` attachment and for an `RGBA16Float` one have
//!   the same fragment module, word for word, and the same vertex module. Neither rounds in the
//!   shader, so the two take one colour-write map (`LoweringInputs::color_writes`, every channel
//!   the device's conversion) and one lowering; the notes of each format's conversion are its
//!   pipeline's (`Linked::fragment_notes`).
//! - The module differs where the format or the rounding mode lowers to other code: a `float4`
//!   into `RGBA16Float` under `NearestEven`, which rounds each channel in the shader; the
//!   rotated `ARGB8Unorm`, whose output is rotated into its image; a word attachment
//!   (`A1BGR5Unorm` on the RTX 5080's profile, which samples it and does not render it), whose
//!   output is one `uint`; and an `int4` into `RGBA8Sint` against `RGBA8Uint`, declared `int`
//!   against `uint`.
//!
//! A characterisation: it pins what the module bakes in, which the sharing of one lowering between
//! such pipelines rests on. `llvm-as` assembles the fixture; without it the
//! test skips visibly.

use crate::budget::Budget;
use crate::device::Device;
use crate::library::Library;
use crate::metal::{PixelFormat, TextureWriteRoundingMode};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::testing::{device, engine_dir, llvm_assemble, AssembleError};
use crate::vk;

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("rt6_samples.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected rt6_samples.ll: {why}"),
    }
}

/// The vertex and fragment modules' words of the fixture's `rt6_fill_vertex` and `fragment`,
/// compiled on `dev` for one colour attachment of `pf` at `rounding`.
fn modules(
    dev: &Device,
    library: &Library,
    fragment: &str,
    pf: PixelFormat,
    rounding: TextureWriteRoundingMode,
) -> [Vec<u32>; 2] {
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
    d.fragment = Some(function(fragment));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
    d.texture_write_rounding_mode = rounding;
    let what = format!("{fragment} {pf:?} {rounding:?}");
    let pipe = dev
        .compile_render_pipeline(&d, &Budget::standard())
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    [vk::ShaderStage::VERTEX, vk::ShaderStage::FRAGMENT].map(|stage| {
        let module = pipe.stages.iter().find(|m| m.stage == stage);
        module
            .unwrap_or_else(|| panic!("{what}: {stage:?}"))
            .spirv
            .to_vec()
    })
}

/// The `float4` and `half4` fills for `BGRA8Unorm` and for `RGBA16Float` at the default rounding
/// on the 780M's profile: the same vertex and fragment modules (the module docs).
#[test]
fn a_fragment_for_bgra8_and_for_rgba16float_is_one_module() {
    let Some(bc) = fixture() else {
        return;
    };
    let library = Library::from_air(&bc).expect("library");
    let dev = device("amd-780m-hawkpoint-radv");
    let toward = TextureWriteRoundingMode::TowardZero;
    for fragment in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
        let [bgra_vertex, bgra] =
            modules(&dev, &library, fragment, PixelFormat::BGRA8Unorm, toward);
        let [half_vertex, half] =
            modules(&dev, &library, fragment, PixelFormat::RGBA16Float, toward);
        assert_eq!(bgra, half, "{fragment}: the fragment modules");
        assert_eq!(bgra_vertex, half_vertex, "{fragment}: the vertex modules");
    }
}

/// Each format or rounding that lowers to other code gives another fragment module than
/// `BGRA8Unorm`'s, or than its unsigned twin's (the module docs).
#[test]
fn a_fragment_for_a_format_that_lowers_otherwise_is_another_module() {
    let Some(bc) = fixture() else {
        return;
    };
    let library = Library::from_air(&bc).expect("library");
    let radv = device("amd-780m-hawkpoint-radv");
    let nvidia = device("nvidia-rtx5080-laptop");
    let toward = TextureWriteRoundingMode::TowardZero;
    let nearest = TextureWriteRoundingMode::NearestEven;
    let float4 = "rt6_fill_rgba32float";
    let cases = [
        (
            "a half rounded to nearest even",
            &radv,
            float4,
            (PixelFormat::BGRA8Unorm, toward),
            (PixelFormat::RGBA16Float, nearest),
        ),
        (
            "a rotated format",
            &radv,
            float4,
            (PixelFormat::BGRA8Unorm, toward),
            (PixelFormat::ARGB8Unorm, toward),
        ),
        (
            "a word attachment",
            &nvidia,
            float4,
            (PixelFormat::BGRA8Unorm, toward),
            (PixelFormat::A1BGR5Unorm, toward),
        ),
        (
            "a signed integer format",
            &radv,
            "rt6_fill_rgba8sint",
            (PixelFormat::RGBA8Uint, toward),
            (PixelFormat::RGBA8Sint, toward),
        ),
    ];
    for (what, dev, fragment, (one, one_rounding), (other, other_rounding)) in cases {
        let [_, a] = modules(dev, &library, fragment, one, one_rounding);
        let [_, b] = modules(dev, &library, fragment, other, other_rounding);
        assert_ne!(a, b, "{what}: {fragment} for {one:?} and for {other:?}");
    }
}
