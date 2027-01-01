//! A fragment function that fetches a blended 8-bit unorm attachment, in the shape of a
//! CoreAnimation composite of the x86 macOS guest (the owned fixture `engine/fbl_fetch_blend8`,
//! under fast math): color 0 blended with one over one minus the source alpha for color and alpha,
//! color 1 `RGBA16Float` of mask none, the function reading color 0. On every profile, a color
//! input of an `ARGB8Unorm` attachment takes Metal's channels of its image's rotated ones. No GPU
//! is used.

use crate::metal::{BlendFactor, ColorWriteMask, PixelFormat};
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::link::RenderLinkInputs;
use crate::pipeline::testing::{compile_with, engine_dir, fragment_inputs};
use crate::spirv::testing::committed_profiles;

/// Fixture `stem` assembled.
fn assembled(stem: &str) -> Vec<u8> {
    let text =
        std::fs::read_to_string(engine_dir().join(format!("{stem}.ll"))).expect("the fixture");
    metal2vulkan_devtools::llvm_assemble_text(&text)
}

/// The attachments: color 0 of `pf` blended one over one minus the source alpha, added, for
/// color and alpha (the guest's blend), color 1 of mask none.
fn attachments(pf: PixelFormat) -> RenderLinkInputs {
    let mut blended = ColorAttachmentDescriptor::new(pf);
    blended.blending_enabled = true;
    blended.source_rgb_blend_factor = BlendFactor::One;
    blended.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    blended.source_alpha_blend_factor = BlendFactor::One;
    blended.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
    let mut unwritten = ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float);
    unwritten.write_mask = ColorWriteMask::NONE;
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(blended);
    r.color_attachments[1] = Some(unwritten);
    r
}

/// A color input of an `ARGB8Unorm` attachment, whose image holds Metal's channels rotated, takes
/// Metal's on every committed profile: through its element, whose view gives them, by the words of
/// a read of an attachment that holds its channels in Metal's order, and in place by a shuffle of
/// the input attachment's texel.
#[test]
fn a_color_input_of_a_rotated_attachment_takes_metals_channels() {
    let fast = assembled("fbl_fetch_blend8");
    let profiles = committed_profiles().expect("profiles");
    let turned = |words: &[u32]| {
        (crate::pipeline::testing::spirv_insts(words).into_iter())
            .filter(|i| i[0] & 0xffff == crate::spv::Op::VectorShuffle as u32)
            .any(|i| i.get(5..) == Some(&[1, 2, 3, 0]))
    };
    let mut in_place = 0;
    for (stem, p) in &profiles {
        let mut r = attachments(PixelFormat::ARGB8Unorm);
        // Unblended: the read is the color input's alone.
        (r.color_attachments[0].as_mut().expect("color 0")).blending_enabled = false;
        let mut inputs = fragment_inputs(&r, p);
        for placed in [false, true] {
            inputs.input_attachments = match placed {
                true => [(0, crate::pipeline::sym::SampledType::Float)].into(),
                false => Default::default(),
            };
            let f = compile_with(&fast, "fbl8_over_loaded", p, &inputs)
                .unwrap_or_else(|e| panic!("{stem}, in place {placed}: {e}"));
            let reads = f.interface.in_place_colors.contains(&0);
            assert_eq!(turned(&f.module.words), reads, "{stem}, in place {placed}");
            in_place += usize::from(reads);
        }
    }
    assert!(!profiles.is_empty() && in_place > 0);
}
