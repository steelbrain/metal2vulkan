//! `ARGB8Unorm` color attachments: an image holding Metal's alpha, red, green and blue in its red,
//! green, blue and alpha.
//!
//! The owned fixture `engine/stage_io`'s render pipeline, its color 0 in `ARGB8Unorm`, goes
//! through `Device::compile_render_pipeline` on every committed profile:
//! - the fragment function writes its `float4` color rotated (an `OpVectorShuffle` of lanes 3, 0,
//!   1, 2) and records the attachment (`ColorForm::Rotated`);
//! - link gives the attachment `R8G8B8A8_UNORM` and the descriptor's write mask rotated;
//! - a blend the image answers in place keeps Vulkan's factors of it; one whose color factors
//!   read Metal's source alpha (`One` or `SourceAlpha` over `OneMinusSourceAlpha`) reads a second
//!   output of copies of it (`HeldColor::factors`, an output of index 1 the function's
//!   last shuffle fills) through Vulkan's `SRC1` factors where the device blends dual-source, else
//!   names the feature; beside another attachment the function writes, the function blends itself
//!   (`HeldColor::blend`), whatever the dual-source limit, or the refusal names the reads of an
//!   attachment the device lacks; so does it one that no Vulkan factor gives, wherever it lies;
//!   alpha to coverage over the image is refused at the attachment
//!   (`FormatCause::RotatedCoverage`);
//! - a blend not exact by construction records `PrecisionNote::RotatedBlendRounding`.
//!
//! No GPU is used.

use crate::budget::Budget;
use crate::device::requirements::VkFeature;
use crate::device::{Device, DeviceDescription};
use crate::error::{
    Attachment, Capability, Cause, Error, Feature, FormatCause, Needs, RuntimeInput,
};
use crate::library::Library;
use crate::metal::{BlendFactor, BlendOperation, ColorWriteMask, PixelFormat, VertexFormat};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use crate::pipeline::testing::{engine_dir, llvm_assemble, spirv_insts};
use crate::pipeline::{
    BlendColorOrder, FunctionDescriptor, PrecisionNote, RenderPipeline, RenderPipelineDescriptor,
    StageSource,
};
use crate::vk;

/// Every committed profile as a device from `Device::from_queries`, by stem.
fn devices() -> Vec<(String, Device)> {
    let dir = metal2vulkan_devtools::profiles_dir();
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("profile directory entry").path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let text = std::fs::read_to_string(&path).expect("read profile");
        let desc = DeviceDescription::from_khronos_json(&text, None).expect("profile parses");
        let dev = Device::from_queries(desc).expect("device derives");
        out.push((stem, dev));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("stage_io.ll"))
}

/// `stage_io`'s vertex and fragment functions, color 0 of `color`, color 2 `RGBA32Uint` where
/// `color2` (else the function's color 2 has no attachment, and it writes color 0 alone).
fn descriptor(
    bc: &[u8],
    color: ColorAttachmentDescriptor,
    color2: bool,
) -> RenderPipelineDescriptor {
    let lib = Library::from_air(bc).expect("library");
    let v = lib.function("stage_io_vertex").expect("vertex");
    let f = lib.function("stage_io_fragment").expect("fragment");
    let mut layout = VertexDescriptor::new();
    layout
        .layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(24)));
    for (index, format, offset) in [
        (0, VertexFormat::Float3, 0),
        (1, VertexFormat::Half2, 12),
        (4, VertexFormat::UShort2, 16),
        (7, VertexFormat::UChar4, 20),
    ] {
        layout
            .attributes
            .insert(index, VertexAttributeDescriptor::new(format, offset, 0));
    }
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(v)));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(f)));
    d.vertex_descriptor = Some(layout);
    d.color_attachments[0] = Some(color);
    if color2 {
        d.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    }
    d.depth_format = Some(PixelFormat::Depth32Float);
    d
}

/// The operands of every instruction of opcode `op` in the pipeline's fragment module.
fn fragment_instructions(pipeline: &RenderPipeline, op: crate::spv::Op) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for s in pipeline
        .stages
        .iter()
        .filter(|s| s.stage == vk::ShaderStage::FRAGMENT)
    {
        let words = &s.spirv;
        for inst in spirv_insts(words) {
            if inst[0] & 0xffff == op as u32 {
                out.push(inst[1..].to_vec());
            }
        }
    }
    out
}

/// Whether the fragment module shuffles a `float4` into `lanes`.
fn shuffles(pipeline: &RenderPipeline, lanes: [u32; 4]) -> bool {
    fragment_instructions(pipeline, crate::spv::Op::VectorShuffle)
        .iter()
        .any(|o| o.len() == 8 && o[4..] == lanes)
}

/// Whether the fragment module rotates a `float4`: an `OpVectorShuffle` of lanes 3, 0, 1, 2.
fn rotates(pipeline: &RenderPipeline) -> bool {
    shuffles(pipeline, [3, 0, 1, 2])
}

/// Whether the fragment module declares an output of dual-source index 1.
fn second_output(pipeline: &RenderPipeline) -> bool {
    fragment_instructions(pipeline, crate::spv::Op::Decorate)
        .iter()
        .any(|d| d.get(1) == Some(&(crate::spv::Decoration::Index as u32)) && d.get(2) == Some(&1))
}

/// Whether the pipeline's fragment stage records `note`.
fn notes(pipeline: &RenderPipeline, note: PrecisionNote) -> bool {
    pipeline
        .stages
        .iter()
        .filter(|s| s.stage == vk::ShaderStage::FRAGMENT)
        .any(|s| s.precision_notes.contains(&note))
}

/// Whether the pipeline's fragment stage records `PrecisionNote::RotatedBlendRounding`.
fn announces_rounding(pipeline: &RenderPipeline) -> bool {
    notes(pipeline, PrecisionNote::RotatedBlendRounding)
}

fn blended(
    source: BlendFactor,
    destination: BlendFactor,
    rgb: BlendOperation,
    alpha: BlendOperation,
) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::ARGB8Unorm);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = source;
    c.source_alpha_blend_factor = source;
    c.destination_rgb_blend_factor = destination;
    c.destination_alpha_blend_factor = destination;
    c.rgb_blend_operation = rgb;
    c.alpha_blend_operation = alpha;
    c
}

#[test]
fn argb8_attachments_take_the_output_mask_and_blend_rotated() {
    let bc = fixture();
    let (mut checked, mut in_function) = (0, 0);
    for (stem, dev) in devices() {
        let compile = |c, color2| {
            dev.compile_render_pipeline(&descriptor(&bc, c, color2), &Budget::standard())
        };
        // Red and alpha of Metal's channels: the image's green and red.
        let mut masked = ColorAttachmentDescriptor::new(PixelFormat::ARGB8Unorm);
        masked.write_mask = ColorWriteMask::RED | ColorWriteMask::ALPHA;
        let p = match compile(masked, true) {
            Ok(p) => p,
            // A device without the image's attachment refuses it as a need of the device.
            Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => continue,
            Err(e) => panic!("{stem}: {e}"),
        };
        checked += 1;
        let state = p.graphics.color_attachments[0].expect("color 0");
        assert_eq!(state.format, vk::Format::R8G8B8A8_UNORM, "{stem}");
        assert_eq!(
            state.write_mask,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G,
            "{stem}"
        );
        assert!(state.blend.is_none(), "{stem}");
        assert!(rotates(&p), "{stem}");
        assert!(!second_output(&p), "{stem}");
        // The same function for `RGBA8Unorm` rotates nothing.
        let plain = compile(
            ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm),
            true,
        )
        .unwrap_or_else(|e| panic!("{stem}: RGBA8Unorm: {e}"));
        assert!(!rotates(&plain), "{stem}");
        use BlendFactor as F;
        use BlendOperation as O;
        // Blends the image answers in place.
        for c in [
            blended(F::SourceColor, F::OneMinusDestinationColor, O::Add, O::Add),
            blended(F::One, F::One, O::ReverseSubtract, O::ReverseSubtract),
            blended(F::SourceAlpha, F::DestinationAlpha, O::Min, O::Min),
        ] {
            match compile(c, true) {
                Ok(p) => {
                    let blend = p.graphics.color_attachments[0].and_then(|s| s.blend);
                    assert!(blend.is_some_and(|b| !b.reads_second_output()), "{stem}");
                    assert!(!second_output(&p), "{stem}: {c:?}");
                    // A product is announced; a minimum, and a difference by factors of one,
                    // are exact by construction.
                    let inexact = c.source_rgb_blend_factor == F::SourceColor;
                    assert_eq!(announces_rounding(&p), inexact, "{stem}: {c:?}");
                }
                Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {}
                Err(e) => panic!("{stem}: {c:?}: {e}"),
            }
        }
        // Blends whose color factors read Metal's source alpha: a second output of copies of it.
        let dual = dev.profile().fragment().dual_src_blend;
        for c in [
            blended(F::One, F::OneMinusSourceAlpha, O::Add, O::Add),
            blended(F::SourceAlpha, F::OneMinusSourceAlpha, O::Add, O::Add),
        ] {
            match compile(c, false) {
                Ok(p) => {
                    assert!(dual, "{stem}");
                    let blend = p.graphics.color_attachments[0].and_then(|s| s.blend);
                    assert!(blend.is_some_and(|b| b.reads_second_output()), "{stem}");
                    assert!(second_output(&p) && rotates(&p), "{stem}: {c:?}");
                    // Copies of Metal's source alpha, under factors that round: announced.
                    assert!(shuffles(&p, [3, 3, 3, 3]), "{stem}: {c:?}");
                    assert!(announces_rounding(&p), "{stem}: {c:?}");
                }
                Err(Error::Unsupported(u)) if !dual => {
                    assert_eq!(u.feature, Feature::DualSourceBlending, "{stem}");
                    assert_eq!(
                        u.needs,
                        Needs::AnyOf(vec![vec![Capability::Feature(VkFeature::DualSrcBlend)]]),
                        "{stem}"
                    );
                }
                Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {}
                Err(e) => panic!("{stem}: {c:?}: {e}"),
            }
            // Beside a second attachment the function writes: the function's own blend.
            let reads = |f| dev.profile().fields().enabled.features.contains(&f);
            let looped = reads(VkFeature::AttachmentFeedbackLoopLayout);
            let ordered = reads(VkFeature::RasterizationOrderColorAttachmentAccess);
            match compile(c, true) {
                Ok(p) => {
                    assert!(dual && looped, "{stem}");
                    let state = p.graphics.color_attachments[0].expect("color 0");
                    assert!(state.blend.is_none(), "{stem}: {c:?}");
                    assert!(!second_output(&p) && rotates(&p), "{stem}: {c:?}");
                    assert!(announces_rounding(&p), "{stem}: {c:?}");
                    assert!(notes(&p, PrecisionNote::DeviceArithmetic), "{stem}: {c:?}");
                    assert!(
                        notes(&p, PrecisionNote::UnorderedFetchWithinDraw),
                        "{stem}: {c:?}"
                    );
                    in_function += 1;
                }
                // The reads the consumer hands in place are its own to name.
                Err(Error::NeedsInput(RuntimeInput::OrderedColorInput)) => {
                    assert!(dual && ordered && !looped, "{stem}");
                }
                Err(Error::Unsupported(u)) if u.feature == Feature::FramebufferFetch => {
                    assert!(dual && !ordered && !looped, "{stem}");
                }
                Err(Error::Unsupported(u)) if u.feature == Feature::DualSourceBlending => {
                    assert!(!dual, "{stem}: {c:?}: {u:?}");
                }
                Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {}
                Err(e) => panic!("{stem}: {c:?} beside color 2: {e}"),
            }
        }
        // The blend color's own channels: the constants rotated, for the whole pipeline.
        let color = blended(F::BlendColor, F::OneMinusBlendColor, O::Add, O::Add);
        let mut d = descriptor(&bc, color, true);
        let made = (dev.compile_render_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(
            made.graphics.blend_color_order,
            BlendColorOrder::Rotated,
            "{stem}"
        );
        d.color_attachments[0] = Some(blended(F::BlendAlpha, F::Zero, O::Add, O::Add));
        let made = (dev.compile_render_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(
            made.graphics.blend_color_order,
            BlendColorOrder::Metal,
            "{stem}"
        );
        // Blends no Vulkan factor gives on the image: the function's own.
        let reads = |f| dev.profile().fields().enabled.features.contains(&f);
        let looped = reads(VkFeature::AttachmentFeedbackLoopLayout);
        let ordered = reads(VkFeature::RasterizationOrderColorAttachmentAccess);
        for c in [
            blended(F::DestinationAlpha, F::Zero, O::Add, O::Add),
            blended(F::SourceAlphaSaturated, F::One, O::Add, O::Add),
            blended(F::One, F::One, O::Add, O::Subtract),
            blended(F::One, F::One, O::Min, O::Max),
        ] {
            match compile(c, true) {
                Ok(p) => {
                    assert!(looped, "{stem}: {c:?}");
                    let state = p.graphics.color_attachments[0].expect("color 0");
                    assert!(state.blend.is_none(), "{stem}: {c:?}");
                    assert!(!second_output(&p) && rotates(&p), "{stem}: {c:?}");
                    assert!(notes(&p, PrecisionNote::DeviceArithmetic), "{stem}: {c:?}");
                    in_function += 1;
                }
                Err(Error::NeedsInput(RuntimeInput::OrderedColorInput)) => {
                    assert!(ordered && !looped, "{stem}: {c:?}");
                }
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, Feature::FramebufferFetch, "{stem}: {c:?}");
                    assert!(!ordered && !looped, "{stem}: {c:?}");
                    let at = u.location.as_ref().and_then(|l| l.attachment());
                    assert_eq!(at, Some(Attachment::Color(0)), "{stem}: {c:?}");
                }
                Err(e) => panic!("{stem}: {c:?}: {e}"),
            }
        }
        // Alpha to coverage over the image.
        let mut d = descriptor(
            &bc,
            ColorAttachmentDescriptor::new(PixelFormat::ARGB8Unorm),
            true,
        );
        d.alpha_to_coverage = true;
        match dev.compile_render_pipeline(&d, &Budget::standard()) {
            Err(Error::Unsupported(u)) => {
                // The refusal names the attachment's pixel format.
                assert_eq!(u.attachment_format, Some(PixelFormat::ARGB8Unorm), "{stem}");
                assert_eq!(
                    (u.feature, u.needs, u.cause),
                    (
                        Feature::Format,
                        Needs::NotImplemented,
                        Some(Cause::Format(FormatCause::RotatedCoverage))
                    )
                );
                let at = u.location.as_ref().and_then(|l| l.attachment());
                assert_eq!(at, Some(Attachment::Color(0)), "{stem}");
            }
            other => panic!("{stem}: alpha to coverage: {:?}", other.map(|_| ())),
        }
    }
    assert!(checked > 0 && in_function > 0);
}

/// A blend that weighs the color by the alpha of the function's own second output over an image
/// that holds Metal's channels rotated, an RGBX one or one of extended-range codes is the
/// function's: the second output is a value of it and no output, so the device needs no
/// `dualSrcBlend`.
#[test]
fn a_blend_by_the_functions_own_second_output_runs_in_the_function() {
    use crate::pipeline::testing::{description, device};
    use BlendFactor as F;
    use BlendOperation as O;
    let bc = llvm_assemble(&engine_dir().join("xrb_dual.ll"));
    let lib = Library::from_air(&bc).expect("library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            lib.function(name).expect("function"),
        ))
    };
    let mut without = description("lavapipe").expect("description");
    without.features.remove(&VkFeature::DualSrcBlend);
    let without = Device::from_queries(without).expect("device derives");
    let devices = [device("lavapipe"), without];
    for (dual, dev) in [true, false].into_iter().zip(&devices) {
        assert_eq!(dev.profile().fragment().dual_src_blend, dual);
        for pf in [
            PixelFormat::ARGB8Unorm,
            PixelFormat::RGBX8Unorm,
            PixelFormat::RGBX16Float,
            PixelFormat::BGR10XR,
            PixelFormat::BGRA10XR,
            PixelFormat::BGR10XRSRGB,
            PixelFormat::BGRA10XRSRGB,
        ] {
            for fragment in ["xrb_dual_half", "xrb_dual_float"] {
                let what = format!("{pf:?} {fragment} dual {dual}");
                let mut c = blended(F::Source1Alpha, F::OneMinusSource1Alpha, O::Add, O::Add);
                c.pixel_format = pf;
                let mut d = RenderPipelineDescriptor::new(function("xrb_dual_vertex"));
                d.fragment = Some(function(fragment));
                d.color_attachments[0] = Some(c);
                match dev.compile_render_pipeline(&d, &Budget::standard()) {
                    Ok(p) => {
                        let state = p.graphics.color_attachments[0].expect("color 0");
                        assert!(state.blend.is_none(), "{what}");
                        assert!(!second_output(&p), "{what}");
                    }
                    // Vulkan's own blend of a rotated image is looked for first, by the second
                    // output it would read.
                    Err(Error::Unsupported(u)) if !dual => {
                        assert_eq!(u.feature, Feature::DualSourceBlending, "{what}");
                        assert_eq!(pf, PixelFormat::ARGB8Unorm, "{what}");
                    }
                    Err(e) => panic!("{what}: {e}"),
                }
            }
        }
    }
}
