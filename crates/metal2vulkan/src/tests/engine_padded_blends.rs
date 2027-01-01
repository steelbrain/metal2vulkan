//! A blend into a padded 10-bit attachment (`R10Unorm_X6`, `RG10Unorm_X12`, their `_sRGB` twins
//! and `RGB10A2Unorm_sRGB`), which Metal makes and draws (the M3 Max under macOS 27.0.1:
//! `probes/padded_and_bfloat_blends.m` of the conformance crate), and which no device blends: the
//! attachment holds the raw words in an unsigned integer format.
//!
//! The fragment function computes it over its read of the attachment
//! (`lower::stage_io::function_blend`): on every committed profile, `rt6_samples`' `half4` and
//! `float4` fills under premultiplied source-over and one plus one, and `xrb_dual`'s second-source
//! blends, whose second output is then a value of the blend and no output. A device that reads no
//! attachment in order between draws refuses it (`FramebufferFetch`). A write mask of some of the
//! channels one word holds is refused (`FormatCause::ExtendedRangeMask`). No GPU is used.

use crate::budget::Budget;
use crate::device::requirements::VkFeature;
use crate::device::{Device, DeviceProfile};
use crate::error::{
    Cause, DescriptorError, Error, Feature, FormatCause, MetalAnswer, Needs, RuntimeInput,
};
use crate::library::Library;
use crate::metal::format::ExtendedRange;
use crate::metal::{BlendFactor, ColorWriteMask, PixelFormat};
use crate::pipeline::artifact::{PrecisionNote, RenderPipeline, StageModule};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::link::RenderLinkInputs;
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{compile_with, device, engine_dir, fragment_inputs, spirv_insts};
use crate::spirv::testing::committed_profiles;
use crate::vk;

/// Fixture `stem` assembled.
fn assembled(stem: &str) -> Vec<u8> {
    let text =
        std::fs::read_to_string(engine_dir().join(format!("{stem}.ll"))).expect("the fixture");
    metal2vulkan_devtools::llvm_assemble_text(&text)
}

/// The padded 10-bit formats.
const PADDED: [PixelFormat; 5] = [
    PixelFormat::R10UnormX6,
    PixelFormat::R10UnormX6SRGB,
    PixelFormat::RG10UnormX12,
    PixelFormat::RG10UnormX12SRGB,
    PixelFormat::RGB10A2UnormSRGB,
];

/// The bfloat formats, which Metal blends nowhere.
const BFLOAT: [PixelFormat; 3] = [
    PixelFormat::R16Bfloat,
    PixelFormat::RG16Bfloat,
    PixelFormat::RGBA16Bfloat,
];

/// A blend's source and destination factors for color and for alpha, each added.
type Factors = [BlendFactor; 4];

/// Premultiplied source-over: one over one minus the source alpha, for color and alpha.
const OVER: Factors = [
    BlendFactor::One,
    BlendFactor::OneMinusSourceAlpha,
    BlendFactor::One,
    BlendFactor::OneMinusSourceAlpha,
];

/// One plus one, for color and alpha.
const ADD: Factors = [BlendFactor::One; 4];

/// The second source's blend: its color and one minus it, its alpha and one minus it.
const SECOND: Factors = [
    BlendFactor::Source1Color,
    BlendFactor::OneMinusSource1Color,
    BlendFactor::Source1Alpha,
    BlendFactor::OneMinusSource1Alpha,
];

/// Color 0 of `pf` blended by `factors`, added, under write mask `mask`.
fn attachment(
    pf: PixelFormat,
    factors: Factors,
    mask: ColorWriteMask,
) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(pf);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = factors[0];
    c.destination_rgb_blend_factor = factors[1];
    c.source_alpha_blend_factor = factors[2];
    c.destination_alpha_blend_factor = factors[3];
    c.write_mask = mask;
    c
}

/// The lowering inputs of a fragment function writing color 0 of `pf` blended by `factors` under
/// `mask` on `p`, as the render pipeline compile sets them.
fn state(
    p: &DeviceProfile,
    pf: PixelFormat,
    factors: Factors,
    mask: ColorWriteMask,
) -> LoweringInputs {
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(attachment(pf, factors, mask));
    fragment_inputs(&r, p)
}

/// Whether `e` is a refusal the device's lack of a capability makes, whatever the blend.
fn device_gap(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u) if u.needs != Needs::NotImplemented)
}

/// The pipeline of `bc`'s `vertex` and `fragment` with color 0 `c`, on `dev`.
fn pipeline(
    dev: &Device,
    (bc, vertex, fragment): (&[u8], &str, &str),
    c: ColorAttachmentDescriptor,
) -> Result<RenderPipeline, Error> {
    let function = |name: &str| {
        FunctionDescriptor::new(
            Library::from_air(bc)
                .expect("library")
                .function(name)
                .expect("function"),
        )
    };
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(function(vertex)));
    d.fragment = Some(StageSource::Function(function(fragment)));
    d.color_attachments[0] = Some(c);
    dev.compile_render_pipeline(&d, &Budget::standard())
}

/// Whether the pipeline's fragment stage records `note`.
fn notes(pipeline: &RenderPipeline, note: PrecisionNote) -> bool {
    (pipeline.stages.iter()).any(|s| s.precision_notes.contains(&note))
}

/// The outputs of dual-source index 1 `pipeline`'s fragment module declares.
fn second_outputs(pipeline: &RenderPipeline) -> usize {
    let fragment = |s: &&StageModule| s.stage == vk::ShaderStage::FRAGMENT;
    let words = (pipeline.stages.iter())
        .find(fragment)
        .map(|s| &s.spirv)
        .expect("a fragment stage");
    let index = [crate::spv::Decoration::Index as u32, 1];
    (spirv_insts(words).into_iter())
        .filter(|i| i[0] & 0xffff == crate::spv::Op::Decorate as u32 && i[2..] == index)
        .count()
}

/// A blend into a padded attachment runs in the fragment function on every committed profile that
/// reads an attachment in order between draws, under every blend and mask here (the module docs):
/// Vulkan blends nothing there and the mask is that of the format's words.
#[test]
fn a_blend_into_a_padded_attachment_runs_in_the_function() {
    let (fills, dual) = (assembled("rt6_samples"), assembled("xrb_dual"));
    // Each function, its vertex function, and the blends it takes.
    let entries: [(&[u8], &str, &str, &[Factors]); 4] = [
        (
            &fills,
            "rt6_fill_vertex",
            "rt6_fill_rgba16float",
            &[OVER, ADD],
        ),
        (
            &fills,
            "rt6_fill_vertex",
            "rt6_fill_rgba32float",
            &[OVER, ADD],
        ),
        (&dual, "xrb_dual_vertex", "xrb_dual_half", &[SECOND]),
        (&dual, "xrb_dual_vertex", "xrb_dual_float", &[SECOND]),
    ];
    // The masks of some of a format's channels: red alone, and the color channels alone.
    let rgb = ColorWriteMask::RED
        .union(ColorWriteMask::GREEN)
        .union(ColorWriteMask::BLUE);
    let (mut made, mut masked, mut unread) = (0, 0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let dev = device(&stem);
        let reads = |f| p.fields().enabled.features.contains(&f);
        let looped = reads(VkFeature::AttachmentFeedbackLoopLayout);
        let ordered = reads(VkFeature::RasterizationOrderColorAttachmentAccess);
        for pf in PADDED {
            let form = ExtendedRange::of(pf).expect("a padded format");
            let words = form.raw_components();
            for &(bc, vertex, fragment, blends) in &entries {
                for &factors in blends {
                    for mask in [ColorWriteMask::ALL, ColorWriteMask::RED, rgb] {
                        let what = format!("{stem} {pf:?} {fragment} {factors:?} {mask:?}");
                        let c = attachment(pf, factors, mask);
                        match pipeline(&dev, (bc, vertex, fragment), c) {
                            Ok(pipe) => {
                                assert!(looped, "{what}");
                                let a = pipe.graphics.color_attachments[0].expect("color 0");
                                assert_eq!(a.format, form.raw_format(), "{what}");
                                assert!(a.blend.is_none(), "{what}");
                                let red = mask == ColorWriteMask::RED;
                                let kept = if red { 1 } else { words };
                                assert_eq!(a.write_mask.as_raw().count_ones(), kept, "{what}");
                                assert_eq!(second_outputs(&pipe), 0, "{what}");
                                for note in [
                                    PrecisionNote::DeviceArithmetic,
                                    PrecisionNote::DevicePackConversion,
                                    PrecisionNote::ExtendedRangeFetch,
                                    PrecisionNote::UnorderedFetchWithinDraw,
                                ] {
                                    assert!(notes(&pipe, note), "{what}: {note:?}");
                                }
                                made += 1;
                            }
                            // The reads the consumer hands in place are its own to name.
                            Err(Error::NeedsInput(RuntimeInput::OrderedColorInput)) => {
                                assert!(ordered && !looped, "{what}");
                                unread += 1;
                            }
                            Err(Error::Unsupported(u))
                                if u.cause
                                    == Some(Cause::Format(FormatCause::ExtendedRangeMask)) =>
                            {
                                assert!(
                                    looped
                                        && pf == PixelFormat::RGB10A2UnormSRGB
                                        && mask != ColorWriteMask::ALL,
                                    "{what}"
                                );
                                masked += 1;
                            }
                            Err(Error::Unsupported(u)) => {
                                assert_eq!(u.feature, Feature::FramebufferFetch, "{what}");
                                assert!(!ordered && !looped, "{what}");
                                unread += 1;
                            }
                            Err(e) => panic!("{what}: {e}"),
                        }
                    }
                }
            }
        }
    }
    assert!(
        made > 0 && masked > 0 && unread > 0,
        "{made} {masked} {unread}"
    );
}

/// A blend by a second output that the function does not return is Metal's pipeline error, and one
/// that stores its source as it is needs no read of the attachment.
#[test]
fn a_padded_blend_reads_what_its_factors_name() {
    let fills = assembled("rt6_samples");
    let fills = (fills.as_slice(), "rt6_fill_vertex", "rt6_fill_rgba16float");
    let kept = [
        BlendFactor::One,
        BlendFactor::Zero,
        BlendFactor::One,
        BlendFactor::Zero,
    ];
    for stem in ["lavapipe", "nvidia-rtx5080-laptop"] {
        let dev = device(stem);
        for pf in PADDED {
            let c = attachment(pf, SECOND, ColorWriteMask::ALL);
            let invalid = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: 0,
                metal: MetalAnswer::NilWithError,
            });
            let made = pipeline(&dev, fills, c).map(drop);
            assert_eq!(made, Err(invalid), "{stem} {pf:?}");
            let c = attachment(pf, kept, ColorWriteMask::ALL);
            let pipe = pipeline(&dev, fills, c).unwrap_or_else(|e| panic!("{stem} {pf:?}: {e}"));
            let a = pipe.graphics.color_attachments[0].expect("color 0");
            assert!(a.blend.is_none(), "{stem} {pf:?}");
            assert!(
                !notes(&pipe, PrecisionNote::ExtendedRangeFetch),
                "{stem} {pf:?}"
            );
        }
    }
}

/// A blend into a bfloat attachment (`R16Bfloat`, `RG16Bfloat`, `RGBA16Bfloat`) is Metal's
/// pipeline error, whatever the function writes there: Metal's pipeline validation asserts that
/// the format is not blendable (the M3 Max under macOS 27.0.1, plain and under the validation
/// layer, with a fragment function writing the attachment, under a mask of no channel, and with no
/// fragment function). So the pipeline is `InvalidDescriptor(ColorAttachment)` on every committed
/// profile, as is the fragment function's translation under that state; the same pipeline
/// unblended is made where the device makes the attachment (the negative control).
#[test]
fn a_blend_into_a_bfloat_attachment_is_metals_pipeline_error() {
    let fills = assembled("rt6_samples");
    let invalid = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
        index: 0,
        metal: MetalAnswer::EndsProcess,
    });
    let fills = (fills.as_slice(), "rt6_fill_vertex", "rt6_fill_rgba16float");
    let (mut refused, mut unblended) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let dev = device(&stem);
        for pf in BFLOAT {
            for mask in [ColorWriteMask::ALL, ColorWriteMask::NONE] {
                let what = format!("{stem} {pf:?} {mask:?}");
                let made = pipeline(&dev, fills, attachment(pf, OVER, mask));
                assert_eq!(made.map(drop), Err(invalid.clone()), "{what}");
                let compiled = compile_with(fills.0, fills.2, &p, &state(&p, pf, OVER, mask));
                assert_eq!(compiled.map(drop), Err(invalid.clone()), "{what}");
                refused += 1;
            }
            let what = format!("{stem} {pf:?} without a fragment function");
            let mut d =
                RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                    Library::from_air(fills.0)
                        .expect("library")
                        .function(fills.1)
                        .expect("function"),
                )));
            d.color_attachments[0] = Some(attachment(pf, OVER, ColorWriteMask::ALL));
            let made = dev.compile_render_pipeline(&d, &Budget::standard());
            assert_eq!(made.map(drop), Err(invalid.clone()), "{what}");
            // The negative control: the same pipeline unblended.
            let mut c = ColorAttachmentDescriptor::new(pf);
            c.blending_enabled = false;
            match pipeline(&dev, fills, c) {
                Ok(_) => unblended += 1,
                Err(e) => assert!(device_gap(&e), "{stem} {pf:?} unblended: {e}"),
            }
        }
    }
    assert!(refused > 0 && unblended > 0, "{refused} {unblended}");
}
