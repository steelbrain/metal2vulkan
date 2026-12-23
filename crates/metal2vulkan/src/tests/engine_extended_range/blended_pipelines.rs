//! Whole render pipelines into an extended-range attachment in the shapes a wide-gamut
//! `CAMetalLayer` client's 2D renderer makes them: color 0 `BGRA10_XR` or its `_sRGB` twin, under
//! the compositing blends (premultiplied source-over among them) and straight alpha-over, write
//! masks of every channel and of none, no depth or stencil attachment, `Stencil8` or
//! `Depth32Float_Stencil8`, one sample and four, a `half4` and a `float4` output; and the shapes
//! beside them: a pipeline without a fragment function, a fragment function that writes no color,
//! and write masks of some channels.
//!
//! On the profiles of the reported device's family (`nvidia-rtx50-linux`, `nvidia-rtx5080-laptop`),
//! on MoltenVK's, on lavapipe's and on the runtime's floor:
//!
//! - For `BGRA10_XR` Vulkan blends the codes where it can, reading a second output
//!   when it needs one. Otherwise the fragment function blends decoded values. A
//!   device with neither the loop nor ordered input reads refuses that fetch
//!   ([`lacks_fetch`]), unless the mask drops the write. The floor also lacks the
//!   UNORM image as a color attachment and as a blended one ([`floor_lacks_the_image`]).
//! - A written blended `BGRA10_XR_sRGB` attachment is refused `NotImplemented(Format)`: Metal's
//!   tile holds the attachment as `half` through the pass, which the raw codes it holds do not keep
//!   (`lower::fragment::fetch::codes_round_the_tile`).
//! - Every other pipeline is made (but lavapipe's of four samples of the twin, below): an unwritten
//!   one with no blend and an empty mask, a partly masked one under the mask of its fields. The
//!   committed lavapipe profile states no multisampled color attachment of the twin's raw format
//!   (`R16G16B16A16_UINT`: its `framebufferIntegerColorSampleCounts` is one sample, and it records
//!   no count of that format's own), so a pipeline of four samples is refused there naming the
//!   properties it needs.
//!
//! An unblended mask of some of the codes one word holds (the two-plane `_sRGB`
//! twin's) is refused on every device (`FormatCause::ExtendedRangeMask`): their merge over an
//! ordered read of the attachment is not built. No GPU is used.
//!
//! `llvm-as` assembles the fixture `rt6_samples`; without it the tests skip visibly.

use super::*;
use crate::error::{Cause, Error, FormatCause, Needs, Unsupported};
use crate::metal::{BlendFactor, ColorWriteMask};
use crate::pipeline::descriptor::{ColorAttachmentDescriptor, RenderPipelineDescriptor};
use crate::pipeline::RenderPipeline;
use crate::vk;

/// The profiles: the reported device's family, MoltenVK's and lavapipe's.
const VENUES: [&str; 4] = [
    "nvidia-rtx50-linux",
    "nvidia-rtx5080-laptop",
    "moltenvk-m3",
    "lavapipe",
];

/// The formats a wide-gamut layer asks for.
const FORMATS: [PixelFormat; 2] = [PixelFormat::BGRA10XR, PixelFormat::BGRA10XRSRGB];

/// The device of committed profile `stem`.
fn device(stem: &str) -> Device {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    Device::from_queries(desc).expect("device")
}

/// The fixture's library; `None` (skipped) without `llvm-as`.
fn library() -> Option<Library> {
    match llvm_assemble(&crate::pipeline::testing::engine_dir().join("rt6_samples.ll")) {
        Ok(b) => Some(Library::from_air(&b).expect("library")),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected rt6_samples.ll: {why}"),
    }
}

/// Whether `e` is the lavapipe profile's gap at four samples: no multisampled color attachment of
/// the raw format it states.
fn lacks_samples(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u)
        if u.feature == Feature::RasterSampleCount && matches!(u.needs, Needs::AnyOf(_)))
}

/// Compile `d` on `dev` (profile `stem`): the pipeline, `None` for lavapipe's gap at four samples,
/// or a panic naming `what`.
fn made(
    stem: &str,
    dev: &Device,
    d: &RenderPipelineDescriptor,
    what: &str,
) -> Option<RenderPipeline> {
    match dev.compile_render_pipeline(d, &Budget::standard()) {
        Ok(pipe) => Some(pipe),
        Err(e) if stem == "lavapipe" && d.raster_sample_count > 1 && lacks_samples(&e) => None,
        Err(e) => panic!("{what}: {e:?}"),
    }
}

/// Compile `d` on `dev`, which must refuse it as a blend into one of Apple's extended-range forms:
/// `NotImplemented(Format)` naming `FormatCause::ExtendedRangeBlend`, at color 0. A panic naming
/// `what` otherwise.
fn refused(dev: &Device, d: &RenderPipelineDescriptor, what: &str) {
    match dev.compile_render_pipeline(d, &Budget::standard()) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::Format, "{what}: {u:?}");
            assert_eq!(u.needs, Needs::NotImplemented, "{what}: {u:?}");
            let cause = Cause::Format(FormatCause::ExtendedRangeBlend);
            assert_eq!(u.cause, Some(cause), "{what}: {u:?}");
            let at = u.location.as_ref().and_then(|l| l.attachment());
            assert_eq!(
                at,
                Some(crate::error::Attachment::Color(0)),
                "{what}: {u:?}"
            );
        }
        other => panic!("{what}: {other:?}"),
    }
}

/// Color 0 of `pf` blended (where `factors`: source and destination for color, then alpha) under
/// `mask`.
fn attachment(
    pf: PixelFormat,
    factors: Option<[BlendFactor; 4]>,
    mask: ColorWriteMask,
) -> ColorAttachmentDescriptor {
    let mut a = ColorAttachmentDescriptor::new(pf);
    if let Some([src, dst, src_a, dst_a]) = factors {
        a.blending_enabled = true;
        a.source_rgb_blend_factor = src;
        a.destination_rgb_blend_factor = dst;
        a.source_alpha_blend_factor = src_a;
        a.destination_alpha_blend_factor = dst_a;
    }
    a.write_mask = mask;
    a
}

/// The refusal of a covered blend into a `BGRA10_XR` attachment on a device whose
/// `R16G16B16A16_UNORM` is not a blended color attachment (the floor's description): `Format`,
/// needing the attachment usage, and also the blend usage for Vulkan's blend, at color 0.
fn floor_lacks_the_image(u: &Unsupported, what: &str, blended: bool) {
    use crate::device::requirements::FormatUsage;
    use crate::error::Capability;
    let usage = |usage| Capability::Format {
        format: vk::Format::R16G16B16A16_UNORM,
        usage,
    };
    let mut usages = vec![usage(FormatUsage::ColorAttachment)];
    if blended {
        usages.push(usage(FormatUsage::ColorAttachmentBlend));
    }
    let needs = Needs::AnyOf(vec![usages]);
    assert_eq!(u.feature, Feature::Format, "{what}: {u:?}");
    assert_eq!(u.needs, needs, "{what}: {u:?}");
    let at = u.location.as_ref().and_then(|l| l.attachment());
    assert_eq!(
        at,
        Some(crate::error::Attachment::Color(0)),
        "{what}: {u:?}"
    );
}

/// A shader blend has neither the loop nor an ordered input for color zero.
pub(super) fn lacks_fetch(u: &Unsupported, what: &str) {
    use crate::device::VkFeature;
    use crate::error::{Attachment, Capability};
    let needs = Needs::AnyOf(vec![
        vec![Capability::Feature(VkFeature::AttachmentFeedbackLoopLayout)],
        vec![Capability::Feature(
            VkFeature::RasterizationOrderColorAttachmentAccess,
        )],
    ]);
    assert_eq!(u.feature, Feature::FramebufferFetch, "{what}: {u:?}");
    assert_eq!(u.needs, needs, "{what}: {u:?}");
    assert_eq!(
        u.location.as_ref().and_then(|l| l.attachment()),
        Some(Attachment::Color(0)),
        "{what}: {u:?}"
    );
}

/// The floor's description with `R16G16B16A16_UNORM` a blended color attachment of
/// `framebufferColorSampleCounts`' counts, as most devices offer it.
fn with_the_unorm_image(mut desc: DeviceDescription) -> DeviceDescription {
    use vk::FormatFeatureFlags2 as F;
    let p = desc
        .formats
        .formats
        .entry(vk::Format::R16G16B16A16_UNORM)
        .or_default();
    p.optimal_tiling |= F::COLOR_ATTACHMENT | F::COLOR_ATTACHMENT_BLEND | F::SAMPLED_IMAGE;
    p.color_attachment_sample_counts =
        vk::SampleCountFlags::COUNT_1 | vk::SampleCountFlags::COUNT_4;
    desc
}

/// Every shape a wide-gamut client makes, with all channels written and with none.
/// Check Vulkan's exact blend factors where it blends, the absence of that blend
/// otherwise, and each missing capability on the floor and on MoltenVK.
#[test]
fn wide_gamut_client_pipelines_blend_the_codes_or_are_refused() {
    let Some(library) = library() else {
        return;
    };
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    use vk::BlendFactor as V;
    use BlendFactor as F;
    let (sa, da) = (F::SourceAlpha, F::DestinationAlpha);
    let (msa, mda) = (F::OneMinusSourceAlpha, F::OneMinusDestinationAlpha);
    let (s1, ms1) = (V::SRC1_ALPHA, V::ONE_MINUS_SRC1_ALPHA);
    let second = [s1, ms1, V::SRC1_COLOR];
    // The compositing blends (source and destination, color then alpha) and straight
    // alpha-over, with Vulkan's destination factors (color, alpha) of `BGRA10_XR`'s, `None` where
    // the function must blend the decoded values.
    type Blend = (&'static str, [F; 4], Option<(V, V)>);
    let blends: [Blend; 12] = [
        ("source-over", [F::One, msa, F::One, msa], Some((ms1, ms1))),
        ("straight-over", [sa, msa, F::One, msa], Some((ms1, ms1))),
        (
            "clear",
            [F::Zero, F::Zero, F::Zero, F::Zero],
            Some((V::ZERO, V::ZERO)),
        ),
        ("destination-over", [mda, F::One, mda, F::One], None),
        ("source-in", [da, F::Zero, da, F::Zero], None),
        ("destination-in", [F::Zero, sa, F::Zero, sa], Some((s1, s1))),
        ("source-out", [mda, F::Zero, mda, F::Zero], None),
        (
            "destination-out",
            [F::Zero, msa, F::Zero, msa],
            Some((ms1, ms1)),
        ),
        ("source-atop", [da, msa, da, msa], None),
        ("xor", [mda, msa, mda, msa], None),
        (
            "plus",
            [F::One, F::One, F::One, F::One],
            Some((V::ONE, V::ONE)),
        ),
        (
            "modulate",
            [F::Zero, F::SourceColor, F::Zero, sa],
            Some((V::SRC1_COLOR, s1)),
        ),
    ];
    let depth_stencil = [
        None,
        Some(PixelFormat::Stencil8),
        Some(PixelFormat::Depth32FloatStencil8),
    ];
    let (mut made_count, mut refused_count, mut floor_count, mut no_read) = (0, 0, 0, 0);
    for stem in VENUES.into_iter().chain(["runtime-floor"]) {
        let dev = device(stem);
        for pf in FORMATS {
            for (name, factors, codes) in blends {
                for mask in [ColorWriteMask::ALL, ColorWriteMask::NONE] {
                    for ds in depth_stencil {
                        for samples in [1, 4] {
                            for fill in ["rt6_fill_rgba16float", "rt6_fill_rgba32float"] {
                                let mut d =
                                    RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                                d.fragment = Some(function(fill));
                                d.color_attachments[0] = Some(attachment(pf, Some(factors), mask));
                                d.raster_sample_count = samples;
                                d.stencil_format = ds;
                                if ds == Some(PixelFormat::Depth32FloatStencil8) {
                                    d.depth_format = ds;
                                }
                                let what = format!(
                                    "{stem} {pf:?} {name} mask {} {ds:?} x{samples} {fill}",
                                    mask.as_raw()
                                );
                                if pf != PixelFormat::BGRA10XR {
                                    refused(&dev, &d, &what);
                                    refused_count += 1;
                                    continue;
                                }
                                let shader = match codes {
                                    None => true,
                                    Some((color, alpha)) => {
                                        stem == "runtime-floor"
                                            && [color, alpha].iter().any(|f| second.contains(f))
                                    }
                                };
                                if shader
                                    && !mask.is_empty()
                                    && matches!(stem, "runtime-floor" | "moltenvk-m3")
                                {
                                    match dev.compile_render_pipeline(&d, &Budget::standard()) {
                                        Err(Error::Unsupported(u)) => lacks_fetch(&u, &what),
                                        other => panic!("{what}: {:?}", other.map(|_| ())),
                                    }
                                    no_read += 1;
                                    continue;
                                }
                                if stem == "runtime-floor" {
                                    match dev.compile_render_pipeline(&d, &Budget::standard()) {
                                        Err(Error::Unsupported(u)) => {
                                            floor_lacks_the_image(&u, &what, !shader)
                                        }
                                        other => panic!("{what}: {:?}", other.map(|_| ())),
                                    }
                                    floor_count += 1;
                                    continue;
                                }
                                let pipe =
                                    match dev.compile_render_pipeline(&d, &Budget::standard()) {
                                        Ok(pipe) => pipe,
                                        Err(e) => panic!("{what}: {e:?}"),
                                    };
                                made_count += 1;
                                let a = pipe.graphics.color_attachments[0].expect("attachment");
                                assert_eq!(a.format, vk::Format::R16G16B16A16_UNORM, "{what}");
                                if let Some((color, alpha)) = codes {
                                    let b = a.blend.expect("a blend");
                                    assert_eq!(
                                        (b.src_color, b.src_alpha),
                                        (V::ONE, V::ONE),
                                        "{what}"
                                    );
                                    assert_eq!(
                                        (b.dst_color, b.dst_alpha),
                                        (color, alpha),
                                        "{what}"
                                    );
                                } else {
                                    assert!(a.blend.is_none(), "{what}");
                                }
                                use vk::ColorComponentFlags as C;
                                let fields = match mask == ColorWriteMask::ALL {
                                    true => C::R | C::G | C::B | C::A,
                                    false => C::empty(),
                                };
                                assert_eq!(a.write_mask, fields, "{what}");
                            }
                        }
                    }
                }
            }
        }
    }
    // Of the twelve linear blends, five require a fetch on MoltenVK.
    // On the floor all but clear and plus require one. An empty mask drops it.
    let shapes = depth_stencil.len() * 2 * 2;
    let all = blends.len() * 2 * shapes;
    assert_eq!(made_count, VENUES.len() * all - 5 * shapes);
    assert_eq!(no_read, (5 + 10) * shapes);
    assert_eq!(floor_count, all - 10 * shapes);
    assert_eq!(refused_count, (VENUES.len() + 1) * all);
}

/// A pipeline without a fragment function and one whose function writes no color (depth alone)
/// leave a blended attachment as it is, under every mask: no blend, an empty mask. An unblended
/// mask of some of the format's channels is made, the mask of the fields, red and blue traded, in
/// `BGRA10_XR`'s `R16G16B16A16_UNORM` image or its twin's raw `R16G16B16A16_UINT` one. A written
/// blended attachment of the twin is refused under every mask (`refused`); `BGRA10_XR`'s blends
/// are [`wide_gamut_client_pipelines_blend_the_codes_or_are_refused`]'s.
#[test]
fn unwritten_and_masked_extended_range_attachments_are_made() {
    let Some(library) = library() else {
        return;
    };
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    use vk::ColorComponentFlags as C;
    let over = [
        BlendFactor::One,
        BlendFactor::OneMinusSourceAlpha,
        BlendFactor::One,
        BlendFactor::OneMinusSourceAlpha,
    ];
    let rgb = ColorWriteMask::RED
        .union(ColorWriteMask::GREEN)
        .union(ColorWriteMask::BLUE);
    // Each mask, and the mask of `BGRA10_XR`'s fields it is.
    let masks = [
        (ColorWriteMask::ALL, C::R | C::G | C::B | C::A),
        (ColorWriteMask::NONE, C::empty()),
        (rgb, C::R | C::G | C::B),
        (ColorWriteMask::ALPHA, C::A),
        (ColorWriteMask::RED, C::B),
        (
            ColorWriteMask::BLUE.union(ColorWriteMask::GREEN),
            C::R | C::G,
        ),
    ];
    let fragments = [
        None,
        Some("rt6_fill_depth32float"),
        Some("rt6_fill_rgba16float"),
    ];
    let mut made_count = 0;
    for stem in VENUES {
        let dev = device(stem);
        for pf in FORMATS {
            for blended in [false, true] {
                for (mask, fields) in masks {
                    for fragment in fragments {
                        for samples in [1, 4] {
                            let factors = blended.then_some(over);
                            let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                            d.fragment = fragment.map(function);
                            d.color_attachments[0] = Some(attachment(pf, factors, mask));
                            d.raster_sample_count = samples;
                            if fragment == Some("rt6_fill_depth32float") {
                                d.depth_format = Some(PixelFormat::Depth32Float);
                            }
                            let what = format!(
                                "{stem} {pf:?} blended {blended} mask {} {fragment:?} x{samples}",
                                mask.as_raw()
                            );
                            let written = fragment == Some("rt6_fill_rgba16float");
                            let codes = pf == PixelFormat::BGRA10XR;
                            if blended && written {
                                if !codes {
                                    refused(&dev, &d, &what);
                                }
                                continue;
                            }
                            let Some(pipe) = made(stem, &dev, &d, &what) else {
                                continue;
                            };
                            made_count += 1;
                            let a = pipe.graphics.color_attachments[0].expect("attachment");
                            assert!(a.blend.is_none(), "{what}");
                            let format = match codes {
                                true => vk::Format::R16G16B16A16_UNORM,
                                false => vk::Format::R16G16B16A16_UINT,
                            };
                            assert_eq!(a.format, format, "{what}");
                            let expected = match written {
                                false => C::empty(),
                                true => fields,
                            };
                            assert_eq!(a.write_mask, expected, "{what}");
                        }
                    }
                }
            }
        }
    }
    // Every shape but the written blended ones: `BGRA10_XR`'s on the four venues at both sample
    // counts, the twin's on the three venues of four samples and lavapipe's single-sampled half.
    let shapes = 2 * masks.len() * fragments.len() - masks.len();
    assert_eq!(made_count, 4 * shapes * 2 + (3 * shapes * 2 + shapes));
}

/// On the runtime's floor (no `fragmentShaderPixelInterlock`), a written blended `BGRA10_XR_sRGB`
/// attachment is refused `NotImplemented(Format)`, as on every device: no device would make it.
/// On the floor the function cannot read the destination for source-over and Vulkan lacks
/// the image for plus. Adding the image allows plus. Adding `dualSrcBlend` too allows
/// source-over with a second output. The unwritten attachment takes no blend on either.
#[test]
fn the_floor_blends_bgra10_xr_codes_and_refuses_its_twin() {
    let Some(library) = library() else {
        return;
    };
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    use crate::device::requirements::VkFeature;
    use BlendFactor as F;
    let over = [
        F::One,
        F::OneMinusSourceAlpha,
        F::One,
        F::OneMinusSourceAlpha,
    ];
    let plus = [F::One; 4];
    let stem = "runtime-floor";
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let floor = DeviceDescription::from_khronos_json(&text, None).expect("description");
    let mut desc = with_the_unorm_image(floor);
    let single = Device::from_queries(desc.clone()).expect("device");
    assert!(
        desc.features.insert(VkFeature::DualSrcBlend),
        "not the floor's"
    );
    desc.limits.max_fragment_dual_src_attachments = 1;
    let paired = Device::from_queries(desc).expect("device");
    let compile = |dev: &Device, pf: PixelFormat, factors: [F; 4], fill: Option<&str>| {
        let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
        d.fragment = fill.map(function);
        d.color_attachments[0] = Some(attachment(pf, Some(factors), ColorWriteMask::ALL));
        dev.compile_render_pipeline(&d, &Budget::standard())
    };
    for fill in ["rt6_fill_rgba16float", "rt6_fill_rgba32float"] {
        let what = format!("{stem} {fill}");
        let floor = device(stem);
        match compile(&floor, PixelFormat::BGRA10XR, over, Some(fill)) {
            Err(Error::Unsupported(u)) => lacks_fetch(&u, &what),
            other => panic!("{what}: {:?}", other.map(|_| ())),
        }
        match compile(&floor, PixelFormat::BGRA10XR, plus, Some(fill)) {
            Err(Error::Unsupported(u)) => floor_lacks_the_image(&u, &what, true),
            other => panic!("{what} plus: {:?}", other.map(|_| ())),
        }
    }
    for (dev, dual) in [(paired, true), (single, false)] {
        for pf in FORMATS {
            for fill in ["rt6_fill_rgba16float", "rt6_fill_rgba32float"] {
                let what = format!("{stem} dual {dual} {pf:?} {fill}");
                let made = compile(&dev, pf, over, Some(fill));
                match (pf, dual, made) {
                    (PixelFormat::BGRA10XR, true, Ok(pipe)) => {
                        let a = pipe.graphics.color_attachments[0].expect("attachment");
                        let b = a.blend.expect("a blend");
                        assert_eq!(b.dst_color, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA, "{what}");
                    }
                    (PixelFormat::BGRA10XR, false, Err(Error::Unsupported(u))) => {
                        lacks_fetch(&u, &what)
                    }
                    (_, _, Err(Error::Unsupported(u))) if pf != PixelFormat::BGRA10XR => {
                        assert_eq!(u.feature, Feature::Format, "{what}: {u:?}");
                        assert_eq!(u.needs, Needs::NotImplemented, "{what}: {u:?}");
                    }
                    (_, _, other) => panic!("{what}: {:?}", other.map(|_| ())),
                }
                if pf == PixelFormat::BGRA10XR {
                    let pipe = compile(&dev, pf, plus, Some(fill))
                        .unwrap_or_else(|e| panic!("{what} plus: {e:?}"));
                    let a = pipe.graphics.color_attachments[0].expect("attachment");
                    let b = a.blend.expect("a blend");
                    assert_eq!(b.dst_color, vk::BlendFactor::ONE, "{what} plus");
                }
            }
            let pipe = compile(&dev, pf, over, None)
                .unwrap_or_else(|e| panic!("{stem} dual {dual} {pf:?} unwritten: {e:?}"));
            let a = pipe.graphics.color_attachments[0].expect("attachment");
            assert!(
                a.blend.is_none() && a.write_mask.is_empty(),
                "{stem} dual {dual} {pf:?}"
            );
        }
    }
}

/// An unblended write of some of the codes one word holds (the two-plane
/// `_sRGB` twin's color word), which no mask of the raw components gives, from a `half4` output and
/// a `float4` one, is refused by `FormatCause::ExtendedRangeMask` on every device here, lavapipe and the floor included: the
/// merge over an ordered read of the attachment is not built. At four samples a device that lacks
/// the raw format's samples may name that instead.
#[test]
fn a_mask_of_some_codes_of_a_word_is_refused_on_every_device() {
    let Some(library) = library() else {
        return;
    };
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let formats = [PixelFormat::RGB10A82PXR10SRGB];
    let masks = [
        ColorWriteMask::RED,
        ColorWriteMask::BLUE.union(ColorWriteMask::GREEN),
        ColorWriteMask::RED.union(ColorWriteMask::ALPHA),
    ];
    let stems = [
        "nvidia-rtx50-linux",
        "nvidia-rtx5080-laptop",
        "moltenvk-m3",
        "intel-uhd770-rpls-anv",
        "lavapipe",
        "runtime-floor",
    ];
    let mut refused = 0;
    for stem in stems {
        let dev = device(stem);
        for pf in formats {
            for mask in masks {
                for fill in ["rt6_fill_rgba16float", "rt6_fill_rgba32float"] {
                    for samples in [1, 4] {
                        let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                        d.fragment = Some(function(fill));
                        d.color_attachments[0] = Some(attachment(pf, None, mask));
                        d.raster_sample_count = samples;
                        let what =
                            format!("{stem} {pf:?} mask {} {fill} x{samples}", mask.as_raw());
                        match dev.compile_render_pipeline(&d, &Budget::standard()) {
                            Err(Error::Unsupported(u))
                                if u.needs == Needs::NotImplemented
                                    && u.cause
                                        == Some(Cause::Format(FormatCause::ExtendedRangeMask)) =>
                            {
                                refused += 1;
                            }
                            Err(e) if samples > 1 && lacks_samples(&e) => {}
                            other => panic!("{what}: {:?}", other.map(|_| ())),
                        }
                    }
                }
            }
        }
    }
    assert!(refused >= stems.len() * formats.len() * masks.len() * 2);
}
