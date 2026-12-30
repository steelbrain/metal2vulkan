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
//!   when it needs one, which a pipeline gives at color 0 written alone. Otherwise the fragment
//!   function blends decoded values. A device with neither the loop nor ordered input reads refuses
//!   that fetch ([`lacks_fetch`]), unless the mask drops the write. The floor also lacks the
//!   UNORM image as a color attachment and as a blended one ([`floor_lacks_the_image`]).
//! - For `BGRA10_XR_sRGB` the fragment function blends every equation of these in linear light, as
//!   it does for `BGR10_XR_sRGB`, reading the destination as an ordinary color fetch does, which
//!   needs neither the loop nor ordered input reads: Vulkan's blend is off. Its image is
//!   `BGRA10_XR`'s, which the floor lacks.
//! - Every other pipeline is made: an unwritten one with no blend and an empty mask, a partly
//!   masked one under the mask of its fields.
//!
//! An unblended mask of some of the codes one word holds (the two-plane `_sRGB`
//! twin's) is refused on every device (`FormatCause::ExtendedRangeMask`): their merge over an
//! ordered read of the attachment is not built. No GPU is used.

use super::*;
use crate::error::{Cause, Error, FormatCause, Needs, Unsupported};
use crate::metal::{BlendFactor, ColorWriteMask};
use crate::pipeline::descriptor::{ColorAttachmentDescriptor, RenderPipelineDescriptor};
use crate::pipeline::testing::{description, device, llvm_assemble};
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

/// The fixture's library.
fn library() -> Library {
    Library::from_air(&llvm_assemble(
        &crate::pipeline::testing::engine_dir().join("rt6_samples.ll"),
    ))
    .expect("library")
}

/// Compile `d` on `dev`: the pipeline, or a panic naming `what`.
fn made(dev: &Device, d: &RenderPipelineDescriptor, what: &str) -> RenderPipeline {
    match dev.compile_render_pipeline(d, &Budget::standard()) {
        Ok(pipe) => pipe,
        Err(e) => panic!("{what}: {e:?}"),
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
    let library = library();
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
    let (mut made_count, mut floor_count, mut no_read) = (0, 0, 0);
    for stem in VENUES.into_iter().chain(["runtime-floor"]) {
        let dev = device(stem);
        for pf in FORMATS {
            let twin = pf == PixelFormat::BGRA10XRSRGB;
            for (name, factors, codes) in blends {
                let codes = codes.filter(|_| !twin);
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
                                let shader = match codes {
                                    None => true,
                                    Some((color, alpha)) => {
                                        stem == "runtime-floor"
                                            && [color, alpha].iter().any(|f| second.contains(f))
                                    }
                                };
                                if shader
                                    && !twin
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
    // Of the twelve blends of the linear format, five require a fetch in place on MoltenVK.
    // On the floor all but clear and plus require one. An empty mask drops it.
    let shapes = depth_stencil.len() * 2 * 2;
    let all = blends.len() * 2 * shapes;
    assert_eq!(made_count, FORMATS.len() * VENUES.len() * all - 5 * shapes);
    assert_eq!(no_read, (5 + 10) * shapes);
    assert_eq!(floor_count, FORMATS.len() * all - 10 * shapes);
}

/// A blend of a linear format whose destination factor Vulkan reads from a second output is
/// Vulkan's at color 0 of a function that writes no other attachment, also where the pipeline
/// attaches one, and the fragment function's everywhere else, on every device: at color 1, beside a
/// written color 0, an unwritten one or none, and at color 0 beside a written color 1. No state
/// then reads a second output, and a device that reads no attachment (MoltenVK's) refuses the fetch
/// at that color, unless the mask drops the write. A blend that reads no second output is Vulkan's
/// at every color.
#[test]
fn a_blend_beside_another_written_color_is_the_functions() {
    use crate::device::VkFeature;
    use crate::error::Attachment;
    use vk::BlendFactor as V;
    use BlendFactor as F;
    let pair = Library::from_air(&llvm_assemble(
        &crate::pipeline::testing::engine_dir().join("rt6_pair.ll"),
    ))
    .expect("library");
    let fills = library();
    let function = |library: &Library, name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let over = [
        F::One,
        F::OneMinusSourceAlpha,
        F::One,
        F::OneMinusSourceAlpha,
    ];
    let screen = [
        F::One,
        F::OneMinusSourceColor,
        F::One,
        F::OneMinusSourceColor,
    ];
    let plus = [F::One; 4];
    let seconds = [
        V::SRC1_COLOR,
        V::ONE_MINUS_SRC1_COLOR,
        V::SRC1_ALPHA,
        V::ONE_MINUS_SRC1_ALPHA,
    ];
    // The format and its blend, and whether Vulkan's blend of the codes reads a second output.
    let blends = [
        (PixelFormat::BGRA10XR, over, true),
        (PixelFormat::BGRA10XR, screen, true),
        (PixelFormat::BGRA10XR, plus, false),
        (PixelFormat::BGR10XR, screen, true),
        (PixelFormat::BGR10XR, over, false),
    ];
    let two = [(&pair, "rt6_pair_vertex"), (&pair, "rt6_pair_two")];
    let second = [(&pair, "rt6_pair_vertex"), (&pair, "rt6_pair_second")];
    let first = [
        (&fills, "rt6_fill_vertex"),
        (&fills, "rt6_fill_rgba32float"),
    ];
    // The functions, the blended color, whether another is attached, and whether the pipeline gives
    // the blend a second output.
    let shapes = [
        (two, 1, true, false),
        (two, 0, true, false),
        (second, 1, true, false),
        (second, 1, false, false),
        (first, 0, true, true),
        (first, 0, false, true),
    ];
    let (mut vulkans, mut functions, mut refused) = (0, 0, 0);
    for stem in VENUES {
        let dev = device(stem);
        for (pf, factors, reads) in blends {
            for ([vertex, fragment], color, beside, gives) in shapes {
                for mask in [ColorWriteMask::ALL, ColorWriteMask::NONE] {
                    let what = format!(
                        "{stem} {pf:?} {factors:?} {} at {color}, another {beside}, mask {}",
                        fragment.1,
                        mask.as_raw()
                    );
                    let mut d = RenderPipelineDescriptor::new(function(vertex.0, vertex.1));
                    d.fragment = Some(function(fragment.0, fragment.1));
                    d.color_attachments[color] = Some(attachment(pf, Some(factors), mask));
                    d.color_attachments[1 - color] =
                        beside.then(|| ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
                    let in_function = reads && !gives;
                    let made = dev.compile_render_pipeline(&d, &Budget::standard());
                    if in_function && !mask.is_empty() && stem == "moltenvk-m3" {
                        match made {
                            Err(Error::Unsupported(u))
                                if u.feature == Feature::FramebufferFetch =>
                            {
                                let at = u.location.as_ref().and_then(|l| l.attachment());
                                assert_eq!(at, Some(Attachment::Color(color as u32)), "{what}");
                            }
                            other => panic!("{what}: {:?}", other.map(|_| ())),
                        }
                        refused += 1;
                        continue;
                    }
                    let pipe = made.unwrap_or_else(|e| panic!("{what}: {e:?}"));
                    let blend = pipe.graphics.color_attachments[color].expect("color").blend;
                    let read = blend.is_some_and(|b| {
                        [b.src_color, b.dst_color, b.src_alpha, b.dst_alpha]
                            .iter()
                            .any(|f| seconds.contains(f))
                    });
                    assert_eq!(blend.is_none(), in_function, "{what}: {blend:?}");
                    assert_eq!(read, reads && gives, "{what}: {blend:?}");
                    let features = pipe.graphics.color_blend_features();
                    assert_eq!(features.contains(&VkFeature::DualSrcBlend), read, "{what}");
                    match in_function {
                        true => functions += 1,
                        false => vulkans += 1,
                    }
                }
            }
        }
    }
    // Three blends of five read a second output, and four shapes of six give none.
    let venues = VENUES.len();
    assert_eq!(refused, 3 * 4);
    assert_eq!(functions, 3 * 4 * (2 * venues - 1));
    assert_eq!(vulkans, (5 * 6 - 3 * 4) * 2 * venues);
}

/// A pipeline without a fragment function and one whose function writes no color (depth alone)
/// leave a blended attachment as it is, under every mask: no blend, an empty mask. An unblended
/// mask of some of the format's channels is made, the mask of the fields, red and blue traded, in
/// the `R16G16B16A16_UNORM` image. The written blends are [`wide_gamut_client_pipelines_blend_the_codes_or_are_refused`]'s.
#[test]
fn unwritten_and_masked_extended_range_attachments_are_made() {
    let library = library();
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
                            if blended && written {
                                continue;
                            }
                            let pipe = made(&dev, &d, &what);
                            made_count += 1;
                            let a = pipe.graphics.color_attachments[0].expect("attachment");
                            assert!(a.blend.is_none(), "{what}");
                            assert_eq!(a.format, vk::Format::R16G16B16A16_UNORM, "{what}");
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
    // Every shape but the written blended ones, at both sample counts.
    let shapes = 2 * masks.len() * fragments.len() - masks.len();
    assert_eq!(made_count, FORMATS.len() * VENUES.len() * shapes * 2);
}

/// On the runtime's floor `BGRA10_XR_sRGB` blends in the function wherever its image is a color
/// attachment, which the floor's description lacks. For `BGRA10_XR` there the function cannot read the destination for source-over and Vulkan lacks
/// the image for plus. Adding the image allows plus. Adding `dualSrcBlend` too allows
/// source-over with a second output. The unwritten attachment takes no blend on either.
#[test]
fn the_floor_blends_bgra10_xr_codes_and_its_twin_in_the_function() {
    let library = library();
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
    let floor = description(stem).expect("description");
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
        for (pf, blended) in [
            (PixelFormat::BGRA10XR, true),
            (PixelFormat::BGRA10XRSRGB, false),
        ] {
            match compile(&floor, pf, plus, Some(fill)) {
                Err(Error::Unsupported(u)) => floor_lacks_the_image(&u, &what, blended),
                other => panic!("{what} {pf:?} plus: {:?}", other.map(|_| ())),
            }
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
                    (PixelFormat::BGRA10XRSRGB, _, Ok(pipe)) => {
                        let a = pipe.graphics.color_attachments[0].expect("attachment");
                        assert!(a.blend.is_none(), "{what}");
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
    let library = library();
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
                            Err(Error::Unsupported(u))
                                if samples > 1 && u.feature == Feature::RasterSampleCount => {}
                            other => panic!("{what}: {:?}", other.map(|_| ())),
                        }
                    }
                }
            }
        }
    }
    assert!(refused >= stems.len() * formats.len() * masks.len() * 2);
}
