//! Extended-range render targets: a fragment function's `float` or `half` output to an attachment
//! of one of Apple's extended-range formats held raw is written as the raw texel Metal stores, and
//! the attachment holds the format's raw texels. To either `BGR10_XR` or `BGRA10_XR` format, held
//! as UNORM codes, the function writes the codes' fractions. On `RGB10A8_2P_XR10` it writes the
//! color plane using linear XR codes and the alpha plane as a color attachment of its own
//! ([`fragment_outputs_to_unorm_targets_write_codes`], [`two_plane_targets_render_their_alpha_planes_past_the_last_attachment`]).
//!
//! - On every committed profile, a fragment function compiled for a pipeline with such an
//!   attachment (`rt6_fill_rgba32float`, `rt6_fill_rgba16float`) records the attachment
//!   (`ColorForm::Raw`), keeps its interface variable's Metal type, declares the
//!   output variable as the raw format's unsigned components, and links: the attachment takes
//!   the raw format, a write of every raw component
//!   under a full mask and of none under an empty one, no blend, and both modules pass L3.
//! - A blended attachment the function does not write (no fragment function) links with no blend
//!   and an empty mask, as Metal leaves an unwritten attachment; one it writes is refused
//!   `NotImplemented(Format)` on every device (`lower::fragment::fetch`;
//!   a padded form's blend is `engine_padded_blends`'). A mask of some of a padded format's
//!   channels is its raw words'.
//!   The two-plane `_sRGB` twin's mask of its three color codes alone is its color word's, of alpha
//!   alone its alpha byte's. A blended attachment no first output writes links so whatever its form, a padded
//!   or bfloat one's too.
//! - Refused, typed: a blended attachment the function writes, a fetch of the attachment
//!   (`NotImplemented(Format)`, on every device), a mask of some of the codes one word holds
//!   (`FormatCause::ExtendedRangeMask`, on every device: their merge over an ordered read of the
//!   attachment is not built, `blended_pipelines`), an
//!   integer or a `float` output (Metal's pipeline errors, `ColorAttachment`), a fragment compiled
//!   without the pipeline's attachments (`NeedsInput(ColorWrites)`).

use super::*;
use crate::error::{Cause, DescriptorError, Error, FormatCause, MetalAnswer, Needs, RuntimeInput};
use crate::metal::ColorWriteMask;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::lower_inputs::ExtendedRangeColor;
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::{IoNumeric, IoRole};
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{
    compile, compile_with, description, engine_dir, fragment_inputs, llvm_assemble, spirv_insts,
};
use crate::spirv::testing::{check_words_valid, spirv_dis};
use crate::vk;

/// The committed profiles of the venues: each desktop driver's and MoltenVK's.
const VENUES: [&str; 5] = [
    "amd-780m-radv",
    "intel-irisxe-rplp-anv",
    "lavapipe",
    "moltenvk-m3",
    "nvidia-rtx5080-laptop",
];

/// The XR format held raw and its form.
const FORMATS: [(PixelFormat, ExtendedRange); 1] = [(
    PixelFormat::RGB10A82PXR10SRGB,
    ExtendedRange::Planes { srgb: true },
)];

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("rt6_samples.ll"))
}

fn venue(stem: &str) -> crate::device::profile::DeviceProfile {
    profile(stem).expect("committed profile")
}

/// A render pipeline of one color attachment, `pf`, written under `mask` and blended where
/// `blended` (adding the source to the destination).
fn pipeline_of(pf: PixelFormat, mask: ColorWriteMask, blended: bool) -> RenderLinkInputs {
    let mut a = ColorAttachmentDescriptor::new(pf);
    a.write_mask = mask;
    if blended {
        a.blending_enabled = true;
        a.destination_rgb_blend_factor = metal::BlendFactor::One;
        a.destination_alpha_blend_factor = metal::BlendFactor::One;
    }
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(a);
    r
}

/// The form an attachment of `pf` is held in.
fn form_of(pf: PixelFormat) -> ExtendedRange {
    ExtendedRange::of(pf).expect("an extended-range format")
}

fn render(r: &RenderLinkInputs) -> LinkInputs {
    LinkInputs::Render(Box::new(r.clone()))
}

fn is_format_refusal(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u) if u.feature == Feature::Format && u.needs == Needs::NotImplemented)
}

/// The fixture's `float4` and `half4` fills compile for each format's attachment on every venue,
/// write its raw texel through an unsigned output variable, and link with the raw format (the
/// module docs).
#[test]
fn fragment_outputs_to_extended_range_targets_write_raw_texels() {
    let bc = fixture();
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, form) in FORMATS {
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                for (mask, written) in [
                    (ColorWriteMask::ALL, true),
                    (ColorWriteMask::NONE, false),
                    (ColorWriteMask::ALPHA, false),
                ] {
                    let what = format!("{stem} {entry} {pf:?} {mask:?}");
                    let r = pipeline_of(pf, mask, false);
                    let inputs = fragment_inputs(&r, &p);
                    let f = compile_with(&bc, entry, &p, &inputs)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let linked = link(&[&v, &f], &render(&r), &p);
                    // A mask of alpha alone keeps the two-plane `_sRGB` twin's alpha byte, the
                    // second raw component beside the color word.
                    if mask == ColorWriteMask::ALPHA {
                        let field = vk::ColorComponentFlags::G;
                        let l = linked.unwrap_or_else(|e| panic!("{what}: link: {e}"));
                        let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                            .expect("attachment");
                        assert_eq!(a.write_mask, field, "{what}");
                        continue;
                    }
                    let l = linked.unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    assert_eq!(
                        f.interface.io.held(0).raw(),
                        Some(ExtendedRangeColor::new(form, false)),
                        "{what}"
                    );
                    let color = f
                        .interface
                        .io
                        .outputs
                        .iter()
                        .find(|o| {
                            matches!(
                                o.role,
                                IoRole::Color {
                                    attachment: 0,
                                    index: 0
                                }
                            )
                        })
                        .expect("color output");
                    assert_eq!(
                        (color.ty.numeric, color.ty.components),
                        (IoNumeric::Float, 4),
                        "{what}"
                    );
                    let g = l.graphics.as_ref().expect("graphics");
                    let a = g.color_attachments[0].expect("attachment");
                    use vk::ColorComponentFlags as C;
                    let raw = match form.raw_components() {
                        1 => C::R,
                        2 => C::R | C::G,
                        _ => C::R | C::G | C::B | C::A,
                    };
                    assert_eq!(a.format, form.raw_format(), "{what}");
                    assert_eq!(
                        a.write_mask,
                        if written { raw } else { C::empty() },
                        "{what}"
                    );
                    assert!(a.blend.is_none(), "{what}");
                    let words: Vec<Vec<u32>> = [&*v, &*f]
                        .iter()
                        .map(|s| {
                            let w = relocate(s, &l.table).expect("relocate");
                            check_words_valid(&w, &s.requirements, &p)
                                .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                            w
                        })
                        .collect();
                    let text = spirv_dis(&words[1]);
                    let pointer = match form.raw_components() {
                        1 => "%_ptr_Output_uint = OpTypePointer Output %uint",
                        2 => "%_ptr_Output_v2uint = OpTypePointer Output %v2uint",
                        _ => "%_ptr_Output_v4uint = OpTypePointer Output %v4uint",
                    };
                    assert!(text.contains(pointer), "{what}\n{text}");
                }
            }
        }
    }
}

/// An RGB blend on a target without alpha has nothing to do under a mask
/// of alpha alone or none. Metal 4's unspecialized mask still writes every channel.
/// Min and max ignore constant and second-source factors even on a device that
/// could not use them in a Vulkan blend.
#[test]
fn xr_srgb_blends_only_read_written_channels_and_used_factors() {
    use crate::device::requirements::VkFeature;
    use crate::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
    use crate::pipeline::PrecisionNote;
    let bc = fixture();
    let mut p = venue("moltenvk-m3");
    p.edit(|x| {
        x.fragment.dual_src_blend = false;
        x.enabled.features.remove(&VkFeature::DualSrcBlend);
        x.enabled
            .features
            .remove(&VkFeature::ConstantAlphaColorBlendFactors);
    });
    let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
    for (mask, op, src, dst, reads) in [
        (M::NONE, O::Add, F::One, F::One, false),
        (M::ALPHA, O::Add, F::BlendColor, F::One, false),
        (
            M::UNSPECIALIZED,
            O::Add,
            F::One,
            F::OneMinusSourceAlpha,
            true,
        ),
        (M::RED, O::Min, F::Source1Color, F::BlendAlpha, true),
        (
            M::BLUE,
            O::Max,
            F::OneMinusBlendAlpha,
            F::Source1Alpha,
            true,
        ),
    ] {
        let what = format!("{mask:?} {op:?} {src:?} {dst:?}");
        let mut r = pipeline_of(PixelFormat::BGR10XRSRGB, mask, true);
        let c = r.color_attachments[0].as_mut().unwrap();
        c.rgb_blend_operation = op;
        c.source_rgb_blend_factor = src;
        c.destination_rgb_blend_factor = dst;
        c.source_alpha_blend_factor = F::Source1Alpha;
        let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let fetch = f
            .interface
            .push
            .fields
            .iter()
            .any(|e| matches!(e.field, PushField::FetchedColor { color: 0, .. }));
        assert_eq!(fetch, reads, "{what}: fetch");
        assert_eq!(
            f.precision.contains(&PrecisionNote::ExtendedRangeBlend),
            reads,
            "{what}"
        );
        let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        let a = l.graphics.as_ref().unwrap().color_attachments[0].unwrap();
        assert!(a.blend.is_none(), "{what}");
        assert_eq!(a.write_mask.is_empty(), !reads, "{what}");
        let words = relocate(&f, &l.table).expect("relocate");
        check_words_valid(&words, &f.requirements, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}

/// Alpha to one changes both RGB factors before attachment zero's shader blend.
/// Another attachment still uses the fragment's alpha. A compiled fragment for
/// one mode must not link under the other.
#[test]
fn xr_srgb_alpha_to_one_affects_only_the_first_attachment() {
    use crate::metal::BlendFactor as F;
    let bc = fixture();
    let p = venue("moltenvk-m3");
    let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
    let mut r = pipeline_of(PixelFormat::BGR10XRSRGB, ColorWriteMask::RED, true);
    let c = r.color_attachments[0].as_mut().unwrap();
    c.source_rgb_blend_factor = F::SourceAlpha;
    c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
    r.color_attachments[1] = r.color_attachments[0];
    for enabled in [false, true] {
        r.alpha_to_one = enabled;
        let inputs = fragment_inputs(&r, &p);
        for i in [0, 1] {
            let b = inputs.held(i).unorm().unwrap().blend.unwrap();
            let factors = if enabled && i == 0 {
                (F::One, F::Zero)
            } else {
                (F::SourceAlpha, F::OneMinusSourceAlpha)
            };
            assert_eq!((b.source_rgb, b.destination_rgb), factors, "color {i}");
        }
        let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &inputs).expect("fragment");
        let fetch = f
            .interface
            .push
            .fields
            .iter()
            .any(|e| matches!(e.field, PushField::FetchedColor { color: 0, .. }));
        assert_eq!(fetch, !enabled);
        let linked = link(&[&v, &f], &render(&r), &p).expect("matching factors");
        assert_eq!(f.interface.io.opaque_color, enabled);
        assert!(!linked.graphics.as_ref().unwrap().alpha_to_one);
        let words = relocate(&f, &linked.table).expect("relocate");
        check_words_valid(&words, &f.requirements, &p).expect("valid fragment");
        r.alpha_to_one = !enabled;
        assert_eq!(
            link(&[&v, &f], &render(&r), &p).unwrap_err(),
            Error::NeedsInput(RuntimeInput::ColorWrites)
        );
    }
}

/// Alpha to one is the fragment function's where color 0's image does not hold Metal's alpha as its
/// own alpha: the state's switch is off, the pipeline needs no feature, source-over keeps no
/// destination term, and a fragment compiled without it does not link, nor one with it into a
/// pipeline without alpha to one. Everywhere else, color 0 of an ordinary format or another
/// attachment of one of these, the switch is Vulkan's.
#[test]
fn alpha_to_one_is_the_functions_where_the_image_does_not_hold_metal_s_alpha() {
    use crate::device::VkFeature;
    use crate::metal::BlendFactor as F;
    use PixelFormat as P;
    let bc = fixture();
    for feature in [true, false] {
        let mut desc = description("lavapipe").unwrap();
        if !feature {
            assert!(desc.features.remove(&VkFeature::AlphaToOne));
        }
        let device = crate::device::Device::from_queries(desc).unwrap();
        let p = device.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        for (pf, blended) in [
            (P::BGRA10XR, true),
            (P::BGR10XR, true),
            (P::RGB10A82PXR10, true),
            (P::ARGB8Unorm, true),
            (P::BGRA10XRSRGB, true),
            (P::RGB10A82PXR10SRGB, false),
        ] {
            for over in [false, true] {
                let what = format!("feature {feature} {pf:?} over {over}");
                if over && !blended {
                    continue;
                }
                let mut r = pipeline_of(pf, ColorWriteMask::ALL, over);
                let c = r.color_attachments[0].as_mut().unwrap();
                c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                c.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
                let plain = compile_with(&bc, "rt6_fill_rgba32float", p, &fragment_inputs(&r, p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                r.alpha_to_one = true;
                let inputs = fragment_inputs(&r, p);
                let f = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(f.interface.io.opaque_color, "{what}");
                assert!(
                    f.interface
                        .io
                        .held_colors
                        .values()
                        .all(|h| h.factors.is_none()),
                    "{what}"
                );
                let l = link(&[&v, &f], &render(&r), p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let g = l.graphics.as_ref().unwrap();
                assert!(!g.alpha_to_one, "{what}");
                assert!(!g.multisample_features().contains(&VkFeature::AlphaToOne));
                let factors = g.color_attachments[0].unwrap().blend.map(|b| b.dst_color);
                assert!(
                    factors.is_none_or(|f| f == vk::BlendFactor::ZERO),
                    "{what}: {factors:?}"
                );
                let words = relocate(&f, &l.table).expect("relocate");
                check_words_valid(&words, &f.requirements, p)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let needs = Error::NeedsInput(RuntimeInput::ColorWrites);
                let e = link(&[&v, &plain], &render(&r), p).unwrap_err();
                assert_eq!(e, needs, "{what}: compiled without");
                r.alpha_to_one = false;
                if !over {
                    let e = link(&[&v, &f], &render(&r), p).unwrap_err();
                    assert_eq!(e, needs, "{what}: linked without");
                }
            }
        }
        // Color 1 of such a format beside an ordinary color 0 keeps its own alpha.
        let mut r = pipeline_of(P::RGBA8Unorm, ColorWriteMask::ALL, false);
        r.color_attachments[1] =
            pipeline_of(P::ARGB8Unorm, ColorWriteMask::ALL, false).color_attachments[0];
        r.alpha_to_one = true;
        let inputs = fragment_inputs(&r, p);
        assert!(!inputs.opaque_color, "feature {feature}");
        let f = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs).expect("fragment");
        assert!(!f.interface.io.opaque_color, "feature {feature}");
        match link(&[&v, &f], &render(&r), p) {
            Ok(l) => assert!(feature && l.graphics.as_ref().unwrap().alpha_to_one),
            Err(Error::Unsupported(u)) => {
                assert!(!feature && u.feature == Feature::AlphaToOne, "{u:?}");
            }
            Err(e) => panic!("feature {feature}: {e}"),
        }
    }
}

/// Metal's pipeline error for a blend of color 0 by a second output the function does not return.
fn no_second_output() -> Error {
    Error::InvalidDescriptor(DescriptorError::ColorAttachment {
        index: 0,
        metal: MetalAnswer::NilWithError,
    })
}

/// A source-only blend needs no fetch, even at four samples; one by the encoder's blend color or
/// its alpha pushes the color. One by a second output that the function does not return is Metal's
/// pipeline error, before a pipeline can blend the nonlinear codes.
#[test]
fn xr_srgb_distinguishes_source_only_blends_and_absent_second_outputs() {
    use crate::metal::BlendFactor as F;
    use crate::pipeline::PrecisionNote;
    let bc = fixture();
    let p = venue("lavapipe");
    let mut r = pipeline_of(PixelFormat::BGR10XRSRGB, ColorWriteMask::ALL, true);
    for (src, dst, returned) in [
        (F::One, F::Zero, true),
        (F::SourceAlpha, F::Zero, true),
        (F::SourceColor, F::OneMinusDestinationAlpha, true),
        (F::BlendColor, F::Zero, true),
        (F::OneMinusBlendAlpha, F::Zero, true),
        (F::Source1Alpha, F::Zero, false),
        (F::One, F::OneMinusSource1Color, false),
    ] {
        let c = r.color_attachments[0].as_mut().unwrap();
        c.source_rgb_blend_factor = src;
        c.destination_rgb_blend_factor = dst;
        let mut inputs = fragment_inputs(&r, &p);
        inputs.multisampled = true;
        let compiled = compile_with(&bc, "rt6_fill_rgba32float", &p, &inputs);
        if !returned {
            let e = compiled.expect_err("the factor reads a second output");
            assert_eq!(e, no_second_output(), "{src:?} {dst:?}");
            continue;
        }
        let a = compiled.expect("source only");
        let fields = &a.interface.push.fields;
        assert!(!fields
            .iter()
            .any(|f| matches!(f.field, PushField::FetchedColor { .. })));
        assert_eq!(
            fields.iter().any(|f| f.field == PushField::BlendColor),
            matches!(src, F::BlendColor | F::OneMinusBlendAlpha),
            "{src:?} {dst:?}"
        );
        assert!(!a.precision.contains(&PrecisionNote::ExtendedRangeFetch));
        assert!(!a
            .precision
            .contains(&PrecisionNote::UnorderedFetchWithinDraw));
        assert_eq!(
            a.precision.contains(&PrecisionNote::ExtendedRangeBlend),
            src != F::One
        );
    }
}

/// A `BGR10_XR_sRGB` shader blend clamps its source, and the destination a blend reads, to the
/// linear-light values of codes 0 and 1022, as Metal's blend and its tile do (an Apple M3 Max, the
/// conformance suite's recordings): every channel `xr-blend-bgr10xr-srgb-one-zero` stores for a
/// source past `638 / 510` is code 947, the encode of that value, and `-add`'s destination term is
/// code 1022's linear value where its code decodes past it. On every venue the fragment's words
/// hold the bounds as constants, `638 / 510` for the source and `638` times the `f32` nearest
/// `1 / 510` for the fetched destination (`lower::texture::extended_unorm::fetched`), and not the
/// decode of code 1022 (Metal's table step 13672 over 8192, 1.6689), which a clamp of the source
/// to the sRGB twin's own codes would hold.
#[test]
fn xr_srgb_blends_clamp_source_and_destination_in_linear_light() {
    use crate::metal::format::extended_srgb::SRGB_DECODE_STEPS;
    use crate::metal::BlendFactor as F;
    let bc = fixture();
    // Whether `words` hold a one-word `OpConstant` (43) of the bits of `value`.
    let holds = |words: &[u32], value: f32| {
        for inst in spirv_insts(words) {
            let op = inst[0] & 0xFFFF;
            if op == 43 && inst.len() == 4 && inst.get(3) == Some(&value.to_bits()) {
                return true;
            }
        }
        false
    };
    let source = 638.0f32 / 510.0;
    let destination = 638.0f32 * (1.0f32 / 510.0);
    let decoded = f32::from(SRGB_DECODE_STEPS[638]) / 8192.0;
    assert_ne!(source.to_bits(), destination.to_bits());
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (name, dst, fetches) in [("one-zero", F::Zero, false), ("add", F::One, true)] {
            let what = format!("{stem} {name}");
            let mut r = pipeline_of(PixelFormat::BGR10XRSRGB, ColorWriteMask::ALL, true);
            let c = r.color_attachments[0].as_mut().expect("attachment");
            c.destination_rgb_blend_factor = dst;
            c.destination_alpha_blend_factor = dst;
            let inputs = fragment_inputs(&r, &p);
            let f = compile_with(&bc, "rt6_fill_rgba16float", &p, &inputs)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let l =
                link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: link: {e}"));
            let words = relocate(&f, &l.table).expect("relocate");
            assert!(holds(&words, source), "{what}: the source's linear bound");
            assert!(
                !holds(&words, decoded),
                "{what}: code 1022's decode as a bound"
            );
            assert_eq!(
                holds(&words, destination),
                fetches,
                "{what}: the destination's linear bound"
            );
        }
    }
}

/// The fixture's `float4` and `half4` fills compile for both `BGR10_XR` and both `BGRA10_XR` formats and an
/// `RGB10A8_2P_XR10` attachment on every venue: the function records the attachment
/// (`ColorForm::Unorm`, with `RGB10A8_2P_XR10`'s alpha plane at Vulkan's color
/// attachment 1), keeps its interface variable's Metal type, declares four `float`s, and links with
/// the UNORM image's format, Metal's mask on its channels (single-plane XR exchanges red and blue,
/// `BGR10_XR`'s and the color plane's alpha bits written with its codes) and no blend, both modules
/// passing L3, and notes the device's arithmetic of the codes (`DevicePackConversion`), which a
/// blend by Vulkan of those codes does not; `RGB10A8_2P_XR10`'s alpha plane is an `R8_UNORM` attachment whose red the mask's
/// alpha bit keeps. The sRGB twins compute these blends over a color fetch. Under premultiplied
/// source-over, each linear format blends with Vulkan's source factor one over one minus the
/// source alpha, which `BGRA10_XR` reads from a second output the function writes, Metal's
/// channels in the image's (every venue blends dual-source), and `BGR10_XR` and
/// `RGB10A8_2P_XR10`'s color plane from the first output's alpha lane, their alpha bits blended to
/// zeros, `RGB10A8_2P_XR10`'s alpha plane blending Metal's alpha equation in red; a blend reading
/// `BGRA10_XR`'s destination alpha, or `RGB10A8_2P_XR10`'s from the other plane, fetches it where
/// possible.
#[test]
fn fragment_outputs_to_unorm_targets_write_codes() {
    use crate::metal::BlendFactor as F;
    use crate::pipeline::lower_inputs::{ExtendedUnormBlend, ExtendedUnormColor, FactorLane};
    use crate::pipeline::PrecisionNote;
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let bc = fixture();
    let masks = [
        ColorWriteMask::ALL,
        ColorWriteMask::NONE,
        ColorWriteMask::RED,
        ColorWriteMask::BLUE.union(ColorWriteMask::GREEN),
        ColorWriteMask::ALPHA,
    ];
    for stem in VENUES {
        let p = venue(stem);
        assert!(p.fields().fragment.dual_src_blend, "{stem}");
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for pf in [
            PixelFormat::BGR10XR,
            PixelFormat::BGR10XRSRGB,
            PixelFormat::BGRA10XR,
            PixelFormat::BGRA10XRSRGB,
            PixelFormat::RGB10A82PXR10,
        ] {
            let srgb = matches!(pf, PixelFormat::BGR10XRSRGB | PixelFormat::BGRA10XRSRGB);
            let four = matches!(pf, PixelFormat::BGRA10XR | PixelFormat::BGRA10XRSRGB);
            let planes = pf == PixelFormat::RGB10A82PXR10;
            // The write the function records: `RGB10A8_2P_XR10`'s alpha plane at Vulkan's color
            // attachment 1, past the pipeline's one.
            let recorded = |write: ExtendedUnormColor| match planes {
                true => write.with_plane(1),
                false => write,
            };
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                for mask in masks {
                    let what = format!("{stem} {entry} {pf:?} {mask:?}");
                    let r = pipeline_of(pf, mask, false);
                    let inputs = fragment_inputs(&r, &p);
                    let f = compile_with(&bc, entry, &p, &inputs)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(
                        f.interface.io.held(0).unorm(),
                        Some(recorded(ExtendedUnormColor::new(pf))),
                        "{what}"
                    );
                    assert!(
                        f.precision.contains(&PrecisionNote::DevicePackConversion),
                        "{what}"
                    );
                    let l = link(&[&v, &f], &render(&r), &p)
                        .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                    assert_eq!(states.len(), 1 + usize::from(planes), "{what}");
                    let a = states[0].expect("attachment");
                    let format = match (four, planes) {
                        (true, _) => vk::Format::R16G16B16A16_UNORM,
                        (false, true) => vk::Format::A2R10G10B10_UNORM_PACK32,
                        (false, false) => vk::Format::A2B10G10R10_UNORM_PACK32,
                    };
                    assert_eq!(a.format, format, "{what}");
                    let want = match (four, mask) {
                        (_, m) if m == ColorWriteMask::NONE => C::empty(),
                        (_, m) if m == ColorWriteMask::ALL => C::R | C::G | C::B | C::A,
                        (true, m) if m == ColorWriteMask::RED => C::B,
                        (true, m) if m == ColorWriteMask::ALPHA => C::A,
                        (true, _) => C::R | C::G,
                        (false, m) if m == ColorWriteMask::RED && planes => C::R | C::A,
                        (false, m) if m == ColorWriteMask::RED => C::B | C::A,
                        (false, m) if m == ColorWriteMask::ALPHA => C::empty(),
                        (false, _) if planes => C::G | C::B | C::A,
                        (false, _) => C::G | C::R | C::A,
                    };
                    assert_eq!(a.write_mask, want, "{what}");
                    assert!(a.blend.is_none(), "{what}");
                    if planes {
                        let plane = states[1].expect("the alpha plane");
                        assert_eq!(plane.format, vk::Format::R8_UNORM, "{what}");
                        let kept = match mask.contains(ColorWriteMask::ALPHA) {
                            true => C::R,
                            false => C::empty(),
                        };
                        assert_eq!(plane.write_mask, kept, "{what}");
                        assert!(plane.blend.is_none(), "{what}");
                        assert!(
                            f.interface.io.outputs.iter().any(|o| o.role
                                == IoRole::Color {
                                    attachment: 1,
                                    index: 0
                                }),
                            "{what}"
                        );
                    }
                    for s in [&*v, &*f] {
                        let w = relocate(s, &l.table).expect("relocate");
                        check_words_valid(&w, &s.requirements, &p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    }
                }
                // Premultiplied source-over, and destination-over, which reads the destination's
                // alpha.
                for (name, factors) in [
                    ("over", [F::One, F::OneMinusSourceAlpha]),
                    ("destination-over", [F::OneMinusDestinationAlpha, F::One]),
                ] {
                    let what = format!("{stem} {entry} {pf:?} {name}");
                    let mut r = pipeline_of(pf, ColorWriteMask::ALL, true);
                    let c = r.color_attachments[0].as_mut().expect("attachment");
                    c.source_rgb_blend_factor = factors[0];
                    c.destination_rgb_blend_factor = factors[1];
                    c.source_alpha_blend_factor = factors[0];
                    c.destination_alpha_blend_factor = factors[1];
                    let inputs = fragment_inputs(&r, &p);
                    let compiled = compile_with(&bc, entry, &p, &inputs);
                    let destination_alpha = (four || planes) && name == "destination-over";
                    if destination_alpha && !srgb && stem == "moltenvk-m3" {
                        match compiled {
                            Err(Error::Unsupported(u)) => {
                                super::blended_pipelines::lacks_fetch(&u, &what)
                            }
                            other => panic!("{what}: {:?}", other.map(|_| ())),
                        }
                        continue;
                    }
                    let shader = destination_alpha || srgb;
                    let f = compiled.unwrap_or_else(|e| panic!("{what}: {e}"));
                    // Only a shader blend encodes the result in the function.
                    assert_eq!(
                        f.precision.contains(&PrecisionNote::DevicePackConversion),
                        shader,
                        "{what}"
                    );
                    let blend = ExtendedUnormBlend::of(r.color_attachments[0].as_ref().unwrap());
                    assert_eq!(
                        f.interface.io.held(0).unorm(),
                        Some(recorded(ExtendedUnormColor::new(pf).with_blend(blend))),
                        "{what}"
                    );
                    let l = link(&[&v, &f], &render(&r), &p)
                        .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                    let a = states[0].expect("attachment");
                    if shader {
                        assert!(a.blend.is_none(), "{what}: a second blend");
                        assert!(
                            f.precision.contains(&PrecisionNote::ExtendedRangeFetch),
                            "{what}"
                        );
                        assert!(
                            f.precision.contains(&PrecisionNote::ExtendedRangeBlend),
                            "{what}"
                        );
                        assert!(f.interface.io.held(0).factors.is_none());
                        let words = relocate(&f, &l.table).expect("relocate");
                        check_words_valid(&words, &f.requirements, &p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                        continue;
                    }
                    let b = a.blend.expect("a blend");
                    assert_eq!(b.src_color, V::ONE, "{what}");
                    let (dst, lanes) = match (four, planes, name) {
                        (true, ..) => (
                            V::ONE_MINUS_SRC1_ALPHA,
                            Some([2, 1, 0, 3].map(FactorLane::Output)),
                        ),
                        // `BGR10_XR` and the color plane read the source alpha from the first
                        // output's alpha lane, their alpha bits blended to zeros.
                        (false, true, _) | (false, false, "over") => (V::ONE_MINUS_SRC_ALPHA, None),
                        (false, false, _) => (V::ONE, None),
                    };
                    if planes || (!four && name == "over") {
                        assert_eq!((b.src_alpha, b.dst_alpha), (V::ZERO, V::ZERO), "{what}");
                    }
                    if planes {
                        // The alpha plane: Metal's alpha equation in red.
                        let plane = states[1].expect("the alpha plane");
                        assert_eq!(plane.format, vk::Format::R8_UNORM, "{what}");
                        assert_eq!(plane.write_mask, C::R, "{what}");
                        let pb = plane.blend.expect("the alpha plane's blend");
                        assert_eq!(
                            (pb.src_color, pb.dst_color, pb.color_op),
                            (V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD),
                            "{what}"
                        );
                    }
                    let mask = C::R | C::G | C::B | C::A;
                    assert_eq!(b.dst_color, dst, "{what}");
                    assert_eq!(a.write_mask, mask, "{what}");
                    assert_eq!(f.interface.io.held(0).factors, lanes, "{what}");
                    for s in [&*v, &*f] {
                        let w = relocate(s, &l.table).expect("relocate");
                        check_words_valid(&w, &s.requirements, &p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    }
                }
            }
        }
    }
}

/// `BGR10_XR`'s blends whose destination factor is the source's alpha or one minus it
/// (premultiplied and straight source-over, destination-in, and premultiplied source-over
/// subtracted) take one output on every venue, alone at color 0 and beside an `RGBA8Unorm`
/// attachment at color 0 or 1 (`color_groups`' `cg_five`, its other colors stored nowhere): the
/// function writes no second output and records no second output's lanes, and link gives the
/// attachment Vulkan's source factor one, Metal's destination factor read from the first output's
/// alpha lane (`SRC_ALPHA`), alpha factors of zero, so its two alpha bits are written as zeros,
/// and a mask of every channel, and the function records `ExtendedRangeDocumentedPadding`. No
/// attachment's blend reads a second output (`SRC1`), and both modules pass L3.
#[test]
fn bgr10_xr_alpha_destination_blends_take_one_output_in_every_shape() {
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::pipeline::artifact::PrecisionNote;
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let groups = llvm_assemble(&engine_dir().join("color_groups.ll"));
    let blended = |src: F, dst: F, op: O| {
        let mut a = ColorAttachmentDescriptor::new(PixelFormat::BGR10XR);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = src;
        a.source_alpha_blend_factor = src;
        a.destination_rgb_blend_factor = dst;
        a.destination_alpha_blend_factor = dst;
        a.rgb_blend_operation = op;
        a.alpha_blend_operation = op;
        a
    };
    let blends = [
        (
            "source-over",
            blended(F::One, F::OneMinusSourceAlpha, O::Add),
            V::ONE_MINUS_SRC_ALPHA,
            vk::BlendOp::ADD,
        ),
        (
            "straight-over",
            blended(F::SourceAlpha, F::OneMinusSourceAlpha, O::Add),
            V::ONE_MINUS_SRC_ALPHA,
            vk::BlendOp::ADD,
        ),
        (
            "destination-in",
            blended(F::Zero, F::SourceAlpha, O::Add),
            V::SRC_ALPHA,
            vk::BlendOp::ADD,
        ),
        (
            "source-over-subtracted",
            blended(F::One, F::OneMinusSourceAlpha, O::Subtract),
            V::ONE_MINUS_SRC_ALPHA,
            vk::BlendOp::SUBTRACT,
        ),
    ];
    let other = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
    let mut linked = 0;
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&groups, "cg_cover", &p).expect("vertex");
        for (name, a, dst, op) in &blends {
            for (shape, at, colors) in [
                ("alone", 0usize, [Some(*a), None]),
                ("beside, at 0", 0, [Some(*a), Some(other)]),
                ("beside, at 1", 1, [Some(other), Some(*a)]),
            ] {
                let what = format!("{stem} {name} {shape}");
                let mut r = RenderLinkInputs::new();
                r.color_attachments[0] = colors[0];
                r.color_attachments[1] = colors[1];
                let mut inputs = fragment_inputs(&r, &p);
                inputs.unattached_colors = (0..5u32)
                    .filter(|&c| r.color_attachments[c as usize].is_none())
                    .collect();
                let f = compile_with(&groups, "cg_five", &p, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    f.interface
                        .io
                        .held_colors
                        .values()
                        .all(|h| h.factors.is_none()),
                    "{what}: a second output's lanes"
                );
                assert!(
                    f.precision
                        .contains(&PrecisionNote::ExtendedRangeDocumentedPadding),
                    "{what}: the padding's note"
                );
                assert!(
                    !f.interface
                        .io
                        .outputs
                        .iter()
                        .any(|o| matches!(o.role, IoRole::Color { index: 1, .. })),
                    "{what}: a second output"
                );
                let l = link(&[&v, &f], &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                for s in states.iter().flatten() {
                    assert!(
                        !s.blend.is_some_and(|b| b.reads_second_output()),
                        "{what}: a SRC1 factor"
                    );
                }
                let s = states[at].unwrap_or_else(|| panic!("{what}: the attachment"));
                let b = s.blend.unwrap_or_else(|| panic!("{what}: a blend"));
                assert_eq!(
                    (
                        b.src_color,
                        b.dst_color,
                        b.color_op,
                        b.src_alpha,
                        b.dst_alpha,
                        b.alpha_op
                    ),
                    (V::ONE, *dst, *op, V::ZERO, V::ZERO, vk::BlendOp::ADD),
                    "{what}"
                );
                assert_eq!(s.write_mask, C::R | C::G | C::B | C::A, "{what}");
                for m in [&*v, &*f] {
                    let w = relocate(m, &l.table).expect("relocate");
                    check_words_valid(&w, &m.requirements, &p)
                        .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
                linked += 1;
            }
        }
    }
    assert_eq!(linked, VENUES.len() * blends.len() * 3);
}

/// A bfloat attachment (`R16Bfloat`, `RG16Bfloat`, `RGBA16Bfloat`) takes the fixture's `float4`
/// and `half4` fills on every venue at either `textureWriteRoundingMode`: the function records
/// the attachment with the mode's rounding (`ExtendedRangeColor::nearest_even`), declares the raw
/// format's unsigned components, and links with the raw format, a write of the format's raw
/// components under a full mask and of none under an empty one, both modules passing L3. A
/// function compiled at the other mode does not link (`NeedsInput(ColorWrites)`). A blend is
/// Metal's pipeline error (`InvalidDescriptor(ColorAttachment)`: Metal's pipeline validation
/// asserts that the format is not blendable), in the function's translation and at link, with no
/// fragment function too.
#[test]
fn fragment_outputs_to_bfloat_targets_write_raw_codes() {
    let bc = fixture();
    use crate::metal::TextureWriteRoundingMode as Mode;
    let forms = [
        (PixelFormat::R16Bfloat, ExtendedRange::R16Bfloat),
        (PixelFormat::RG16Bfloat, ExtendedRange::Rg16Bfloat),
        (PixelFormat::RGBA16Bfloat, ExtendedRange::Rgba16Bfloat),
    ];
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, form) in forms {
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                for (mode, other) in [
                    (Mode::TowardZero, Mode::NearestEven),
                    (Mode::NearestEven, Mode::TowardZero),
                ] {
                    for (mask, written) in
                        [(ColorWriteMask::ALL, true), (ColorWriteMask::NONE, false)]
                    {
                        let what = format!("{stem} {entry} {pf:?} {mode:?} {mask:?}");
                        let mut r = pipeline_of(pf, mask, false);
                        r.texture_write_rounding_mode = mode;
                        let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                            .unwrap_or_else(|e| panic!("{what}: {e}"));
                        let write = f.interface.io.held(0).raw();
                        assert_eq!(
                            write,
                            Some(ExtendedRangeColor::new(form, false).with_rounding(mode)),
                            "{what}"
                        );
                        assert_eq!(
                            write.map(|w| w.nearest_even),
                            Some(mode == Mode::NearestEven),
                            "{what}"
                        );
                        let l = link(&[&v, &f], &render(&r), &p)
                            .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                        let g = l.graphics.as_ref().expect("graphics");
                        let a = g.color_attachments[0].expect("attachment");
                        use vk::ColorComponentFlags as C;
                        let raw = match form.raw_components() {
                            1 => C::R,
                            2 => C::R | C::G,
                            _ => C::R | C::G | C::B | C::A,
                        };
                        assert_eq!(a.format, form.raw_format(), "{what}");
                        assert_eq!(
                            a.write_mask,
                            if written { raw } else { C::empty() },
                            "{what}"
                        );
                        assert!(a.blend.is_none(), "{what}");
                        let words: Vec<Vec<u32>> = [&*v, &*f]
                            .iter()
                            .map(|s| {
                                let w = relocate(s, &l.table).expect("relocate");
                                check_words_valid(&w, &s.requirements, &p)
                                    .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                                w
                            })
                            .collect();
                        let text = spirv_dis(&words[1]);
                        let pointer = match form.raw_components() {
                            1 => "%_ptr_Output_uint = OpTypePointer Output %uint",
                            2 => "%_ptr_Output_v2uint = OpTypePointer Output %v2uint",
                            _ => "%_ptr_Output_v4uint = OpTypePointer Output %v4uint",
                        };
                        assert!(text.contains(pointer), "{what}\n{text}");
                        // The function of the other mode's pipeline.
                        let mut o = r.clone();
                        o.texture_write_rounding_mode = other;
                        let e = link(&[&v, &f], &render(&o), &p).expect_err(&what);
                        assert!(
                            matches!(e, Error::NeedsInput(RuntimeInput::ColorWrites)),
                            "{what} at {other:?}: {e}"
                        );
                    }
                }
            }
            // Blended: Metal's pipeline error, in the lowering and at link, with no fragment
            // function too.
            let what = format!("{stem} {pf:?} blended");
            let invalid = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: 0,
                metal: MetalAnswer::EndsProcess,
            });
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                let e = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p)).expect_err(&what);
                assert_eq!(e, invalid, "{what} {entry}");
            }
            let e = link(&[&v], &render(&r), &p).expect_err(&what);
            assert_eq!(e, invalid, "{what}, unwritten");
            // The negative control: the same pipeline unblended, unwritten, leaves the attachment
            // as Metal leaves an unwritten one, no blend and an empty mask.
            let r = pipeline_of(pf, ColorWriteMask::ALL, false);
            let l =
                link(&[&v], &render(&r), &p).unwrap_or_else(|e| panic!("{what}, unwritten: {e}"));
            let a =
                l.graphics.as_ref().expect("graphics").color_attachments[0].expect("attachment");
            assert_eq!(a.format, form.raw_format(), "{what}, unwritten");
            assert!(
                a.write_mask.is_empty() && a.blend.is_none(),
                "{what}, unwritten"
            );
        }
    }
}

/// A padded attachment (`R10Unorm_X6`, `RG10Unorm_X12`, and their `_sRGB` twins, the store's code
/// through the twin's table) links under every write mask, the fixture's `float4` fill writing the
/// raw words its mask keeps: a channel is a raw word, and one the mask leaves out keeps the word
/// the pass loaded. Each module passes L3. Blended but unwritten (no fragment function, and
/// `RGB10A2Unorm_sRGB` among them), the attachment takes no blend and an empty mask, as Metal
/// leaves an unwritten attachment, where link's format table refused the blend before.
#[test]
fn padded_targets_write_the_words_their_mask_keeps() {
    let bc = fixture();
    use vk::ColorComponentFlags as C;
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, form) in [
            (PixelFormat::R10UnormX6, ExtendedRange::R10X6),
            (PixelFormat::RG10UnormX12, ExtendedRange::Rg10X12),
            (PixelFormat::R10UnormX6SRGB, ExtendedRange::R10X6Srgb),
            (PixelFormat::RG10UnormX12SRGB, ExtendedRange::Rg10X12Srgb),
        ] {
            let channels = match form.raw_components() {
                1 => C::R,
                _ => C::R | C::G,
            };
            for (mask, kept) in [
                (ColorWriteMask::ALL, C::R | C::G),
                (ColorWriteMask::NONE, C::empty()),
                (ColorWriteMask::RED, C::R),
                (ColorWriteMask::GREEN, C::G),
                (ColorWriteMask::RED.union(ColorWriteMask::BLUE), C::R),
                (ColorWriteMask::ALPHA, C::empty()),
            ] {
                let what = format!("{stem} {pf:?} {mask:?}");
                let r = pipeline_of(pf, mask, false);
                let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let l = link(&[&v, &f], &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                let g = l.graphics.as_ref().expect("graphics");
                let a = g.color_attachments[0].expect("attachment");
                assert_eq!(a.format, form.raw_format(), "{what}");
                assert_eq!(a.write_mask, kept & channels, "{what}");
                for s in [&*v, &*f] {
                    let w = relocate(s, &l.table).expect("relocate");
                    check_words_valid(&w, &s.requirements, &p)
                        .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
            }
        }
        for (pf, form) in [
            (PixelFormat::R10UnormX6, ExtendedRange::R10X6),
            (PixelFormat::RG10UnormX12, ExtendedRange::Rg10X12),
            (PixelFormat::RGB10A2UnormSRGB, ExtendedRange::Rgb10A2Srgb),
        ] {
            let what = format!("{stem} {pf:?} blended, unwritten");
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            let l = link(&[&v], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let a =
                l.graphics.as_ref().expect("graphics").color_attachments[0].expect("attachment");
            assert_eq!(a.format, form.raw_format(), "{what}");
            assert!(a.write_mask.is_empty() && a.blend.is_none(), "{what}");
        }
    }
}

/// What the module docs list as refused is refused, typed.
#[test]
fn unmodelled_extended_range_targets_are_refused() {
    let bc = fixture();
    for stem in ["lavapipe", "moltenvk-m3"] {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, _) in FORMATS {
            let what = format!("{stem} {pf:?}");
            // Blended: refused on every device, whichever form it fetches in.
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            match compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p)) {
                Err(e) => assert!(is_format_refusal(&e), "{what} blended: {e}"),
                Ok(a) => panic!("{what} blended: made, {:?}", a.precision),
            }
            // Blended but not written (no fragment function): the draw leaves the attachment as
            // it is, as Metal leaves an unwritten one, so it takes no blend and an empty mask,
            // under any descriptor mask. Before, link's format table refused the blend.
            for mask in [ColorWriteMask::ALL, ColorWriteMask::RED] {
                let r = pipeline_of(pf, mask, true);
                let l = link(&[&v], &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what} blended, unwritten: {e}"));
                let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                    .expect("attachment");
                assert_eq!(a.format, form_of(pf).raw_format(), "{what}");
                assert!(a.write_mask.is_empty(), "{what} blended, unwritten");
                assert!(a.blend.is_none(), "{what} blended, unwritten");
            }
            // A mask of some of the codes one word holds is refused.
            let r = pipeline_of(pf, ColorWriteMask::RED, false);
            let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let linked = link(&[&v, &f], &render(&r), &p);
            // Their merge over an ordered read of the attachment is not built.
            match linked.expect_err(&what) {
                Error::Unsupported(u) => assert_eq!(
                    (u.feature, u.needs, u.cause),
                    (
                        Feature::Format,
                        Needs::NotImplemented,
                        Some(Cause::Format(FormatCause::ExtendedRangeMask))
                    ),
                    "{what} red mask"
                ),
                e => panic!("{what} red mask: {e}"),
            }
            // The two-plane forms' three color codes alone are the color word, the
            // first raw component.
            if let ExtendedRange::Planes { .. } = form_of(pf) {
                let rgb = ColorWriteMask::RED
                    .union(ColorWriteMask::GREEN)
                    .union(ColorWriteMask::BLUE);
                let r = pipeline_of(pf, rgb, false);
                let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let l = link(&[&v, &f], &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what} color mask: {e}"));
                let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                    .expect("attachment");
                assert_eq!(
                    a.write_mask,
                    vk::ColorComponentFlags::R,
                    "{what} color mask"
                );
            }
            // Metal's pipeline errors: an integer output, a `float` output to a format of
            // three or four channels.
            let r = pipeline_of(pf, ColorWriteMask::ALL, false);
            for entry in ["rt6_fill_rgba8uint", "rt6_fill_r32float"] {
                let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what} {entry}: {e}"));
                let e = link(&[&v, &f], &render(&r), &p).expect_err(&what);
                assert!(
                    matches!(
                        e,
                        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                            index: 0,
                            metal: MetalAnswer::NilWithError,
                        })
                    ),
                    "{what} {entry}: {e}"
                );
            }
            // Compiled without the pipeline's attachments.
            let f = compile(&bc, "rt6_fill_rgba32float", &p).expect("fragment");
            let e = link(&[&v, &f], &render(&r), &p).expect_err(&what);
            assert!(
                matches!(e, Error::NeedsInput(RuntimeInput::ColorWrites)),
                "{what} standalone: {e}"
            );
        }
    }
    // A framebuffer fetch of such an attachment (`exf_fetch_blend` reads `float4 [[color(0)]]`
    // and writes color 0 unblended), on lavapipe, which reads it through a pushed texture
    // (`lower::fragment::color`): refused, as on every device; compiled without the pipeline's
    // attachments, link refuses the attachment's format the same way.
    let fetch = llvm_assemble(&engine_dir().join("exf_fetch_blend.ll"));
    let p = venue("lavapipe");
    let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
    for (pf, _) in FORMATS {
        let what = format!("{pf:?} fetch");
        let r = pipeline_of(pf, ColorWriteMask::ALL, false);
        match compile_with(&fetch, "exf_fetch_blend", &p, &fragment_inputs(&r, &p)) {
            Err(e) => assert!(is_format_refusal(&e), "{what}: {e}"),
            Ok(_) => panic!("{what}: made"),
        }
        let f = compile(&fetch, "exf_fetch_blend", &p).expect("fragment");
        let e = link(&[&v, &f], &render(&r), &p).expect_err(&what);
        assert!(is_format_refusal(&e), "{what} standalone: {e}");
    }
}

/// Two `RGB10A8_2P_XR10` attachments, 0 and 2, beside an `RGBA8Unorm` attachment 1, under
/// `color_groups`' `cg_five` (colors 0 to 4, its colors 3 and 4 stored nowhere), on every venue:
/// the function records each with its alpha plane at Vulkan's color attachments 3 and 4, in index
/// order past the last attachment (`metal::format::second_plane_attachments`), and writes an
/// output at each; link gives the planes `R8_UNORM` states there whose red the mask's alpha bit
/// keeps, attachment 0's blended by Metal's alpha equation under premultiplied source-over and
/// attachment 2's unblended, and both modules pass L3. A multiply at attachment 2 uses the spare
/// lane for XR black, blends its alpha plane natively and reports the mask's precision window.
/// Refused, typed: more than one raster sample
/// (`FormatCause::TwoPlaneSamples`, at link), a plane past the device's `maxColorAttachments` (an
/// `RGB10A8_2P_XR10` attachment at the last index, at link). A blend of attachment 0 reading the
/// destination alpha (destination-over) is the function's, over a fetch of the color and its alpha
/// plane, the alpha plane's Vulkan's; a venue without the feedback loop refuses the fetch, and one
/// by the function's second output is refused everywhere (`FormatCause::TwoPlaneBlend`), both in
/// the lowering.
#[test]
fn two_plane_targets_render_their_alpha_planes_past_the_last_attachment() {
    use crate::device::requirements::VkLimit;
    use crate::error::Capability;
    use crate::metal::BlendFactor as F;
    use crate::pipeline::artifact::PrecisionNote;
    use crate::pipeline::lower_inputs::{ExtendedUnormBlend, ExtendedUnormColor};
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let groups = llvm_assemble(&engine_dir().join("color_groups.ll"));
    let two = PixelFormat::RGB10A82PXR10;
    // Blended by `factors`, source and destination, in both terms.
    let blended = |factors: [F; 2]| {
        let mut a = ColorAttachmentDescriptor::new(two);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = factors[0];
        a.source_alpha_blend_factor = factors[0];
        a.destination_rgb_blend_factor = factors[1];
        a.destination_alpha_blend_factor = factors[1];
        a
    };
    let over = blended([F::One, F::OneMinusSourceAlpha]);
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(over);
    r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(two));
    // `cg_five`'s colors the pipeline has no attachment for are stored nowhere, as
    // `Device::compile_render_pipeline` asks.
    let inputs = |r: &RenderLinkInputs, p: &crate::device::profile::DeviceProfile| {
        let mut inputs = fragment_inputs(r, p);
        inputs.unattached_colors = (0..5u32)
            .filter(|&c| r.color_attachments[c as usize].is_none())
            .collect();
        inputs
    };
    let is_cause = |e: &Error, cause: FormatCause| matches!(e, Error::Unsupported(u) if u.cause == Some(Cause::Format(cause)));
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&groups, "cg_cover", &p).expect("vertex");
        let f = compile_with(&groups, "cg_five", &p, &inputs(&r, &p))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let io = &f.interface.io;
        assert_eq!(
            (io.held_colors.iter())
                .filter_map(|(&color, held)| Some((color, held.unorm()?)))
                .collect::<BTreeMap<_, _>>(),
            BTreeMap::from([
                (
                    0,
                    ExtendedUnormColor::new(two)
                        .with_blend(ExtendedUnormBlend::of(&over))
                        .with_plane(3)
                ),
                (2, ExtendedUnormColor::new(two).with_plane(4)),
            ]),
            "{stem}"
        );
        assert_eq!(io.unattached_colors, [3, 4], "{stem}");
        for place in [3, 4] {
            assert!(
                io.outputs.iter().any(|o| o.role
                    == IoRole::Color {
                        attachment: place,
                        index: 0
                    }),
                "{stem}: the alpha plane at {place}"
            );
        }
        let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{stem}: link: {e}"));
        let states = &l.graphics.as_ref().expect("graphics").color_attachments;
        assert_eq!(states.len(), 5, "{stem}");
        let state = |at: usize| states[at].unwrap_or_else(|| panic!("{stem}: attachment {at}"));
        assert_eq!(
            state(0)
                .blend
                .map(|b| (b.dst_color, b.src_alpha, b.dst_alpha)),
            Some((V::ONE_MINUS_SRC_ALPHA, V::ZERO, V::ZERO)),
            "{stem}"
        );
        assert_eq!(state(1).format, vk::Format::R8G8B8A8_UNORM, "{stem}");
        assert_eq!(
            state(2).format,
            vk::Format::A2R10G10B10_UNORM_PACK32,
            "{stem}"
        );
        assert!(state(2).blend.is_none(), "{stem}");
        for (at, blend) in [
            (3, Some((V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD))),
            (4, None),
        ] {
            let plane = state(at);
            assert_eq!(plane.format, vk::Format::R8_UNORM, "{stem} {at}");
            assert_eq!(plane.write_mask, C::R, "{stem} {at}");
            assert_eq!(
                plane.blend.map(|b| (b.src_color, b.dst_color, b.color_op)),
                blend,
                "{stem} {at}"
            );
        }
        for s in [&*v, &*f] {
            let w = relocate(s, &l.table).expect("relocate");
            check_words_valid(&w, &s.requirements, &p)
                .unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        }
        // A mask multiplies the two-plane destination. The spare alpha lane carries XR black.
        let mut mask = r.clone();
        mask.color_attachments[0] = Some(ColorAttachmentDescriptor::new(two));
        mask.color_attachments[2] = Some(blended([F::DestinationColor, F::Zero]));
        let m = compile_with(&groups, "cg_five", &p, &inputs(&mask, &p))
            .unwrap_or_else(|e| panic!("{stem}: mask: {e}"));
        for note in [
            PrecisionNote::ExtendedRangeBlend,
            PrecisionNote::ExtendedRangeBlendWindow,
        ] {
            assert!(m.precision.contains(&note), "{stem}: {note:?}");
        }
        let masked = link(&[&v, &m], &render(&mask), &p)
            .unwrap_or_else(|e| panic!("{stem}: mask link: {e}"));
        let targets = &masked
            .graphics
            .as_ref()
            .expect("graphics")
            .color_attachments;
        for (at, factors) in [
            (2, (V::SRC_ALPHA, V::ONE_MINUS_SRC_COLOR)),
            (4, (V::DST_COLOR, V::ZERO)),
        ] {
            let blend = targets[at].expect("attachment").blend.expect("blend");
            assert_eq!((blend.src_color, blend.dst_color), factors, "{stem}: {at}");
        }
        let w = relocate(&m, &masked.table).expect("relocate");
        check_words_valid(&w, &m.requirements, &p)
            .unwrap_or_else(|e| panic!("{stem}: mask L3: {e}"));
        // More than one raster sample: the alpha plane is an image of one sample.
        let mut multisampled = r.clone();
        multisampled.raster_sample_count = 4;
        let e = link(&[&v, &f], &render(&multisampled), &p).expect_err(stem);
        assert!(is_cause(&e, FormatCause::TwoPlaneSamples), "{stem}: {e}");
        // A plane past the device's color attachments.
        let max = p.fields().limits.max_color_attachments;
        let mut last = RenderLinkInputs::new();
        last.color_attachments[max as usize - 1] = Some(ColorAttachmentDescriptor::new(two));
        let f = compile_with(&groups, "cg_five", &p, &inputs(&last, &p))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        match link(&[&v, &f], &render(&last), &p) {
            Err(Error::Unsupported(u)) => assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Limit {
                    limit: VkLimit::MaxColorAttachments,
                    required: u64::from(max) + 1,
                    available: u64::from(max),
                }]]),
                "{stem}"
            ),
            other => panic!("{stem}: a plane past the attachments: {other:?}"),
        }
        // Destination-over reads the destination alpha, which the alpha plane holds.
        let mut under = r.clone();
        under.color_attachments[0] = Some(blended([F::OneMinusDestinationAlpha, F::One]));
        let made = compile_with(&groups, "cg_five", &p, &inputs(&under, &p));
        match (made, stem) {
            (Err(Error::Unsupported(u)), "moltenvk-m3") => {
                super::blended_pipelines::lacks_fetch(&u, stem)
            }
            (Ok(f), _) => {
                let fields: Vec<_> = f.interface.push.fields.iter().map(|f| f.field).collect();
                assert!(
                    fields.contains(&PushField::FetchedPlane { color: 0 }),
                    "{stem}"
                );
                let l = link(&[&v, &f], &render(&under), &p)
                    .unwrap_or_else(|e| panic!("{stem}: destination-over link: {e}"));
                let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                assert!(
                    states[0].expect("the color plane").blend.is_none(),
                    "{stem}"
                );
                let plane = states[3]
                    .and_then(|s| s.blend)
                    .expect("the alpha plane's blend");
                assert_eq!(
                    (plane.src_color, plane.dst_color),
                    (V::ONE_MINUS_DST_COLOR, V::ONE),
                    "{stem}"
                );
                let w = relocate(&f, &l.table).expect("relocate");
                check_words_valid(&w, &f.requirements, &p)
                    .unwrap_or_else(|e| panic!("{stem}: destination-over L3: {e}"));
            }
            (other, _) => panic!("{stem}: destination-over: {:?}", other.map(|_| ())),
        }
        let mut second = r.clone();
        second.color_attachments[0] = Some(blended([F::One, F::OneMinusSource1Alpha]));
        let e = compile_with(&groups, "cg_five", &p, &inputs(&second, &p)).expect_err(stem);
        assert!(is_cause(&e, FormatCause::TwoPlaneBlend), "{stem}: {e}");
    }
}

/// How many of the module's `OpVectorShuffle`s write a multiply's color output: lanes 0 to 2 of
/// the first vector (the mask's complement) and, in lane 3, lane 3 of a constant whose every lane
/// is `black`, XR black's code over the field's maximum (`lower::stage_io::extended_unorm_color`).
fn black_lane_shuffles(words: &[u32], black: f32) -> usize {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::Op;
    use std::collections::BTreeSet;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let ids = |i: &crate::spirv_binary::Instruction| -> Vec<u32> {
        (i.operands.iter())
            .filter_map(|o| match o {
                Operand::IdRef(id) => Some(*id),
                _ => None,
            })
            .collect()
    };
    let scalars: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::Constant)
        .filter(|i| i.operands.first() == Some(&Operand::Word(black.to_bits())))
        .filter_map(|i| i.result_id)
        .collect();
    let blacks: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::ConstantComposite)
        .filter(|i| {
            let parts = ids(i);
            parts.len() == 4 && parts.iter().all(|part| scalars.contains(part))
        })
        .filter_map(|i| i.result_id)
        .collect();
    (module.instructions.iter())
        .filter(|i| i.opcode == Op::VectorShuffle)
        .filter(|i| {
            let lanes: Vec<u32> = (i.operands.iter().skip(2))
                .filter_map(|o| match o {
                    Operand::Word(w) => Some(*w),
                    _ => None,
                })
                .collect();
            matches!(i.operands.get(1), Some(Operand::IdRef(b)) if blacks.contains(b))
                && lanes == [0, 1, 2, 7]
        })
        .count()
}

/// An `RGB10A8_2P_XR10` multiply (`DestinationColor` and `Zero`, added) keeps its color plane's
/// state and its spare lane whatever else the pipeline asks, and leaves Metal's alpha equation to
/// the alpha plane, on every venue, beside an `RGBA8Unorm` attachment 1 under `color_groups`'
/// `cg_five`:
///
/// - the color plane blends `SRC_ALPHA` and `ONE_MINUS_SRC_COLOR`, added, its alpha bits by zero
///   and zero, and the function writes the mask's complement with XR black's code in the alpha
///   lane once for each multiplying attachment;
/// - the alpha plane blends Metal's alpha equation: `DST_COLOR` and `ZERO` where the alpha is
///   multiplied too, `ZERO` and `ONE` where it is kept;
/// - under a write mask of red and blue, the color plane writes red, blue and its alpha bits and
///   the alpha plane nothing; under one of green and alpha, green and the alpha bits, and the
///   plane its red, by the alpha equation;
/// - two multiplying attachments, 0 and 2, each keep that state and their own plane's,
///
/// and every module passes L3.
#[test]
fn two_plane_multiplies_keep_their_spare_lane_and_the_alpha_equation() {
    use crate::metal::BlendFactor as F;
    use crate::pipeline::artifact::PrecisionNote;
    use std::collections::BTreeSet;
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let groups = llvm_assemble(&engine_dir().join("color_groups.ll"));
    let two = PixelFormat::RGB10A82PXR10;
    let rgba = C::R | C::G | C::B | C::A;
    // A multiply of the color, its alpha by `alpha`, source and destination, under `mask`.
    let multiply = |alpha: [F; 2], mask: ColorWriteMask| {
        let mut a = ColorAttachmentDescriptor::new(two);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = F::DestinationColor;
        a.destination_rgb_blend_factor = F::Zero;
        a.source_alpha_blend_factor = alpha[0];
        a.destination_alpha_blend_factor = alpha[1];
        a.write_mask = mask;
        a
    };
    let multiplied = [F::DestinationColor, F::Zero];
    let kept = [F::Zero, F::One];
    let all = ColorWriteMask::ALL;
    let plain = ColorAttachmentDescriptor::new(two);
    // Each case: its attachments 0 and 2, and for each multiplying attachment its color plane's
    // write mask, its alpha plane's place, write mask and blend factors.
    type Plane = (usize, usize, C, C, Option<(V, V)>);
    let cases: [(
        &str,
        ColorAttachmentDescriptor,
        ColorAttachmentDescriptor,
        Vec<Plane>,
    ); 5] = [
        (
            "multiplied",
            plain,
            multiply(multiplied, all),
            vec![(2, 4, rgba, C::R, Some((V::DST_COLOR, V::ZERO)))],
        ),
        (
            "kept",
            plain,
            multiply(kept, all),
            vec![(2, 4, rgba, C::R, Some((V::ZERO, V::ONE)))],
        ),
        (
            "red-blue",
            plain,
            multiply(multiplied, ColorWriteMask::RED | ColorWriteMask::BLUE),
            vec![(2, 4, C::R | C::B | C::A, C::empty(), None)],
        ),
        (
            "green-alpha",
            plain,
            multiply(multiplied, ColorWriteMask::GREEN | ColorWriteMask::ALPHA),
            vec![(2, 4, C::G | C::A, C::R, Some((V::DST_COLOR, V::ZERO)))],
        ),
        (
            "two",
            multiply(multiplied, all),
            multiply(kept, all),
            vec![
                (0, 3, rgba, C::R, Some((V::DST_COLOR, V::ZERO))),
                (2, 4, rgba, C::R, Some((V::ZERO, V::ONE))),
            ],
        ),
    ];
    let black = (384.0f64 / 1023.0) as f32;
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&groups, "cg_cover", &p).expect("vertex");
        for (name, first, third, planes) in &cases {
            let mut r = RenderLinkInputs::new();
            r.color_attachments[0] = Some(*first);
            r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            r.color_attachments[2] = Some(*third);
            let mut inputs = fragment_inputs(&r, &p);
            inputs.unattached_colors = BTreeSet::from([3, 4]);
            let f = compile_with(&groups, "cg_five", &p, &inputs)
                .unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
            assert!(
                f.precision
                    .contains(&PrecisionNote::ExtendedRangeBlendWindow),
                "{stem} {name}: the mask's window"
            );
            let l = link(&[&v, &f], &render(&r), &p)
                .unwrap_or_else(|e| panic!("{stem} {name}: link: {e}"));
            let states = &l.graphics.as_ref().expect("graphics").color_attachments;
            let state =
                |at: usize| states[at].unwrap_or_else(|| panic!("{stem} {name}: attachment {at}"));
            for &(at, place, color_mask, plane_mask, plane_blend) in planes {
                let color = state(at);
                assert_eq!(color.write_mask, color_mask, "{stem} {name}: {at}'s mask");
                let blend = color.blend.expect("the color plane's blend");
                assert_eq!(
                    (
                        blend.src_color,
                        blend.dst_color,
                        blend.color_op,
                        blend.src_alpha,
                        blend.dst_alpha
                    ),
                    (
                        V::SRC_ALPHA,
                        V::ONE_MINUS_SRC_COLOR,
                        vk::BlendOp::ADD,
                        V::ZERO,
                        V::ZERO
                    ),
                    "{stem} {name}: {at}'s color plane"
                );
                let plane = state(place);
                assert_eq!(plane.format, vk::Format::R8_UNORM, "{stem} {name}: {place}");
                assert_eq!(
                    plane.write_mask, plane_mask,
                    "{stem} {name}: {place}'s mask"
                );
                assert_eq!(
                    plane.blend.map(|b| (b.src_color, b.dst_color)),
                    plane_blend,
                    "{stem} {name}: {place}'s alpha equation"
                );
            }
            let w = relocate(&f, &l.table).expect("relocate");
            assert_eq!(
                black_lane_shuffles(&w, black),
                planes.len(),
                "{stem} {name}: XR black in each multiply's spare lane"
            );
            check_words_valid(&w, &f.requirements, &p)
                .unwrap_or_else(|e| panic!("{stem} {name}: L3: {e}"));
        }
    }
}

/// The view of lavapipe with only the three facts the attachment depends on varied.
fn r32_device(native: bool, ordered: bool, feedback: bool) -> crate::device::Device {
    crate::device::Device::from_queries(r32_description(native, ordered, feedback)).unwrap()
}

/// What [`r32_device`] is made from.
fn r32_description(
    native: bool,
    ordered: bool,
    feedback: bool,
) -> crate::device::DeviceDescription {
    use crate::device::VkFeature;
    let mut desc = description("lavapipe").unwrap();
    if !feedback {
        desc.features
            .remove(&VkFeature::AttachmentFeedbackLoopLayout);
    }
    if !ordered {
        desc.features
            .remove(&VkFeature::RasterizationOrderColorAttachmentAccess);
    }
    if !native {
        let properties = desc
            .formats
            .formats
            .get_mut(&vk::Format::R32_SFLOAT)
            .unwrap();
        properties.optimal_tiling = properties
            .optimal_tiling
            .difference(vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND);
    }
    desc
}

#[test]
fn ordered_r32_add_reads_the_input_only_without_native_blend() {
    use crate::device::VkFeature;
    let bc = fixture();
    let r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::RED, true);
    for (native, ordered) in [(false, false), (false, true), (true, false), (true, true)] {
        let dev = r32_device(native, ordered, false);
        let p = dev.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).unwrap();
        let mut inputs = fragment_inputs(&r, p);
        if ordered && !native {
            assert!(matches!(
                compile_with(&bc, "rt6_fill_rgba32float", p, &inputs),
                Err(Error::NeedsInput(RuntimeInput::OrderedColorInput))
            ));
        }
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
        let f = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs).unwrap();
        let linked = link(&[&v, &f], &render(&r), p);
        if !native && !ordered {
            assert!(f.interface.in_place_colors.is_empty());
            assert!(matches!(linked, Err(Error::Unsupported(_))));
            continue;
        }
        let linked = linked.unwrap_or_else(|e| panic!("ordered {ordered}, native {native}: {e:?}"));
        if !native {
            assert_eq!(linked.layout.sets.len(), 4);
            for (set, entry) in linked.layout.sets.iter().enumerate() {
                assert_eq!(entry.set, set as u32);
            }
            assert!(linked.layout.sets[1].bindings.is_empty());
            assert!(linked.layout.sets[2].bindings.is_empty());
            assert_eq!(linked.layout.sets[3].bindings[0].binding, 0);
        }
        let color = linked.graphics.as_ref().unwrap().color_attachments[0].unwrap();
        assert_eq!(color.format, vk::Format::R32_SFLOAT);
        assert_eq!(color.blend.is_some(), native);
        assert_eq!(
            f.requirements
                .features
                .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
            !native
        );
        assert_eq!(!f.interface.in_place_colors.is_empty(), !native);
        let words = relocate(&f, &linked.table).unwrap();
        check_words_valid(&words, &f.requirements, p).unwrap();
        let mut a2o = r.clone();
        a2o.alpha_to_one = true;
        let mut a2o_in = fragment_inputs(&a2o, p);
        a2o_in.input_attachments = inputs.input_attachments;
        let f2 = compile_with(&bc, "rt6_fill_rgba32float", p, &a2o_in).unwrap();
        let l2 = link(&[&v, &f2], &render(&a2o), p).unwrap();
        let g2 = l2.graphics.as_ref().unwrap();
        let b2 = g2.color_attachments[0].unwrap().blend.is_some();
        assert_eq!((g2.alpha_to_one, b2), (true, native));
        check_words_valid(&relocate(&f2, &l2.table).unwrap(), &f2.requirements, p).unwrap();
    }
}

/// A blend of an `RGBX32Float` attachment is the device's own, or refused where the device blends no
/// `R32G32B32A32_SFLOAT`. The function's own blend, which `RGBA32Float` takes there, would read the
/// attachment's fourth channel as the destination's alpha, and that channel holds the bits of green.
#[test]
fn an_rgbx32_float_blend_is_the_devices_own_or_refused() {
    let bc = fixture();
    for native in [true, false] {
        let mut desc = r32_description(true, true, false);
        if !native {
            let format = vk::Format::R32G32B32A32_SFLOAT;
            let properties = desc.formats.formats.get_mut(&format).unwrap();
            properties.optimal_tiling = properties
                .optimal_tiling
                .difference(vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND);
        }
        let device = crate::device::Device::from_queries(desc).unwrap();
        let p = device.profile();
        let blended = |pf| pipeline_of(pf, ColorWriteMask::ALL, true);
        let shaders = |pf| fragment_inputs(&blended(pf), p).held(0).blends_float();
        assert_eq!(shaders(PixelFormat::RGBA32Float), !native);
        assert!(!shaders(PixelFormat::RGBX32Float));
        let r = blended(PixelFormat::RGBX32Float);
        let v = compile(&bc, "rt6_fill_vertex", p).unwrap();
        let f = compile_with(&bc, "rt6_fill_rgba32float", p, &fragment_inputs(&r, p)).unwrap();
        assert!(f.interface.in_place_colors.is_empty());
        match (native, link(&[&v, &f], &render(&r), p)) {
            (true, Ok(linked)) => {
                let color = linked.graphics.unwrap().color_attachments[0].unwrap();
                assert!(color.blend.is_some());
            }
            (false, Err(Error::Unsupported(u))) => assert_eq!(u.feature, Feature::Format),
            (_, other) => panic!("native {native}: {:?}", other.map(|_| ())),
        }
    }
}

/// Keep unsupported blend factors and slots past the input attachment layout off shader blend.
#[test]
fn ordered_r32_add_is_limited_to_red_addition_and_the_input_slots() {
    let device = r32_device(false, true, false);
    let p = device.profile();
    let r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::ALL, true);
    let writes = |r: &RenderLinkInputs, slot: u32, p: &crate::device::DeviceProfile| {
        fragment_inputs(r, p).held(slot).rules[0].is_some_and(|c| c.is_float_blend())
    };
    assert!(writes(&r, 0, p));
    assert!(!writes(&r, 0, r32_device(false, true, true).profile()));
    let mut a = r.color_attachments[0].unwrap();
    let mut other = r.clone();
    a.source_rgb_blend_factor = metal::BlendFactor::BlendColor;
    other.color_attachments[0] = Some(a);
    assert!(!writes(&other, 0, p));
    let masked = pipeline_of(PixelFormat::R32Float, ColorWriteMask::GREEN, true);
    assert!(!writes(&masked, 0, p));
    let last = crate::pipeline::IN_PLACE_COLORS - 1;
    other.color_attachments[last as usize] = r.color_attachments[0];
    assert!(writes(&other, last, p));
}

#[test]
fn ordered_r32_add_requires_a_single_sample_float_input() {
    use crate::device::VkFeature;
    use crate::error::Capability;
    use crate::pipeline::sym::SampledType;
    let bc = fixture();
    let device = r32_device(false, true, false);
    let p = device.profile();
    let r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::RED, true);
    let mut inputs = fragment_inputs(&r, p);
    inputs.input_attachments.insert(0, SampledType::Float);
    let v = compile(&bc, "rt6_fill_vertex", p).unwrap();
    let f = compile_with(&bc, "rt6_fill_r32float", p, &inputs).unwrap();
    let linked = link(&[&v, &f], &render(&r), p).unwrap();
    check_words_valid(&relocate(&f, &linked.table).unwrap(), &f.requirements, p).unwrap();
    let mut integer = inputs.clone();
    integer.input_attachments.insert(0, SampledType::Uint);
    assert_eq!(
        compile_with(&bc, "rt6_fill_r32float", p, &integer).unwrap_err(),
        Error::NeedsInput(RuntimeInput::OrderedColorInput)
    );
    let mut tile = inputs.clone();
    tile.tile_image_attachments = true;
    let mut array = inputs;
    array.arrayed_fetches.insert(0);
    for wrong in [tile, array] {
        assert_eq!(
            compile_with(&bc, "rt6_fill_r32float", p, &wrong).unwrap_err(),
            Error::NeedsInput(RuntimeInput::OrderedColorInput)
        );
    }
    // A device that orders neither read refuses the rule, naming both reads' features.
    let unordered = r32_device(false, false, false);
    let mut given = fragment_inputs(&r, p);
    given.input_attachments.insert(0, SampledType::Float);
    let e = compile_with(&bc, "rt6_fill_r32float", unordered.profile(), &given).unwrap_err();
    let wanted = [
        VkFeature::ShaderTileImageColorReadAccess,
        VkFeature::RasterizationOrderColorAttachmentAccess,
    ]
    .map(|f| vec![Capability::Feature(f)]);
    assert!(
        matches!(&e, Error::Unsupported(u) if u.feature == Feature::FramebufferFetch
            && u.needs == Needs::AnyOf(wanted.to_vec())),
        "{e:?}"
    );
    // Without a fragment output, the descriptor alone must not request an input.
    let linked = link(&[&v], &render(&r), p).unwrap();
    let attachment = linked.graphics.as_ref().unwrap().color_attachments[0].unwrap();
    assert!(attachment.blend.is_none());
    assert!(attachment.write_mask.is_empty());
    assert!(linked.layout.sets.len() < 4);
    // A standalone function with no blend cannot be paired with this state.
    let plain = compile(&bc, "rt6_fill_r32float", p).unwrap();
    assert!(matches!(
        link(&[&v, &plain], &render(&r), p),
        Err(Error::NeedsInput(RuntimeInput::ColorWrites))
    ));
}

#[test]
fn float_32_bit_targets_compile_and_link_shader_blend_without_native_blend() {
    use crate::device::{
        Device, DeviceProfile,
        VkExtension::{ExtRasterizationOrderAttachmentAccess as ERo, ExtShaderTileImage as ETi},
        VkFeature as VF,
    };
    use crate::error::{DescriptorError, MetalAnswer};
    use crate::library::FunctionArtifact;
    use crate::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
    use crate::pipeline::color_writes::{input_attachments as in_atts, pipeline_writes};
    use crate::pipeline::link::LinkTable;
    use crate::pipeline::stage_io::{CoverageLoop, CoverageLoopRefusal};
    use crate::pipeline::sym::{PushField as PF, ResourceKind::InputAttachment as InAtt};
    use crate::spv::{GlslStd450Op as GOp, Op};
    use vk::{Format as VkF, FormatFeatureFlags2 as FF};
    use {PixelFormat as P, RuntimeInput as RI};

    let bc = fixture();
    let (ro, ti) = (
        VF::RasterizationOrderColorAttachmentAccess,
        VF::ShaderTileImageColorReadAccess,
    );
    let (v_rg, v_r) = (VkF::R32G32_SFLOAT, VkF::R32_SFLOAT);
    let v_rgba = VkF::R32G32B32A32_SFLOAT;
    let (f32_, f16_) = ("rt6_fill_rgba32float", "rt6_fill_rgba16float");
    let (one, sa, omsa) = (F::One, F::SourceAlpha, F::OneMinusSourceAlpha);
    let da = F::DestinationAlpha;
    let cases = [
        (P::RG32Float, v_rg, f32_, one, omsa, O::Add),
        (P::R32Float, v_r, f16_, sa, omsa, O::Add),
        (P::RGBA32Float, v_rgba, f32_, sa, da, O::Subtract),
    ];
    let mut base = description("lavapipe").unwrap();
    base.features.remove(&VF::AttachmentFeedbackLoopLayout);
    base.features.insert(VF::AlphaToOne);
    base.extensions.extend([ERo, ETi]);
    let make_dev = |tile: bool, native: bool, dual: bool| {
        let mut d = base.clone();
        for f in [ro, ti] {
            d.features.remove(&f);
        }
        if !dual {
            d.features.remove(&VF::DualSrcBlend);
        }
        d.features.insert(if tile { ti } else { ro });
        let bit = FF::COLOR_ATTACHMENT_BLEND.as_raw();
        for fmt in [v_rg, v_r, v_rgba] {
            let f = &mut d.formats.formats.get_mut(&fmt).unwrap().optimal_tiling;
            *f = FF::from_raw((f.as_raw() & !bit) | (bit * u64::from(native)));
        }
        Device::from_queries(d).unwrap()
    };
    let pipe = |pf, mask, sr, dr, op| {
        let mut r = pipeline_of(pf, mask, true);
        let c = r.color_attachments[0].as_mut().unwrap();
        (c.source_rgb_blend_factor, c.destination_rgb_blend_factor) = (sr, dr);
        c.rgb_blend_operation = op;
        r
    };
    let lnk =
        |st: &[&FunctionArtifact], r: &RenderLinkInputs, p: &DeviceProfile| link(st, &render(r), p);
    let att0 = |st: &[&FunctionArtifact], r: &RenderLinkInputs, p: &DeviceProfile| {
        lnk(st, r, p).unwrap().graphics.unwrap().color_attachments[0].unwrap()
    };
    let check_ok = |f: &FunctionArtifact, t: &LinkTable, p: &DeviceProfile| {
        check_words_valid(&relocate(f, t).unwrap(), &f.requirements, p).unwrap();
    };
    fn assert_unsup<T>(res: Result<T, Error>) {
        assert!(matches!(res, Err(Error::Unsupported(_))));
    }
    let need_ord = Error::NeedsInput(RI::OrderedColorInput);
    for (tile, native) in [(false, false), (false, true), (true, false), (true, true)] {
        let dev = make_dev(tile, native, true);
        let p = dev.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).unwrap();
        let sh = !native;
        for &(pf, vk_fmt, frag, sr, dr, op) in &cases {
            let mut r = pipe(pf, M::ALL, sr, dr, op);
            let c = r.color_attachments[0].as_mut().unwrap();
            c.source_alpha_blend_factor = F::SourceColor;
            c.destination_alpha_blend_factor = F::SourceAlphaSaturated;
            let mut inp = fragment_inputs(&r, p);
            inp.tile_image_attachments = tile;
            if sh {
                assert_eq!(compile_with(&bc, frag, p, &inp).unwrap_err(), need_ord);
            }
            inp.input_attachments = in_atts(&r.color_attachments, false, p);
            if tile && sh {
                inp.tile_image_attachments = false;
                assert_eq!(compile_with(&bc, frag, p, &inp).unwrap_err(), need_ord);
                inp.tile_image_attachments = true;
            }
            let f = compile_with(&bc, frag, p, &inp).unwrap();
            let io = &f.interface;
            assert!(io
                .push
                .fields
                .iter()
                .all(|x| !matches!(x.field, PF::FetchedColor { .. })));
            let in0 = io.descriptors.iter().any(|x| x.slot.kind == InAtt(0));
            assert_eq!((in0, io.in_place_colors.contains(&0)), (sh && !tile, sh));
            let want_ft = [sh && !tile, sh && tile];
            assert_eq!(
                [ro, ti].map(|k| f.requirements.features.contains(&k)),
                want_ft
            );
            let linked = lnk(&[&v, &f], &r, p).unwrap();
            let att = linked.graphics.as_ref().unwrap().color_attachments[0].unwrap();
            assert_eq!((att.format, att.blend.is_some()), (vk_fmt, native));
            check_ok(&f, &linked.table, p);
        }
    }
    let tile_dev = make_dev(true, false, true);
    let tp = tile_dev.profile();
    let tv = compile(&bc, "rt6_fill_vertex", tp).unwrap();
    let glsl_ops = |words: &[u32]| {
        let (mut set, mut ops, mut rest) = (None, Vec::new(), &words[5..]);
        while let Some(&w0) = rest.first() {
            let (inst, tail) = rest.split_at((w0 >> 16) as usize);
            rest = tail;
            if (w0 & 0xFFFF) == Op::ExtInstImport as u32 {
                set = Some(inst[1]);
            } else if (w0 & 0xFFFF) == Op::ExtInst as u32 && Some(inst[3]) == set {
                ops.push(inst[4]);
            }
        }
        ops
    };
    for (op, fac, want_op) in [
        (O::Min, one, GOp::NMin as u32),
        (O::Max, one, GOp::NMax as u32),
        (O::Add, F::SourceAlphaSaturated, GOp::NMin as u32),
    ] {
        let r = pipe(P::RGBA32Float, M::UNSPECIALIZED, fac, one, op);
        let mut inp = fragment_inputs(&r, tp);
        inp.tile_image_attachments = true;
        inp.input_attachments = in_atts(&r.color_attachments, false, tp);
        let f = compile_with(&bc, f32_, tp, &inp).unwrap();
        let linked = lnk(&[&tv, &f], &r, tp).unwrap();
        let words = relocate(&f, &linked.table).unwrap();
        check_words_valid(&words, &f.requirements, tp).unwrap();
        let ops = glsl_ops(&words);
        assert!(ops.contains(&want_op) && !ops.contains(&(GOp::FMin as u32)));
        assert!(!ops.contains(&(GOp::FMax as u32)));
    }
    for pf in [P::R32Float, P::RG32Float] {
        let mut r_ok = pipe(pf, M::ALL, one, one, O::Add);
        r_ok.alpha_to_one = true;
        let mut inp_ok = fragment_inputs(&r_ok, tp);
        inp_ok.tile_image_attachments = true;
        inp_ok.input_attachments = in_atts(&r_ok.color_attachments, false, tp);
        let f_ok = compile_with(&bc, f32_, tp, &inp_ok).unwrap();
        assert!(f_ok.interface.in_place_colors.contains(&0));
        let l_ok = lnk(&[&tv, &f_ok], &r_ok, tp).unwrap();
        let g_ok = l_ok.graphics.as_ref().unwrap();
        assert!(g_ok.alpha_to_one && g_ok.color_attachments[0].unwrap().blend.is_none());
        check_ok(&f_ok, &l_ok.table, tp);
    }
    for (pf, dr) in [(P::RG32Float, omsa), (P::RGBA32Float, one)] {
        let mut r_a2o = pipe(pf, M::ALL, one, dr, O::Add);
        r_a2o.alpha_to_one = true;
        let f_a2o = compile_with(&bc, f32_, tp, &fragment_inputs(&r_a2o, tp)).unwrap();
        assert!(!f_a2o.interface.in_place_colors.contains(&0));
        assert_unsup(lnk(&[&tv, &f_a2o], &r_a2o, tp));
    }
    let ro_dev = make_dev(false, false, true);
    let r_rep = pipe(P::RG32Float, M::ALL, one, F::Zero, O::Add);
    let mut inp_rep = fragment_inputs(&r_rep, ro_dev.profile());
    inp_rep.input_attachments = in_atts(&r_rep.color_attachments, false, ro_dev.profile());
    let f_rep = compile_with(&bc, f32_, ro_dev.profile(), &inp_rep).unwrap();
    assert_unsup(lnk(&[&tv, &f_rep], &r_rep, tp));
    for mask in [M::NONE, M::BLUE] {
        let r = pipe(P::RG32Float, mask, one, omsa, O::Add);
        let f = compile_with(&bc, f32_, tp, &fragment_inputs(&r, tp)).unwrap();
        assert!(!f.interface.in_place_colors.contains(&0));
        let att = att0(&[&tv, &f], &r, tp);
        assert!(att.write_mask.is_empty() && att.blend.is_none());
    }
    let nat = make_dev(true, true, true);
    let b_flag = vk::ColorComponentFlags::B;
    for (bl, p_chk) in [(false, tp), (true, nat.profile())] {
        let r_b = pipeline_of(P::RG32Float, M::BLUE, bl);
        let f_b = compile_with(&bc, f32_, p_chk, &fragment_inputs(&r_b, p_chk)).unwrap();
        let a = att0(&[&tv, &f_b], &r_b, p_chk);
        assert_eq!((a.write_mask, a.blend.is_some()), (b_flag, bl));
    }
    let mut r_unw = pipeline_of(P::RG32Float, M::ALL, true);
    r_unw.depth_format = Some(P::Depth32Float);
    let f_depth = compile(&bc, "rt6_fill_depth32float", tp).unwrap();
    assert!(att0(&[&tv, &f_depth], &r_unw, tp).blend.is_none());
    let mut r_disc = pipeline_of(P::RG32Float, M::ALL, true);
    r_disc.rasterization_enabled = false;
    assert!(att0(&[&tv], &r_disc, tp).blend.is_none());
    let no_dual = make_dev(true, false, false);
    let r_dual = pipe(P::RG32Float, M::NONE, F::Source1Color, one, O::Add);
    assert_unsup(lnk(&[&tv], &r_dual, no_dual.profile()));
    let f_plain = compile(&bc, f32_, tp).unwrap();
    let bad_c0 = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
        index: 0,
        metal: MetalAnswer::NilWithError,
    });
    assert_eq!(lnk(&[&tv, &f_plain], &r_dual, tp).unwrap_err(), bad_c0);
    let r_rgba = pipe(P::RGBA32Float, M::ALL, one, omsa, O::Add);
    let mut inp_rgba = fragment_inputs(&r_rgba, tp);
    inp_rgba.tile_image_attachments = true;
    inp_rgba.input_attachments = in_atts(&r_rgba.color_attachments, false, tp);
    let f_short = compile_with(&bc, "rt6_fill_rg32float", tp, &inp_rgba).unwrap();
    assert_eq!(lnk(&[&tv, &f_short], &r_rgba, tp).unwrap_err(), bad_c0);
    for ti_on in [true, false] {
        let mut inp_u32 = inp_rgba.clone();
        inp_u32.tile_image_attachments = ti_on;
        let f_u32 = compile_with(&bc, "rt6_fill_rgba32uint", tp, &inp_u32).unwrap();
        tp.check(&f_u32.requirements).unwrap();
    }
    let f_half_c = compile_with(&bc, f16_, tp, &inp_rgba).unwrap();
    let g_half = lnk(&[&tv, &f_half_c], &r_rgba, tp).unwrap().graphics;
    let mut c_half = g_half.unwrap().color_attachments;
    assert!(c_half[0].unwrap().blend.is_none());
    let mut f_half = (*f_half_c).clone();
    f_half.interface.io.half_blend_colors = vec![0];
    let hp = crate::pipeline::artifact::PrecisionNote::HalfOutputPrecision;
    assert!(pipeline_writes(&f_half, &c_half, false).0.contains(&hp));
    c_half[0].as_mut().unwrap().write_mask = vk::ColorComponentFlags::empty();
    assert!(!pipeline_writes(&f_half, &c_half, false).0.contains(&hp));
    let f_1x = compile_with(&bc, f32_, tp, &inp_rgba).unwrap();
    let mut r_4x = r_rgba.clone();
    r_4x.raster_sample_count = 4;
    let need_ms = Error::NeedsInput(RI::Multisampled);
    assert_eq!(lnk(&[&tv, &f_1x], &r_4x, tp).unwrap_err(), need_ms);
    let mut inp_4x = inp_rgba;
    inp_4x.multisampled = true;
    let f_4x = compile_with(&bc, f32_, tp, &inp_4x).unwrap();
    check_ok(&f_4x, &lnk(&[&tv, &f_4x], &r_4x, tp).unwrap().table, tp);

    const COV_F4: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define <4 x float> @cov_f4(i32 %0, i32 %1) {
  %a = xor i32 %0, %1
  %z = icmp eq i32 %a, 0
  %r = select i1 %z, <4 x float> zeroinitializer, <4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>
  ret <4 x float> %r
}
!air.fragment = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @cov_f4, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !7}
!4 = !{i32 0, !"air.sample_mask_in", !"air.arg_type_name", !"uint", !"air.arg_name", !"m"}
!7 = !{i32 1, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"s"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 3, i32 2, i32 0}
"#;
    let cov_bc = crate::pipeline::testing::llvm_assemble_text(COV_F4);
    let f_cov = compile_with(&cov_bc, "cov_f4", tp, &inp_4x).unwrap();
    let cl_att = CoverageLoopRefusal::Attachments;
    let ref_att = CoverageLoop::Refused(cl_att);
    assert_eq!(f_cov.interface.io.coverage_loop, ref_att);
    assert_eq!(lnk(&[&tv, &f_cov], &r_4x, tp).unwrap_err(), cl_att.error());
    let mut r_c01 = pipeline_of(P::RGBA8Unorm, M::ALL, false);
    r_c01.raster_sample_count = 4;
    let mut c1 = ColorAttachmentDescriptor::new(P::RG32Float);
    c1.blending_enabled = true;
    c1.destination_rgb_blend_factor = omsa;
    r_c01.color_attachments[1] = Some(c1);
    let mut inp_c01 = fragment_inputs(&r_c01, tp);
    inp_c01.multisampled = true;
    inp_c01.tile_image_attachments = true;
    let f_c01 = compile_with(&cov_bc, "cov_f4", tp, &inp_c01).unwrap();
    assert_eq!(f_c01.interface.io.coverage_loop, CoverageLoop::Looped);
    check_ok(&f_c01, &lnk(&[&tv, &f_c01], &r_c01, tp).unwrap().table, tp);

    // A blend of codes the function computes reads each sample's texel too, where it reads one.
    let subtract = O::ReverseSubtract;
    for (operation, looped) in [(subtract, ref_att), (O::Add, CoverageLoop::Looped)] {
        let mut r_xr = pipe(P::BGR10XR, M::ALL, one, one, operation);
        r_xr.raster_sample_count = 4;
        let mut inputs = fragment_inputs(&r_xr, ro_dev.profile());
        inputs.multisampled = true;
        inputs.input_attachments = in_atts(&r_xr.color_attachments, false, ro_dev.profile());
        let f_xr = compile_with(&cov_bc, "cov_f4", ro_dev.profile(), &inputs).unwrap();
        let shown = f_xr.interface.io.coverage_loop;
        assert_eq!(shown, looped, "BGR10XR {operation:?}");
    }
}

/// A caller's own `HeldColor::rules` may name a 32-bit float blend the function does not
/// compute: a factor of the blend color or of a second output, or no operation. Each is refused
/// `NotImplemented(Format)` before the function is lowered; a minimum, which weighs no term, takes
/// any factor.
#[test]
fn a_float_blend_rule_the_function_does_not_compute_is_refused() {
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::pipeline::lower_inputs::ChannelWrite;
    let bc = fixture();
    let device = r32_device(false, true, false);
    let p = device.profile();
    let r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::RED, true);
    let mut inputs = fragment_inputs(&r, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
    let mut blend = |source, destination, operation| {
        inputs.held_colors.entry(0).or_default().rules = [
            Some(ChannelWrite::FloatBlend {
                source,
                destination,
                operation,
                has_alpha: false,
            }),
            None,
            None,
            None,
        ];
        compile_with(&bc, "rt6_fill_r32float", p, &inputs)
    };
    for (source, destination, operation) in [
        (F::BlendColor, F::One, O::Add),
        (F::One, F::OneMinusBlendAlpha, O::Subtract),
        (F::Source1Color, F::One, O::ReverseSubtract),
        (F::One, F::Unspecialized, O::Add),
        (F::One, F::One, O::Unspecialized),
    ] {
        let e = blend(source, destination, operation).expect_err("not computed");
        assert!(
            is_format_refusal(&e),
            "{source:?} {destination:?} {operation:?}: {e:?}"
        );
    }
    blend(F::BlendColor, F::Source1Color, O::Min).expect("a minimum");
    blend(F::One, F::OneMinusSourceAlpha, O::Add).expect("source over");
}

/// A fragment function's own blend into a 32-bit float attachment records the notes of its
/// arithmetic: `NativeMinMax` for a minimum, a maximum and a saturated source alpha,
/// `DeviceDenormals` and `NativeNanEncoding` for a sum, and `DeviceArithmetic` for one whose factors
/// are other than zero and one. The channels the function writes alone count, and a device that
/// blends the format records none of the four.
#[test]
fn a_float_blend_notes_the_arithmetic_it_computes() {
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::pipeline::artifact::PrecisionNote as N;
    let bc = fixture();
    let kept = [
        N::DeviceDenormals,
        N::NativeNanEncoding,
        N::DeviceArithmetic,
        N::NativeMinMax,
    ];
    let notes = |native, (source, destination, operation), alpha| {
        let device = r32_device(native, true, false);
        let p = device.profile();
        let mut r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::RED, true);
        let c = r.color_attachments[0].as_mut().expect("attachment");
        c.source_rgb_blend_factor = source;
        c.destination_rgb_blend_factor = destination;
        c.rgb_blend_operation = operation;
        c.alpha_blend_operation = alpha;
        let mut inputs = fragment_inputs(&r, p);
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
        let f = compile_with(&bc, "rt6_fill_r32float", p, &inputs).expect("compiled");
        assert_eq!(f.interface.in_place_colors.contains(&0), !native);
        kept.map(|n| f.precision.contains(&n))
    };
    for (blend, want) in [
        ((F::One, F::One, O::Add), [true, true, false, false]),
        ((F::Zero, F::One, O::Subtract), [true, true, false, false]),
        (
            (F::One, F::OneMinusSourceAlpha, O::Add),
            [true, true, true, false],
        ),
        (
            (F::DestinationColor, F::Zero, O::ReverseSubtract),
            [true, true, true, false],
        ),
        (
            (F::SourceAlphaSaturated, F::One, O::Add),
            [true, true, true, true],
        ),
        ((F::One, F::One, O::Min), [false, false, false, true]),
        (
            (F::SourceAlpha, F::One, O::Max),
            [false, false, false, true],
        ),
    ] {
        assert_eq!(notes(false, blend, O::Add), want, "{blend:?}");
        assert_eq!(notes(true, blend, O::Add), [false; 4], "{blend:?} native");
    }
    let unwritten = notes(false, (F::One, F::One, O::Add), O::Max);
    assert_eq!(unwritten, [true, true, false, false], "the alpha channel");
}

/// A fragment function that blends a 32-bit float attachment itself declares
/// `SignedZeroInfNanPreserve` for 32 bits, whatever the operation: the texel it blends over is any
/// `float`, an infinity or a NaN included. On a device without the mode it records
/// `DeviceSignedZeroInfNan` instead, and the function that a device's own blend serves does neither.
#[test]
fn a_float_blend_keeps_infinities_and_nans() {
    use crate::metal::BlendOperation as O;
    use crate::pipeline::artifact::PrecisionNote as N;
    let bc = fixture();
    for (native, mode, op) in [
        (false, true, O::Add),
        (false, true, O::Min),
        (false, false, O::Add),
        (true, true, O::Add),
    ] {
        let mut desc = r32_description(native, true, false);
        desc.float_controls.f32.signed_zero_inf_nan_preserve = mode;
        let device = crate::device::Device::from_queries(desc).unwrap();
        let p = device.profile();
        let mut r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::RED, true);
        let c = r.color_attachments[0].as_mut().expect("attachment");
        c.rgb_blend_operation = op;
        let mut inputs = fragment_inputs(&r, p);
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
        let f = compile_with(&bc, "rt6_fill_r32float", p, &inputs).expect("compiled");
        let (_, words) = crate::pipeline::testing::link_and_validate(&f, p).expect("a module");
        assert_eq!(
            (
                super::super::engine_simd::declares_signed_zero_inf_nan(&words, 32),
                f.precision.contains(&N::DeviceSignedZeroInfNan),
            ),
            (!native && mode, !native && !mode),
            "native {native}, mode {mode}, {op:?}"
        );
    }
}

/// A blend of `RGB10A8_2P_XR10`'s color plane that the function computes reads what its equation
/// weighs, on every device that reads attachments: the color plane where a term reads the
/// destination, the alpha plane beside it where one weighs by the destination alpha, and neither
/// under a source weighed alone or a mask that writes no color. Through the feedback loop each is
/// an element pushed for it (`PushField::FetchedColor`, `PushField::FetchedPlane`); without the
/// loop each is the subpass's input attachment, ordered within a draw, which the color plane's
/// pushed word says and the alpha plane's need not. A device with neither refuses the read. The
/// color plane takes no Vulkan blend, the alpha plane Vulkan's of the alpha's equation, also under
/// a mask of the alpha alone. Every module passes L3.
#[test]
fn two_plane_blends_in_the_function_read_the_planes_they_weigh() {
    use crate::device::VkFeature;
    use crate::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
    use crate::pipeline::sym::ResourceKind;
    use crate::pipeline::PrecisionNote as N;
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let bc = fixture();
    // The color's equation, and whether it reads the color plane, the alpha plane and the
    // encoder's blend color.
    let blends = [
        ((F::DestinationAlpha, F::Zero, O::Add), (true, true, false)),
        (
            (F::DestinationAlpha, F::OneMinusSourceAlpha, O::Add),
            (true, true, false),
        ),
        (
            (F::SourceAlphaSaturated, F::One, O::Add),
            (true, true, false),
        ),
        (
            (F::One, F::OneMinusSourceColor, O::Add),
            (true, false, false),
        ),
        ((F::Zero, F::SourceColor, O::Add), (true, false, false)),
        ((F::One, F::One, O::ReverseSubtract), (true, false, false)),
        (
            (F::OneMinusDestinationColor, F::Zero, O::Add),
            (true, false, false),
        ),
        (
            (F::DestinationColor, F::OneMinusSourceAlpha, O::Add),
            (true, false, false),
        ),
        (
            (F::BlendColor, F::OneMinusBlendColor, O::Add),
            (true, false, true),
        ),
        ((F::BlendAlpha, F::Zero, O::Add), (false, false, true)),
    ];
    for (feedback, ordered) in [(true, false), (true, true), (false, true), (false, false)] {
        let device = xr_device(false, feedback, ordered);
        let p = device.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        for ((src, dst, op), (color, alpha, constant)) in blends {
            for mask in [M::ALL, M::RED, M::ALPHA] {
                let what =
                    format!("loop {feedback} ordered {ordered} {src:?} {dst:?} {op:?} {mask:?}");
                let mut r = pipeline_of(PixelFormat::RGB10A82PXR10, mask, true);
                let c = r.color_attachments[0].as_mut().expect("attachment");
                c.source_rgb_blend_factor = src;
                c.destination_rgb_blend_factor = dst;
                c.rgb_blend_operation = op;
                let written = mask != M::ALPHA;
                let (color, alpha, constant) =
                    (color && written, alpha && written, constant && written);
                let mut inputs = fragment_inputs(&r, p);
                let made = compile_with(&bc, "rt6_fill_rgba16float", p, &inputs);
                let f = match made {
                    Ok(f) => {
                        assert!(feedback || !color, "{what}: a read of neither form");
                        f
                    }
                    Err(Error::Unsupported(u)) if !feedback && !ordered && color => {
                        super::blended_pipelines::lacks_fetch(&u, &what);
                        continue;
                    }
                    Err(Error::NeedsInput(RuntimeInput::OrderedColorInput))
                        if !feedback && color =>
                    {
                        crate::pipeline::color_writes::add_plane_inputs(&mut inputs, 8);
                        compile_with(&bc, "rt6_fill_rgba16float", p, &inputs)
                            .unwrap_or_else(|e| panic!("{what}: with the inputs: {e}"))
                    }
                    Err(e) => panic!("{what}: {e}"),
                };
                let pushed = |field| f.interface.push.fields.iter().any(|f| f.field == field);
                let fetched = (f.interface.push.fields.iter())
                    .any(|f| matches!(f.field, PushField::FetchedColor { color: 0, .. }));
                let input = |slot| {
                    (f.interface.descriptors.iter())
                        .any(|d| d.slot.kind == ResourceKind::InputAttachment(slot))
                };
                assert_eq!(fetched, color, "{what}: the color plane");
                assert_eq!(
                    f.interface.in_place_colors.contains(&0),
                    color && !feedback,
                    "{what}: the color plane in place"
                );
                assert_eq!(
                    pushed(PushField::FetchedPlane { color: 0 }),
                    alpha && feedback,
                    "{what}: the alpha plane's element"
                );
                assert_eq!(
                    (input(0), input(1)),
                    (color && !feedback, alpha && !feedback),
                    "{what}: the subpass's inputs"
                );
                assert_eq!(
                    pushed(PushField::BlendColor),
                    constant,
                    "{what}: the blend color"
                );
                let noted = |note| f.precision.contains(&note);
                assert_eq!(noted(N::ExtendedRangeFetch), color, "{what}");
                assert_eq!(
                    noted(N::UnorderedFetchWithinDraw),
                    color && feedback,
                    "{what}"
                );
                assert!(noted(N::ExtendedRangeBlend), "{what}");
                assert!(!noted(N::ExtendedRangeBlendWindow), "{what}");
                assert_eq!(
                    (f.requirements.features)
                        .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
                    color && !feedback,
                    "{what}: the ordering"
                );
                let l = link(&[&v, &f], &render(&r), p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                let [first, plane] = [0, 1].map(|at: usize| states[at].expect("attachment"));
                assert_eq!(first.blend, None, "{what}");
                let kept = [(M::RED, C::R), (M::GREEN, C::G), (M::BLUE, C::B)];
                let kept = kept
                    .into_iter()
                    .filter(|&(channel, _)| mask.contains(channel));
                let kept = kept.fold(C::empty(), |all, (_, c)| all | c);
                // The plane's own alpha, which the color plane's image holds as one, may be
                // written.
                let colors = C::R | C::G | C::B;
                assert_eq!(first.write_mask & colors, kept, "{what}");
                // One and one, added, of the alpha.
                assert_eq!(plane.write_mask.is_empty(), mask == M::RED, "{what}");
                if mask != M::RED {
                    let b = plane.blend.expect("the alpha plane's blend");
                    assert_eq!((b.src_color, b.dst_color), (V::ONE, V::ONE), "{what}");
                }
                let words = relocate(&f, &l.table).expect("relocation");
                check_words_valid(&words, &f.requirements, p)
                    .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            }
        }
    }
}

/// The view of lavapipe with its dual-source blending, its attachment feedback loop and its
/// rasterization-order colour reads each kept or removed.
fn xr_device(dual: bool, feedback: bool, ordered: bool) -> crate::device::Device {
    use crate::device::VkFeature;
    let mut desc = description("lavapipe").unwrap();
    for (kept, feature) in [
        (dual, VkFeature::DualSrcBlend),
        (feedback, VkFeature::AttachmentFeedbackLoopLayout),
        (ordered, VkFeature::RasterizationOrderColorAttachmentAccess),
    ] {
        if !kept {
            assert!(desc.features.remove(&feature), "lavapipe's {feature:?}");
        }
    }
    crate::device::Device::from_queries(desc).unwrap()
}

/// Under both ways of reading the destination the BGRA shader blend uses one output,
/// the current sample and the mask of the stored fields. A masked write reads nothing.
/// Link cannot reuse a single-sample read at four samples or replace an encoded alpha
/// with Vulkan's raw one. A factor of a second output the function does not return is Metal's
/// pipeline error.
#[test]
fn bgra10_xr_shader_blends_observe_the_mask_and_sample_count() {
    use crate::device::VkFeature;
    use crate::metal::{BlendFactor as F, ColorWriteMask as M};
    use crate::pipeline::PrecisionNote as Note;
    use vk::ColorComponentFlags as C;
    let bc = fixture();
    for feedback in [false, true] {
        let device = xr_device(false, feedback, true);
        let p = device.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        for (mask, fields) in [(M::ALPHA, C::A), (M::RED, C::B), (M::NONE, C::empty())] {
            let mut r = pipeline_of(PixelFormat::BGRA10XR, mask, true);
            let color = r.color_attachments[0].as_mut().unwrap();
            color.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
            color.destination_alpha_blend_factor = F::OneMinusSourceColor;
            let read = !mask.is_empty();
            for entry in ["rt6_fill_rgba16float", "rt6_fill_rgba32float"] {
                let mut inputs = fragment_inputs(&r, p);
                if !feedback {
                    if read {
                        assert!(matches!(
                            compile_with(&bc, entry, p, &inputs),
                            Err(Error::NeedsInput(RuntimeInput::OrderedColorInput))
                        ));
                    }
                    inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
                        &r.color_attachments,
                        false,
                        p,
                    );
                }
                for samples in [1, 4] {
                    let mut draw = r.clone();
                    draw.raster_sample_count = samples;
                    inputs.multisampled = samples > 1;
                    let f = compile_with(&bc, entry, p, &inputs).unwrap();
                    let l = link(&[&v, &f], &render(&draw), p).expect("link");
                    let a = l.graphics.as_ref().unwrap().color_attachments[0].unwrap();
                    assert_eq!((a.write_mask, a.blend), (fields, None));
                    assert!(f
                        .interface
                        .io
                        .held_colors
                        .values()
                        .all(|h| h.factors.is_none()));
                    assert!(!f.requirements.features.contains(&VkFeature::DualSrcBlend));
                    assert_eq!(
                        f.requirements
                            .features
                            .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
                        read && !feedback
                    );
                    assert_eq!(f.interface.in_place_colors.contains(&0), read && !feedback);
                    assert_eq!(f.precision.contains(&Note::ExtendedRangeFetch), read);
                    assert_eq!(f.precision.contains(&Note::ExtendedRangeBlend), read);
                    assert_eq!(
                        f.precision.contains(&Note::UnorderedFetchWithinDraw),
                        read && feedback
                    );
                    assert!(!f.precision.contains(&Note::ExtendedRangeBlendWindow));
                    let words = relocate(&f, &l.table).expect("relocation");
                    check_words_valid(&words, &f.requirements, p).expect("L3");
                    if read && samples == 1 {
                        draw.raster_sample_count = 4;
                        assert_eq!(
                            link(&[&v, &f], &render(&draw), p).unwrap_err(),
                            Error::NeedsInput(RuntimeInput::Multisampled)
                        );
                        draw.raster_sample_count = 1;
                        // Under alpha to one these factors leave no destination term: the
                        // function stores the source, and this one does not link.
                        draw.alpha_to_one = true;
                        assert_eq!(
                            link(&[&v, &f], &render(&draw), p).unwrap_err(),
                            Error::NeedsInput(RuntimeInput::ColorWrites)
                        );
                        let f = compile_with(&bc, entry, p, &fragment_inputs(&draw, p)).unwrap();
                        assert!(!f.precision.contains(&Note::ExtendedRangeFetch));
                        link(&[&v, &f], &render(&draw), p).expect("the source alone");
                    }
                }
            }
        }
        let mut r = pipeline_of(PixelFormat::BGRA10XR, M::ALL, true);
        r.color_attachments[0]
            .as_mut()
            .unwrap()
            .source_alpha_blend_factor = F::Source1Color;
        let mut inputs = fragment_inputs(&r, p);
        if !feedback {
            inputs.input_attachments =
                crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
        }
        let error = compile_with(&bc, "rt6_fill_rgba16float", p, &inputs).unwrap_err();
        assert_eq!(error, no_second_output());
    }
}

/// A blend by the encoder's blend color into `BGR10_XR`, `BGRA10_XR` or an `_sRGB` twin is the
/// fragment function's own: it reads the color from `PushField::BlendColor`, 16 bytes, where a term
/// it stores weighs by the color or its alpha, and the destination where a term does. A minimum
/// weighs none, `BGR10_XR` stores no alpha, and under a mask that stores nothing neither is read.
#[test]
fn extended_range_blends_read_the_encoders_blend_color() {
    use crate::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask as M};
    use crate::pipeline::PrecisionNote as Note;
    type Term = (F, F, O);
    let bc = fixture();
    let device = xr_device(true, true, true);
    let p = device.profile();
    let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
    let plain: Term = (F::One, F::Zero, O::Add);
    for format in [
        PixelFormat::BGR10XR,
        PixelFormat::BGRA10XR,
        PixelFormat::BGR10XRSRGB,
        PixelFormat::BGRA10XRSRGB,
    ] {
        let alpha = matches!(format, PixelFormat::BGRA10XR | PixelFormat::BGRA10XRSRGB);
        let pushed = |rgb: Term, a: Term, mask: M| {
            let mut r = pipeline_of(format, mask, true);
            let c = r.color_attachments[0].as_mut().expect("attachment");
            c.source_rgb_blend_factor = rgb.0;
            c.destination_rgb_blend_factor = rgb.1;
            c.rgb_blend_operation = rgb.2;
            c.source_alpha_blend_factor = a.0;
            c.destination_alpha_blend_factor = a.1;
            c.alpha_blend_operation = a.2;
            let f = compile_with(&bc, "rt6_fill_rgba16float", p, &fragment_inputs(&r, p))
                .expect("compiled");
            let l = link(&[&v, &f], &render(&r), p).expect("link");
            let words = relocate(&f, &l.table).expect("relocation");
            check_words_valid(&words, &f.requirements, p).expect("valid");
            let state = l.graphics.as_ref().unwrap().color_attachments[0].unwrap();
            assert_eq!(state.blend, None, "{format:?} {rgb:?} {a:?}");
            let field = (f.interface.push.fields.iter()).find(|f| f.field == PushField::BlendColor);
            assert!(field.is_none_or(|f| f.size == 16));
            (
                field.is_some(),
                f.precision.contains(&Note::ExtendedRangeFetch),
            )
        };
        for factor in [
            F::BlendColor,
            F::OneMinusBlendColor,
            F::BlendAlpha,
            F::OneMinusBlendAlpha,
        ] {
            let source = (factor, F::Zero, O::Add);
            assert_eq!(pushed(source, source, M::ALL), (true, false), "{format:?}");
            let over = (F::One, factor, O::ReverseSubtract);
            assert_eq!(pushed(over, over, M::ALL), (true, true), "{format:?}");
            if alpha {
                assert_eq!(pushed(plain, over, M::ALL), (true, true), "{format:?}");
            }
        }
        let least = (F::BlendColor, F::BlendAlpha, O::Min);
        if ExtendedRange::srgb_codes(format) {
            assert_eq!(pushed(least, least, M::ALL), (false, true), "{format:?}");
        }
        let source = (F::BlendColor, F::One, O::Add);
        assert_eq!(pushed(source, source, M::NONE), (false, false));
    }
}

/// A fade by the encoder's blend color is Vulkan's blend by its constants in a linear format, which
/// takes them as the image holds the channels, red and blue exchanged: nothing is pushed and
/// nothing read. The constants are one state of a pass's attachments, so beside an attachment that
/// blends by them in Metal's order the fade is the fragment function's, and the constants keep
/// Metal's order; beside one that does not, it stays Vulkan's. An `_sRGB` twin's fade is the
/// function's always.
#[test]
fn a_fade_by_the_blend_color_takes_the_constants_in_one_order() {
    use crate::metal::{BlendFactor as F, ColorWriteMask as M};
    use crate::pipeline::{BlendColorOrder, PrecisionNote as Note};
    use vk::BlendFactor as V;
    let bc = fixture();
    let device = xr_device(true, true, true);
    let p = device.profile();
    let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
    let by_color = |format| {
        let mut c = ColorAttachmentDescriptor::new(format);
        c.blending_enabled = true;
        c.source_rgb_blend_factor = F::BlendColor;
        c.source_alpha_blend_factor = F::BlendColor;
        c.destination_rgb_blend_factor = F::OneMinusBlendColor;
        c.destination_alpha_blend_factor = F::OneMinusBlendColor;
        c
    };
    let mut plain = by_color(PixelFormat::RGBA8Unorm);
    plain.blending_enabled = false;
    for (format, linear) in [
        (PixelFormat::BGR10XR, true),
        (PixelFormat::BGRA10XR, true),
        (PixelFormat::BGR10XRSRGB, false),
        (PixelFormat::BGRA10XRSRGB, false),
    ] {
        for (beside, orders) in [
            (None, true),
            (Some(plain), true),
            (Some(by_color(PixelFormat::BGRA10XR)), true),
            (Some(by_color(PixelFormat::RGBA8Unorm)), false),
        ] {
            let mut r = pipeline_of(format, M::ALL, true);
            r.color_attachments[0] = Some(by_color(format));
            r.color_attachments[1] = beside;
            let f = compile_with(&bc, "rt6_fill_rgba16float", p, &fragment_inputs(&r, p))
                .expect("compiled");
            let l = link(&[&v, &f], &render(&r), p).expect("link");
            let words = relocate(&f, &l.table).expect("relocation");
            check_words_valid(&words, &f.requirements, p).expect("valid");
            let graphics = l.graphics.as_ref().unwrap();
            let blend = graphics.color_attachments[0].unwrap().blend;
            let what = format!("{format:?} beside {beside:?}");
            let vulkans = linear && orders;
            assert_eq!(
                blend.map(|b| (b.src_color, b.dst_color)),
                vulkans.then_some((V::CONSTANT_COLOR, V::ONE_MINUS_CONSTANT_COLOR)),
                "{what}"
            );
            let order = match vulkans {
                true => BlendColorOrder::Exchanged,
                false => BlendColorOrder::Metal,
            };
            assert_eq!(graphics.blend_color_order, order, "{what}");
            let pushed = (f.interface.push.fields.iter()).any(|f| f.field == PushField::BlendColor);
            assert_eq!(pushed, !vulkans, "{what}");
            let fetched = f.precision.contains(&Note::ExtendedRangeFetch);
            assert_eq!(fetched, !vulkans, "{what}");
        }
    }
}

/// The blends of [`bgr10_xr_source_color_blends_are_dual_source_or_the_functions`]: screen,
/// modulate, and the subtraction the window note measured worst.
const SOURCE_COLOR_BLENDS: [(
    &str,
    crate::metal::BlendFactor,
    crate::metal::BlendFactor,
    crate::metal::BlendOperation,
); 3] = {
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    [
        ("screen", F::One, F::OneMinusSourceColor, O::Add),
        ("modulate", F::Zero, F::SourceColor, O::Add),
        (
            "subtracted",
            F::OneMinusSourceAlpha,
            F::SourceColor,
            O::Subtract,
        ),
    ]
};

/// The fragment function `entry` of `bc` and its link with `v` into one `BGR10_XR` attachment
/// under the blend `(src, dst, op)` on `p`, given the colour's input attachment where `input`.
fn bgr_pipeline(
    bc: &[u8],
    (entry, v): (&str, &crate::library::FunctionArtifact),
    (src, dst, op): (
        crate::metal::BlendFactor,
        crate::metal::BlendFactor,
        crate::metal::BlendOperation,
    ),
    p: &crate::device::DeviceProfile,
    input: bool,
    samples: u32,
) -> Result<
    (
        std::sync::Arc<crate::library::FunctionArtifact>,
        crate::pipeline::link::Linked,
    ),
    Error,
> {
    let mut r = pipeline_of(PixelFormat::BGR10XR, ColorWriteMask::ALL, true);
    let c = r.color_attachments[0].as_mut().expect("attachment");
    c.source_rgb_blend_factor = src;
    c.destination_rgb_blend_factor = dst;
    c.rgb_blend_operation = op;
    r.raster_sample_count = samples;
    let mut inputs = fragment_inputs(&r, p);
    inputs.multisampled = samples > 1;
    if input {
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
    }
    let f = compile_with(bc, entry, p, &inputs)?;
    let l = link(&[v, &*f], &render(&r), p)?;
    for s in [v, &*f] {
        let w = relocate(s, &l.table).expect("relocate");
        check_words_valid(&w, &s.requirements, p).unwrap_or_else(|e| panic!("L3: {e}"));
    }
    Ok((f, l))
}

/// A destination colour factor needs a decoded channel even with dual-source blending.
/// With destination alpha one, a zero destination term in a reverse subtraction needs no read.
#[test]
fn bgr10_xr_decoded_blends_read_only_the_destination_they_use() {
    use crate::device::VkFeature;
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::pipeline::PrecisionNote as N;

    let bc = fixture();
    for dual in [false, true] {
        for (feedback, ordered) in [(true, false), (false, true), (false, false)] {
            let device = xr_device(dual, feedback, ordered);
            let p = device.profile();
            let v = compile(&bc, "rt6_fill_vertex", p).unwrap();
            for (src, dst, op, read) in [
                (F::DestinationColor, F::Zero, O::Add, true),
                (
                    F::One,
                    F::OneMinusDestinationColor,
                    O::ReverseSubtract,
                    true,
                ),
                (F::One, F::SourceAlphaSaturated, O::Subtract, false),
                (
                    F::One,
                    F::OneMinusDestinationAlpha,
                    O::ReverseSubtract,
                    false,
                ),
            ] {
                let input = read && !feedback && ordered;
                for samples in [1, 4] {
                    let made = bgr_pipeline(
                        &bc,
                        ("rt6_fill_rgba16float", &v),
                        (src, dst, op),
                        p,
                        input,
                        samples,
                    );
                    if read && !feedback && !ordered {
                        assert!(
                            matches!(made, Err(Error::Unsupported(u)) if u.feature == Feature::FramebufferFetch)
                        );
                        continue;
                    }
                    let (f, l) = made.expect("single-plane blend");
                    assert!(l.graphics.as_ref().unwrap().color_attachments[0]
                        .unwrap()
                        .blend
                        .is_none());
                    assert!(f
                        .interface
                        .io
                        .held_colors
                        .values()
                        .all(|h| h.factors.is_none()));
                    assert!(f.precision.contains(&N::ExtendedRangeBlend));
                    assert!(!f.precision.contains(&N::ExtendedRangeBlendWindow));
                    assert_eq!(f.precision.contains(&N::ExtendedRangeFetch), read);
                    assert_eq!(
                        f.precision.contains(&N::UnorderedFetchWithinDraw),
                        read && feedback
                    );
                    assert_eq!(
                        f.requirements
                            .features
                            .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
                        input
                    );
                    assert!(!f.requirements.features.contains(&VkFeature::DualSrcBlend));
                    assert_eq!(f.interface.in_place_colors.contains(&0), input);
                }
            }
        }
    }
}

/// `BGR10_XR` under a blend whose color's destination factor is the source's color or one minus it
/// takes one of two forms, chosen by the device's `dualSrcBlend` alone:
///
/// - With `dualSrcBlend`, whatever else the device has (the attachment feedback loop, ordered
///   colour reads, both or neither: MoltenVK's committed M3 profile has neither), Vulkan's blend of
///   the codes as before: the function reads no destination (no `PushField::FetchedColor`), writes
///   the second output whose lanes `HeldColor::factors` names, and link gives the attachment Vulkan's
///   source factor one and its destination factor read from the second output (`SRC1_COLOR` or its
///   complement), whose pipeline needs `dualSrcBlend`, with `ExtendedRangeBlend` and no
///   `ExtendedRangeFetch`.
/// - Without it, the fragment function's blend: it fetches the destination and writes no second
///   output, and link gives the attachment no Vulkan blend, a mask of every channel and a pipeline
///   that needs no `dualSrcBlend`. With the loop it reads the pushed element and requires nothing
///   more; without it, it needs the colour's input attachment (`NeedsInput(OrderedColorInput)`
///   without one) and requires `rasterizationOrderColorAttachmentAccess`, reading it in place. It
///   records `ExtendedRangeBlend` and `ExtendedRangeFetch`, and no window note: Vulkan clamps no
///   source term or factor of it.
/// - Without it and with neither the loop nor ordered reads, refused `FramebufferFetch` at the
///   attachment, naming both. Before this form such a device refused it `DualSourceBlending`
///   (issue 64).
///
/// Every module passes L3.
#[test]
fn bgr10_xr_source_color_blends_are_dual_source_or_the_functions() {
    use crate::device::VkFeature;
    use crate::error::Capability;
    use crate::metal::BlendFactor as F;
    use crate::pipeline::artifact::PrecisionNote;
    use vk::ColorComponentFlags as C;
    let bc = fixture();
    let mut devices: Vec<(String, crate::device::DeviceProfile)> = Vec::new();
    for dual in [true, false] {
        for feedback in [true, false] {
            for ordered in [true, false] {
                let p = xr_device(dual, feedback, ordered).profile().clone();
                devices.push((
                    format!("lavapipe dual {dual} feedback {feedback} ordered {ordered}"),
                    p,
                ));
            }
        }
    }
    let moltenvk = crate::pipeline::testing::profile("moltenvk-m3").expect("profile");
    assert!(
        moltenvk.fields().fragment.dual_src_blend,
        "moltenvk-m3's dualSrcBlend"
    );
    devices.push(("moltenvk-m3".to_string(), moltenvk));
    let (mut dual_made, mut shader_made, mut refused) = (0, 0, 0);
    for (device, p) in &devices {
        let enabled = &p.fields().enabled.features;
        let feedback = enabled.contains(&VkFeature::AttachmentFeedbackLoopLayout);
        let ordered = enabled.contains(&VkFeature::RasterizationOrderColorAttachmentAccess);
        let dual = p.fields().fragment.dual_src_blend;
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        for (name, src, dst, op) in SOURCE_COLOR_BLENDS {
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                let what = format!("{device} {name} {entry}");
                let made = bgr_pipeline(&bc, (entry, &*v), (src, dst, op), p, false, 1);
                if dual {
                    let (f, l) = made.unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert!(
                        !f.interface
                            .push
                            .fields
                            .iter()
                            .any(|e| matches!(e.field, PushField::FetchedColor { .. })),
                        "{what}: a fetch of the destination"
                    );
                    assert!(
                        f.interface.io.held(0).factors.is_some(),
                        "{what}: the second output's lanes"
                    );
                    assert!(
                        f.precision.contains(&PrecisionNote::ExtendedRangeBlend),
                        "{what}"
                    );
                    assert!(
                        !f.precision.contains(&PrecisionNote::ExtendedRangeFetch),
                        "{what}"
                    );
                    let g = l.graphics.as_ref().expect("graphics");
                    assert!(
                        g.color_blend_features().contains(&VkFeature::DualSrcBlend),
                        "{what}: dualSrcBlend"
                    );
                    let a = g.color_attachments[0].expect("attachment");
                    let b = a.blend.expect("a blend");
                    let from = match dst {
                        F::SourceColor => vk::BlendFactor::SRC1_COLOR,
                        _ => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
                    };
                    assert_eq!(
                        (b.src_color, b.dst_color),
                        (vk::BlendFactor::ONE, from),
                        "{what}"
                    );
                    dual_made += 1;
                    continue;
                }
                if !feedback && !ordered {
                    let wanted = Needs::AnyOf(vec![
                        vec![Capability::Feature(VkFeature::AttachmentFeedbackLoopLayout)],
                        vec![Capability::Feature(
                            VkFeature::RasterizationOrderColorAttachmentAccess,
                        )],
                    ]);
                    match made {
                        Err(Error::Unsupported(u))
                            if u.feature == Feature::FramebufferFetch && u.needs == wanted =>
                        {
                            assert!(
                                u.location
                                    .as_ref()
                                    .is_some_and(|at| at.attachment().is_some()),
                                "{what}: {u:?}"
                            );
                        }
                        other => panic!("{what}: {:?}", other.map(|_| ())),
                    }
                    refused += 1;
                    continue;
                }
                let (f, l) = match feedback {
                    true => made.unwrap_or_else(|e| panic!("{what}: {e}")),
                    false => {
                        assert!(
                            matches!(
                                made,
                                Err(Error::NeedsInput(RuntimeInput::OrderedColorInput))
                            ),
                            "{what}: {:?}",
                            made.map(|_| ())
                        );
                        bgr_pipeline(&bc, (entry, &*v), (src, dst, op), p, true, 1)
                            .unwrap_or_else(|e| panic!("{what}: with the input: {e}"))
                    }
                };
                assert!(
                    f.interface
                        .push
                        .fields
                        .iter()
                        .any(|e| matches!(e.field, PushField::FetchedColor { color: 0, .. })),
                    "{what}: the destination's fetch"
                );
                assert!(
                    f.interface
                        .io
                        .held_colors
                        .values()
                        .all(|h| h.factors.is_none()),
                    "{what}: a second output's lanes"
                );
                assert!(
                    !f.interface
                        .io
                        .outputs
                        .iter()
                        .any(|o| matches!(o.role, IoRole::Color { index: 1, .. })),
                    "{what}: a second output"
                );
                assert!(
                    !f.requirements.features.contains(&VkFeature::DualSrcBlend),
                    "{what}: dualSrcBlend"
                );
                assert_eq!(
                    f.requirements
                        .features
                        .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
                    !feedback,
                    "{what}: the ordering"
                );
                assert_eq!(
                    f.interface.in_place_colors,
                    match feedback {
                        true => Vec::new(),
                        false => vec![0],
                    },
                    "{what}: in place"
                );
                for note in [
                    PrecisionNote::ExtendedRangeBlend,
                    PrecisionNote::ExtendedRangeFetch,
                ] {
                    assert!(f.precision.contains(&note), "{what}: {note:?}");
                }
                assert_eq!(
                    f.precision
                        .contains(&PrecisionNote::UnorderedFetchWithinDraw),
                    feedback,
                    "{what}: the unordered read's note"
                );
                assert!(
                    !f.precision
                        .contains(&PrecisionNote::ExtendedRangeBlendWindow),
                    "{what}: the window note"
                );
                let g = l.graphics.as_ref().expect("graphics");
                assert!(
                    !g.color_blend_features().contains(&VkFeature::DualSrcBlend),
                    "{what}: the pipeline's dualSrcBlend"
                );
                let a = g.color_attachments[0].expect("attachment");
                assert!(a.blend.is_none(), "{what}: a Vulkan blend");
                assert_eq!(a.write_mask, C::R | C::G | C::B | C::A, "{what}");
                shader_made += 1;
            }
        }
    }
    // Each blend from both fills: four lavapipe views and MoltenVK's with dual-source blending,
    // three without it that read in order, one with neither.
    let each = SOURCE_COLOR_BLENDS.len() * 2;
    assert_eq!(
        (dual_made, shader_made, refused),
        (5 * each, 3 * each, each)
    );
}

/// Where the function takes the blend of [`SOURCE_COLOR_BLENDS`] (no `dualSrcBlend`), a mask of no
/// color channel leaves it none, so it reads no destination and no device refuses it; where the
/// device has `dualSrcBlend`, the mask changes nothing of the function's inputs. Alpha to one folds
/// into the function's factors at color 0 alone. Without the loop, the last
/// color blends through its input attachment as the first does.
#[test]
fn bgr10_xr_source_color_blends_in_the_function_follow_the_pipeline_state() {
    use crate::metal::{BlendFactor as F, ColorWriteMask as M};
    use crate::pipeline::artifact::PrecisionNote;
    let bc = fixture();
    let state = |mask: M, color: usize| {
        let mut r = pipeline_of(PixelFormat::BGR10XR, mask, true);
        let c = r.color_attachments[0].as_mut().expect("attachment");
        c.source_rgb_blend_factor = F::OneMinusSourceAlpha;
        c.destination_rgb_blend_factor = F::SourceColor;
        r.color_attachments.swap(0, color);
        r
    };
    for dual in [true, false] {
        let device = xr_device(dual, false, false);
        let p = device.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        for mask in [M::NONE, M::ALPHA] {
            let r = state(mask, 0);
            let inputs = fragment_inputs(&r, p);
            let kept = inputs.held(0).unorm().unwrap().blend.is_some();
            assert_eq!(kept, dual, "{mask:?}");
            let f = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs).expect("fragment");
            assert_eq!(
                f.precision.contains(&PrecisionNote::ExtendedRangeBlend),
                dual,
                "{mask:?}"
            );
            let l = link(&[&v, &f], &render(&r), p).expect("link");
            let a = l.graphics.as_ref().expect("graphics").color_attachments[0].expect("color");
            assert_eq!(a.blend.is_some(), dual, "{mask:?}");
            assert!(a.write_mask.is_empty(), "{mask:?}");
        }
        let mut r = state(M::ALL, 0);
        r.color_attachments[1] = r.color_attachments[0];
        r.alpha_to_one = true;
        let inputs = fragment_inputs(&r, p);
        for (color, source) in [(0, F::Zero), (1, F::OneMinusSourceAlpha)] {
            let b = inputs.held(color).unorm().unwrap().blend.expect("blend");
            assert_eq!(
                (b.source_rgb, b.destination_rgb),
                (source, F::SourceColor),
                "dual {dual} color {color}"
            );
        }
    }
    let ordered = xr_device(false, false, true);
    let p = ordered.profile();
    let last = crate::pipeline::IN_PLACE_COLORS - 1;
    let text = std::fs::read_to_string(engine_dir().join("rt6_samples.ll")).expect("fixture");
    let zero = "!25 = !{!\"air.render_target\", i32 0,";
    assert_eq!(text.matches(zero).count(), 1, "the float4 output's color");
    let text = text.replace(zero, &zero.replace("i32 0", &format!("i32 {last}")));
    let bc = metal2vulkan_devtools::llvm_assemble_text(&text);
    let r = state(M::ALL, last as usize);
    let mut inputs = fragment_inputs(&r, p);
    let float = crate::pipeline::sym::SampledType::Float;
    inputs.input_attachments.insert(last, float);
    let f = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs).expect("fragment");
    assert!(f.precision.contains(&PrecisionNote::ExtendedRangeBlend));
}
