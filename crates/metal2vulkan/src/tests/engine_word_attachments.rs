//! Color attachments a device renders through the view of their word
//! (`metal::format::WordAttachment`, `ColorForm::Word`).
//!
//! - On the RTX 5080's profile, which samples `R5G5B5A1_UNORM_PACK16` and `R4G4B4A4_UNORM_PACK16`
//!   but renders neither, a fragment function compiled for a pipeline with an `A1BGR5Unorm` or
//!   `ABGR4Unorm` attachment (`rt6_fill_rgba32float`, `rt6_fill_rgba16float`) records the
//!   attachment (`ColorForm::Word`), keeps its interface variable's Metal type, declares the
//!   output variable as one `uint`, and links: the
//!   attachment takes `R16_UINT`, a write of its one component under a full mask and of none under
//!   an empty one, no blend, and both modules pass L3.
//! - Where the device renders the format (lavapipe), the attachment takes the format itself.
//! - A mask of some of the format's channels, or a blend, on the 5080: the whole render pipeline
//!   is the device's lack of the format.
//! - The 8-bit sRGB formats write the word too: `R8Unorm_sRGB` on the 5080, which samples
//!   `R8_SRGB` and does not render it, and `RG8Unorm_sRGB` on a 5080 that samples `R8G8_SRGB` so;
//!   a partial mask or a blend of one is the device's lack of the format there: the merge of the
//!   word into the texel over an ordered read of the attachment is not built. Where the device
//!   samples no image of the format's own (the 5080's `R8G8_SRGB`, lavapipe's both), no word
//!   serves it and its pipeline is the device's lack of the format.
//! - `RGB9E5Float`, which the 5080 samples and does not render, takes a `float` output's word
//!   through `R32_UINT`, and a `half` output's: where the output is a conversion of a `float` that
//!   nothing else reads, from that `float` with no conversion in the module and no precision note;
//!   where a conversion reaches it otherwise, from the `half`, with `HalfOutputPrecision`; a
//!   loaded `half` from itself with no note. A partial mask or a blend is the device's lack of the
//!   format.
//! - A function that reads such an attachment (`pfx_fetch`'s `pfx_fetch_read` and
//!   `pfx_fetch_read_half`, `[[color(0)]]`) reads it through a sampled image of floats, a view of
//!   the format itself, and never in place, where a pipeline's input attachment or tile image holds
//!   the word.
//! - A fragment compiled without the pipeline's attachments does not link
//!   (`NeedsInput(ColorWrites)`).
//!
//! The encode's and the blend's words are `lower::arith`'s tests'
//! (`word_attachments_store_metals_words`, `a_packed_word_attachment_blend_stores_metals_words`).

use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Error, Feature, Needs, RuntimeInput};
use crate::library::Library;
use crate::lower::select::LowerInputs;
use crate::metal::format::WordAttachment;
use crate::metal::{self, ColorWriteMask, PixelFormat};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::color_writes;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::lower_inputs::{ColorForm, HeldColor};
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::{IoNumeric, IoRole};
use crate::pipeline::testing::{
    compile, compile_with, description, device, engine_dir, fragment_inputs, llvm_assemble, profile,
};
use crate::spirv::testing::{check_words_valid, spirv_dis};
use crate::vk;

const FORMATS: [PixelFormat; 2] = [PixelFormat::A1BGR5Unorm, PixelFormat::ABGR4Unorm];

/// The 8-bit sRGB formats with words: `R8Unorm_sRGB`, which the 5080 renders through its word,
/// and `RG8Unorm_sRGB`, which a 5080 that sampled `R8G8_SRGB` would ([`sampling_rg8_srgb`]).
const SRGB: [PixelFormat; 2] = [PixelFormat::R8UnormSRGB, PixelFormat::RG8UnormSRGB];

const ENTRIES: [&str; 2] = ["rt6_fill_rgba32float", "rt6_fill_rgba16float"];

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("rt6_samples.ll"))
}

fn venue(stem: &str) -> crate::device::profile::DeviceProfile {
    profile(stem).expect("committed profile")
}

/// The 5080's device with `R8G8_SRGB` held as its `R8_SRGB` is, sampled and not rendered: a
/// device that holds the format's own image without its attachment, which no committed profile
/// is (the 5080 holds no `R8G8_SRGB` image, so no word serves its `RG8Unorm_sRGB`).
fn sampling_rg8_srgb() -> Device {
    let mut desc = description("nvidia-rtx5080-laptop").expect("committed profile");
    let r8 = desc.formats.formats[&vk::Format::R8_SRGB];
    desc.formats.formats.insert(vk::Format::R8G8_SRGB, r8);
    Device::from_queries(desc).expect("device")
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

fn render(r: &RenderLinkInputs) -> LinkInputs {
    LinkInputs::Render(Box::new(r.clone()))
}

/// The device's lack of a format as a color attachment (blended or not).
fn lacks_attachment(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u) if u.feature == Feature::Format && u.needs != Needs::NotImplemented)
}

/// The fixture's `float4` and `half4` fills write each format's word through one `uint` on the
/// RTX 5080's profile (`RG8Unorm_sRGB`'s on [`sampling_rg8_srgb`]'s) and link with the word's
/// format (the module docs).
#[test]
fn fragment_outputs_to_word_attachments_write_the_word() {
    let bc = fixture();
    let nvidia = venue("nvidia-rtx5080-laptop");
    let rg8 = sampling_rg8_srgb().profile().clone();
    for pf in FORMATS.into_iter().chain(SRGB) {
        let p = match pf {
            PixelFormat::RG8UnormSRGB => &rg8,
            _ => &nvidia,
        };
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        let word = WordAttachment::of(pf, p).expect("a word attachment on the 5080");
        let channels = [
            ColorWriteMask::RED,
            ColorWriteMask::GREEN,
            ColorWriteMask::BLUE,
            ColorWriteMask::ALPHA,
        ]
        .into_iter()
        .zip(word.fields())
        .filter(|(_, f)| f.is_some())
        .fold(ColorWriteMask::NONE, |m, (c, _)| m.union(c));
        for entry in ENTRIES {
            for (mask, written) in [
                (ColorWriteMask::ALL, true),
                (ColorWriteMask::NONE, false),
                (ColorWriteMask::RED, true),
            ] {
                let what = format!("{entry} {pf:?} {mask:?}");
                let r = pipeline_of(pf, mask, false);
                let inputs = fragment_inputs(&r, p);
                let f =
                    compile_with(&bc, entry, p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
                let linked = link(&[&v, &f], &render(&r), p);
                // Without the pipeline's fetch state, a mask of some of the format's channels is
                // the device's lack of the format.
                let kept = mask.intersection(channels);
                if !kept.is_empty() && kept != channels {
                    assert!(inputs.held(0).word().is_none(), "{what}");
                    let e = linked.expect_err(&what);
                    assert!(lacks_attachment(&e), "{what}: {e}");
                    continue;
                }
                let l = linked.unwrap_or_else(|e| panic!("{what}: link: {e}"));
                assert_eq!(
                    f.interface.io.held(0),
                    HeldColor {
                        form: ColorForm::Word(word),
                        ..HeldColor::default()
                    },
                    "{what}"
                );
                // The fills hold no float operation, so their entries let a device assume no NaN,
                // which a packed channel stores as 0; an sRGB one's encode is the device's.
                assert!(
                    f.precision.contains(&PrecisionNote::DevicePackConversion),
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
                assert_eq!(a.format, word.word_format(), "{what}");
                assert_eq!(
                    a.write_mask,
                    match written {
                        true => vk::ColorComponentFlags::R,
                        false => vk::ColorComponentFlags::empty(),
                    },
                    "{what}"
                );
                assert!(a.blend.is_none(), "{what}");
                let words: Vec<Vec<u32>> = [&*v, &*f]
                    .iter()
                    .map(|s| {
                        let w = relocate(s, &l.table).expect("relocate");
                        check_words_valid(&w, &s.requirements, p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                        w
                    })
                    .collect();
                let text = spirv_dis(&words[1]);
                assert!(
                    text.contains("%_ptr_Output_uint = OpTypePointer Output %uint"),
                    "{what}\n{text}"
                );
            }
        }
    }
}

/// Which formats each committed profile's device renders through a word: what the runtime's device
/// tests of word targets run there. A format a device stops holding so is a row they no longer run,
/// and no failure of theirs.
#[test]
fn each_committed_profile_holds_its_formats_as_words() {
    use PixelFormat::{A1BGR5Unorm, ABGR4Unorm, BGRA4Unorm, R8UnormSRGB, RGB9E5Float};
    let held = |stem: &str| -> &[PixelFormat] {
        match stem {
            "amd-780m-hawkpoint-radv" | "amd-780m-radv" | "amd-rdna2-apu-radv" => &[],
            "gate-lavapipe" | "gate-lavapipe-x86_64" | "lavapipe" | "runtime-floor" => {
                &[RGB9E5Float]
            }
            "intel-arl-anv"
            | "intel-irisxe-anv"
            | "intel-irisxe-rplp-anv"
            | "intel-uhd770-rpls-anv" => &[RGB9E5Float, R8UnormSRGB],
            "moltenvk-m3" => &[BGRA4Unorm],
            "nvidia-pascal-linux" | "nvidia-rtx50-linux" => {
                &[RGB9E5Float, A1BGR5Unorm, ABGR4Unorm, R8UnormSRGB]
            }
            "nvidia-rtx5080-laptop" => &[
                RGB9E5Float,
                A1BGR5Unorm,
                ABGR4Unorm,
                BGRA4Unorm,
                R8UnormSRGB,
            ],
            _ => panic!("{stem}: a profile this table does not name"),
        }
    };
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("the profiles") {
        let words: Vec<PixelFormat> = [
            RGB9E5Float,
            A1BGR5Unorm,
            ABGR4Unorm,
            BGRA4Unorm,
            PixelFormat::B5G6R5Unorm,
            PixelFormat::BGR5A1Unorm,
            R8UnormSRGB,
            PixelFormat::RG8UnormSRGB,
        ]
        .into_iter()
        .filter(|&pf| WordAttachment::of(pf, &p).is_some())
        .collect();
        assert_eq!(words, held(&stem), "{stem}");
    }
}

/// A word attachment written under a mask of some of its channels, or blended, is the device's
/// lack of the format in the whole pipeline on the 5080's device, which does not order fetch (the
/// module docs).
#[test]
fn masked_and_blended_word_attachments_are_the_devices_lack_of_the_format() {
    let bc = fixture();
    let dev = device("nvidia-rtx5080-laptop");
    let library = Library::from_air(&bc).expect("library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let mut checked = 0;
    for pf in FORMATS {
        for entry in ENTRIES {
            for mask in [
                ColorWriteMask::RED | ColorWriteMask::GREEN,
                ColorWriteMask::ALPHA,
                ColorWriteMask::RED | ColorWriteMask::GREEN | ColorWriteMask::BLUE,
                ColorWriteMask::ALL,
            ] {
                for blended in [false, true] {
                    if mask == ColorWriteMask::ALL && !blended {
                        continue;
                    }
                    let what = format!("{entry} {pf:?} {mask:?} blended {blended}");
                    let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
                    d.fragment = Some(function(entry));
                    d.color_attachments[0] = pipeline_of(pf, mask, blended).color_attachments[0];
                    let e = dev
                        .compile_render_pipeline(&d, &Budget::standard())
                        .map(|_| ())
                        .expect_err(&what);
                    assert!(lacks_attachment(&e), "{what}: {e}");
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 28);
}

/// An 8-bit sRGB word attachment written under a mask of some of its channels, or blended, is the
/// device's lack of the format on a 5080 that samples `R8G8_SRGB` ([`sampling_rg8_srgb`]), which
/// renders neither format (the merge over the word and Metal's sRGB blend over it are not built).
/// Where the device does not sample the format's own image (the 5080's `R8G8_SRGB`, lavapipe's
/// both), no word serves the attachment, as the runtime holds no texture of it, and a pipeline
/// into it under the full mask, unblended, is the device's lack of the format too.
#[test]
fn srgb_word_attachments_neither_merge_nor_blend() {
    let bc = fixture();
    let library = Library::from_air(&bc).expect("library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let rg8 = sampling_rg8_srgb();
    for pf in SRGB {
        assert!(WordAttachment::of(pf, rg8.profile()).is_some(), "{pf:?}");
    }
    let unheld = [
        ("nvidia-rtx5080-laptop", &[PixelFormat::RG8UnormSRGB][..]),
        ("lavapipe", &SRGB[..]),
    ]
    .map(|(stem, formats)| (stem, device(stem), formats));
    let pipeline = |entry: &str, pf, mask, blended| {
        let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
        d.fragment = Some(function(entry));
        d.color_attachments[0] = pipeline_of(pf, mask, blended).color_attachments[0];
        d
    };
    for entry in ENTRIES {
        for (stem, dev, formats) in &unheld {
            for &pf in *formats {
                let what = format!("{stem} {entry} {pf:?}");
                assert_eq!(WordAttachment::of(pf, dev.profile()), None, "{what}");
                let e = dev
                    .compile_render_pipeline(
                        &pipeline(entry, pf, ColorWriteMask::ALL, false),
                        &Budget::standard(),
                    )
                    .map(|_| ())
                    .expect_err(&what);
                assert!(lacks_attachment(&e), "{what}: {e}");
            }
        }
        for (pf, mask, blended) in [
            (PixelFormat::RG8UnormSRGB, ColorWriteMask::RED, false),
            (PixelFormat::RG8UnormSRGB, ColorWriteMask::GREEN, false),
            (
                PixelFormat::RG8UnormSRGB,
                ColorWriteMask::GREEN | ColorWriteMask::ALPHA,
                false,
            ),
            (PixelFormat::RG8UnormSRGB, ColorWriteMask::ALL, true),
            (PixelFormat::R8UnormSRGB, ColorWriteMask::ALL, true),
        ] {
            let what = format!("{entry} {pf:?} {mask:?} blended {blended}");
            let e = rg8
                .compile_render_pipeline(&pipeline(entry, pf, mask, blended), &Budget::standard())
                .map(|_| ())
                .expect_err(&what);
            assert!(lacks_attachment(&e), "{what}: {e}");
        }
    }
}

/// An `RGB9E5Float` attachment on the 5080's device renders a `float` output, and a `half` output
/// the function loads, through an `R32_UINT` view and no conversion note (`HalfOutputPrecision`
/// neither); a mask of some of its channels, or a blend, is the device's lack of the format (the
/// module docs).
#[test]
fn an_rgb9e5_attachment_takes_a_float_outputs_word() {
    let bc = fixture();
    let dev = device("nvidia-rtx5080-laptop");
    let library = Library::from_air(&bc).expect("library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let pf = PixelFormat::RGB9E5Float;
    for entry in ENTRIES {
        let half = entry == "rt6_fill_rgba16float";
        for (mask, blended) in [
            (ColorWriteMask::ALL, false),
            (
                ColorWriteMask::RED | ColorWriteMask::GREEN | ColorWriteMask::BLUE,
                false,
            ),
            (ColorWriteMask::RED, false),
            (ColorWriteMask::ALL, true),
        ] {
            let what = format!("{entry} {mask:?} blended {blended}");
            let mut d = RenderPipelineDescriptor::new(function("rt6_fill_vertex"));
            d.fragment = Some(function(entry));
            d.color_attachments[0] = pipeline_of(pf, mask, blended).color_attachments[0];
            let made = dev.compile_render_pipeline(&d, &Budget::standard());
            let whole =
                mask.contains(ColorWriteMask::RED | ColorWriteMask::GREEN | ColorWriteMask::BLUE);
            if blended || !whole {
                let e = made.expect_err(&what);
                assert!(lacks_attachment(&e), "{what}: {e}");
                continue;
            }
            let pipe = made.unwrap_or_else(|e| panic!("{what}: {e}"));
            let a = pipe.graphics.color_attachments[0].expect("attachment");
            assert_eq!(a.format, vk::Format::R32_UINT, "{what}");
            assert_eq!(a.write_mask, vk::ColorComponentFlags::R, "{what}");
            assert!(a.blend.is_none(), "{what}");
            for s in &pipe.stages {
                for note in [
                    PrecisionNote::DeviceColorConversion,
                    PrecisionNote::HalfOutputPrecision,
                ] {
                    assert!(
                        !s.precision_notes.contains(&note),
                        "{what} (half {half}): {:?}",
                        s.precision_notes
                    );
                }
                check_words_valid(&s.spirv, &pipe.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            }
        }
    }
}

/// The fixtures `half_word_outputs/half_word_outputs` (fast math), `half_word_outputs_safe`
/// (without it) and `half_word_shapes`, assembled.
fn half_word_fixture(name: &str) -> Vec<u8> {
    let path = crate::pipeline::testing::fixtures_dir()
        .join("half_word_outputs")
        .join(format!("{name}.ll"));
    llvm_assemble(&path)
}

/// A `half` output to an `RGB9E5Float` attachment on the 5080's device: where the output, or the
/// one member of the returned struct, is a conversion of a `float` that nothing else reads, in a
/// module with fast math and in one without, the module holds the conversion as its `float` (no
/// `OpFConvert` is left) and records neither `HalfOutputPrecision` nor
/// `HalfOutputFastMathBlend`; where the conversion's lanes are moved into the output, or the
/// conversion is also stored, it keeps the conversion and records `HalfOutputPrecision` (the
/// module docs). Every module passes L3.
#[test]
fn an_rgb9e5_attachment_rounds_a_converted_half_outputs_float() {
    let dev = device("nvidia-rtx5080-laptop");
    let mut checked = 0;
    for (fixture, vertex, fragment, folded) in [
        ("half_word_outputs", "hwo_vertex", "hwo_converted", true),
        (
            "half_word_outputs_safe",
            "hws_vertex",
            "hws_converted",
            true,
        ),
        ("half_word_shapes", "hwp_vertex", "hwp_member", true),
        ("half_word_shapes", "hwp_vertex", "hwp_gathered", false),
        ("half_word_shapes", "hwp_vertex", "hwp_shared", false),
    ] {
        let bc = half_word_fixture(fixture);
        let library = Library::from_air(&bc).expect("library");
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("function"),
            ))
        };
        let what = format!("{fixture} {fragment}");
        let mut d = RenderPipelineDescriptor::new(function(vertex));
        d.fragment = Some(function(fragment));
        d.color_attachments[0] =
            pipeline_of(PixelFormat::RGB9E5Float, ColorWriteMask::ALL, false).color_attachments[0];
        let pipe = dev
            .compile_render_pipeline(&d, &Budget::standard())
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let a = pipe.graphics.color_attachments[0].expect("attachment");
        assert_eq!(a.format, vk::Format::R32_UINT, "{what}");
        let notes: Vec<PrecisionNote> = pipe
            .stages
            .iter()
            .flat_map(|s| s.precision_notes.iter().copied())
            .collect();
        let converts = pipe
            .stages
            .iter()
            .any(|s| spirv_dis(&s.spirv).contains("OpFConvert"));
        assert_eq!(
            notes.contains(&PrecisionNote::HalfOutputPrecision),
            !folded,
            "{what}: {notes:?}"
        );
        assert_eq!(converts, !folded, "{what}");
        if folded {
            assert!(
                !notes.contains(&PrecisionNote::HalfOutputFastMathBlend),
                "{what}: {notes:?}"
            );
        }
        for s in &pipe.stages {
            check_words_valid(&s.spirv, &pipe.requirements, dev.profile())
                .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
        checked += 1;
    }
    assert_eq!(checked, 5);
}

/// A blended word attachment compiled without the pipeline's fetch state is refused as the
/// device's lack of the format, and a fragment compiled without the pipeline's attachments does
/// not link; where the device renders the format, the attachment takes it (the module docs).
#[test]
fn word_attachments_refuse_blends_and_other_maps() {
    let bc = fixture();
    let nvidia = venue("nvidia-rtx5080-laptop");
    let lavapipe = venue("lavapipe");
    for pf in FORMATS {
        for entry in ENTRIES {
            let what = format!("{entry} {pf:?}");
            // Blended: no word view, and the device has no attachment of the format.
            let v = compile(&bc, "rt6_fill_vertex", &nvidia).expect("vertex");
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            let inputs = fragment_inputs(&r, &nvidia);
            assert!(inputs.held(0).word().is_none(), "{what}");
            let f = compile_with(&bc, entry, &nvidia, &inputs)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let e = link(&[&v, &f], &render(&r), &nvidia).expect_err(&what);
            assert!(lacks_attachment(&e), "{what}: blended: {e}");
            // Compiled without the pipeline's attachments.
            let r = pipeline_of(pf, ColorWriteMask::ALL, false);
            let f = compile_with(&bc, entry, &nvidia, &LowerInputs::new())
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let e = link(&[&v, &f], &render(&r), &nvidia).expect_err(&what);
            assert!(
                matches!(e, Error::NeedsInput(RuntimeInput::ColorWrites)),
                "{what}: another map: {e}"
            );
            // A device that renders the format takes it.
            let v = compile(&bc, "rt6_fill_vertex", &lavapipe).expect("vertex");
            let inputs = fragment_inputs(&r, &lavapipe);
            assert!(inputs.held(0).word().is_none(), "{what}");
            let f = compile_with(&bc, entry, &lavapipe, &inputs)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let l = link(&[&v, &f], &render(&r), &lavapipe)
                .unwrap_or_else(|e| panic!("{what}: lavapipe: {e}"));
            let a = l.graphics.as_ref().expect("graphics").color_attachments[0].expect("color");
            assert_eq!(
                Some(a.format),
                crate::metal::format::direct_format(pf),
                "{what}"
            );
        }
    }
}

/// A colour input records the conversion of its attachment's texel as a texture's read does, of a
/// native attachment as of one held as its word, read through the feedback loop and in place: a
/// `float` one the device's, a `half` one the `half` of it. One whose codes the function decodes
/// (`BGR10_XR`) records neither.
#[test]
fn a_colour_input_notes_the_conversion_of_its_texel() {
    let bc = llvm_assemble(&engine_dir().join("pfx_fetch.ll"));
    let nvidia = venue("nvidia-rtx5080-laptop");
    let native = [PixelFormat::BGRA8Unorm, PixelFormat::RGBA16Float];
    let words = [PixelFormat::B5G6R5Unorm, PixelFormat::A1BGR5Unorm];
    for pf in native
        .into_iter()
        .chain(words)
        .chain([PixelFormat::BGR10XR])
    {
        let mut r = pipeline_of(pf, ColorWriteMask::ALL, false);
        r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        let converted = pf != PixelFormat::BGR10XR;
        for (entry, half) in [("pfx_fetch_read", false), ("pfx_fetch_read_half", true)] {
            for in_place in [false, true] {
                let what = format!("{entry} {pf:?} in place {in_place}");
                let mut inputs = fragment_inputs(&r, &nvidia);
                if in_place {
                    inputs.input_attachments =
                        color_writes::input_attachments(&r.color_attachments, false, &nvidia);
                }
                let f = compile_with(&bc, entry, &nvidia, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                for (note, noted) in [
                    (PrecisionNote::DeviceTexelConversion, converted && !half),
                    (PrecisionNote::HalfTexelConversion, converted && half),
                ] {
                    assert_eq!(f.precision.contains(&note), noted, "{what}: {note:?}");
                }
            }
        }
    }
}

/// A colour input of a word attachment (the module docs): the function's module samples floats, on
/// a device that reads its colours through the feedback loop and on one that reads them in place,
/// and notes the device's decode of `R8Unorm_sRGB`, whose attachment has the word's format.
#[test]
fn a_colour_input_of_a_word_attachment_reads_the_formats_own_view() {
    let bc = llvm_assemble(&engine_dir().join("pfx_fetch.ll"));
    let nvidia = venue("nvidia-rtx5080-laptop");
    let seen = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    let v = compile(&bc, "pfx_fetch_vertex", &nvidia).expect("vertex");
    let formats = [PixelFormat::R8UnormSRGB, PixelFormat::RGB9E5Float];
    for pf in FORMATS.into_iter().chain(formats) {
        let word = WordAttachment::of(pf, &nvidia).expect("a word attachment on the 5080");
        let mut r = pipeline_of(pf, ColorWriteMask::ALL, false);
        r.color_attachments[1] = seen;
        for entry in ["pfx_fetch_read", "pfx_fetch_read_half"] {
            for in_place in [false, true] {
                let what = format!("{entry} {pf:?} in place {in_place}");
                let mut inputs = fragment_inputs(&r, &nvidia);
                assert_eq!(inputs.held(0).word(), Some(word), "{what}");
                if in_place {
                    inputs.input_attachments =
                        color_writes::input_attachments(&r.color_attachments, false, &nvidia);
                    assert_eq!(
                        inputs.input_attachments.keys().collect::<Vec<_>>(),
                        [&1],
                        "{what}: the word is no input attachment"
                    );
                }
                let f = compile_with(&bc, entry, &nvidia, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(f.interface.in_place_colors.is_empty(), "{what}");
                assert_eq!(
                    f.precision.contains(&PrecisionNote::SrgbTexelDecode),
                    pf == PixelFormat::R8UnormSRGB,
                    "{what}: the device's sRGB decode"
                );
                let l = link(&[&v, &f], &render(&r), &nvidia)
                    .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                let g = l.graphics.as_ref().expect("graphics");
                let a = g.color_attachments[0].expect("the word's attachment");
                assert_eq!(a.format, word.word_format(), "{what}");
                let words = relocate(&f, &l.table).expect("relocate");
                check_words_valid(&words, &f.requirements, &nvidia)
                    .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                let text = spirv_dis(&words);
                assert!(text.contains("OpTypeImage %float 2D"), "{what}\n{text}");
                assert!(!text.contains("OpTypeImage %uint"), "{what}\n{text}");
            }
        }
    }
}
