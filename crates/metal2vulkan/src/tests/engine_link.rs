//! Render and compute pipelines linked end to end from compiled engine functions.
//!
//! The owned fixture `engine/stage_io` compiles under the vertex-fetch projection of a
//! vertex descriptor, and its vertex and fragment entries link as one render pipeline: attributes
//! at dense locations in `VertexInputState`, every fragment input at its vertex output's
//! location, colors at their attachments, and both modules pass L3 under the pipeline's table.
//! The pipeline-level refusals (a foreign projection, a color attachment of another class, a
//! dual-source blend without its second output) are typed. A kernel reached by device address
//! states that the binder must build the resident root table. No GPU is used.
//!
//! `llvm-as` assembles the fixtures; a missing tool skips visibly.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::budget::SPIRV_WORDS;
use crate::device::requirements::FormatUsage;
use crate::device::DeviceProfile;
use crate::error::{DescriptorError, Error, Feature, MetalAnswer, RuntimeInput};
use crate::library::{FunctionArtifact, FunctionConstantValues};
use crate::metal::{BlendFactor, PixelFormat, VertexFormat};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use crate::pipeline::link::vertex::vertex_fetch_projection;
use crate::pipeline::link::{link, LinkInputs, Linked, RenderLinkInputs};
use crate::pipeline::lower_inputs::{LoweringInputs, VertexFetch};
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::{IoNumeric, IoRole};
use crate::pipeline::sym::VaryingKey;
use crate::pipeline::testing::{
    compile, engine_dir, fragment_inputs, llvm_assemble, meter, profile, AssembleError,
};
use crate::spirv::testing::{check_words_valid, spirv_dis};
use crate::vk;

/// Profiles whose format tables list the fixture's vertex and attachment formats.
const PROFILES: [&str; 3] = ["moltenvk-m3", "lavapipe", "amd-780m-radv"];

fn assemble(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(name)) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

fn prof(stem: &str) -> DeviceProfile {
    profile(stem).expect("committed profile")
}

/// The vertex descriptor of `stage_io_vertex`'s `Attributes`: one interleaved per-vertex buffer.
fn vertex_descriptor() -> VertexDescriptor {
    let mut d = VertexDescriptor::new();
    d.layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(24)));
    for (index, format, offset) in [
        (0, VertexFormat::Float3, 0),
        (1, VertexFormat::Half2, 12),
        (4, VertexFormat::UShort2, 16),
        (7, VertexFormat::UChar4, 20),
    ] {
        d.attributes
            .insert(index, VertexAttributeDescriptor::new(format, offset, 0));
    }
    d
}

/// `stage_io_fragment`'s targets: a float color at 0 and an unsigned-integer one at 2.
fn render_inputs(d: VertexDescriptor) -> RenderLinkInputs {
    let mut r = RenderLinkInputs::new();
    r.vertex_descriptor = Some(d);
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    r.depth_format = Some(PixelFormat::Depth32Float);
    r
}

fn render(r: &RenderLinkInputs) -> LinkInputs {
    LinkInputs::Render(Box::new(r.clone()))
}

/// Compile `entry` with lowering inputs `inputs`.
fn compile_with(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    inputs: &LoweringInputs,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// The vertex function compiled under the projection of `d` on `p` (the two-step flow of a
/// render pipeline: the function's attribute classes, then the projection as a lowering input).
fn vertex_under(
    bc: &[u8],
    d: &VertexDescriptor,
    p: &DeviceProfile,
) -> Result<Arc<FunctionArtifact>, Error> {
    let first = compile(bc, "stage_io_vertex", p)?;
    let classes: BTreeMap<u32, IoNumeric> = first
        .interface
        .io
        .attributes()
        .into_iter()
        .map(|(a, (n, _))| (a, n))
        .collect();
    let mut inputs = LoweringInputs::new();
    inputs.vertex_fetch = Some(vertex_fetch_projection(Some(d), &classes, p)?);
    compile_with(bc, "stage_io_vertex", p, &inputs)
}

/// The relocated `Location` literal of `key` in `a`'s words.
fn location(a: &FunctionArtifact, words: &[u32], key: &VaryingKey) -> u32 {
    let at = a
        .module
        .relocs
        .iter()
        .find(|(s, _)| *s == crate::pipeline::sym::Symbol::Location(key.clone()))
        .map(|(_, at)| *at)
        .unwrap_or_else(|| panic!("no Location reloc for {key:?}"));
    words[at as usize]
}

/// Relocate every stage under `l` and run L3 on each.
fn validate_all(l: &Linked, stages: &[&FunctionArtifact], p: &DeviceProfile) -> Vec<Vec<u32>> {
    stages
        .iter()
        .map(|a| {
            let words = relocate(a, &l.table).expect("relocate");
            check_words_valid(&words, &a.requirements, p).unwrap_or_else(|e| panic!("L3: {e}"));
            words
        })
        .collect()
}

/// The fixture's vertex and fragment entries link as one render pipeline on every profile with
/// the formats, under the identity domains (where the attributes are fixed function): dense
/// attribute locations in `VertexInputState`, fragment inputs at their vertex outputs' locations,
/// colors at their attachments, and L3 on both relocated modules.
#[test]
fn a_vertex_fragment_pipeline_links_end_to_end() {
    let Some(bc) = assemble("stage_io.ll") else {
        return;
    };
    for stem in PROFILES {
        let p = prof(stem);
        assert!(
            p.supports_format(vk::Format::R32G32B32_SFLOAT, FormatUsage::VertexBuffer),
            "{stem} lists vertex formats"
        );
        let d = vertex_descriptor();
        let v = vertex_under(&bc, &d, &p).unwrap_or_else(|e| panic!("{stem}: vertex: {e}"));
        let r = render_inputs(d);
        let f =
            compile_with(&bc, "stage_io_fragment", &p, &fragment_inputs(&r, &p)).expect("fragment");
        let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let words = validate_all(&l, &[&v, &f], &p);
        let (vw, fw) = (&words[0], &words[1]);
        // Attributes 0, 1, 4, 7 at locations 0..4, fixed function, in one binding.
        let attrs: Vec<(u32, u32, vk::Format, u32)> = l
            .vertex_input
            .attributes
            .iter()
            .map(|a| (a.location, a.binding, a.format, a.offset))
            .collect();
        assert_eq!(
            attrs,
            vec![
                (0, 0, vk::Format::R32G32B32_SFLOAT, 0),
                (1, 0, vk::Format::R16G16_SFLOAT, 12),
                (2, 0, vk::Format::R16G16_UINT, 16),
                (3, 0, vk::Format::R8G8B8A8_UINT, 20),
            ],
            "{stem}"
        );
        assert!(l.vertex_input.pulled.is_empty(), "{stem}");
        for (n, index) in [0u32, 1, 4, 7].into_iter().enumerate() {
            assert_eq!(
                location(&v, vw, &VaryingKey::attribute(index)),
                n as u32,
                "{stem}: attribute {index}"
            );
        }
        for input in &f.interface.io.inputs {
            assert_eq!(
                location(&f, fw, &input.key),
                location(&v, vw, &input.key),
                "{stem}: {:?}",
                input.key
            );
        }
        for c in &f.interface.io.outputs {
            let IoRole::Color { attachment, .. } = c.role else {
                panic!("fragment output role {:?}", c.role)
            };
            assert_eq!(location(&f, fw, &c.key), attachment, "{stem}");
        }
        let g = l.graphics.as_ref().expect("graphics");
        assert_eq!(g.color_attachments.len(), 3, "{stem}");
        assert_eq!(g.depth_format, Some(vk::Format::D32_SFLOAT), "{stem}");
    }
}

/// Pipeline-level refusals: a stage compiled under another projection (a signed-integer attribute
/// format's), and a color attachment whose numeric class differs from the output's.
#[test]
fn pipeline_mismatches_are_typed_refusals() {
    let Some(bc) = assemble("stage_io.ll") else {
        return;
    };
    let p = prof("moltenvk-m3");
    let v = vertex_under(&bc, &vertex_descriptor(), &p).expect("vertex");
    // The fragment compiled for the attachments' color writes, which every change below keeps.
    let targets = render_inputs(vertex_descriptor());
    let f = compile_with(&bc, "stage_io_fragment", &p, &fragment_inputs(&targets, &p))
        .expect("fragment");
    // Attribute 4 as a signed format: its projection differs, so the stage compiled for the
    // unsigned one is foreign to the descriptor; compiled under that projection it links.
    let mut signed = vertex_descriptor();
    signed.attributes.insert(
        4,
        VertexAttributeDescriptor::new(VertexFormat::Short2, 16, 0),
    );
    assert_eq!(
        link(&[&v, &f], &render(&render_inputs(signed.clone())), &p).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::VertexAttribute { attribute: 4 })
    );
    let own = vertex_under(&bc, &signed, &p).expect("signed attribute");
    link(&[&own, &f], &render(&render_inputs(signed.clone())), &p).expect("its own links");
    let mut r = render_inputs(vertex_descriptor());
    // A float attachment for the `uint4` output: Metal's pipeline error.
    r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    assert_eq!(
        link(&[&v, &f], &render(&r), &p).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: 2,
            metal: MetalAnswer::NilWithError,
        })
    );
    // A signed-integer attachment: the fragment compiled for an unsigned one declares the output
    // `uint`, so it is a stage of another pipeline.
    r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Sint));
    assert_eq!(
        link(&[&v, &f], &render(&r), &p).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: 2,
            metal: MetalAnswer::NilWithError,
        })
    );
    // An absent attachment discards the output.
    r.color_attachments[2] = None;
    link(&[&v, &f], &render(&r), &p).expect("absent attachment");
}

/// A fragment function compiled for a render pipeline that has no attachment at a color it writes
/// (`LoweringInputs::unattached_colors`) keeps no output variable there, so the linked pipeline
/// writes no location without an attachment, as Metal discards the write: its interface lists the
/// color as unattached, the pipeline's color outputs leave it out, and both relocated modules pass
/// L3. Link refuses it in a pipeline with an attachment there, and under alpha to coverage for
/// color 0, whose alpha the coverage reads (`NeedsInput(ColorWrites)`). Compiled without the input,
/// the function still writes the location.
#[test]
fn a_color_without_an_attachment_is_written_nowhere() {
    let Some(bc) = assemble("stage_io.ll") else {
        return;
    };
    let uint_output = "OpTypePointer Output %v4uint";
    for stem in PROFILES {
        let p = prof(stem);
        let v = vertex_under(&bc, &vertex_descriptor(), &p).expect("vertex");
        let attached = render_inputs(vertex_descriptor());
        let mut r = attached.clone();
        r.color_attachments[2] = None;
        let plain =
            compile_with(&bc, "stage_io_fragment", &p, &fragment_inputs(&r, &p)).expect("fragment");
        let mut inputs = fragment_inputs(&r, &p);
        inputs.unattached_colors.insert(2);
        let f = compile_with(&bc, "stage_io_fragment", &p, &inputs).expect("unattached");
        let colors = |a: &FunctionArtifact| -> Vec<u32> {
            a.interface
                .io
                .outputs
                .iter()
                .filter_map(|o| match o.role {
                    IoRole::Color { attachment, .. } => Some(attachment),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(colors(&plain), [0, 2], "{stem}");
        assert_eq!(colors(&f), [0], "{stem}");
        assert_eq!(f.interface.io.unattached_colors, [2], "{stem}");
        assert!(plain.interface.io.unattached_colors.is_empty(), "{stem}");
        for (a, outputs, written) in [(&plain, 0b101, true), (&f, 0b1, false)] {
            let l = link(&[&v, a], &render(&r), &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
            let g = l.graphics.as_ref().expect("graphics");
            assert_eq!(g.color_outputs, outputs, "{stem}");
            let words = validate_all(&l, &[&v, a], &p);
            let text = spirv_dis(&words[1]);
            assert_eq!(text.contains(uint_output), written, "{stem}\n{text}");
        }
        // With the attachment the write is Metal's to store: the stage is another pipeline's.
        assert_eq!(
            link(&[&v, &f], &render(&attached), &p).unwrap_err(),
            Error::NeedsInput(RuntimeInput::ColorWrites),
            "{stem}"
        );
        link(&[&v, &plain], &render(&attached), &p).expect("plain fragment");
        // Color 0's alpha decides the coverage under alpha to coverage, attachment or not.
        let mut covered = r.clone();
        covered.color_attachments[0] = None;
        covered.alpha_to_coverage = true;
        let mut inputs = fragment_inputs(&covered, &p);
        inputs.unattached_colors.extend([0, 2]);
        let f = compile_with(&bc, "stage_io_fragment", &p, &inputs).expect("no color 0");
        assert_eq!(colors(&f), [0; 0], "{stem}");
        assert_eq!(
            link(&[&v, &f], &render(&covered), &p).unwrap_err(),
            Error::NeedsInput(RuntimeInput::ColorWrites),
            "{stem}"
        );
    }
}

/// `signed_color`'s targets: a float color at 0, a signed-integer one at 1, an unsigned-integer
/// one at 2.
fn signed_targets() -> RenderLinkInputs {
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Sint));
    r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RG32Uint));
    r
}

/// The declared class of `a`'s color output to `attachment`.
fn color_class(a: &FunctionArtifact, attachment: u32) -> Option<IoNumeric> {
    a.interface
        .io
        .outputs
        .iter()
        .find(|o| {
            o.role
                == IoRole::Color {
                    attachment,
                    index: 0,
                }
        })
        .map(|o| o.ty.numeric)
}

/// A 32-bit integer color output to a signed-integer attachment is declared `int` when the fragment
/// compiles with that attachment in `LoweringInputs::signed_color_attachments`, its bits stored by
/// `OpBitcast`, and links against the attachment (L3 on both relocated modules). Compiled without
/// it, or linked against an unsigned attachment, the stage is another pipeline's
/// (`ColorAttachment`); a narrower integer output to one is `NotImplemented`.
#[test]
fn a_signed_integer_attachment_takes_an_int_output() {
    let Some(bc) = assemble("signed_color.ll") else {
        return;
    };
    for stem in PROFILES {
        let p = prof(stem);
        for format in [
            vk::Format::R32G32B32A32_SINT,
            vk::Format::R32G32_UINT,
            vk::Format::R8G8B8A8_UNORM,
        ] {
            assert!(
                p.supports_format(format, FormatUsage::ColorAttachment),
                "{stem}: {format:?}"
            );
        }
        let v = compile(&bc, "signed_color_v", &p).expect("vertex");
        let mut inputs = fragment_inputs(&signed_targets(), &p);
        inputs.signed_color_attachments.insert(1);
        let f = compile_with(&bc, "signed_targets_f", &p, &inputs).expect("fragment");
        assert_eq!(color_class(&f, 0), Some(IoNumeric::Float), "{stem}");
        assert_eq!(color_class(&f, 1), Some(IoNumeric::Sint), "{stem}");
        assert_eq!(color_class(&f, 2), Some(IoNumeric::Uint), "{stem}");
        let l = link(&[&v, &f], &render(&signed_targets()), &p).expect("signed pipeline");
        let words = validate_all(&l, &[&v, &f], &p);
        let text = spirv_dis(&words[1]);
        assert!(
            text.contains("%_ptr_Output_v4int = OpTypePointer Output %v4int"),
            "{stem}: the int4 output\n{text}"
        );
        assert!(
            text.contains("OpBitcast %v4int"),
            "{stem}: its bits\n{text}"
        );
        assert!(
            text.contains("%_ptr_Output_v2uint = OpTypePointer Output %v2uint"),
            "{stem}: the uint2 output\n{text}"
        );
        // The whole return as the signed color.
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Sint));
        inputs.signed_color_attachments = [0].into();
        inputs.color_writes = fragment_inputs(&r, &p).color_writes;
        let whole = compile_with(&bc, "signed_color_f", &p, &inputs).expect("int4 return");
        assert_eq!(color_class(&whole, 0), Some(IoNumeric::Sint), "{stem}");
        let l = link(&[&v, &whole], &render(&r), &p).expect("int4 pipeline");
        validate_all(&l, &[&v, &whole], &p);
        // A narrow signed output's lanes are sign-extended into the `int4`; without the input it is
        // a `uint` output, as the whole return is.
        let narrow = compile_with(&bc, "narrow_signed_color_f", &p, &inputs).expect("short4");
        assert_eq!(color_class(&narrow, 0), Some(IoNumeric::Sint), "{stem}");
        let l = link(&[&v, &narrow], &render(&r), &p).expect("short4 pipeline");
        let words = validate_all(&l, &[&v, &narrow], &p);
        let text = spirv_dis(&words[1]);
        assert!(
            text.contains("OpShiftRightArithmetic %v4int"),
            "{stem}: the sign extension\n{text}"
        );
        compile(&bc, "narrow_signed_color_f", &p).expect("narrow output for an unsigned target");
        // Another pipeline's stage: compiled without the attachment, or linked to a `uint` one.
        let plain = compile(&bc, "signed_targets_f", &p).expect("fragment without the input");
        assert_eq!(color_class(&plain, 1), Some(IoNumeric::Uint), "{stem}");
        assert_eq!(
            link(&[&v, &plain], &render(&signed_targets()), &p).unwrap_err(),
            Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: 1,
                metal: MetalAnswer::NilWithError,
            }),
            "{stem}"
        );
        let mut unsigned = signed_targets();
        unsigned.color_attachments[1] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        assert_eq!(
            link(&[&v, &f], &render(&unsigned), &p).unwrap_err(),
            Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: 1,
                metal: MetalAnswer::NilWithError,
            }),
            "{stem}"
        );
    }
}

/// A blend that reads `Source1` needs the fragment function's `index(1)` output at that
/// attachment; the dual-source entry links, the single-output one is refused.
#[test]
fn dual_source_blending_needs_the_second_output() {
    let Some(bc) = assemble("stage_io.ll") else {
        return;
    };
    let p = prof("moltenvk-m3");
    let v = compile(&bc, "stage_io_vertex_position", &p).expect("vertex");
    let mut r = RenderLinkInputs::new();
    let mut blend = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
    blend.blending_enabled = true;
    blend.destination_rgb_blend_factor = BlendFactor::OneMinusSource1Color;
    r.color_attachments[0] = Some(blend);
    let inputs = fragment_inputs(&r, &p);
    let dual =
        compile_with(&bc, "stage_io_fragment_dual_source", &p, &inputs).expect("dual source");
    let single = compile_with(&bc, "stage_io_fragment_point", &p, &inputs).expect("single output");
    let l = link(&[&v, &dual], &render(&r), &p).expect("dual-source pipeline");
    validate_all(&l, &[&v, &dual], &p);
    assert_eq!(
        l.table.locations[&VaryingKey::color(0, 1)],
        (0, 0),
        "the second output shares location 0 (its Index is 1)"
    );
    assert_eq!(
        link(&[&v, &single], &render(&r), &p).unwrap_err(),
        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
            index: 0,
            metal: MetalAnswer::NilWithError,
        })
    );
}

/// The fixture's vertex function compiles fixed function for the descriptor's attributes.
#[test]
fn the_projection_of_the_fixture_is_fixed_function() {
    let Some(bc) = assemble("stage_io.ll") else {
        return;
    };
    let p = prof("moltenvk-m3");
    let v = vertex_under(&bc, &vertex_descriptor(), &p).expect("vertex");
    let attrs = v.interface.io.attributes();
    assert_eq!(attrs.len(), 4);
    // Every attribute is fixed function, which keeps nothing of its format.
    for (a, (_, f)) in &attrs {
        assert_eq!(*f, VertexFetch::FixedFunction, "attribute {a}");
    }
}

/// A fragment function's write to a half-float channel records the device's NaN encoding
/// (`PrecisionNote::DeviceNanEncoding`) on every profile: a `float` output's, whose own NaN
/// reaches the device's conversion, and a `half` output's, its widening's NaN the device's
/// (NVIDIA's on the RTX 5080 Laptop GPU stores `0x7fff`). A write to an `RGBA8Unorm` attachment
/// records none.
#[test]
fn half_float_writes_note_the_nan_encoding_where_the_device_rewrites_it() {
    use crate::pipeline::artifact::PrecisionNote;
    let Some(bc) = assemble("rt6_samples.ll") else {
        return;
    };
    let note = PrecisionNote::DeviceNanEncoding;
    for (stem, float_note, half_note) in [
        ("lavapipe", true, true),
        ("gate-lavapipe-x86_64", true, true),
        ("amd-780m-radv", true, true),
        ("intel-irisxe-rplp-anv", true, true),
        ("nvidia-rtx50-linux", true, true),
        ("nvidia-rtx5080-laptop", true, true),
        ("moltenvk-m3", true, true),
    ] {
        let p = prof(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (entry, noted) in [
            ("rt6_fill_rgba32float", float_note),
            ("rt6_fill_rgba16float", half_note),
        ] {
            for (pf, want) in [
                (PixelFormat::RGBA16Float, noted),
                (PixelFormat::RGBA8Unorm, false),
            ] {
                let what = format!("{stem} {entry} {pf:?}");
                let mut r = RenderLinkInputs::new();
                r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
                let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
                assert_eq!(notes.contains(&note), want, "{what}: {notes:?}");
            }
        }
    }
}

/// A fragment function's output every return of which holds a constant none of whose lanes is a
/// NaN (`stage_io::returns_no_nan`) stores no NaN, so its write to a half-float channel records no
/// `PrecisionNote::DeviceNanEncoding` where a computed one does: a constant `half4` and `float4`,
/// and a struct's constant color 0, record none; a constant whose red is a NaN, a computed
/// `half4` and the struct's computed color 1 record it, on lavapipe and MoltenVK (whose `half`
/// outputs' NaNs the device canonicalizes).
#[test]
fn constant_colors_without_a_nan_record_no_nan_encoding() {
    use crate::pipeline::artifact::PrecisionNote;
    let Some(bc) = assemble("ncw_constant_colors.ll") else {
        return;
    };
    let note = PrecisionNote::DeviceNanEncoding;
    for stem in ["lavapipe", "moltenvk-m3"] {
        let p = prof(stem);
        let v = compile(&bc, "ncw_vertex", &p).expect("vertex");
        for (entry, color, noted) in [
            ("ncw_constant_half", 0, false),
            ("ncw_constant_float", 0, false),
            ("ncw_constant_nan", 0, true),
            ("ncw_computed_half", 0, true),
            ("ncw_constant_pair", 0, false),
            ("ncw_constant_pair", 1, true),
        ] {
            let what = format!("{stem} {entry} color {color}");
            let mut r = RenderLinkInputs::new();
            r.color_attachments[color] =
                Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
            let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
            assert_eq!(notes.contains(&note), noted, "{what}: {notes:?}");
            validate_all(&l, &[&v, &f], &p);
        }
    }
}

/// Under `TextureWriteRoundingMode::NearestEven` a `float` output to a half-float attachment rounds
/// to nearest even in the function on every profile, MoltenVK's included (listed as rounded, no
/// device conversion noted, the device's blend of one and zero dropped), and the pipeline links
/// valid; a `half` output, already a half, rounds nothing. Under alpha-to-coverage the alpha rounds too, and a pipeline whose function rounds it
/// records `PrecisionNote::CoverageReadsRoundedAlpha`. After a blend of other factors the device
/// rounds the blend's result, which Metal rounds to nearest even: the channels are written as
/// computed and the pipeline's fragment stage announces `PrecisionNote::BlendedWriteRounding` (no
/// device conversion noted), MoltenVK's too.
#[test]
fn half_attachments_round_to_nearest_even_under_mode_two() {
    use crate::metal::{BlendFactor, TextureWriteRoundingMode};
    use crate::pipeline::artifact::PrecisionNote;
    use crate::pipeline::color_writes::HALF_NEAREST;
    let Some(bc) = assemble("rt6_samples.ll") else {
        return;
    };
    for stem in [
        "moltenvk-m3",
        "lavapipe",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
    ] {
        let p = prof(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        r.texture_write_rounding_mode = TextureWriteRoundingMode::NearestEven;
        let mut covered = r.clone();
        covered.alpha_to_coverage = true;
        for (entry, r) in [
            ("rt6_fill_rgba32float", &r),
            ("rt6_fill_rgba16float", &r),
            ("rt6_fill_rgba32float", &covered),
            ("rt6_fill_rgba16float", &covered),
        ] {
            let what = format!("{stem} {entry} coverage {}", r.alpha_to_coverage);
            let f = compile_with(&bc, entry, &p, &fragment_inputs(r, &p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(
                f.interface.io.color_writes.get(&0),
                Some(&[Some(HALF_NEAREST); 4]),
                "{what}"
            );
            let float = entry == "rt6_fill_rgba32float";
            assert_eq!(f.interface.io.rounded_colors.contains(&0), float, "{what}");
            let l = link(&[&v, &f], &render(r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            validate_all(&l, &[&v, &f], &p);
            let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
            assert!(
                !notes.contains(&PrecisionNote::DeviceColorConversion),
                "{what}: {notes:?}"
            );
            assert_eq!(
                notes.contains(&PrecisionNote::CoverageReadsRoundedAlpha),
                float && r.alpha_to_coverage,
                "{what}: {notes:?}"
            );
        }
        let mut blended = r.clone();
        if let Some(a) = blended.color_attachments[0].as_mut() {
            a.blending_enabled = true;
            a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        }
        let f = compile_with(
            &bc,
            "rt6_fill_rgba32float",
            &p,
            &fragment_inputs(&blended, &p),
        )
        .unwrap_or_else(|e| panic!("{stem} blended: {e}"));
        assert!(
            !f.interface.io.rounded_colors.contains(&0),
            "{stem} blended"
        );
        let l = link(&[&v, &f], &render(&blended), &p)
            .unwrap_or_else(|e| panic!("{stem} blended: {e}"));
        validate_all(&l, &[&v, &f], &p);
        let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
        assert!(
            notes.contains(&PrecisionNote::BlendedWriteRounding)
                && !notes.contains(&PrecisionNote::DeviceColorConversion),
            "{stem} blended: {notes:?}"
        );
    }
}

/// A two-plane YCbCr attachment a pass renders through its image of `half`s takes a `float`
/// output's red, green and blue rounded to nearest even in the function at either rounding mode,
/// on every profile that renders it (`metal::format::write_conversion`): listed as rounded, its
/// alpha written as computed, no device conversion noted, and the pipeline links valid; a `half`
/// output, already a half, rounds nothing. After a blend of other factors the device's blending
/// rounds the result into the `half`: the channels are written as computed and the pipeline's
/// fragment stage notes `PrecisionNote::DeviceColorConversion`.
#[test]
fn ycbcr_attachments_round_to_nearest_even_at_either_mode() {
    use crate::metal::TextureWriteRoundingMode as Mode;
    use crate::pipeline::artifact::PrecisionNote;
    use crate::pipeline::color_writes::HALF_NEAREST;
    let Some(bc) = assemble("rt6_samples.ll") else {
        return;
    };
    let pf = PixelFormat::RGB84202P;
    let usages = [FormatUsage::ColorAttachment].into();
    let mut rendered = 0;
    for stem in [
        "moltenvk-m3",
        "lavapipe",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
    ] {
        let p = prof(stem);
        if crate::metal::format::vk_format(pf, &usages, &p).is_err() {
            println!("{stem}: no {pf:?} attachment");
            continue;
        }
        rendered += 1;
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for mode in [Mode::TowardZero, Mode::NearestEven] {
            let mut r = RenderLinkInputs::new();
            r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
            r.texture_write_rounding_mode = mode;
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                let what = format!("{stem} {mode:?} {entry}");
                let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let nearest = Some(HALF_NEAREST);
                assert_eq!(
                    f.interface.io.color_writes.get(&0),
                    Some(&[nearest, nearest, nearest, None]),
                    "{what}"
                );
                let float = entry == "rt6_fill_rgba32float";
                assert_eq!(f.interface.io.rounded_colors.contains(&0), float, "{what}");
                let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                validate_all(&l, &[&v, &f], &p);
                let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
                assert!(
                    !notes.contains(&PrecisionNote::DeviceColorConversion),
                    "{what}: {notes:?}"
                );
            }
            let mut blended = r.clone();
            if let Some(a) = blended.color_attachments[0].as_mut() {
                a.blending_enabled = true;
                a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
            }
            let what = format!("{stem} {mode:?} blended");
            let f = compile_with(
                &bc,
                "rt6_fill_rgba32float",
                &p,
                &fragment_inputs(&blended, &p),
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(!f.interface.io.rounded_colors.contains(&0), "{what}");
            let l =
                link(&[&v, &f], &render(&blended), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            validate_all(&l, &[&v, &f], &p);
            let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
            assert!(
                notes.contains(&PrecisionNote::DeviceColorConversion),
                "{what}: {notes:?}"
            );
        }
    }
    assert!(rendered > 0, "no profile renders {pf:?}");
}

/// A fragment function's `float` texture write that Apple's `textureWriteRoundingMode` 2 may store
/// otherwise (owned fixture `tob_renders`: `tob_write` into a 2D texture, `tob_write_buffer` into a
/// texture buffer) records the mode it compiled under in `StageIo::texture_write_rounding`: its
/// slot's storage declares no format. At either mode such a stage compiles and links, valid; a
/// stage compiled under the other mode does not link (`NeedsInput(ColorWrites)`). A fragment
/// function that writes no texture (`tob_solid`) records nothing and no
/// `PrecisionNote::DeviceColorConversion` over an `RGBA32Float` attachment, and compiles and links
/// alike at either mode.
#[test]
fn mode_two_fragment_texture_writes_round_as_metal_or_the_device() {
    use crate::metal::TextureWriteRoundingMode as Mode;
    use crate::pipeline::artifact::PrecisionNote;
    let Some(bc) = assemble("tob_renders.ll") else {
        return;
    };
    // Whether the write records the mode, and whether it records the note at the default mode
    // and at mode 2 (`None`: not held, a formatless slot's note being its clauses').
    for stem in ["lavapipe", "amd-780m-radv"] {
        let p = prof(stem);
        let v = compile(&bc, "tob_rect", &p).expect("vertex");
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        let mut two = r.clone();
        two.texture_write_rounding_mode = Mode::NearestEven;
        let cases = [
            ("tob_write", true, None),
            ("tob_write_buffer", true, None),
            ("tob_solid", false, Some([false, false])),
        ];
        for (entry, records, notes) in cases {
            let what = format!("{stem} {entry}");
            let inputs = |r: &RenderLinkInputs| {
                let mut inputs = fragment_inputs(r, &p);
                // The fragment's push fields follow the vertex function's.
                inputs.push_base = (v.interface.push.push_range).map_or(0, |(at, size)| at + size);
                inputs
            };
            for (k, mode, ri, ro) in [
                (0, Mode::TowardZero, &r, &two),
                (1, Mode::NearestEven, &two, &r),
            ] {
                let what = format!("{what} {mode:?}");
                // Recorded where it may be such, linked, valid.
                let f = compile_with(&bc, entry, &p, &inputs(ri))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(
                    f.interface.io.texture_write_rounding,
                    records.then_some(mode),
                    "{what}"
                );
                if let Some(notes) = notes {
                    let noted = f.precision.contains(&PrecisionNote::DeviceColorConversion);
                    assert_eq!(noted, notes[k], "{what}: {:?}", f.precision);
                }
                let l = link(&[&v, &f], &render(ri), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                validate_all(&l, &[&v, &f], &p);
                // Compiled under one mode, into a pipeline of the other.
                match link(&[&v, &f], &render(ro), &p) {
                    Err(e) if records => {
                        assert_eq!(e, Error::NeedsInput(RuntimeInput::ColorWrites), "{what}")
                    }
                    Ok(_) if !records => {}
                    other => panic!("{what}: {other:?}"),
                }
            }
        }
    }
}

/// An integer past a channel's range is the device's conversion, and noted: a texel written to an
/// argument buffer's texture, whose format the function does not know, and a color output wider
/// than a channel of its attachment. A write through a slot saturates in the shader, and an output
/// as wide as its channels stores as it is, so neither is noted.
#[test]
fn integers_past_a_channel_s_range_are_noted_as_the_device_s() {
    use crate::pipeline::artifact::PrecisionNote::DeviceColorConversion;
    let Some(bc) = assemble("integer_channel_writes.ll") else {
        return;
    };
    for stem in ["amd-780m-radv", "nvidia-rtx5080-laptop", "lavapipe"] {
        let p = prof(stem);
        for (entry, noted) in [
            ("icw_uint", false),
            ("icw_int", false),
            ("icw_held_uint", true),
            ("icw_held_int", true),
        ] {
            let f = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            let notes = &f.precision;
            assert_eq!(
                notes.contains(&DeviceColorConversion),
                noted,
                "{stem} {entry}: {notes:?}"
            );
        }
        let v = compile(&bc, "icw_vertex", &p).expect("vertex");
        for (entry, pf, noted) in [
            ("icw_color_uint", PixelFormat::R8Uint, true),
            ("icw_color_uint", PixelFormat::RGB10A2Uint, true),
            ("icw_color_uint", PixelFormat::RGBA32Uint, false),
            ("icw_color_int", PixelFormat::RG16Sint, true),
            ("icw_color_int", PixelFormat::R32Sint, false),
        ] {
            let what = format!("{stem} {entry} {pf:?}");
            let mut r = RenderLinkInputs::new();
            r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(pf));
            let mut inputs = fragment_inputs(&r, &p);
            if entry == "icw_color_int" {
                inputs.signed_color_attachments.insert(0);
            }
            let f = compile_with(&bc, entry, &p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
            let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
            assert_eq!(
                notes.contains(&DeviceColorConversion),
                noted,
                "{what}: {notes:?}"
            );
        }
    }
}

/// A fragment function's output to a normalized or small float attachment is written as computed
/// on every profile, its conversion the device's: nothing rounds (no `OpIsNan` of a rounding), the
/// attachment is not listed as rounded, and its blend of one and zero takes no Vulkan blend, as
/// Metal's stores the output as written. The pipeline's fragment stage records
/// `PrecisionNote::DeviceColorConversion` but for a `half` output to a half-float channel, a half
/// already, which records none.
#[test]
fn color_conversions_are_left_to_the_device() {
    use crate::pipeline::artifact::PrecisionNote;
    let Some(bc) = assemble("rt6_samples.ll") else {
        return;
    };
    for stem in [
        "amd-780m-radv",
        "intel-irisxe-rplp-anv",
        "intel-uhd770-rpls-anv",
        "nvidia-rtx5080-laptop",
        "lavapipe",
    ] {
        let p = prof(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (entry, float) in [
            ("rt6_fill_rgba32float", true),
            ("rt6_fill_rgba16float", false),
        ] {
            for pf in [
                PixelFormat::RGBA16Float,
                PixelFormat::R16Float,
                PixelFormat::RG11B10Float,
                PixelFormat::RGBA16Unorm,
                PixelFormat::RG16Snorm,
            ] {
                for blended in [false, true] {
                    let what = format!("{stem} {entry} {pf:?} blended {blended}");
                    let mut r = RenderLinkInputs::new();
                    let mut a = ColorAttachmentDescriptor::new(pf);
                    a.blending_enabled = blended;
                    r.color_attachments[0] = Some(a);
                    let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let l =
                        link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                    let words = validate_all(&l, &[&v, &f], &p);
                    let text = spirv_dis(&words[1]);
                    assert!(!text.contains("OpIsNan"), "{what}\n{text}");
                    assert!(!f.interface.io.rounded_colors.contains(&0), "{what}");
                    // A `half` output to a half-float channel is a half already.
                    let held =
                        !float && matches!(pf, PixelFormat::RGBA16Float | PixelFormat::R16Float);
                    let (notes, _) = crate::pipeline::compile::api::stage_notes(&f, &l);
                    assert_eq!(
                        notes.contains(&PrecisionNote::DeviceColorConversion),
                        !held,
                        "{what}: {notes:?}"
                    );
                    let blend = l.graphics.as_ref().expect("graphics").color_attachments[0]
                        .as_ref()
                        .expect("attachment")
                        .blend
                        .is_some();
                    assert!(!blend, "{what}");
                }
            }
        }
    }
}

/// A render pipeline's graphics state states what its vertex function writes, read from the
/// compiled AIR: `ob3_index_buffer`, which stores to a device buffer, writes memory and no point
/// size; `rt6_point`, which writes `[[point_size]]`, writes a point size and no memory; `rt6_full`
/// writes neither, its module's default point size of 1 included. The two that return a position
/// link with and without a fragment function (`rt6_white`); `ob3_index_buffer`, which returns
/// nothing, links alone, as a rasterization-disabled draw takes it. On a desktop and a MoltenVK
/// profile.
#[test]
fn the_graphics_state_states_what_the_vertex_function_writes() {
    let (Some(ob3), Some(rt6)) = (
        assemble("ob3_index_buffer.ll"),
        assemble("rt6_render_state.ll"),
    ) else {
        return;
    };
    for stem in ["lavapipe", "moltenvk-m3"] {
        let p = prof(stem);
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let white = compile_with(&rt6, "rt6_white", &p, &fragment_inputs(&r, &p))
            .unwrap_or_else(|e| panic!("{stem} rt6_white: {e}"));
        for (bc, entry, positioned, memory, point_size) in [
            (&ob3, "ob3_index_buffer", false, true, false),
            (&rt6, "rt6_point", true, false, true),
            (&rt6, "rt6_full", true, false, false),
        ] {
            let what = format!("{stem} {entry}");
            let v = compile(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let mut shapes = vec![vec![&*v]];
            if positioned {
                shapes.push(vec![&*v, &*white]);
            }
            // Metal makes a pipeline of a vertex function that writes no position only with
            // rasterization disabled (`DescriptorError::RasterizedVoidVertex`).
            let mut r = r.clone();
            r.rasterization_enabled = positioned;
            for stages in shapes {
                let graphics = link(&stages, &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what}: link: {e}"))
                    .graphics
                    .expect("graphics");
                let shape = format!("{what} ({} stages)", stages.len());
                assert_eq!(graphics.vertex_writes_memory, memory, "{shape}");
                assert_eq!(graphics.writes_point_size, point_size, "{shape}");
            }
        }
    }
}

/// End-to-end AIR -> SPIR-V link and standalone artifact round-trip for `halfN -> floatN`
/// (`1..=4` lanes) and `bfloat2 -> bfloat2`: every float varying stays 32-bit without
/// `StorageInputOutput16`, while `float2 -> half2` and `bfloat2 -> float2` stay refused.
#[test]
fn half_to_float_varyings_compile_link_and_validate_end_to_end() {
    use crate::budget::Budget;
    use crate::device::{requirements::VkFeature, Device};
    use crate::error::{Cause, RefusalBasis, Unsupported, VaryingCause};
    use crate::library::{CompiledFunction, Library};
    use crate::pipeline::descriptor::{FunctionDescriptor, RenderPipelineDescriptor, StageSource};
    use crate::pipeline::testing::{description, llvm_assemble_text};
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::{Decoration, Op, StorageClass};

    #[derive(Clone, Copy, Debug)]
    enum S {
        Half,
        BFloat,
        Float,
    }
    let names = |s: S, n: u32| {
        let (ll, m, c0) = match s {
            S::Half => ("half", "half", "0xH3400"),
            S::BFloat => ("bfloat", "bfloat", "0xR3E80"),
            S::Float => ("float", "float", "2.500000e-01"),
        };
        let ty = if n == 1 {
            ll.to_owned()
        } else {
            format!("<{n} x {ll}>")
        };
        let msl = if n == 1 {
            m.to_owned()
        } else {
            format!("{m}{n}")
        };
        (ll, ty, msl, c0)
    };
    let vertex_ir = |s: S, n: u32, uniform: bool| -> String {
        let (ll, ty, msl, c0) = names(s, n);
        let out = format!("<{{ <4 x float>, {ty} }}>");
        let (params, pmd, body, val) = if uniform {
            let v = if n == 1 {
                c0.to_owned()
            } else {
                format!("<{}>", vec![format!("{ll} {c0}"); n as usize].join(", "))
            };
            ("", "!5 = !{}\n", String::new(), v)
        } else {
            let mut b = String::from(match s {
                S::Float => "  %f = uitofp i32 %id to float\n  %e = fadd float %f, 2.500000e-01\n",
                S::Half => "  %f = uitofp i32 %id to float\n  %h = fptrunc float %f to half\n  %e = fadd half %h, 0xH3400\n",
                S::BFloat => "  %f = uitofp i32 %id to float\n  %bf = fptrunc float %f to bfloat\n  %e = fadd bfloat %bf, 0xR3E80\n",
            });
            let mut v = "%e".to_owned();
            if n > 1 {
                v = "zeroinitializer".to_owned();
                for i in 0..n {
                    b.push_str(&format!(
                        "  %v{i} = insertelement {ty} {v}, {ll} %e, i32 {i}\n"
                    ));
                    v = format!("%v{i}");
                }
            }
            ("i32 %id", "!5 = !{!6}\n!6 = !{i32 0, !\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"id\"}\n", b, v)
        };
        format!(
            "target triple = \"air64-apple-macosx14.0.0\"\ndefine {out} @vs({params}) {{\n{body}\
  %p = insertvalue {out} undef, <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, 0\n\
  %o = insertvalue {out} %p, {ty} {val}, 1\n  ret {out} %o\n}}\n\
!air.vertex = !{{!0}}\n!0 = !{{ptr @vs, !1, !5}}\n!1 = !{{!2, !3}}\n\
!2 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}\n\
!3 = !{{!\"air.vertex_output\", !\"user(slot8)\", !\"air.arg_type_name\", !\"{msl}\", !\"air.arg_name\", !\"v\"}}\n{pmd}"
        )
    };
    let fragment_ir = |s: S, n: u32, interp: &str| -> String {
        let (_, ty, msl, _) = names(s, n);
        let (ext, l) = if n == 1 {
            (String::new(), "%v")
        } else {
            (format!("  %l = extractelement {ty} %v, i32 0\n"), "%l")
        };
        let cvt = match s {
            S::Float => format!("fadd float {l}, 0.0"),
            S::Half => format!("fpext half {l} to float"),
            S::BFloat => format!("fpext bfloat {l} to float"),
        };
        format!(
            "target triple = \"air64-apple-macosx14.0.0\"\ndefine <4 x float> @fs({ty} %v) {{\n{ext}  %x = {cvt}\n\
  %c = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0\n  ret <4 x float> %c\n}}\n\
!air.fragment = !{{!0}}\n!0 = !{{ptr @fs, !1, !3}}\n!1 = !{{!2}}\n\
!2 = !{{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"color\"}}\n\
!3 = !{{!4}}\n!4 = !{{i32 0, !\"air.fragment_input\", !\"user(slot8)\", {interp}, !\"air.arg_type_name\", !\"{msl}\", !\"air.arg_name\", !\"v\"}}\n"
        )
    };
    let asm = |text: &str| match llvm_assemble_text(text) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected:\n{text}\n{why}"),
    };
    let var_shape = |words: &[u32], sc: StorageClass| -> (u32, u32) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let m = parse_bytes(&bytes).expect("parse");
        let def = |id| {
            m.instructions
                .iter()
                .find(|i| i.result_id == Some(id))
                .expect("def")
        };
        let mut found = None;
        for i in &m.instructions {
            let (Op::Decorate, [Operand::IdRef(id), Operand::Word(d), Operand::Word(0)]) =
                (i.opcode, i.operands.as_slice())
            else {
                continue;
            };
            if *d != Decoration::Location as u32 {
                continue;
            }
            let v = def(*id);
            if v.opcode != Op::Variable || v.operands[0] != Operand::Word(sc as u32) {
                continue;
            }
            let [_, Operand::IdRef(pt)] = def(v.result_type.unwrap()).operands.as_slice() else {
                panic!("ptr")
            };
            let pt = def(*pt);
            let shape = match (pt.opcode, pt.operands.as_slice()) {
                (Op::TypeFloat, [Operand::Word(w)]) => (*w, 1),
                (Op::TypeVector, [Operand::IdRef(e), Operand::Word(n)]) => {
                    let e = def(*e);
                    assert_eq!(e.opcode, Op::TypeFloat);
                    let [Operand::Word(w)] = e.operands.as_slice() else {
                        panic!("width")
                    };
                    (*w, *n)
                }
                _ => panic!("expected float"),
            };
            assert!(found.replace(shape).is_none());
        }
        found.expect("varying at Location 0")
    };

    const PERSP: &str = "!\"air.center\", !\"air.perspective\"";
    const NOPERSP: &str = "!\"air.center\", !\"air.no_perspective\"";
    const FLAT: &str = "!\"air.flat\"";
    let budget = Budget::standard();
    let sfn = |bc: &[u8], name: &str| {
        let lib = Library::from_air(bc).expect("lib");
        FunctionDescriptor::new(lib.function(name).expect("fn"))
    };
    let pipe = |vs, fs| {
        let mut d = RenderPipelineDescriptor::new(vs);
        d.fragment = Some(fs);
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d
    };

    // Assemble each AIR pair once and compile across all three profiles.
    let mut assembled = Vec::new();
    for (vs_s, fs_s, n, interp, uniform) in [
        (S::Half, S::Float, 1, PERSP, false),
        (S::Half, S::Float, 2, NOPERSP, false),
        (S::Half, S::Float, 2, PERSP, true),
        (S::Half, S::Float, 3, PERSP, false),
        (S::Half, S::Float, 4, FLAT, false),
        (S::BFloat, S::BFloat, 2, PERSP, false),
    ] {
        let Some(vs_bc) = asm(&vertex_ir(vs_s, n, uniform)) else {
            return;
        };
        let Some(fs_bc) = asm(&fragment_ir(fs_s, n, interp)) else {
            return;
        };
        assembled.push((vs_s, fs_s, n, vs_bc, fs_bc));
    }

    for stem in ["lavapipe", "moltenvk-m3", "runtime-floor"] {
        let dev = Device::from_queries(description(stem).expect("profile")).expect("device");
        for (vs_s, fs_s, n, vs_bc, fs_bc) in &assembled {
            let d = pipe(
                StageSource::Function(sfn(vs_bc, "vs")),
                StageSource::Function(sfn(fs_bc, "fs")),
            );
            let c = dev
                .compile_render_pipeline(&d, &budget)
                .unwrap_or_else(|e| panic!("{stem} {vs_s:?}{n}->{fs_s:?}{n}: {e}"));
            assert!(!c
                .requirements
                .features
                .contains(&VkFeature::StorageInputOutput16));
            for m in &c.stages {
                check_words_valid(&m.spirv, &c.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{stem} {:?}: {e}", m.stage));
            }
            let spv = |st| &c.stages.iter().find(|m| m.stage == st).unwrap().spirv;
            assert_eq!(
                var_shape(spv(vk::ShaderStage::VERTEX), StorageClass::Output),
                (32, *n)
            );
            assert_eq!(
                var_shape(spv(vk::ShaderStage::FRAGMENT), StorageClass::Input),
                (32, *n)
            );
            assert_eq!(
                dev.render_pipeline_key(&d, &budget).unwrap().pipeline,
                c.key
            );
        }
    }

    // Standalone compiled stages round-tripped through artifact bytes preserve `IoType::bfloat`.
    let want_bw = |u: Unsupported| -> Error {
        Unsupported {
            cause: Some(Cause::UnmatchedVarying(VaryingCause::BitWidth)),
            ..u
        }
        .into()
    };
    let want_bfloat = want_bw(Unsupported::not_implemented(Feature::UnmatchedVarying));
    let want_narrow = want_bw(Unsupported::not_representable(Feature::UnmatchedVarying));
    let dev = Device::from_queries(description("lavapipe").expect("profile")).expect("device");
    let p = dev.profile();
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let rt = |ir: String, name: &str, inp: &LoweringInputs| -> Option<CompiledFunction> {
        let bc = asm(&ir)?;
        let f = dev
            .compile_function(&sfn(&bc, name), inp, &budget)
            .expect(name);
        Some(CompiledFunction::from_bytes(&f.to_bytes(), &dev).expect("round-trip"))
    };
    let Some(vs_h2) = rt(vertex_ir(S::Half, 2, false), "vs", &LoweringInputs::new()) else {
        return;
    };
    let Some(vs_bf2) = rt(vertex_ir(S::BFloat, 2, false), "vs", &LoweringInputs::new()) else {
        return;
    };
    let Some(vs_f2) = rt(vertex_ir(S::Float, 2, false), "vs", &LoweringInputs::new()) else {
        return;
    };
    let Some(fs_f2) = rt(
        fragment_ir(S::Float, 2, PERSP),
        "fs",
        &fragment_inputs(&r, p),
    ) else {
        return;
    };
    let Some(fs_h2) = rt(
        fragment_ir(S::Half, 2, PERSP),
        "fs",
        &fragment_inputs(&r, p),
    ) else {
        return;
    };
    let c = dev
        .compile_render_pipeline(
            &pipe(
                StageSource::Compiled(vs_h2),
                StageSource::Compiled(fs_f2.clone()),
            ),
            &budget,
        )
        .expect("standalone half2->float2");
    for m in &c.stages {
        check_words_valid(&m.spirv, &c.requirements, p)
            .unwrap_or_else(|e| panic!("standalone {:?}: {e}", m.stage));
    }
    let bf_err = dev
        .compile_render_pipeline(
            &pipe(StageSource::Compiled(vs_bf2), StageSource::Compiled(fs_f2)),
            &budget,
        )
        .expect_err("bfloat2->float2 refused");
    assert_eq!(bf_err.basis(), Some(RefusalBasis::Ours));
    assert_eq!(bf_err, want_bfloat);
    let narrow_err = dev
        .compile_render_pipeline(
            &pipe(StageSource::Compiled(vs_f2), StageSource::Compiled(fs_h2)),
            &budget,
        )
        .expect_err("float2->half2 refused");
    assert_eq!(narrow_err.basis(), Some(RefusalBasis::MetalMeasured));
    assert_eq!(narrow_err, want_narrow);
}
