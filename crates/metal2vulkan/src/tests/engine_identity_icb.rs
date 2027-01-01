//! Indirect command buffers under the identity domains: GPU-encoded plain and indexed triangle
//! draws, and plain and indexed patch draws.
//!
//! - The owned fixture `engine/icb_merged_indexed.ll`'s kernels, which bind three vertex buffers
//!   and a fragment buffer of each command and draw indexed triangles of 16-bit and of 32-bit
//!   indices, and `engine/icb_indexed_extras.ll`'s `icb_extras_reset`, which resets render
//!   commands, compile and
//!   validate on every profile with device addresses.
//! - A kernel's plain triangle draws (`engine/icb_merged_draws.ll`'s `icb_merged_triangles`)
//!   compile and validate on the same profiles, as do its plain draws of points and of lines
//!   (`icb_merged_points`, `icb_merged_lines`), and an indexed draw of a strip, or of a type the
//!   kernel reads.
//! - A plain draw writes 1 at the word of the primitive type it names, a constant or a value the
//!   kernel reads, and 0 at every other's, and a vertex buffer's attribute stride where the
//!   buffer's commands hold strides alone: run on the CPU interpreter.
//! - The vertex function of a state made with `supportIndirectCommandBuffers` pushes the execution
//!   range's address and its command (`PushField::IndirectRange`, `PushField::IndirectSequence`,
//!   `PushField::IndirectBase`)
//!   in its window; the same state made without it pushes neither. Both validate.
//! - That vertex function reads an attribute at the stride its command gives, a word of its window,
//!   and holds no division: the read's reach is tested by the product.
//! - The functions of such a state compiled to read their command's record
//!   (`VariantKey::indirect_records`) push the records' address and layout
//!   (`PushField::IndirectRecords`, `PushField::IndirectLayout`) and the first command, and no
//!   sequence; the vertex function hands the command to the fragment function, whose own record's
//!   buffers it reads. An indexed triangle state's and an indexed patch state's stages validate on
//!   the profiles with `shaderDrawParameters`; a device without it is refused.
//! - A kernel's operation on a command buffer whose word is 0, the `gpuResourceID` of a nil
//!   command buffer (one the runtime refused to make), reads and writes nothing: run on the CPU
//!   interpreter, `icb_extras_reset` over a word of 0 reads no byte at address 0 and leaves the
//!   records as they were, and over the records' address resets the command.
//! - A kernel a command of a buffer of dispatches runs (`LoweringInputs::indirect_records`,
//!   `IndirectDispatchLayout`) is pushed its record's address and layout and no region: run on the
//!   CPU interpreter, it writes through the buffer its record binds, in the threadgroups its
//!   record's region states, what the same kernel writes with its buffer and its region pushed;
//!   of a buffer that inherits the encoder's buffers, through the pushed one.

use crate::budget::Budget;
use crate::cache::VariantKey;
use crate::device::{Device, VkFeature};
use crate::error::{Error, Feature};
use crate::library::Library;
use crate::lower::select::Plan;
use crate::metal::{
    PixelFormat, PrimitiveType, TessellationControlPointIndexType, VertexFormat, VertexStepFunction,
};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
    TessellationDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, description, engine_dir, engine_fixture, link_and_validate, llvm_assemble_text,
    profile, typed_module, typed_module_with,
};
use crate::pipeline::{
    nonuniform_region_bytes, threadgroup_constants, IndirectDispatchLayout,
    IndirectDrawLayout as Records, LoweringInputs, SpecKey,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::check_words_valid;

use super::engine_partial_threadgroups::neighbour;
use super::engine_word_phases::{bounds_word, slot_word};

/// Profiles with `bufferDeviceAddress` and `shaderInt64`.
const PROFILES: [&str; 2] = ["lavapipe", "moltenvk-m3"];

/// Kernels that bind each command's buffers, draw indexed triangles of either index size, reset
/// commands or copy them, and a vertex function that copies them, compile and validate under the
/// identity domains on every profile; so do functions that read a command buffer's size, and kernels
/// that choose the command buffer as they run (its word is then a device pointer's bytes).
#[test]
fn kernels_encode_indexed_triangle_draws_and_resets_under_the_identity_domains() {
    let kernels = [
        ("icb_merged_indexed", "icb_indexed_16"),
        ("icb_merged_indexed", "icb_indexed_32"),
        ("icb_indexed_extras", "icb_extras_reset"),
        ("icb_command_copies", "icb_copies_render"),
        ("icb_command_copies", "icb_copies_render_vertex"),
        ("icb_command_buffer_size", "icb_sized_copies"),
        ("icb_command_buffer_size", "icb_sized_copies_constant"),
        ("icb_command_buffer_size", "icb_sized_copies_vertex"),
        ("icb_command_buffer_size", "icb_sizes"),
        ("icb_chosen_commands", "icc_chosen"),
        ("icb_chosen_commands", "icc_indexed"),
        ("icb_chosen_commands", "icc_kept"),
        ("icb_chosen_commands", "icc_swapped"),
        ("icb_chosen_commands", "icc_sized"),
    ];
    for (fixture, entry) in kernels {
        let bc = engine_fixture(fixture);
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain triangle draws into an indirect command buffer, with each command's three
/// vertex buffers, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_plain_triangle_draws_into_commands_compile_under_the_identity_domains() {
    let bc = engine_fixture("icb_merged_draws");
    for stem in PROFILES {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let entry = "icb_merged_triangles";
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    }
}

/// A kernel's patch draws into an indirect command buffer, with each command's three vertex
/// buffers and its factors' address, and its indexed patch draws, with their control-point
/// indices' address too, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_patch_draws_into_commands_compile_under_the_identity_domains() {
    for entry in ["icb_merged_patches", "icb_merged_ipatches"] {
        let bc = engine_fixture(entry);
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain draws of points and of lines compile, validate and state their type, as does an
/// indexed draw of a strip, or of a type the kernel reads, which the consumer draws once it read
/// where the indices lie.
#[test]
fn a_kernels_draws_of_other_types_compile_and_state_their_type() {
    let draws = engine_fixture("icb_merged_draws");
    let indexed = engine_text("icb_merged_indexed");
    for stem in PROFILES {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        for (entry, of) in [
            ("icb_merged_points", PrimitiveType::Point),
            ("icb_merged_lines", PrimitiveType::Line),
        ] {
            let (plan, _) = typed_module(&draws, entry, &p)
                .unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            let stated = RuntimeFact::EncodedDraw {
                primitive_type: Some(of),
                indexed: false,
            };
            assert!(plan.facts.contains(&stated), "{stem}: {entry}");
            let a = compile(&draws, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
        for entry in ["icb_indexed_16", "icb_indexed_32"] {
            for (of, primitive_type) in [
                ("1", Some(PrimitiveType::Line)),
                ("4", Some(PrimitiveType::TriangleStrip)),
                ("%7", None),
            ] {
                let what = format!("{stem}: {entry}: type {of}");
                let text = indexed.replace(
                    "i32 %7, i32 3, i32 %21",
                    &format!("i32 %7, i32 {of}, i32 %21"),
                );
                assert_ne!(text, indexed);
                let bc = llvm_assemble_text(&text);
                let (plan, _) =
                    typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let stated = RuntimeFact::EncodedDraw {
                    primitive_type,
                    indexed: true,
                };
                assert!(plan.facts.contains(&stated), "{what}");
                let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            }
        }
    }
}

/// The text of fixture `stem`.
fn engine_text(stem: &str) -> String {
    let path = engine_dir().join(format!("{stem}.ll"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The word a plain draw's record holds of each primitive type, and the attribute stride of a
/// vertex buffer bound with one: `icb_merged_triangles`, its draw's type a constant each time and
/// one it reads, its last buffer bound with a stride of 24, encodes command 0 of a buffer that
/// holds strides and of one that does not, whose words past its own are as they were.
#[test]
fn a_kernels_plain_draw_writes_its_type_s_word_and_its_buffer_s_stride() {
    let text = engine_text("icb_merged_draws");
    let entry = "icb_merged_triangles";
    let at = text
        .find(&format!("define void @{entry}"))
        .expect("the kernel");
    let (head, kernel) = text.split_at(at);
    let bound = "i64 -1, i32 2)";
    assert!(kernel.contains(bound), "the kernel's third vertex buffer");
    let kernel = kernel.replacen(bound, "i64 24, i32 2)", 1);
    // The vertices the draw counts, which the kernel reads, are its type too where it reads one.
    let named = |of: &str| {
        let kernel = kernel.replacen("i32 %5, i32 3,", &format!("i32 %5, i32 {of},"), 1);
        llvm_assemble_text(&format!("{head}{kernel}"))
    };
    for strides in [true, false] {
        let layout = (Records::new(3, 0).expect("a layout")).with_strides(strides);
        let mut records = layout.header(1, ZERO, NIL).to_vec();
        records.resize(layout.bytes(1) as usize, 0xee);
        for (what, of, count) in [
            ("points", "0", 3u32),
            ("lines", "1", 3),
            ("a line strip", "2", 3),
            ("triangles", "3", 3),
            ("a triangle strip", "4", 3),
            ("a type read", "%17", 4),
        ] {
            let bc = named(of);
            let of = of.parse::<u32>().unwrap_or(count);
            let words = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let slots: [Option<Vec<u8>>; 5] = [
                Some(RECORDS.to_le_bytes().to_vec()),
                Some(words(&[0, count, 1, 0])),
                Some(vec![0; 4]),
                Some(vec![0; 16]),
                Some(vec![0; 32]),
            ];
            for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
                let what = format!("{stem}: {what}, strides {strides}");
                let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
                let (plan, m) =
                    typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let resources = thread_resources(&plan, &slots, &records);
                let out = run(&m, &Config::default(), resources)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let read = |at: u64| {
                    let at = at as usize;
                    let word = &out.buffers[5][at..at + 4];
                    u32::from_le_bytes(word.try_into().expect("4 bytes"))
                };
                let word = |at: u32| read(layout.command(0) + u64::from(at));
                for &each in PrimitiveType::ALL {
                    let want = u32::from(each.as_raw() == of);
                    assert_eq!(read(layout.draws(1, 0, each)), want, "{what}: {each:?}");
                }
                assert_eq!(word(layout.plain_draw()), count, "{what}");
                if strides {
                    let held = [0, 1, 2].map(|slot| word(layout.vertex_stride(slot)));
                    assert_eq!(held, [0xeeee_eeee, 0xeeee_eeee, 24], "{what}");
                }
                let third = word(layout.vertex_slot(2)) as u64
                    | u64::from(word(layout.vertex_slot(2) + 4)) << 32;
                assert_eq!(third, slot_word(guest(4)), "{what}: the buffer bound");
            }
        }
    }
}

/// The words past an argument buffer whose first member is a command buffer, indexed by a signed
/// run-time index, which a negative index takes back into the command buffer's field: a vertex
/// function binds each command's buffers from the addresses there, and a kernel reads and writes
/// words there. The field holds the command buffer's word, so each access is a plain access and
/// both compile and validate.
#[test]
fn an_access_past_an_encoder_is_a_plain_access_of_its_command_buffers_word() {
    let bc = engine_fixture("icb_encoder_tail");
    for entry in ["tail_bind", "tail_count"] {
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// The vertex function of a state for indirect command buffers pushes the execution range's
/// address and its command; the same state without the flag pushes neither.
#[test]
fn a_state_for_indirect_command_buffers_pushes_its_execution_range() {
    let bc = engine_fixture("icb_merged_indexed");
    let library = Library::from_air(&bc).expect("the library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    for stem in PROFILES {
        let desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
        for flagged in [false, true] {
            let mut d = RenderPipelineDescriptor::new(function("icb_indexed_vertex"));
            d.fragment = Some(function("icb_indexed_fragment"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.support_indirect_command_buffers = flagged;
            let p = (device.compile_render_pipeline(&d, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
            let vertex = &p.interface.push[0];
            let pushed = |field| {
                (vertex.fields.iter())
                    .any(|f| f.field == field && matches!(f.loc, PushLoc::Push { .. }))
            };
            assert_eq!(
                (
                    pushed(PushField::IndirectRange),
                    pushed(PushField::IndirectSequence),
                    pushed(PushField::IndirectBase)
                ),
                (flagged, flagged, flagged),
                "{stem}: flagged {flagged}"
            );
            for stage in &p.stages {
                check_words_valid(&stage.spirv, &p.requirements, device.profile()).unwrap_or_else(
                    |e| panic!("{stem}: flagged {flagged}: {:?}: {e}", stage.stage),
                );
            }
        }
    }
}

/// The vertex function of a state for indirect command buffers reads its attribute, of each
/// component's size, at the stride its command gives, and holds no division: a one-byte format's
/// room of `2^32 - 1` over the stride is a test NVIDIA's compiler refuses the whole pipeline for.
#[test]
fn a_fetch_at_a_command_s_stride_holds_no_division() {
    use crate::spirv_binary::parse_bytes;
    use crate::spv::Op;
    let bc = engine_fixture("icb_render_stride_template");
    let library = Library::from_air(&bc).expect("the library");
    for stem in PROFILES {
        let desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
        for format in [
            VertexFormat::UInt,
            VertexFormat::UShort,
            VertexFormat::UChar,
        ] {
            let function = library
                .function("icb_render_stride_template")
                .expect("the function");
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.rasterization_enabled = false;
            d.support_indirect_command_buffers = true;
            let mut v = VertexDescriptor::new();
            (v.attributes).insert(0, VertexAttributeDescriptor::new(format, 0, 1));
            (v.layouts).insert(1, VertexBufferLayoutDescriptor::new(Some(8)));
            d.vertex_descriptor = Some(v);
            let p = (device.compile_render_pipeline(&d, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem}: {format:?}: {e:?}"));
            let strides = (p.interface.push[0].fields.iter())
                .filter(|f| f.field == PushField::VertexBufferStride(1))
                .count();
            assert_eq!(
                strides, 1,
                "{stem}: {format:?}: the stride is a word of the window"
            );
            let words = &p.stages[0].spirv;
            check_words_valid(words, &p.requirements, device.profile())
                .unwrap_or_else(|e| panic!("{stem}: {format:?}: {e}"));
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let m = parse_bytes(&bytes).expect("a module");
            let divisions = (m.instructions.iter())
                .filter(|i| i.opcode == Op::UDiv)
                .count();
            assert_eq!(divisions, 0, "{stem}: {format:?}");
        }
    }
}

/// The descriptor of the state of `engine/icb_merged_ipatches.ll`'s functions (`bc`), made for
/// indirect command buffers, its control-point indices 16 bits each.
fn indexed_patch_state(bc: &[u8]) -> RenderPipelineDescriptor {
    let library = Library::from_air(bc).expect("the library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("icb_merged_ipatch_vertex"));
    d.fragment = Some(function("icb_merged_ipatch_fragment"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    d.support_indirect_command_buffers = true;
    let mut v = VertexDescriptor::new();
    v.attributes.insert(
        0,
        VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 2),
    );
    let mut corners = VertexBufferLayoutDescriptor::new(Some(8));
    corners.step_function = VertexStepFunction::PerPatchControlPoint;
    v.layouts.insert(2, corners);
    d.vertex_descriptor = Some(v);
    d.tessellation = Some(TessellationDescriptor {
        control_point_index_type: TessellationControlPointIndexType::UInt16,
        ..TessellationDescriptor::default()
    });
    d
}

/// A patch state made for indirect command buffers pushes its command's factor scale past the
/// control stage's three addresses, below the vertex function's own fields, and says so in a note;
/// the same state made without pushes none. Both validate.
#[test]
fn a_patch_state_for_indirect_command_buffers_pushes_a_scale() {
    let mut d = indexed_patch_state(&engine_fixture("icb_merged_ipatches"));
    let desc = description("lavapipe").unwrap_or_else(|e| panic!("{e}"));
    let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
    for commands in [true, false] {
        d.support_indirect_command_buffers = commands;
        let p = (device.compile_render_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{commands}: {e:?}"));
        let fields = (p.interface.push.iter()).flat_map(|push| &push.fields);
        let places: Vec<(PushField, u32)> = fields
            .filter_map(|f| match f.loc {
                PushLoc::Push { offset } => Some((f.field, offset)),
                _ => None,
            })
            .collect();
        let at = |field| places.iter().find(|(f, _)| *f == field).map(|&(_, at)| at);
        let scale = at(PushField::TessellationFactorScale);
        assert_eq!(scale, commands.then_some(24), "{commands}: the scale");
        let first = (places.iter())
            .filter(|(f, _)| {
                !matches!(
                    f,
                    PushField::TessellationFactorAddress
                        | PushField::ControlPointIndexAddress
                        | PushField::PatchIndexAddress
                        | PushField::TessellationFactorScale
                )
            })
            .map(|&(_, at)| at)
            .min();
        let want = if commands { 32 } else { 24 };
        assert_eq!(first, Some(want), "{commands}: the functions' own fields");
        let noted = (p.stages.iter())
            .any(|s| (s.precision_notes).contains(&PrecisionNote::TessellationFactorScale));
        assert_eq!(noted, commands, "{commands}: the scale's note");
        for stage in &p.stages {
            check_words_valid(&stage.spirv, &p.requirements, device.profile())
                .unwrap_or_else(|e| panic!("{commands}: {:?}: {e}", stage.stage));
        }
    }
}

/// The states of [`a_state_for_indirect_command_buffers_pushes_its_execution_range`]'s functions
/// and of an indexed patch draw's (`engine/icb_merged_ipatches.ll`), their functions reading their
/// command's record: every stage validates, the vertex function pushes the records' address, their
/// layout, the first command and the execution range and no sequence, and the fragment function
/// pushes the records' address and layout of the one it reads its own buffer from. A device without
/// `shaderDrawParameters`, whose vertex function cannot tell a multi-draw's draws apart, refuses
/// the triangles' variant.
#[test]
fn a_state_whose_functions_read_their_commands_record_validates() {
    let (indexed, patches) = (
        engine_fixture("icb_merged_indexed"),
        engine_fixture("icb_merged_ipatches"),
    );
    let mut key = VariantKey::new();
    key.indirect_records = true;
    let state = |bc: &[u8], (vertex, fragment): (&str, &str)| {
        let library = Library::from_air(bc).expect("the library");
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(vertex));
        d.fragment = Some(function(fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.support_indirect_command_buffers = true;
        d
    };
    let triangles = state(&indexed, ("icb_indexed_vertex", "icb_indexed_fragment"));
    let patch = indexed_patch_state(&patches);
    for stem in ["lavapipe", "intel-irisxe-rplp-anv"] {
        let desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
        for (what, d) in [("triangles", &triangles), ("patches", &patch)] {
            let p = (device.compile_render_variant(d, &key, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem}: {what}: {e:?}"));
            let pushed = |stage: Stage, field| {
                (p.interface.push.iter())
                    .filter(|push| push.stage == stage)
                    .flat_map(|push| &push.fields)
                    .any(|f| f.field == field && matches!(f.loc, PushLoc::Push { .. }))
            };
            // The patches' fragment function reads no buffer, and so no record.
            let shades = what == "triangles";
            for (stage, field, want) in [
                (Stage::Vertex, PushField::IndirectRecords, true),
                (Stage::Vertex, PushField::IndirectLayout, true),
                (Stage::Vertex, PushField::IndirectBase, true),
                (Stage::Vertex, PushField::IndirectRange, true),
                (Stage::Vertex, PushField::IndirectSequence, false),
                (Stage::Fragment, PushField::IndirectRecords, shades),
                (Stage::Fragment, PushField::IndirectLayout, shades),
                (Stage::Fragment, PushField::IndirectBase, false),
            ] {
                assert_eq!(
                    pushed(stage, field),
                    want,
                    "{stem}: {what}: {stage:?} {field:?}"
                );
            }
            // A triangle's vertex function finds its command's vertex and instance from the draw's
            // first instance, an indexed command's vertex offset.
            const DECORATE: u32 = 4 << 16 | crate::spv::Op::Decorate as u32;
            const BUILTIN: u32 = crate::spv::Decoration::BuiltIn as u32;
            const BASE: u32 = crate::spv::BuiltIn::BaseInstance as u32;
            let base = p.stages.iter().any(|stage| {
                (stage.spirv.windows(4)).any(|w| w[0] == DECORATE && w[2..] == [BUILTIN, BASE])
            });
            assert!(base || what == "patches", "{stem}: no base instance");
            for stage in &p.stages {
                check_words_valid(&stage.spirv, &p.requirements, device.profile())
                    .unwrap_or_else(|e| panic!("{stem}: {what}: {:?}: {e}", stage.stage));
            }
        }
    }
    let mut desc = description("lavapipe").unwrap_or_else(|e| panic!("{e}"));
    desc.features.remove(&VkFeature::ShaderDrawParameters);
    let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
    match device.compile_render_variant(&triangles, &key, &Budget::standard()) {
        Err(Error::Unsupported(u)) => assert_eq!(
            u.feature,
            Feature::GpuEncodedIndirectCommands,
            "without draw parameters: {u:?}"
        ),
        other => panic!("without draw parameters: {:?}", other.err()),
    }
}

/// The Metal address of the interpreter runs' `[[buffer(i)]]`.
pub(super) fn guest(i: usize) -> u64 {
    0x1_0000_0000 + i as u64 * 0x1_0000
}

/// The address of the records the interpreter runs' command buffer word may name.
pub(super) const RECORDS: u64 = 0x2_0000_0000;

/// The address of the zero range the interpreter runs push (`PushField::ZeroAddress`).
const ZERO: u64 = 0x7_0000_0000;

/// The resources of `icb_extras_reset`'s `plan` for one thread: `[[buffer(0)]]` the encoder,
/// whose command buffer word is `word`, `[[buffer(1)]]` the parameters (command 0), then the
/// records at [`RECORDS`] and the zero range.
fn reset_resources(plan: &Plan, word: u64, records: &[u8]) -> Resources {
    let slots = [Some(word.to_le_bytes().to_vec()), Some(vec![0u8; 16])];
    thread_resources(plan, &slots, records)
}

/// The resources of a kernel's `plan` for one thread: `[[buffer(i)]]` the bytes of `slots[i]` at
/// [`guest`]`(i)`, or nil (address 0, no bytes) where it is `None`, then the records at
/// [`RECORDS`] and the zero range.
pub(super) fn thread_resources(
    plan: &Plan,
    slots: &[Option<Vec<u8>>],
    records: &[u8],
) -> Resources {
    let address = |i: usize| slots[i].as_ref().map_or(0, |_| guest(i));
    let len = |i: usize| slots[i].as_ref().map_or(0, Vec::len);
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{:?} spilled to the ArgumentTable", f.field);
        };
        let at = offset as usize;
        let bytes = match f.field {
            PushField::SlotBindOffset(_) | PushField::TailWord => vec![0; f.size as usize],
            // One thread: the first threadgroup, a threadgroup of 1, a grid of 1.
            PushField::DispatchRegion => [0u32, 0, 0, 0, 1, 1, 1, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
            PushField::SlotGuestBase(s) => {
                slot_word(address(s.index as usize)).to_le_bytes().to_vec()
            }
            PushField::SlotBounds(s) => bounds_word(len(s.index as usize), 0).to_vec(),
            PushField::ZeroAddress => ZERO.to_le_bytes().to_vec(),
            other => panic!("unexpected push field {other:?}"),
        };
        push[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    let slot = |index| ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index,
    };
    let mut buffers: Vec<Buffer> = (slots.iter().enumerate())
        .filter_map(|(i, b)| {
            Some(Buffer {
                slot: Some(slot(i as u32)),
                address: Some(guest(i)),
                bytes: b.clone()?,
            })
        })
        .collect();
    buffers.push(Buffer {
        slot: None,
        address: Some(RECORDS),
        bytes: records.to_vec(),
    });
    buffers.push(Buffer {
        slot: None,
        address: Some(ZERO),
        bytes: vec![0; 16],
    });
    Resources {
        buffers,
        push,
        spec: crate::pipeline::threadgroup_constants([1, 1, 1])
            .into_iter()
            .collect(),
    }
}

/// A reset of a command buffer whose word is 0, a nil command buffer's `gpuResourceID`, reads no
/// byte of its header at address 0 (the interpreter traps on an address no buffer holds) and
/// writes nothing; the same reset over the records' address resets command 0, so the operation
/// ran.
#[test]
fn an_operation_on_a_command_buffer_word_of_0_reads_and_writes_nothing() {
    let bc = engine_fixture("icb_indexed_extras");
    let entry = "icb_extras_reset";
    // Two commands of no slots past the header; their bytes 0xAA.
    let layout = Records::new(0, 0).expect("a layout");
    let mut records = vec![0xAAu8; layout.bytes(2) as usize];
    let header = [(Records::CAPACITY_AT, 2u32), (Records::VERTEX_SLOTS_AT, 0)]
        .into_iter()
        .chain([
            (Records::FRAGMENT_SLOTS_AT, 0),
            (Records::STRIDE_AT, layout.stride()),
        ]);
    for (at, v) in header {
        records[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let at = Records::RESET_INDEX_AT as usize;
    records[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let records_after = |word| {
            let out = run(
                &m,
                &Config::default(),
                reset_resources(&plan, word, &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: a command buffer word of {word:#x}: {e}"));
            out.buffers[2].clone()
        };
        assert_eq!(records_after(0), records, "{stem}: a word of 0 wrote");
        assert_ne!(
            records_after(RECORDS),
            records,
            "{stem}: the reset wrote nothing"
        );
    }
}

/// The address of the nil buffer a command buffer's header names, which the interpreter runs
/// place apart from every buffer.
pub(super) const NIL: u64 = 0x3_0000_0000;

/// A kernel's indexed patch draw that names nil buffers (an address of 0: a vertex buffer, the
/// control-point indices and the factors) writes the address of the nil buffer the header names
/// in their place, so that no execution reads at address 0; a buffer that is not nil keeps its
/// address, and the patch indices' nil stays 0, Metal's "none". Run on the CPU interpreter:
/// `icb_merged_ipatches` encodes command 0 with `frame`, `points` and `factors` nil.
#[test]
fn a_kernels_command_that_names_a_nil_buffer_writes_the_nil_buffers_address() {
    let bc = engine_fixture("icb_merged_ipatches");
    let entry = "icb_merged_ipatches";
    let layout = Records::new(3, 0).expect("a layout");
    let mut records = vec![0u8; layout.bytes(1) as usize];
    let header = [(Records::CAPACITY_AT, 1u32), (Records::VERTEX_SLOTS_AT, 3)]
        .into_iter()
        .chain([
            (Records::FRAGMENT_SLOTS_AT, 0),
            (Records::STRIDE_AT, layout.stride()),
        ]);
    for (at, v) in header {
        records[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let at = Records::RESET_INDEX_AT as usize;
    records[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
    let at = Records::NIL_AT as usize;
    records[at..at + 8].copy_from_slice(&NIL.to_le_bytes());
    // The encoder, one draw (start 0, a patch, an instance, base 0), a mark, the frame (nil), the
    // corners, the control-point indices (nil) and the factors (nil).
    let draw: Vec<u8> = [0u32, 1, 1, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slots = [
        Some(RECORDS.to_le_bytes().to_vec()),
        Some(draw),
        Some(vec![0u8; 4]),
        None,
        Some(vec![0u8; 32]),
        None,
        None,
    ];
    let command = layout.command(0) as usize;
    let word = |bytes: &[u8], at: u32| {
        let at = command + at as usize;
        u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
    };
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let out = run(
            &m,
            &Config::default(),
            thread_resources(&plan, &slots, &records),
        )
        .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let after = &out.buffers[4];
        let written = [
            word(after, layout.vertex_slot(1)),
            word(after, layout.vertex_slot(2)),
            word(after, layout.factors()),
            word(after, layout.patch_indices()),
            word(after, layout.control_point_indices()),
        ];
        let want = [slot_word(NIL), slot_word(guest(4)), NIL, 0, NIL];
        assert_eq!(written, want, "{stem}: the nil buffers' addresses");
    }
}

/// A kernel's patch draw writes the factor scale its command draws with, run on the CPU
/// interpreter: `bind::tessellation_factor_scale` of the encoding's, and one instance; under a
/// scale that draws no patch, a scale of 1 and no instance, beside the control points of a patch
/// (`Records::patch_word`). A constant scale of 1 (`icb_merged_ipatches`) writes 1 over whatever
/// the command held.
#[test]
fn a_kernels_patch_draw_writes_its_factor_scale() {
    /// The control points of a patch of each kernel's draw.
    const SCALED_POINTS: u32 = 1;
    const MERGED_POINTS: u32 = 4;
    let layout = Records::new(0, 0).expect("a layout");
    let recorded = |layout: Records| {
        let mut records = vec![0xAAu8; layout.bytes(1) as usize];
        let header = layout.header(1, ZERO, NIL);
        records[..header.len()].copy_from_slice(&header);
        records
    };
    let word = |bytes: &[u8], at: u64| {
        let at = at as usize;
        u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
    };
    let scales = [
        1.0,
        0.5,
        2.0,
        1.0004,
        2.0009,
        1.0 + 1.0 / 2048.0,
        1.0 + 3.0 / 2048.0,
        1.0 / 32_768.0,
        1.0 / 1_073_741_824.0,
        1.0 / 33_554_432.0,
        65_504.0,
        65_520.0,
        f32::MAX,
        f32::INFINITY,
        0.0,
        -0.0,
        -1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(1),
    ];
    let bytes = |words: &[u32]| Some(words.iter().flat_map(|w| w.to_le_bytes()).collect());
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let written = |entry: &str, layout: Records, slots: &[Option<Vec<u8>>]| {
            let (plan, m) = typed_module(&engine_fixture(entry), entry, &p)
                .unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            let records = recorded(layout);
            let out = run(
                &m,
                &Config::default(),
                thread_resources(&plan, slots, &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            // The records follow the buffers that are not nil.
            let after = &out.buffers[slots.iter().flatten().count()];
            let at = |field: u32| word(after, layout.command(0) + u64::from(field));
            // The patches, the instances and the scale.
            [
                at(layout.draw()),
                at(layout.draw() + 4),
                at(layout.factor_scale()),
            ]
        };
        for scale in scales {
            let slots = [
                Some(RECORDS.to_le_bytes().to_vec()),
                Some(vec![0; 8]),
                bytes(&[scale.to_bits()]),
            ];
            let want = match crate::bind::tessellation_factor_scale(scale) {
                Some(scale) => [1, 1, Records::patch_word(scale, SCALED_POINTS)],
                None => [1, 0, Records::patch_word(1.0, SCALED_POINTS)],
            };
            let got = written("icb_render_patch_scale", layout, &slots);
            assert_eq!(got, want, "{stem}: {scale} ({:#x})", scale.to_bits());
        }
        // The encoder, one draw (start 0, a patch, an instance, base 0), a mark, the frame, the
        // corners, the control-point indices and the factors.
        let slots = [
            Some(RECORDS.to_le_bytes().to_vec()),
            bytes(&[0, 1, 1, 0]),
            Some(vec![0; 4]),
            Some(vec![0; 16]),
            Some(vec![0; 32]),
            Some(vec![0; 8]),
            Some(vec![0; 8]),
        ];
        let layout = Records::new(3, 0).expect("a layout");
        let got = written("icb_merged_ipatches", layout, &slots);
        let want = [1, 1, Records::patch_word(1.0, MERGED_POINTS)];
        assert_eq!(got, want, "{stem}: a constant scale of 1");
    }
}

/// A kernel that reads the buffers it names in a command at constant offsets past their first byte
/// alone writes each buffer's own address, whichever operand names it: a vertex and a fragment
/// buffer, an indexed draw's indices, and an indexed patch draw's patch indices, control-point
/// indices and factors. A pointer to the word before a buffer's address writes that word's
/// address. Run on the CPU interpreter: `engine/icb_encodes_read_buffers.ll`'s kernels encode
/// command 0.
#[test]
fn a_kernels_command_names_a_buffer_the_kernel_reads_past_its_first_byte() {
    let bc = engine_fixture("icb_encodes_read_buffers");
    let layout = Records::new(2, 1).expect("a layout");
    let mut records = vec![0u8; layout.bytes(1) as usize];
    let header = layout.header(1, ZERO, NIL);
    records[..header.len()].copy_from_slice(&header);
    let command = layout.command(0) as usize;
    let of_slots = [
        (layout.vertex_slot(0), slot_word(guest(1))),
        (layout.vertex_slot(1), slot_word(guest(2) - 4)),
        (layout.fragment_slot(0), slot_word(guest(3))),
    ];
    let of_indices = [(layout.index(), guest(1))];
    let of_patches = [
        (layout.patch_indices(), guest(1)),
        (layout.control_point_indices(), guest(2)),
        (layout.factors(), guest(3)),
    ];
    // Each kernel, the buffers it names (`[[buffer(1)]]` on), and where a command keeps them.
    let kernels: [(&str, usize, &[(u32, u64)]); 3] = [
        ("icb_reads_drawn_buffers", 3, &of_slots),
        ("icb_reads_drawn_indices", 1, &of_indices),
        ("icb_reads_drawn_patches", 3, &of_patches),
    ];
    let mut wrong = Vec::new();
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        for (entry, named, want) in kernels {
            let (plan, m) =
                typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            let slots: Vec<Option<Vec<u8>>> = [Some(RECORDS.to_le_bytes().to_vec())]
                .into_iter()
                .chain((0..named).map(|_| Some(vec![0u8; 96])))
                .collect();
            let out = run(
                &m,
                &Config::default(),
                thread_resources(&plan, &slots, &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            let after = &out.buffers[slots.len()];
            for &(at, want) in want {
                let at = command + at as usize;
                let wrote = u64::from_le_bytes(after[at..at + 8].try_into().expect("8 bytes"));
                if wrote != want {
                    wrong.push(format!(
                        "{stem}: {entry}: {wrote:#x} at {at}, not {want:#x}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A kernel's copy of a render command, run on the CPU interpreter: command 2 of three over
/// command 0 writes command 0's every byte as command 2's, those past the last command among them, and no
/// other byte; a copy from or to a
/// command past the capacity, or of a command buffer whose word is 0 on either side, writes
/// nothing (the interpreter traps on an address no buffer holds, address 0 among them).
#[test]
fn a_kernels_copy_of_a_command_writes_the_whole_command_alone() {
    let bc = engine_fixture("icb_command_copies");
    let entry = "icb_copies_render";
    let layout = Records::new(3, 1).expect("a layout");
    let mut records: Vec<u8> = (0..layout.bytes(3)).map(|i| (i % 251) as u8).collect();
    let header = layout.header(3, ZERO, NIL);
    records[..header.len()].copy_from_slice(&header);
    let command = |i: u32| {
        let at = layout.command(i) as usize;
        at..at + layout.stride() as usize
    };
    let mut copied = records.clone();
    copied.copy_within(command(2), command(0).start);
    let strips = |i: u32| layout.strips(3, i) as usize;
    copied.copy_within(strips(2)..strips(3), strips(0));
    assert_ne!(copied, records);
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        for (into, from, [to, of], after) in [
            (RECORDS, RECORDS, [0u32, 2], &copied),
            (RECORDS, RECORDS, [3, 2], &records),
            (RECORDS, RECORDS, [0, 3], &records),
            (0, RECORDS, [0, 2], &records),
            (RECORDS, 0, [0, 2], &records),
        ] {
            let ids = [into, from].iter().flat_map(|w| w.to_le_bytes()).collect();
            let copies = [to, of].iter().flat_map(|w| w.to_le_bytes()).collect();
            let out = run(
                &m,
                &Config::default(),
                thread_resources(&plan, &[Some(ids), Some(copies)], &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: {of} of {from:#x} over {to} of {into:#x}: {e}"));
            assert!(
                out.buffers[2] == *after,
                "{stem}: {of} of {from:#x} over {to} of {into:#x}"
            );
        }
    }
}

/// `command_buffer::size`, run on the CPU interpreter: the commands the buffer was made to hold,
/// and 0 for a command buffer whose word is 0, whose header is not read (the interpreter traps on
/// an address no buffer holds, address 0 among them).
#[test]
fn a_command_buffers_size_is_the_commands_it_holds() {
    let bc = engine_fixture("icb_command_buffer_size");
    let layout = Records::new(3, 1).expect("a layout");
    let mut records = vec![0xAAu8; layout.bytes(5) as usize];
    let header = layout.header(5, ZERO, NIL);
    records[..header.len()].copy_from_slice(&header);
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) =
            typed_module(&bc, "icb_sizes", &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        for (into, from, want) in [(RECORDS, 0, [5u32, 0]), (0, RECORDS, [0, 5])] {
            let ids = [into, from].iter().flat_map(|w| w.to_le_bytes()).collect();
            let slots = [Some(ids), Some(vec![0xAA; 8])];
            let out = run(
                &m,
                &Config::default(),
                thread_resources(&plan, &slots, &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: {into:#x} and {from:#x}: {e}"));
            let want: Vec<u8> = want.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(out.buffers[1], want, "{stem}: {into:#x} and {from:#x}");
            assert_eq!(out.buffers[2], records, "{stem}: a read of a size wrote");
        }
    }
}

/// What the partial-threadgroups variant of `neighbour` writes over a grid of 6 threads in
/// threadgroups of 4, whose last is partial, on profile `stem`: with its buffer and its region
/// pushed, or as a command's kernel, whose record binds its buffer (`own`) or leaves it the pushed
/// one. The buffer the other of the two names, and the region of the tiles, which the pushed layout
/// does not pick, are ones the kernel must not read.
fn neighbour_words(stem: &str, record: Option<bool>) -> Vec<u8> {
    let bc = llvm_assemble_text(&neighbour(false));
    let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
    let mut inputs = LoweringInputs::new();
    inputs.partial_threadgroups = true;
    inputs.indirect_records = record.is_some();
    let (plan, m) = typed_module_with(&bc, "neighbour", &p, &inputs)
        .unwrap_or_else(|e| panic!("{stem}: {record:?}: {e:?}"));
    let region = nonuniform_region_bytes([0; 3], [6, 1, 1], [4, 1, 1]).expect("a region");
    let layout = IndirectDispatchLayout::new(2).expect("a layout");
    let other = slot_word(0x5_0000_0000);
    let mut bytes = layout.reset_command(other);
    if record == Some(true) {
        let slot = layout.slot(0) as usize;
        bytes[slot..slot + 8].copy_from_slice(&slot_word(guest(0)).to_le_bytes());
    }
    bytes[layout.region(true) as usize..][..32].fill(0xff);
    bytes[layout.region(false) as usize..][..32].copy_from_slice(&region);
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{:?} spilled to the ArgumentTable", f.field);
        };
        let value = match f.field {
            PushField::SlotBindOffset(_) | PushField::TailWord => vec![0; f.size as usize],
            PushField::DispatchRegion if record.is_none() => region.to_vec(),
            PushField::SlotGuestBase(_) => match record {
                Some(true) => other.to_le_bytes().to_vec(),
                _ => slot_word(guest(0)).to_le_bytes().to_vec(),
            },
            PushField::SlotBounds(_) => bounds_word(24, 0).to_vec(),
            PushField::ZeroAddress => ZERO.to_le_bytes().to_vec(),
            PushField::IndirectRecords if record.is_some() => RECORDS.to_le_bytes().to_vec(),
            PushField::IndirectLayout if record.is_some() => layout
                .push_word(record == Some(false), false)
                .to_le_bytes()
                .to_vec(),
            other => panic!("{stem}: {record:?}: unexpected push field {other:?}"),
        };
        push[offset as usize..][..value.len()].copy_from_slice(&value);
    }
    let resources = Resources {
        buffers: vec![
            Buffer {
                slot: Some(ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Buffer,
                    index: 0,
                }),
                address: Some(guest(0)),
                bytes: vec![0xEE; 24],
            },
            Buffer {
                slot: None,
                address: Some(RECORDS),
                bytes,
            },
            Buffer {
                slot: None,
                address: Some(ZERO),
                bytes: vec![0; 16],
            },
        ],
        push,
        spec: (threadgroup_constants([4, 1, 1]).into_iter())
            .chain([(SpecKey::MultiRegion, 1)])
            .collect(),
    };
    let config = Config {
        workgroups: [2, 1, 1],
        ..Config::default()
    };
    let out = run(&m, &config, resources).unwrap_or_else(|e| panic!("{stem}: {record:?}: {e}"));
    out.buffers[0].clone()
}

/// A kernel compiled under `LoweringInputs::indirect_records` finds its buffer and its region in
/// its command's record, and writes what it writes with both pushed; a buffer the command does not
/// bind itself is the pushed one.
#[test]
fn a_commands_kernel_reads_its_buffers_and_its_region_from_its_record() {
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let want = neighbour_words(stem, None);
        // Thread 4, the first of a threadgroup of two, reads its neighbour's word.
        assert_eq!(want[16..20], (2u32 << 24 | 4 << 12).to_le_bytes(), "{stem}");
        for own in [true, false] {
            assert_eq!(neighbour_words(stem, Some(own)), want, "{stem}: own {own}");
        }
    }
}
