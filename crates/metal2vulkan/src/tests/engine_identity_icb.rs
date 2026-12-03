//! Indirect command buffers under the identity domains: GPU-encoded plain and indexed triangle
//! draws, and plain and indexed patch draws.
//!
//! - The owned fixture `engine/icb_merged_indexed.ll`'s kernels, which bind three vertex buffers
//!   and a fragment buffer of each command and draw indexed triangles of 16-bit and of 32-bit
//!   indices, and `engine/icb_indexed_extras.ll`'s `icb_extras_reset`, which resets render
//!   commands, compile and
//!   validate on every profile with device addresses.
//! - A kernel's plain triangle draws (`engine/icb_merged_draws.ll`'s `icb_merged_triangles`)
//!   compile and validate on the same profiles; its plain draws of points and of lines
//!   (`icb_merged_points`, `icb_merged_lines`) are refused,
//!   `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.
//! - A kernel's patch draws (`engine/icb_merged_patches.ll`'s `icb_merged_patches`: three vertex
//!   buffers of each command, no patch index buffer, factors of its own) and its indexed patch
//!   draws (`engine/icb_merged_ipatches.ll`'s `icb_merged_ipatches`: the same, with 16-bit
//!   control-point indices of its own) compile and validate on the same profiles.
//! - An access past an argument buffer whose first member is a command buffer, by a signed
//!   run-time index that may reach the command buffer's field (`engine/icb_encoder_tail.ll`), is a
//!   plain access of the field's word: it compiles and validates; under the resident-table domains
//!   it is refused, `Unsupported{ArgumentBufferObjects, NotImplemented}`.
//! - The vertex function of a state made with `supportIndirectCommandBuffers` pushes the execution
//!   range's address and its command (`PushField::IndirectRange`, `PushField::IndirectSequence`,
//!   `PushField::IndirectBase`)
//!   in its window; the same state made without it pushes neither. Both validate.
//!
//! `llvm-as` assembles the fixtures; without it a test skips visibly.

use crate::budget::Budget;
use crate::device::{Device, DevicePolicy, HandleDomain, PointerDomain};
use crate::error::{Error, Feature, Needs};
use crate::library::Library;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{
    compile, description, engine_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};
use crate::spirv::testing::check_words_valid;

/// Profiles with `bufferDeviceAddress` and `shaderInt64`.
const PROFILES: [&str; 2] = ["lavapipe", "moltenvk-m3"];

fn identity() -> DevicePolicy {
    DevicePolicy {
        pointer_domain: PointerDomain::Identity,
        handle_domain: HandleDomain::Identity,
        ..DevicePolicy::default()
    }
}

/// The bitcode of the engine fixture `name`, or `None` (printed) where `llvm-as` is missing.
fn assemble(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{name}.ll"))) {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{name}: {e:?}"),
    }
}

/// Kernels that bind each command's buffers, draw indexed triangles of either index size, or
/// reset commands compile and validate under the identity domains on every profile.
#[test]
fn kernels_encode_indexed_triangle_draws_and_resets_under_the_identity_domains() {
    let kernels = [
        ("icb_merged_indexed", "icb_indexed_16"),
        ("icb_merged_indexed", "icb_indexed_32"),
        ("icb_indexed_extras", "icb_extras_reset"),
    ];
    for (fixture, entry) in kernels {
        let Some(bc) = assemble(fixture) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain triangle draws into an indirect command buffer, with each command's three
/// vertex buffers, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_plain_triangle_draws_into_commands_compile_under_the_identity_domains() {
    let Some(bc) = assemble("icb_merged_draws") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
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
        let Some(bc) = assemble(entry) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain draw of points or of lines into an indirect command buffer is refused: an
/// execution draws one topology, triangles.
#[test]
fn a_kernels_plain_draw_of_points_or_lines_into_commands_is_refused() {
    let Some(bc) = assemble("icb_merged_draws") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
        for entry in ["icb_merged_points", "icb_merged_lines"] {
            match compile(&bc, entry, &p) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, u.needs),
                    (Feature::GpuEncodedIndirectCommands, Needs::NotImplemented),
                    "{stem}: {entry}"
                ),
                other => panic!("{stem}: {entry}: {other:?}"),
            }
        }
    }
}

/// The words past an argument buffer whose first member is a command buffer, indexed by a signed
/// run-time index, which a negative index takes back into the command buffer's field: a vertex
/// function binds each command's buffers from the addresses there, and a kernel reads and writes
/// words there. Under the identity domains the field holds the command buffer's word, so each
/// access is a plain access and both compile and validate; under the resident-table domains,
/// where the field holds no value a translation defines, both are refused.
#[test]
fn an_access_past_an_encoder_is_a_plain_access_of_its_command_buffers_word() {
    let Some(bc) = assemble("icb_encoder_tail") else {
        return;
    };
    for entry in ["tail_bind", "tail_count"] {
        for stem in PROFILES {
            let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            let p = profile(stem, DevicePolicy::RESIDENT_TABLES).unwrap_or_else(|e| panic!("{e}"));
            match compile(&bc, entry, &p) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, u.needs),
                    (Feature::ArgumentBufferObjects, Needs::NotImplemented),
                    "{stem}: {entry}"
                ),
                other => panic!("{stem}: {entry}: {other:?}"),
            }
        }
    }
}

/// The vertex function of a state for indirect command buffers pushes the execution range's
/// address and its command; the same state without the flag pushes neither.
#[test]
fn a_state_for_indirect_command_buffers_pushes_its_execution_range() {
    let Some(bc) = assemble("icb_merged_indexed") else {
        return;
    };
    let library = Library::from_air(&bc).expect("the library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    for stem in PROFILES {
        let desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::from_queries(desc, identity()).unwrap_or_else(|e| panic!("{e}"));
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
