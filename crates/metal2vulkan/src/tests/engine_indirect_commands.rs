//! Indirect-command objects and the encoder operations that take them (`lower::access::object`).
//!
//! A kernel gives a compute command and a render command a pipeline state through its argument
//! buffer (the other encoder operations' forms are `tests::engine_identity_icb`'s). A kernel whose
//! argument buffer holds a `depth_stencil_state` compiles with it unread and is refused
//! `NotImplemented(IndirectRenderState)` where it reads it.

use crate::error::{Error, Feature, Needs};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::testing::{compile, llvm_assemble_text, DATALAYOUT};
use crate::pipeline::IndirectDrawLayout;
use crate::spirv::testing::committed_profiles;

use super::engine_identity_dispatches::{encoded_by, records};
use super::engine_identity_icb::{NIL, RECORDS};

fn assemble(body: &str) -> Vec<u8> {
    let text = format!(
        "target datalayout = \"{DATALAYOUT}\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n{body}"
    );
    llvm_assemble_text(&text)
}

/// The argument buffer `{command_buffer commands; compute_pipeline_state pipeline;}` at Metal
/// buffer 0 (16 bytes, read), then the kernel's own buffers and the thread position.
const COMPUTE_META: &str = r#"
!air.kernel = !{!0}
!air.version = !{!20}
!air.language_version = !{!21}
!0 = !{ptr @encode, !1, !2}
!1 = !{}
!2 = !{!3, !7, !8, !9, !10}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !4, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Encoder", !"air.arg_name", !"enc"}
!4 = !{i32 0, i32 8, i32 0, !"command_buffer", !"commands", !"air.indirect_argument", !5, i32 8, i32 8, i32 0, !"compute_pipeline_state", !"pipeline", !"air.indirect_argument", !6}
!5 = !{i32 0, !"air.command_buffer", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"command_buffer", !"air.arg_name", !"commands"}
!6 = !{i32 1, !"air.compute_pipeline_state", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"compute_pipeline_state", !"air.arg_name", !"pipeline"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"data"}
!8 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"consts"}
!9 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Params", !"air.arg_name", !"params"}
!10 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// A kernel whose body loads the argument buffer's command buffer (and, where `pipeline`, its
/// pipeline state as `%pso`), then calls `@air.{op}` on command `t` with `args` after the index;
/// `types` are those operands' types.
fn encoder_kernel(op: &str, args: &str, types: &str, pipeline: bool, meta: &str) -> String {
    let pso = match pipeline {
        true => {
            "  %pp = getelementptr inbounds %enc, ptr addrspace(1) %enc, i64 0, i32 1\n  \
             %pso = load ptr addrspace(1), ptr addrspace(1) %pp, align 8\n"
        }
        false => "",
    };
    format!(
        r#"%enc = type {{ ptr addrspace(1), ptr addrspace(1) }}

define void @encode(ptr addrspace(1) %enc, ptr addrspace(1) %data, ptr addrspace(2) %consts, ptr addrspace(1) %params, i32 %t) {{
entry:
  %pc = getelementptr inbounds %enc, ptr addrspace(1) %enc, i64 0, i32 0
  %cmd = load ptr addrspace(1), ptr addrspace(1) %pc, align 8
{pso}  call void @air.{op}(ptr addrspace(1) %cmd, i32 %t{args})
  ret void
}}

declare void @air.{op}(ptr addrspace(1), i32{types})
{meta}"#
    )
}

/// A kernel's `render_command::set_barrier` writes nothing and states that a draw may have a barrier;
/// a `clear_barrier` writes and states nothing.
#[test]
fn a_kernels_barrier_of_a_draw_is_stated_and_not_written() {
    let meta = COMPUTE_META.replace("compute_pipeline_state", "render_pipeline_state");
    let layout = IndirectDrawLayout::new(2, 1).expect("a layout");
    let mut before = vec![0xABu8; layout.bytes(3) as usize];
    let header = layout.header(3, NIL, NIL);
    before[..header.len()].copy_from_slice(&header);
    let slots = [vec![0; 16], vec![0; 16], vec![0; 32]];
    for (op, states) in [
        ("set_barrier_render_command", true),
        ("clear_barrier_render_command", false),
    ] {
        let bc = assemble(&encoder_kernel(op, "", "", false, &meta));
        for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
            let encoder = [RECORDS, 7];
            let (after, facts) = encoded_by((&bc, "encode"), stem, (&encoder, &slots), &before);
            assert!(after == before, "{stem}: {op}");
            let stated = facts.contains(&RuntimeFact::EncodedDrawBarrier);
            assert_eq!(stated, states, "{stem}: {op}");
        }
    }
}

/// A kernel whose argument buffer holds a `depth_stencil_state` it never reads compiles on every
/// committed profile, as Metal's compiler compiles such a kernel on an M4; one that reads the
/// state for anything but a setter is refused `NotImplemented(IndirectRenderState)`, the state's
/// one use being a render command's.
#[test]
fn a_depth_stencil_state_member_compiles_unread_and_is_refused_read() {
    let meta = COMPUTE_META.replace("compute_pipeline_state", "depth_stencil_state");
    let kernel = |body: &str| {
        format!(
            r#"%enc = type {{ ptr addrspace(1), ptr addrspace(1) }}

define void @encode(ptr addrspace(1) %enc, ptr addrspace(1) %data, ptr addrspace(2) %consts, ptr addrspace(1) %params, i32 %t) {{
entry:
{body}  ret void
}}
{meta}"#
        )
    };
    let unread = kernel("");
    let read = kernel(
        "  %ps = getelementptr inbounds %enc, ptr addrspace(1) %enc, i64 0, i32 1\n  \
         %ds = load ptr addrspace(1), ptr addrspace(1) %ps, align 8\n  \
         store ptr addrspace(1) %ds, ptr addrspace(1) %params, align 8\n",
    );
    let (unread, read) = (assemble(&unread), assemble(&read));
    let all = committed_profiles().expect("profiles");
    assert!(!all.is_empty());
    for (stem, p) in all {
        if let Err(e) = compile(&unread, "encode", &p) {
            panic!("an unread depth/stencil state on {stem}: {e}");
        }
        let Error::Unsupported(u) = compile(&read, "encode", &p).expect_err(&stem) else {
            panic!("a read depth/stencil state on {stem}: not Unsupported");
        };
        assert_eq!(
            (u.feature, u.needs),
            (Feature::IndirectRenderState, Needs::NotImplemented),
            "{stem}"
        );
    }
}

/// The bitcode of a kernel that gives command `t` the pipeline state its argument buffer holds,
/// through setter `op` of a command of `meta`'s argument buffer.
fn state_setter(op: &str, meta: &str) -> Vec<u8> {
    let (args, types) = (", ptr addrspace(1) %pso", ", ptr addrspace(1)");
    assemble(&encoder_kernel(op, args, types, true, meta))
}

/// A kernel's `compute_command::set_compute_pipeline_state` writes the low 32 bits of the state's
/// `gpuResourceID` beside the counts of either form of the command's dispatch, and nothing else,
/// and the kernel states that it gives commands states; through a nil command buffer it writes
/// nothing.
#[test]
fn a_kernels_pipeline_setter_writes_the_states_word_in_the_record() {
    let bc = state_setter("set_pipeline_state_compute_command", COMPUTE_META);
    let (layout, before) = records();
    let slots = [vec![0; 16], vec![0; 16], vec![0; 32]];
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        for (commands, state) in [(RECORDS, 7u64), (RECORDS, 0x1_0000_0002), (0, 7)] {
            let encoder = [commands, state];
            let (after, facts) = encoded_by((&bc, "encode"), stem, (&encoder, &slots), &before);
            let mut want = before.clone();
            for tiles in [true, false].into_iter().filter(|_| commands != 0) {
                let at = layout.command(0) as usize + layout.state(tiles) as usize;
                want[at..at + 4].copy_from_slice(&(state as u32).to_le_bytes());
            }
            assert!(after == want, "{stem}: state {state:#x} in {commands:#x}");
            assert!(facts.contains(&RuntimeFact::EncodedDispatchState), "{stem}");
        }
    }
}

/// A kernel's `render_command::set_render_pipeline_state` writes the low 32 bits of the state's
/// `gpuResourceID` at the command's place past the last one, and nothing else, and the kernel states
/// that it gives draws states; through a nil command buffer it writes nothing.
#[test]
fn a_kernels_pipeline_setter_of_a_draw_writes_the_states_word_past_the_records() {
    let meta = COMPUTE_META.replace("compute_pipeline_state", "render_pipeline_state");
    let bc = state_setter("set_pipeline_state_render_command", &meta);
    let layout = IndirectDrawLayout::new(2, 1).expect("a layout");
    let mut before = vec![0xABu8; layout.bytes(3) as usize];
    let header = layout.header(3, NIL, NIL);
    before[..header.len()].copy_from_slice(&header);
    let slots = [vec![0; 16], vec![0; 16], vec![0; 32]];
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        for (commands, state) in [(RECORDS, 7u64), (RECORDS, 0x1_0000_0002), (0, 7)] {
            let encoder = [commands, state];
            let (after, facts) = encoded_by((&bc, "encode"), stem, (&encoder, &slots), &before);
            let mut want = before.clone();
            if commands != 0 {
                let at = layout.state(3, 0) as usize;
                want[at..at + 4].copy_from_slice(&(state as u32).to_le_bytes());
            }
            assert!(after == want, "{stem}: state {state:#x} in {commands:#x}");
            assert!(facts.contains(&RuntimeFact::EncodedDrawState), "{stem}");
        }
    }
}

/// A kernel that gives a command the state of an array it indexes by a value it reads writes that
/// state's word, as one of a member of its own does.
#[test]
fn a_kernel_chooses_a_pipeline_state_of_an_array() {
    for (class, setter) in [
        (
            "compute_pipeline_state",
            "set_pipeline_state_compute_command",
        ),
        ("render_pipeline_state", "set_pipeline_state_render_command"),
    ] {
        let one = format!("i32 8, i32 8, i32 0, !\"{class}\"");
        let array = format!("i32 8, i32 16, i32 0, !\"array<{class}, 2>\"");
        let meta = COMPUTE_META.replace("compute_pipeline_state", class);
        assert!(meta.contains(&one));
        let meta = (meta.replace(&one, &array))
            .replace(
                "i32 1, i32 1, !\"air.arg_type_name\"",
                "i32 1, i32 2, !\"air.arg_type_name\"",
            )
            .replace(
                "i32 16, !\"air.location_index\"",
                "i32 24, !\"air.location_index\"",
            )
            .replace(
                "!\"air.arg_type_size\", i32 16",
                "!\"air.arg_type_size\", i32 24",
            );
        let body = format!(
            r#"%enc = type {{ ptr addrspace(1), [2 x ptr addrspace(1)] }}

define void @encode(ptr addrspace(1) %enc, ptr addrspace(1) %data, ptr addrspace(2) %consts, ptr addrspace(1) %params, i32 %t) {{
entry:
  %cmd = load ptr addrspace(1), ptr addrspace(1) %enc, align 8
  %n = load i32, ptr addrspace(1) %data, align 4
  %i = zext i32 %n to i64
  %pp = getelementptr inbounds %enc, ptr addrspace(1) %enc, i64 0, i32 1, i64 %i
  %pso = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  call void @air.{setter}(ptr addrspace(1) %cmd, i32 %t, ptr addrspace(1) %pso)
  ret void
}}

declare void @air.{setter}(ptr addrspace(1), i32, ptr addrspace(1))
{meta}"#
        );
        let bc = assemble(&body);
        let draws = IndirectDrawLayout::new(2, 1).expect("a layout");
        let (dispatches, of_dispatches) = records();
        let (before, places) = match class {
            "compute_pipeline_state" => {
                let command = dispatches.command(0);
                let at = |tiles| command as usize + dispatches.state(tiles) as usize;
                (of_dispatches, vec![at(true), at(false)])
            }
            _ => {
                let mut before = vec![0xABu8; draws.bytes(3) as usize];
                let header = draws.header(3, NIL, NIL);
                before[..header.len()].copy_from_slice(&header);
                (before, vec![draws.state(3, 0) as usize])
            }
        };
        for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
            for (chosen, state) in [(0u32, 5u32), (1, 9)] {
                let mut data = vec![0; 16];
                data[..4].copy_from_slice(&chosen.to_le_bytes());
                let slots = [data, vec![0; 16], vec![0; 32]];
                let encoder = [RECORDS, 5, 9];
                let (after, _) = encoded_by((&bc, "encode"), stem, (&encoder, &slots), &before);
                let mut want = before.clone();
                for &at in &places {
                    want[at..at + 4].copy_from_slice(&state.to_le_bytes());
                }
                assert!(after == want, "{stem}: {class} {chosen}");
            }
        }
    }
}
