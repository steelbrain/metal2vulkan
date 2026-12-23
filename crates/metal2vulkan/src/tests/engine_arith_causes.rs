//! Every cause of an arith refusal of an aggregate that holds a pointer, reached.
//!
//! `Feature::Lowering(LowerFamily::Arith)` refuses an aggregate that holds a pointer wherever no
//! insertion, extraction, constant or member-wise phi supplies it, and each refusal names the
//! instruction that supplies the aggregate (`Unsupported::cause`, `ArithCause`). One kernel of our
//! own per supplier, in LLVM text below, over two sampled textures `t0` and `t1`, the output `out`
//! and a constant buffer `raw` of no layout, each reading the texture of a pack
//! `{ ptr addrspace(1), i32 }` and compiled for moltenvk-m3:
//!
//! - `k_select`: a `select` of two packs, refused at the `select`;
//! - `k_select_late`: the same `select` in a block laid out after the extraction that reads it,
//!   which names the same cause whichever of the two the selection meets first;
//! - `k_load`: a pack loaded from `raw`, refused at the load;
//! - `k_load_wide`: a pack loaded through a pointer loaded from `raw` (a wide pointer, which the
//!   dynamic access takes), refused at the same leaf;
//! - `k_freeze`: a `freeze` of a pack, another instruction, refused at the `freeze`;
//! - `k_phi_select` and `k_phi_load`: a member-wise phi of a pack built in the entry (or loaded
//!   there from `raw`) and a pack a `select` (or a load from `raw`) makes in a block laid out after
//!   the phi's, so the selection meets the phi first: the phi has no composite type, and its
//!   refusal names the supplier its planning met;
//! - `k_phi_late`: `k_phi_select`'s phi, with the extraction that reads it in a block laid out
//!   before the phi's, so the selection meets the extraction first.
//!
//! `k_phi_mixed`, a phi of a pack of `t0` and one loaded from `raw`, merges a bound texture with an
//! argument buffer's in a form no heap handle is made for, which is refused before its supplier is
//! asked for.
//!
//! A parameter that is such an aggregate has no input: no IR is known to reach it (`UNREACHED`).
//! Each outcome is printed before any is judged, so one run names every cause.
//!
//! `llvm-as` assembles the module; without it the test skips visibly. No GPU is used.

use crate::device::profile::DeviceProfile;
use crate::error::{ArgumentBufferCause, Cause, Error, Feature, LowerFamily, Needs};
use crate::pipeline::testing::{compile, llvm_assemble_text, profile, AssembleError};

/// A read of texture `%t` at `(gid, 0)` into `out[0]`, then `ret`.
const READ: &str = "  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %co = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %rv = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %rs, <2 x i32> %co, <2 x i32> zeroinitializer, i32 0, i32 0)
  %rx = extractvalue { <4 x float>, i8 } %rv, 0
  store <4 x float> %rx, ptr addrspace(1) %out, align 16
  ret void
";

/// The two packs of `t0` and `t1`, and `%pp`, the `select` of them by the parity of `gid`.
const PACKS: &str = "  %a0 = insertvalue { ptr addrspace(1), i32 } poison, ptr addrspace(1) %t0, 0
  %a = insertvalue { ptr addrspace(1), i32 } %a0, i32 0, 1
  %b0 = insertvalue { ptr addrspace(1), i32 } poison, ptr addrspace(1) %t1, 0
  %b = insertvalue { ptr addrspace(1), i32 } %b0, i32 1, 1
  %pp = select i1 %odd, { ptr addrspace(1), i32 } %a, { ptr addrspace(1), i32 } %b
";

/// `%odd`, the parity of `gid`, and `%a`, the pack of `t0`, in a member-wise phi's entry block.
const ENTRY: &str = "  %odd = trunc i32 %gid to i1
  %a0 = insertvalue { ptr addrspace(1), i32 } poison, ptr addrspace(1) %t0, 0
  %a = insertvalue { ptr addrspace(1), i32 } %a0, i32 0, 1
";

const MODULE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @k_select(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
  %odd = trunc i32 %gid to i1
{packs}  %t = extractvalue { ptr addrspace(1), i32 } %pp, 0
{read}}

define void @k_select_late(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
entry:
  %odd = trunc i32 %gid to i1
  br label %make
use:
  %t = extractvalue { ptr addrspace(1), i32 } %pp, 0
{read}make:
{packs}  br label %use
}

define void @k_load(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
  %pl = load { ptr addrspace(1), i32 }, ptr addrspace(2) %raw, align 8
  %t = extractvalue { ptr addrspace(1), i32 } %pl, 0
{read}}

define void @k_load_wide(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
  %q = load ptr addrspace(2), ptr addrspace(2) %raw, align 8
  %pl = load { ptr addrspace(1), i32 }, ptr addrspace(2) %q, align 8
  %t = extractvalue { ptr addrspace(1), i32 } %pl, 0
{read}}

define void @k_freeze(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
  %a0 = insertvalue { ptr addrspace(1), i32 } poison, ptr addrspace(1) %t0, 0
  %a = insertvalue { ptr addrspace(1), i32 } %a0, i32 0, 1
  %f = freeze { ptr addrspace(1), i32 } %a
  %t = extractvalue { ptr addrspace(1), i32 } %f, 0
{read}}

define void @k_phi_select(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
entry:
{entry}  br i1 %odd, label %make, label %join
join:
  %m = phi { ptr addrspace(1), i32 } [ %pp, %make ], [ %a, %entry ]
  %t = extractvalue { ptr addrspace(1), i32 } %m, 0
{read}make:
  %b0 = insertvalue { ptr addrspace(1), i32 } poison, ptr addrspace(1) %t1, 0
  %b = insertvalue { ptr addrspace(1), i32 } %b0, i32 1, 1
  %pp = select i1 %odd, { ptr addrspace(1), i32 } %a, { ptr addrspace(1), i32 } %b
  br label %join
}

define void @k_phi_load(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
entry:
  %odd = trunc i32 %gid to i1
  %first = load { ptr addrspace(1), i32 }, ptr addrspace(2) %raw, align 8
  br i1 %odd, label %make, label %join
join:
  %m = phi { ptr addrspace(1), i32 } [ %pl, %make ], [ %first, %entry ]
  %t = extractvalue { ptr addrspace(1), i32 } %m, 0
{read}make:
  %pl = load { ptr addrspace(1), i32 }, ptr addrspace(2) %raw, align 8
  br label %join
}

define void @k_phi_mixed(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
entry:
{entry}  br i1 %odd, label %make, label %join
join:
  %m = phi { ptr addrspace(1), i32 } [ %pl, %make ], [ %a, %entry ]
  %t = extractvalue { ptr addrspace(1), i32 } %m, 0
{read}make:
  %pl = load { ptr addrspace(1), i32 }, ptr addrspace(2) %raw, align 8
  br label %join
}

define void @k_phi_late(ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw) {
entry:
{entry}  br i1 %odd, label %make, label %join
use:
  %t = extractvalue { ptr addrspace(1), i32 } %m, 0
{read}join:
  %m = phi { ptr addrspace(1), i32 } [ %pp, %make ], [ %a, %entry ]
  br label %use
make:
  %b0 = insertvalue { ptr addrspace(1), i32 } poison, ptr addrspace(1) %t1, 0
  %b = insertvalue { ptr addrspace(1), i32 } %b0, i32 1, 1
  %pp = select i1 %odd, { ptr addrspace(1), i32 } %a, { ptr addrspace(1), i32 } %b
  br label %join
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0, !1, !2, !3, !13, !14, !15, !16, !17}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @k_select, !4, !5}
!1 = !{ptr @k_select_late, !4, !5}
!2 = !{ptr @k_load, !4, !5}
!3 = !{ptr @k_freeze, !4, !5}
!4 = !{}
!5 = !{!6, !7, !8, !11, !12}
!6 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t0"}
!7 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t1"}
!8 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
!11 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!12 = !{i32 4, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"void", !"air.arg_name", !"raw"}
!13 = !{ptr @k_load_wide, !4, !5}
!14 = !{ptr @k_phi_select, !4, !5}
!15 = !{ptr @k_phi_load, !4, !5}
!16 = !{ptr @k_phi_late, !4, !5}
!17 = !{ptr @k_phi_mixed, !4, !5}
"#;

/// The causes no IR is known to reach, each with why it has no input. An input that reaches one
/// belongs among the inputs below, and the cause leaves this list.
const UNREACHED: [(&str, &str); 1] = [(
    "PointerAggregateParameter",
    "no IR known to reach it: an entry's parameters are the pointers, scalars and vectors its \
     ABI binds",
)];

/// Each supplier's kernel is refused as `Lowering(Arith)`, not implemented, at an instruction,
/// naming the instruction that supplies the aggregate, and no kernel names a cause of
/// [`UNREACHED`].
#[test]
fn each_pointer_aggregate_refusal_names_its_supplier() {
    let text = MODULE
        .replace("{packs}", PACKS)
        .replace("{entry}", ENTRY)
        .replace("{read}", READ);
    let bitcode = match llvm_assemble_text(&text) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("llvm-as rejected the module: {e:?}"),
    };
    let m3: DeviceProfile = profile("moltenvk-m3").expect("profile");
    let mut failed = Vec::new();
    let mut named = Vec::new();
    for (cause, entry) in [
        ("PointerAggregateSelect", "k_select"),
        ("PointerAggregateSelect", "k_select_late"),
        ("PointerAggregateLoad", "k_load"),
        ("PointerAggregateLoad", "k_load_wide"),
        ("PointerAggregateOther", "k_freeze"),
        ("PointerAggregateSelect", "k_phi_select"),
        ("PointerAggregateLoad", "k_phi_load"),
        ("PointerAggregateSelect", "k_phi_late"),
    ] {
        let line = match compile(&bitcode, entry, &m3) {
            Ok(_) => format!("{cause}: {entry}: compiled"),
            Err(Error::Unsupported(u)) => {
                let got = format!(
                    "{:?} {:?} {:?} located={}",
                    u.feature,
                    u.needs,
                    u.cause,
                    u.location.is_some()
                );
                named.push(format!("{:?}", u.cause));
                let want = format!(
                    "{:?} {:?} Some(Arith({cause})) located=true",
                    Feature::Lowering(LowerFamily::Arith),
                    Needs::NotImplemented
                );
                if got == want {
                    eprintln!("{cause}: {entry}: {got}");
                    continue;
                }
                format!("{cause}: {entry}: {got}")
            }
            Err(e) => format!("{cause}: {entry}: {e}"),
        };
        eprintln!("{line}");
        failed.push(line);
    }
    for (cause, why) in UNREACHED {
        eprintln!("{cause}: {why}");
        let reached = format!("Some(Arith({cause}))");
        if named.contains(&reached) {
            failed.push(format!("{cause}: reached"));
        }
    }
    // The bound texture's pack beside the loaded one: the handle merge is refused before the
    // aggregate's supplier is asked for.
    match compile(&bitcode, "k_phi_mixed", &m3) {
        Err(Error::Unsupported(u))
            if u.cause == Some(Cause::ArgumentBuffer(ArgumentBufferCause::StaticAndHeap)) => {}
        other => failed.push(format!("k_phi_mixed: {:?}", other.err())),
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
