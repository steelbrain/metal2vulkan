//! Every refusal of an aggregate that holds a pointer names the structure it met.
//!
//! The arith family follows such an aggregate's members through insertion and extraction chains,
//! constants and member-wise phis (`lower::arith::aggregate`). Where it stops, the refusal names
//! why: one kernel of our own per structure, in LLVM text below, compiled for moltenvk-m3 unless
//! named:
//!
//! - `k_phi_null`: a member-wise phi whose pointer member only an undefined and a null pointer
//!   reach, so no value gives it a form: `Lowering(Access)`, `PointerJoin`, as a pointer phi whose
//!   sides the lowering cannot hold in one form;
//! - `k_phi_ptr_vector`: a member-wise phi with a vector of pointers as a member:
//!   `Lowering(Access)`, `PointerInAggregate`;
//! - `k_chain`: an extraction behind an insertion chain of more than 4096 links, past the bound on
//!   the walk: `LimitExceeded(WorkUnits)`;
//! - `k_phi_deep`, `k_phi_count` and `k_phi_leaves`: a member-wise phi nested more than 8 levels
//!   deep, of more than 256 members, and of more than 256 scalar leaves: `Lowering(Arith)`,
//!   `AggregateSize`;
//! - `k_phi_global`: a member-wise phi one of whose incoming aggregates is a constant holding a
//!   constant global's address as its pointer member, a constant the member has no form for:
//!   `Lowering(Arith)`, `PointerAggregateOther`;
//! - `k_accel_handle`: an extraction of an acceleration structure out of an insertion chain, a
//!   handle of a class other than a texture's or a sampler's: `Lowering(Access)`, `HandleClass`,
//!   on amd-780m-radv, which answers the ray-query query (moltenvk-m3 refuses the acceleration
//!   structure itself first, as `RayTracing`).
//!
//! An aggregate that holds no pointer is held as one composite value, within the same bounds:
//! `k_plain_wide` and `k_plain_deep`, a phi of an array of 300 `i32`s and of an `i32` nested in
//! 10 one-member structs, are refused as `Lowering(Arith)`, `AggregateSize`.
//!
//! Each outcome is printed before any is judged, so one run names every structure.
//!
//! `llvm-as` assembles the module; without it the test skips visibly. No GPU is used.

use crate::device::profile::DeviceProfile;
use crate::error::{Error, Feature, Limit, LowerFamily, Needs};
use crate::pipeline::testing::{compile, llvm_assemble_text, profile, AssembleError};

const HEADER: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@g = internal addrspace(2) constant [4 x float] [float 1.0, float 2.0, float 3.0, float 4.0], align 4

"#;

/// The parameters of a kernel over two sampled textures, its output, its position and a constant
/// buffer of no layout.
const PARAMS: &str = "ptr addrspace(1) %t0, ptr addrspace(1) %t1, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %raw";

/// `out[0].x = float(%n)`, then `ret`.
const STORE: &str = "  %f = uitofp i32 %n to float
  %v = insertelement <4 x float> zeroinitializer, float %f, i64 0
  store <4 x float> %v, ptr addrspace(1) %out, align 16
  ret void
";

/// A phi of aggregate type `ty` joining `a`, made in the entry by `make_a`, and `b`, made in
/// another block by `make_b`, and `%n`, the `i32` member at `at` of the phi, stored.
fn phi_kernel(name: &str, ty: &str, make_a: &str, make_b: &str, at: &str) -> String {
    format!(
        "define void @{name}({PARAMS}) {{
entry:
  %odd = trunc i32 %gid to i1
{make_a}  br i1 %odd, label %make, label %join
make:
{make_b}  br label %join
join:
  %m = phi {ty} [ %a, %entry ], [ %b, %make ]
  %n = extractvalue {ty} %m, {at}
{STORE}}}

"
    )
}

/// `{ ... { ptr addrspace(1), i32 } ... }`: the pack nested in `levels` one-member structs.
fn nested(levels: usize) -> String {
    let mut t = "{ ptr addrspace(1), i32 }".to_owned();
    for _ in 0..levels {
        t = format!("{{ {t} }}");
    }
    t
}

/// The links of `k_chain`'s insertion chain: more than the walk's bound of 4096 steps.
const LINKS: usize = 4100;

fn module() -> String {
    let mut text = HEADER.to_owned();
    let pack = "{ ptr addrspace(1), i32 }";
    text += &phi_kernel(
        "k_phi_null",
        pack,
        &format!("  %a = insertvalue {pack} poison, i32 0, 1\n"),
        &format!("  %b = insertvalue {pack} zeroinitializer, i32 1, 1\n"),
        "1",
    );
    let vector = "{ <2 x ptr addrspace(1)>, i32 }";
    text += &phi_kernel(
        "k_phi_ptr_vector",
        vector,
        &format!("  %a = insertvalue {vector} poison, i32 0, 1\n"),
        &format!("  %b = insertvalue {vector} poison, i32 1, 1\n"),
        "1",
    );
    let chain = format!("{{ ptr addrspace(1), [{LINKS} x i32], i32 }}");
    text += &format!(
        "define void @k_chain({PARAMS}) {{\n  %c0 = insertvalue {chain} poison, ptr addrspace(1) %t0, 0\n"
    );
    for k in 0..LINKS {
        text += &format!(
            "  %c{} = insertvalue {chain} %c{k}, i32 %gid, 1, {k}\n",
            k + 1
        );
    }
    text += &format!("  %n = extractvalue {chain} %c{LINKS}, 2\n{STORE}}}\n\n");
    let deep = nested(9);
    let path = "0, 0, 0, 0, 0, 0, 0, 0, 0";
    text += &phi_kernel(
        "k_phi_deep",
        &deep,
        &format!("  %a = insertvalue {deep} poison, i32 0, {path}, 1\n"),
        &format!("  %b = insertvalue {deep} poison, i32 1, {path}, 1\n"),
        &format!("{path}, 1"),
    );
    let count = format!("[300 x {pack}]");
    text += &phi_kernel(
        "k_phi_count",
        &count,
        &format!("  %a = insertvalue {count} poison, i32 0, 5, 1\n"),
        &format!("  %b = insertvalue {count} poison, i32 1, 5, 1\n"),
        "5, 1",
    );
    let leaves = "{ [200 x i32], [200 x i32], ptr addrspace(1) }";
    text += &phi_kernel(
        "k_phi_leaves",
        leaves,
        &format!(
            "  %a0 = insertvalue {leaves} poison, ptr addrspace(1) %t0, 2\n  %a = insertvalue {leaves} %a0, i32 0, 0, 3\n"
        ),
        &format!(
            "  %b0 = insertvalue {leaves} poison, ptr addrspace(1) %t1, 2\n  %b = insertvalue {leaves} %b0, i32 1, 0, 3\n"
        ),
        "0, 3",
    );
    let wide = "[300 x i32]";
    text += &phi_kernel(
        "k_plain_wide",
        wide,
        &format!("  %a = insertvalue {wide} zeroinitializer, i32 0, 5\n"),
        &format!("  %b = insertvalue {wide} zeroinitializer, i32 1, 5\n"),
        "5",
    );
    let mut plain = "i32".to_owned();
    for _ in 0..10 {
        plain = format!("{{ {plain} }}");
    }
    let zeros = ["0"; 10].join(", ");
    text += &phi_kernel(
        "k_plain_deep",
        &plain,
        &format!("  %a = insertvalue {plain} zeroinitializer, i32 0, {zeros}\n"),
        &format!("  %b = insertvalue {plain} zeroinitializer, i32 1, {zeros}\n"),
        &zeros,
    );
    let constant = "{ ptr addrspace(2), i32 }";
    text += &format!(
        "define void @k_phi_global({PARAMS}) {{
entry:
  %odd = trunc i32 %gid to i1
  %a0 = insertvalue {constant} poison, ptr addrspace(2) %raw, 0
  %a = insertvalue {constant} %a0, i32 0, 1
  br i1 %odd, label %make, label %join
make:
  br label %join
join:
  %m = phi {constant} [ %a, %entry ], [ {{ ptr addrspace(2) @g, i32 1 }}, %make ]
  %n = extractvalue {constant} %m, 1
{STORE}}}

"
    );
    text += &format!(
        "define void @k_accel_handle(ptr addrspace(1) %out, ptr addrspace(1) %h0, ptr addrspace(1) %h1, i32 %gid) {{
entry:
  %odd = trunc i32 %gid to i1
  %a0 = insertvalue {pack} poison, ptr addrspace(1) %h0, 0
  %a = insertvalue {pack} %a0, i32 0, 1
  %m = freeze i1 %odd
  br label %join
join:
  %t = extractvalue {pack} %a, 0
  %z = icmp eq ptr addrspace(1) %t, null
  %n = zext i1 %z to i32
  store i32 %n, ptr addrspace(1) %out, align 4
  ret void
}}

"
    );
    text += METADATA;
    text
}

const METADATA: &str = r#"!air.kernel = !{!0, !1, !2, !3, !4, !5, !6, !7, !22, !23}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @k_phi_null, !8, !11}
!1 = !{ptr @k_phi_ptr_vector, !8, !11}
!2 = !{ptr @k_chain, !8, !11}
!3 = !{ptr @k_phi_deep, !8, !11}
!4 = !{ptr @k_phi_count, !8, !11}
!5 = !{ptr @k_phi_leaves, !8, !11}
!6 = !{ptr @k_phi_global, !8, !11}
!7 = !{ptr @k_accel_handle, !8, !17}
!22 = !{ptr @k_plain_wide, !8, !11}
!23 = !{ptr @k_plain_deep, !8, !11}
!8 = !{}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
!11 = !{!12, !13, !14, !15, !16}
!12 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t0"}
!13 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t1"}
!14 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!15 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!16 = !{i32 4, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"void", !"air.arg_name", !"raw"}
!17 = !{!18, !19, !20, !21}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!19 = !{i32 1, !"air.instance_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>", !"air.arg_name", !"h0"}
!20 = !{i32 2, !"air.instance_acceleration_structure", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>", !"air.arg_name", !"h1"}
!21 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"#;

/// A not-implemented refusal of `family`, located, naming `cause` (its `Debug`).
fn refusal(family: LowerFamily, cause: &str) -> String {
    format!(
        "{:?} {:?} Some({cause}) located=true",
        Feature::Lowering(family),
        Needs::NotImplemented
    )
}

/// Each kernel's outcome on the profile named, printed, then judged: the failures.
fn judge(bitcode: &[u8], cases: Vec<(&str, &str, String)>) -> Vec<String> {
    let mut failed = Vec::new();
    for (entry, stem, want) in cases {
        let p: DeviceProfile = profile(stem).expect("profile");
        let got = match compile(bitcode, entry, &p) {
            Ok(_) => "compiled".to_owned(),
            Err(Error::Unsupported(u)) => format!(
                "{:?} {:?} {:?} located={}",
                u.feature,
                u.needs,
                u.cause,
                u.location.is_some()
            ),
            Err(e) => format!("{e:?}"),
        };
        eprintln!("{entry} on {stem}: {got}");
        if got != want {
            failed.push(format!("{entry} on {stem}: {got}, want {want}"));
        }
    }
    failed
}

/// The module assembled, or `None` where `llvm-as` is missing.
fn assembled() -> Option<Vec<u8>> {
    match llvm_assemble_text(&module()) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("llvm-as rejected the module: {e:?}"),
    }
}

/// Each kernel's outcome is the refusal its structure names.
#[test]
fn each_aggregate_refusal_names_its_structure() {
    let Some(bitcode) = assembled() else {
        return;
    };
    let m3 = "moltenvk-m3";
    let access = |cause: &str| refusal(LowerFamily::Access, &format!("Access({cause})"));
    let arith = |cause: &str| refusal(LowerFamily::Arith, &format!("Arith({cause})"));
    let work = format!("{:?}", Error::LimitExceeded(Limit::WorkUnits));
    let failed = judge(
        &bitcode,
        vec![
            ("k_phi_null", m3, access("PointerJoin")),
            ("k_phi_ptr_vector", m3, access("PointerInAggregate")),
            ("k_chain", m3, work),
            ("k_phi_deep", m3, arith("AggregateSize")),
            ("k_phi_count", m3, arith("AggregateSize")),
            ("k_phi_leaves", m3, arith("AggregateSize")),
            ("k_phi_global", m3, arith("PointerAggregateOther")),
            ("k_accel_handle", "amd-780m-radv", access("HandleClass")),
        ],
    );
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A phi of an aggregate holding no pointer past the bounds is refused as `AggregateSize`.
#[test]
fn a_plain_aggregate_past_the_bounds_names_its_size() {
    let Some(bitcode) = assembled() else {
        return;
    };
    let size = refusal(LowerFamily::Arith, "Arith(AggregateSize)");
    let failed = judge(
        &bitcode,
        vec![
            ("k_plain_wide", "moltenvk-m3", size.clone()),
            ("k_plain_deep", "moltenvk-m3", size),
        ],
    );
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
