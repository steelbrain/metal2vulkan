//! A static initializer's integer operations that Metal's compiler makes of plain arithmetic:
//! saturated sums and differences, funnel shifts and absolute values, of scalars and of vectors.
//! The module is LLVM text written here, assembled with `llvm-as`.

use super::*;

/// The word an entry stores of a constant that an initializer sets to `call`'s result, of type `ty`.
fn worked_out(ty: &str, call: &str, declared: &str) -> Option<u64> {
    let text = format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\
@made = internal addrspace(2) global {ty} zeroinitializer, align 8\n\
@llvm.global_ctors = appending global [1 x {{ i32, ptr, ptr }}] [{{ i32, ptr, ptr }} {{ i32 65535, ptr @init, ptr null }}]\n\
define internal void @init() section \"air.static_init\" {{\n\
\x20 %v = call {ty} {call}\n\
\x20 store {ty} %v, ptr addrspace(2) @made, align 8\n\
\x20 ret void\n}}\n\
define void @k(ptr addrspace(1) %out) {{\n\
\x20 %v = load {ty}, ptr addrspace(2) @made, align 8\n\
\x20 store {ty} %v, ptr addrspace(1) %out, align 8\n\
\x20 ret void\n}}\n\
declare {ty} {declared}\n\
!air.kernel = !{{!0}}\n\
!air.version = !{{!5}}\n\
!air.language_version = !{{!6}}\n\
!0 = !{{ptr @k, !1, !2}}\n\
!1 = !{{}}\n\
!2 = !{{!3}}\n\
!3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 8, !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"ulong\", !\"air.arg_name\", !\"out\"}}\n\
!5 = !{{i32 2, i32 8, i32 0}}\n\
!6 = !{{!\"Metal\", i32 3, i32 2, i32 0}}\n"
    );
    let bitcode = metal2vulkan_devtools::llvm_assemble_text(&text);
    let d = crate::bitcode::decode(&bitcode, &mut meter()).expect("decoded");
    let req = SpecRequest {
        entry: "k".into(),
        ..SpecRequest::default()
    };
    let entry = specialize(d.module, &d.abi, &req, &mut meter()).ok()?;
    let body = (entry.module.func(entry.func))
        .and_then(|f| f.body.as_ref())
        .expect("the entry's body");
    let stored = body.insts.values().find_map(|i| match &i.kind {
        InstKind::Store { val, .. } => Some(*val),
        _ => None,
    });
    let Some(Value::Const(c)) = stored else {
        panic!("a constant stored: {stored:?}");
    };
    let word = |c| match entry.module.consts().get(c).map(|c| &c.value) {
        Some(Const::Int(v)) => *v,
        Some(Const::Null) => 0,
        v => panic!("a word: {v:?}"),
    };
    // A pair of 32-bit lanes as one number.
    Some(match entry.module.consts().get(c).map(|c| &c.value) {
        Some(Const::Aggregate(lanes)) => word(lanes[0]) | word(lanes[1]) << 32,
        _ => word(c),
    })
}

#[test]
fn an_initializers_saturated_sums_shifts_and_sizes_are_constants() {
    let two = |op: &str, a: i64, b: i64| {
        let call = format!("@llvm.{op}.i32(i32 {a}, i32 {b})");
        worked_out("i32", &call, &format!("@llvm.{op}.i32(i32, i32)"))
    };
    let word = |v: i64| Some(u64::from(v as u32));
    assert_eq!(two("usub.sat", 10, 3), word(7));
    assert_eq!(two("usub.sat", 3, 10), word(0));
    assert_eq!(two("uadd.sat", -2, 1), word(-1));
    assert_eq!(two("uadd.sat", -2, 9), word(-1));
    let (most, least) = (i64::from(i32::MAX), i64::from(i32::MIN));
    assert_eq!(two("sadd.sat", most, 1), word(most));
    assert_eq!(two("sadd.sat", -5, 3), word(-2));
    assert_eq!(two("ssub.sat", least, 1), word(least));
    let turned = |op: &str, a: u32, b: u32, by: u32| {
        let (a, b) = (a as i32, b as i32);
        let call = format!("@llvm.{op}.i32(i32 {a}, i32 {b}, i32 {by})");
        worked_out("i32", &call, &format!("@llvm.{op}.i32(i32, i32, i32)"))
    };
    assert_eq!(
        turned("fshl", 0x1234_5678, 0x9ABC_DEF0, 8),
        word(0x3456_789A)
    );
    assert_eq!(
        turned("fshl", 0x1234_5678, 0x9ABC_DEF0, 32),
        word(0x1234_5678)
    );
    assert_eq!(
        turned("fshr", 0x1234_5678, 0x9ABC_DEF0, 8),
        word(0x789A_BCDE)
    );
    assert_eq!(
        turned("fshr", 0x1234_5678, 0x9ABC_DEF0, 0),
        word(0x9ABC_DEF0)
    );
    let size = |x: i64| {
        let call = format!("@llvm.abs.i32(i32 {x}, i1 false)");
        worked_out("i32", &call, "@llvm.abs.i32(i32, i1)")
    };
    assert_eq!(size(-9), word(9));
    assert_eq!(size(least), word(least));
}

#[test]
fn an_initializers_vectors_of_such_numbers_are_constants() {
    let pair = |x: u64, y: u64| Some(x | y << 32);
    let of = |call: &str, declared: &str| worked_out("<2 x i32>", call, declared);
    let two = "(<2 x i32>, <2 x i32>)";
    for (op, x, y) in [("usub.sat", 0, 4), ("umin", 3, 5), ("uadd.sat", 13, 14)] {
        let call = format!("@llvm.{op}.v2i32(<2 x i32> <i32 3, i32 9>, <2 x i32> <i32 10, i32 5>)");
        let declared = format!("@llvm.{op}.v2i32{two}");
        assert_eq!(of(&call, &declared), pair(x, y), "{op}");
    }
    let call = "@llvm.fshl.v2i32(<2 x i32> <i32 1, i32 2>, <2 x i32> <i32 1, i32 -2147483648>, \
                <2 x i32> <i32 4, i32 1>)";
    let declared = "@llvm.fshl.v2i32(<2 x i32>, <2 x i32>, <2 x i32>)";
    assert_eq!(of(call, declared), pair(16, 5));
    let call = "@llvm.abs.v2i32(<2 x i32> <i32 -7, i32 7>, i1 true)";
    assert_eq!(of(call, "@llvm.abs.v2i32(<2 x i32>, i1)"), pair(7, 7));
}
