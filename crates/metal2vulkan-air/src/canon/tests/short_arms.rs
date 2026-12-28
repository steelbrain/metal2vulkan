//! Where Metal's backend keeps the threads of a short arm that inlining alone would let it speculate
//! (`canon::arms`): the shapes of the conformance case `group-functions-in-short-arms`, whose answers
//! an Apple M3 Max gave. The modules are LLVM text written here, assembled with `llvm-as`.

use super::*;

const HEAD: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n";

/// The ABI of a kernel `@k(ptr addrspace(1) %out)`, `out` a read-write `int` buffer at index 0, and
/// what every kernel here calls.
const TAIL: &str = "declare i32 @air.quad_broadcast_first.u.i32(i32) #9\n\
attributes #0 = { convergent nounwind }\n\
attributes #1 = { convergent noinline nounwind optnone }\n\
attributes #2 = { convergent noinline nounwind }\n\
attributes #9 = { convergent nounwind willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!5}\n\
!air.language_version = !{!6}\n\
!0 = !{ptr @k, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", !\"out\"}\n\
!5 = !{i32 2, i32 8, i32 0}\n\
!6 = !{!\"Metal\", i32 3, i32 2, i32 0}\n";

/// The kernel `@k` of `body` (functions): the branches its entry keeps, and whether it notes one no
/// measurement decides.
fn kept(body: &str) -> (usize, bool) {
    let bitcode = metal2vulkan_devtools::llvm_assemble_text(&format!("{HEAD}{body}{TAIL}"));
    let d = crate::bitcode::decode(&bitcode, &mut meter()).expect("decoded");
    let req = SpecRequest {
        entry: "k".into(),
        ..SpecRequest::default()
    };
    let entry = specialize(d.module, &d.abi, &req, &mut meter()).expect("specialized");
    let body = (entry.module.func(entry.func))
        .and_then(|f| f.body.as_ref())
        .expect("the entry's body");
    let branches = (body.insts.values())
        .filter(|i| matches!(i.kind, InstKind::CondBr { .. }))
        .count();
    (branches, entry.unmeasured_speculation)
}

/// A kernel of attributes `attrs` that takes `arm` where the first bit of its word is set and stores
/// `%r`, which `join` gives where the arms meet, after `start`.
fn kernel(attrs: &str, start: &str, arm: &str, join: &str) -> String {
    format!(
        "define void @k(ptr addrspace(1) %out) {attrs} {{\n\
         top:\n\
         {start}\
         \x20 %x = load i32, ptr addrspace(1) %out, align 4\n\
         \x20 %bit = and i32 %x, 1\n\
         \x20 %c = icmp ne i32 %bit, 0\n\
         \x20 br i1 %c, label %arm, label %join\n\
         arm:\n\
         {arm}\
         \x20 br label %join\n\
         join:\n\
         {join}\
         \x20 store i32 %r, ptr addrspace(1) %out, align 4\n\
         \x20 ret void\n}}\n"
    )
}

const FIRST: &str = "  %a = call i32 @air.quad_broadcast_first.u.i32(i32 %x) #9\n";
const CHOSEN: &str = "  %r = phi i32 [ %a, %arm ], [ 7777, %top ]\n";

#[test]
fn an_arm_that_calls_a_function_keeps_its_threads() {
    let helper = "define internal i32 @more(i32 %x) #2 {\n\
         \x20 %y = add i32 %x, 1\n\
         \x20 ret i32 %y\n}\n";
    let calls = "  %y = call i32 @more(i32 %x) #0\n\
         \x20 %a = call i32 @air.quad_broadcast_first.u.i32(i32 %y) #9\n";
    assert_eq!(kept(&kernel("#0", "", FIRST, CHOSEN)), (0, false));
    let called = kernel("#0", "", calls, CHOSEN);
    assert_eq!(kept(&format!("{helper}{called}")), (1, false));
    // Metal's compiler may inline one it was not told to leave.
    let inlined = helper.replace("#2", "#0");
    assert_eq!(kept(&format!("{inlined}{called}")), (1, true));
}

#[test]
fn an_arm_that_sets_a_variable_a_function_was_given_keeps_its_threads() {
    let helper = "define internal void @change(ptr %v) #2 {\n\
         \x20 %a = load i32, ptr %v, align 4\n\
         \x20 %b = mul i32 %a, 3\n\
         \x20 store i32 %b, ptr %v, align 4\n\
         \x20 ret void\n}\n";
    let start = "  %v = alloca i32, align 4\n\
         \x20 store i32 7777, ptr %v, align 4\n\
         \x20 call void @change(ptr %v) #0\n";
    let arm = format!("{FIRST}  store i32 %a, ptr %v, align 4\n");
    let join = "  call void @change(ptr %v) #0\n\
         \x20 %r = load i32, ptr %v, align 4\n";
    let set = kernel("#0", start, &arm, join);
    assert_eq!(kept(&format!("{helper}{set}")), (1, false));
}

#[test]
fn a_function_is_decided_as_it_lies_where_it_is_called() {
    let of = |attrs: &str| {
        format!(
            "define internal i32 @one(i32 %x, i1 %c) {attrs} {{\n\
             top:\n\
             \x20 br i1 %c, label %arm, label %join\n\
             arm:\n\
             {FIRST}\
             \x20 br label %join\n\
             join:\n\
             {CHOSEN}\
             \x20 ret i32 %r\n}}\n"
        )
    };
    let calls = "define void @k(ptr addrspace(1) %out) #0 {\n\
         \x20 %x = load i32, ptr addrspace(1) %out, align 4\n\
         \x20 %c = icmp ne i32 %x, 0\n\
         \x20 %r = call i32 @one(i32 %x, i1 %c) #0\n\
         \x20 store i32 %r, ptr addrspace(1) %out, align 4\n\
         \x20 ret void\n}\n";
    for attrs in ["#0", "#1", "#2"] {
        assert_eq!(
            kept(&format!("{}{calls}", of(attrs))),
            (0, false),
            "{attrs}"
        );
    }
}

#[test]
fn an_unoptimized_arm_keeps_its_threads_where_it_sets_a_variable() {
    let start = "  %v = alloca i32, align 4\n\
         \x20 %own = alloca i32, align 4\n\
         \x20 store i32 7777, ptr %v, align 4\n";
    let arm = "  store i32 %x, ptr %own, align 4\n\
         \x20 %o = load i32, ptr %own, align 4\n\
         \x20 %a = call i32 @air.quad_broadcast_first.u.i32(i32 %o) #9\n";
    let read = "  %r = load i32, ptr %v, align 4\n";
    let set = format!("{arm}  store i32 %a, ptr %v, align 4\n");
    // A variable of the arm's own is no more than the value it holds.
    assert_eq!(kept(&kernel("#1", start, arm, CHOSEN)), (0, false));
    assert_eq!(kept(&kernel("#1", start, &set, read)), (1, false));
    // Metal's compiler reads the variables of an unmarked function as values first.
    assert_eq!(kept(&kernel("#0", start, &set, read)), (0, false));
}

#[test]
fn an_unoptimized_arm_of_more_than_one_step_keeps_its_threads() {
    let start = "  %own = alloca i32, align 4\n\
         \x20 %more = alloca i32, align 4\n\
         \x20 %last = alloca i32, align 4\n\
         \x20 %given = alloca i32, align 4\n\
         \x20 store i32 7, ptr %given, align 4\n";
    let through = |v: &str, from: &str, to: &str| {
        format!("  store i32 %{from}, ptr %{v}, align 4\n  %{to} = load i32, ptr %{v}, align 4\n")
    };
    let first = "  %a = call i32 @air.quad_broadcast_first.u.i32(i32 %o) #9\n";
    let steps = |n: usize| -> String {
        let mut out = through("own", "x", "s0");
        for i in 0..n {
            out += &format!("  %s{} = add i32 %s{i}, 5\n", i + 1);
        }
        out + &format!("  %o = add i32 %s{n}, 1\n{first}")
    };
    // Ten instructions, eleven to fourteen (which nothing measured), and fifteen.
    assert_eq!(kept(&kernel("#1", start, &steps(6), CHOSEN)), (0, false));
    assert_eq!(kept(&kernel("#1", start, &steps(7), CHOSEN)), (1, true));
    assert_eq!(kept(&kernel("#1", start, &steps(10), CHOSEN)), (1, true));
    assert_eq!(kept(&kernel("#1", start, &steps(11), CHOSEN)), (1, false));
    // Three variables of its own.
    let own = through("own", "x", "p") + &through("more", "p", "q") + &through("last", "q", "o");
    let own = own + first;
    assert_eq!(kept(&kernel("#1", start, &own, CHOSEN)), (1, false));
    // Two group operations.
    let two = format!("{FIRST}  %b = call i32 @air.quad_broadcast_first.u.i32(i32 %a) #9\n");
    let two_join = CHOSEN.replace("%a, %arm", "%b, %arm");
    assert_eq!(kept(&kernel("#1", start, &two, &two_join)), (1, false));
    assert_eq!(kept(&kernel("#0", start, &two, &two_join)), (0, false));
    // A variable a function was given.
    let helper = "define internal void @change(ptr %v) #2 {\n\
         \x20 store i32 3, ptr %v, align 4\n\
         \x20 ret void\n}\n";
    let given = format!("{start}  call void @change(ptr %given) #0\n");
    let read = format!("  %o = load i32, ptr %given, align 4\n{first}");
    let read = kernel("#1", &given, &read, CHOSEN);
    assert_eq!(kept(&format!("{helper}{read}")), (1, false));
}

#[test]
fn an_unoptimized_choice_not_every_thread_reaches_keeps_its_threads() {
    let of = |attrs: &str, set: &str| {
        format!(
            "define void @k(ptr addrspace(1) %out) {attrs} {{\n\
             top:\n\
             \x20 %v = alloca i32, align 4\n\
             \x20 %x = load i32, ptr addrspace(1) %out, align 4\n\
             \x20 %c = icmp ugt i32 %x, 7\n\
             \x20 %d = icmp ugt i32 %x, 9\n\
             \x20 br i1 %c, label %outer, label %skip\n\
             outer:\n\
             \x20 br i1 %d, label %arm, label %other\n\
             arm:\n\
             {FIRST}\
             \x20 br label %met\n\
             other:\n\
             \x20 br label %met\n\
             met:\n\
             \x20 %n = phi i32 [ %a, %arm ], [ 8888, %other ]\n\
             {set}\
             \x20 br label %join\n\
             skip:\n\
             \x20 br label %join\n\
             join:\n\
             \x20 %r = phi i32 [ %n, %met ], [ 7777, %skip ]\n\
             \x20 %w = load i32, ptr %v, align 4\n\
             \x20 %s = add i32 %r, %w\n\
             \x20 store i32 %s, ptr addrspace(1) %out, align 4\n\
             \x20 ret void\n}}\n"
        )
    };
    // A choice in a choice: Metal keeps both, and speculates both where it optimizes.
    assert_eq!(kept(&of("#1", "")), (2, false));
    assert_eq!(kept(&of("#0", "")), (0, false));
    // A choice in a statement: no measurement.
    let set = "  store i32 %n, ptr %v, align 4\n";
    assert_eq!(kept(&of("#1", set)), (2, true));
}

#[test]
fn a_counted_loop_left_early_is_noted() {
    let of = |test: &str| {
        format!(
            "define void @k(ptr addrspace(1) %out) #0 {{\n\
             top:\n\
             \x20 %x = load i32, ptr addrspace(1) %out, align 4\n\
             \x20 br label %head\n\
             head:\n\
             \x20 %i = phi i32 [ 0, %top ], [ %n, %body ]\n\
             \x20 %v = phi i32 [ %x, %top ], [ %a, %body ]\n\
             \x20 %s = add i32 %i, %x\n\
             \x20 %m = urem i32 %s, 5\n\
             \x20 %c = icmp eq i32 %m, 4\n\
             \x20 br i1 %c, label %end, label %body\n\
             body:\n\
             \x20 %a = call i32 @air.quad_broadcast_first.u.i32(i32 %v) #9\n\
             \x20 %n = add i32 %i, 1\n\
             \x20 %d = icmp eq i32 %n, {test}\n\
             \x20 br i1 %d, label %end, label %head\n\
             end:\n\
             \x20 %r = phi i32 [ %v, %head ], [ %a, %body ]\n\
             \x20 store i32 %r, ptr addrspace(1) %out, align 4\n\
             \x20 ret void\n}}\n"
        )
    };
    assert_eq!(kept(&of("3")), (2, true));
    // A trip count the run decides: nothing to write out.
    assert_eq!(kept(&of("%x")), (2, false));
}
