//! Function pointers chosen at run time end to end.
//!
//! The owned fixture `engine/fpc_chosen_pointers` holds kernels that call through pointers
//! chosen among functions' addresses, not a table's entries alone: a select of two, a phi of
//! three, one carried around a loop, a private array, comparisons, a threadgroup array, a 64-bit
//! integer written to device memory and read back by the neighbouring thread, a table's entry
//! merged with an address and stored beside one, and recursion through a pointer each function
//! chooses. The functions are `engine/fpc_pointer_functions`', which the pipeline links;
//! `fpc_own_*` choose among the caller's own functions and link nothing. `engine/fpc_constant_tables`
//! holds kernels whose pointers lie in program-scope constants, read at an index the run knows, and
//! `engine/fpc_passed_pointers` functions that recurse and pass on a pointer or a table that differs
//! between their calls.
//!
//! - On the CPU interpreter every kernel computes what Metal does (our probes ran the fixture's own
//!   AIR): the select, phi, loop, array, comparison and threadgroup shapes; the integer round trip,
//!   whose bits are each function's word, the same in every thread; the table shapes, an entry
//!   holding a function's handle equal to that function's address; and the recursion to depth
//!   `2k - 1` at `maxCallStackDepth` `k`, as plain Metal reaches (and to `2k`, whose last call
//!   answers the zero a call past the stack yields), and zero past the stack (the recorded
//!   near-equivalent).
//! - A visible function whose address a kernel takes and the pipeline does not link needs it
//!   (`NeedsInput{LinkedFunction}`), as Metal refuses the pipeline ("unresolved visible function
//!   reference"), and the recursion's stack is refused past `k` 8179, as Metal's is.

use std::collections::BTreeMap;

use crate::bind::FunctionTableWords;
use crate::budget::SPIRV_WORDS;
use crate::device::DeviceProfile;
use crate::error::{DiagName, Error, Limit, RuntimeInput};
use crate::library::FunctionConstantValues;
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode_linked, EntryRef, LinkedSource};
use crate::pipeline::testing::{
    buffer_slot, engine_fixture, le_words, link_and_validate, meter, profile,
    typed_module_linked_with,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::committed_profiles;
use crate::spirv::testing::refuses_threadgroup_memory;

use super::engine_word_phases::ZERO_UNMAPPED;

const CALLER: &str = "fpc_chosen_pointers";
const FUNCTIONS: &str = "fpc_pointer_functions";
const TABLES: &str = "fpc_constant_tables";
const PASSED: &str = "fpc_passed_pointers";
/// The functions every kernel but the `fpc_own_*` ones links, in this order: their handles are
/// words 2 to 6.
const LINKED: [&str; 5] = [
    "fpc_inc",
    "fpc_dbl",
    "fpc_sq",
    "fpc_rec_even",
    "fpc_rec_odd",
];
/// The functions of [`PASSED`], which its kernels link.
const PASSING: [&str; 7] = [
    "fpp_inc",
    "fpp_dbl",
    "fpp_sq",
    "fpp_walk",
    "fpp_swap",
    "fpp_pick",
    "fpp_tables",
];
/// Threads of each dispatch, all in one threadgroup.
const N: u32 = 40;

fn fixtures() -> (Vec<u8>, Vec<u8>) {
    (engine_fixture(CALLER), engine_fixture(FUNCTIONS))
}

/// The kernels of `caller` and, by the name `plain`, the same compiled without optimization, where
/// each pointer lies in a variable until it is compared or called; each with the linked functions.
fn both_ways(caller: &str, plain: &str) -> [(Vec<u8>, Vec<u8>); 2] {
    [caller, &format!("../shader_programs/{plain}")]
        .map(|caller| (engine_fixture(caller), engine_fixture(FUNCTIONS)))
}

/// [`fixtures`] both ways.
fn chosen_both_ways() -> [(Vec<u8>, Vec<u8>); 2] {
    both_ways(CALLER, "functions_chosen_unoptimized")
}

/// The functions `kernel`'s pipeline links.
fn linked_names(kernel: &str) -> &'static [&'static str] {
    if kernel.starts_with("fpc_own_") {
        &[]
    } else if kernel.starts_with("fpp_") {
        &PASSING
    } else {
        &LINKED
    }
}

fn sources<'a>(
    functions: &'a [u8],
    names: &[&'a str],
    none: &'a FunctionConstantValues,
) -> Vec<LinkedSource<'a>> {
    names
        .iter()
        .map(|name| LinkedSource::new(name, functions, none))
        .collect()
}

fn depth(k: u32) -> LowerInputs {
    LowerInputs {
        max_call_stack_depth: Some(k),
        ..LowerInputs::new()
    }
}

/// `kernel` compiled on `p` at depth `k`, the functions `names` linked.
fn compile(
    (caller, functions): &(Vec<u8>, Vec<u8>),
    kernel: &str,
    names: &[&str],
    k: u32,
    p: &DeviceProfile,
) -> Result<std::sync::Arc<crate::library::FunctionArtifact>, Error> {
    let none = FunctionConstantValues::defaults();
    compile_bitcode_linked(
        caller,
        EntryRef::Name(kernel),
        (&none, &sources(functions, names, &none)),
        p,
        &depth(k),
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// The zero range's first bytes, which a null table's words are read from.
fn none_read() -> Buffer {
    Buffer {
        slot: None,
        address: Some(ZERO_UNMAPPED),
        bytes: vec![0; 8],
    }
}

/// Run `kernel` at depth `k` on `p` over [`N`] threads in one threadgroup, buffer `i` of
/// `buffers` at its index: every buffer's bytes after the run.
fn dispatch(
    fx: &(Vec<u8>, Vec<u8>),
    kernel: &str,
    k: u32,
    p: &DeviceProfile,
    buffers: &[(u32, Vec<u8>)],
) -> Vec<Vec<u8>> {
    dispatch_over(fx, kernel, k, p, buffers, &[])
}

/// [`dispatch`] with the memory of `more` mapped too.
fn dispatch_over(
    fx: &(Vec<u8>, Vec<u8>),
    kernel: &str,
    k: u32,
    p: &DeviceProfile,
    buffers: &[(u32, Vec<u8>)],
    more: &[Buffer],
) -> Vec<Vec<u8>> {
    let none = FunctionConstantValues::defaults();
    let linked = sources(&fx.1, linked_names(kernel), &none);
    let (plan, m) = typed_module_linked_with(&fx.0, kernel, p, &linked, &depth(k))
        .unwrap_or_else(|e| panic!("{kernel}: {e}"));
    // Zero bind offsets, and a region the single-region dispatch does not read.
    let push = super::identity_harness::push_block(&plan, super::identity_harness::no_region);
    let spec = BTreeMap::from(crate::pipeline::threadgroup_constants([N, 1, 1]));
    let res = Resources {
        buffers: buffers
            .iter()
            .map(|(i, bytes)| Buffer {
                slot: Some(buffer_slot(*i)),
                address: None,
                bytes: bytes.clone(),
            })
            .chain(more.iter().cloned())
            .collect(),
        push,
        spec,
    };
    let res = super::identity_harness::bind_plan(&plan, res, &BTreeMap::new());
    let cfg = Config {
        workgroups: [1, 1, 1],
        ..Config::default()
    };
    run(&m, &cfg, res)
        .unwrap_or_else(|e| panic!("{kernel}: {e:?}"))
        .buffers
}

fn zeros() -> Vec<u8> {
    vec![0; N as usize * 8]
}

fn inc(x: u32) -> u32 {
    x.wrapping_add(1)
}

fn dbl(x: u32) -> u32 {
    x.wrapping_mul(2)
}

fn sq(x: u32) -> u32 {
    x.wrapping_mul(x)
}

const OPS: [fn(u32) -> u32; 3] = [inc, dbl, sq];

/// The comparisons' word: of `[inc, dbl, sq, inc]`, `f` at `tid % 4` and `g` at
/// `(tid / 4) % 4`; bit 0 `f == g`, bit 1 `f` is `inc`, bit 2 `f` is not null, bit 3 `g` is `sq`.
fn compared(tid: u32) -> u32 {
    let of = [0, 1, 2, 0];
    let (f, g) = (of[(tid % 4) as usize], of[((tid / 4) % 4) as usize]);
    4 | u32::from(f == g) | (u32::from(f == 0) << 1) | (u32::from(g == 2) << 3)
}

fn looped(tid: u32) -> u32 {
    let (mut f, mut acc) = (0, tid);
    for _ in 0..4 {
        acc = OPS[f](acc);
        f = if acc & 1 != 0 { 0 } else { 1 };
    }
    acc
}

/// A kernel that reads only `tid`, with the word Metal answers for it.
type Shape = (&'static str, fn(u32) -> u32);

/// Each kernel that reads only `tid`.
const SHAPES: [Shape; 9] = [
    ("fpc_select", |t| if t & 1 != 0 { inc(t) } else { dbl(t) }),
    ("fpc_phi", |t| OPS[(t % 3) as usize](t + 5)),
    ("fpc_loop", looped),
    ("fpc_private_array", |t| OPS[(t % 3) as usize](t)),
    ("fpc_compare", compared),
    (
        "fpc_threadgroup",
        |t| if t & 1 != 0 { inc(t) } else { sq(t) },
    ),
    (
        "fpc_own_select",
        |t| if t & 1 != 0 { inc(t) } else { dbl(t) },
    ),
    ("fpc_own_private_array", |t| OPS[(t % 3) as usize](t)),
    ("fpc_own_compare", compared),
];

/// Each kernel of [`TABLES`].
const HELD: [Shape; 6] = [
    ("fpc_constant_table", |t| OPS[(t % 3) as usize](t)),
    ("fpc_own_constant_table", |t| OPS[(t % 3) as usize](t)),
    ("fpc_constant_steps", |t| {
        OPS[(t % 3) as usize](t) + 100 * (t / 2 % 3 + 1)
    }),
    ("fpc_own_constant_pairs", |t| {
        let (functions, k) = [([0, 1], 10), ([2, 0], 20)][(t >> 1 & 1) as usize];
        OPS[functions[(t & 1) as usize]](t) + k
    }),
    ("fpc_own_constant_gaps", |t| match t & 3 {
        0 => inc(t) + 2000,
        2 => sq(t),
        _ => 1000,
    }),
    ("fpc_own_constant_matches", matched),
];

/// The word of `fpc_own_constant_matches`: its pointers by the function each is, or none.
fn matched(tid: u32) -> u32 {
    let gaps = [Some(0), None, Some(2), None];
    let pair = [[0, 1], [2, 0]][(tid >> 1 & 1) as usize];
    let same = Some(tid % 3) == gaps[(tid >> 1 & 3) as usize];
    u32::from(same) | (u32::from(pair[0] != pair[1]) << 1)
}

/// Every other kernel.
const OTHERS: [&str; 5] = [
    "fpc_int_back",
    "fpc_table_mix",
    "fpc_table_store",
    "fpc_recurse",
    "fpc_wide",
];

/// `fpc_rec_even(n)` (`odd` false) or `fpc_rec_odd(n)` with `calls` activations the stack holds,
/// the root's among them: Metal's answer when the recursion fits, the zero a call past the stack
/// yields otherwise.
fn recursed(odd: bool, n: u32, calls: u32) -> u32 {
    if n == 0 || calls == 0 {
        return 0;
    }
    let next = if n & 2 != 0 { !odd } else { odd };
    (if odd { 2 * n } else { n }).wrapping_add(recursed(next, n - 1, calls - 1))
}

/// Every kernel compiles and passes L3 on every committed profile, its functions linked, in a
/// library compiled without optimization too.
#[test]
fn chosen_pointer_kernels_validate_on_every_profile() {
    for fx in chosen_both_ways() {
        for (stem, p) in committed_profiles().expect("profiles") {
            for kernel in SHAPES.iter().map(|&(k, _)| k).chain(OTHERS) {
                let a = match compile(&fx, kernel, linked_names(kernel), 1, &p) {
                    // A profile without zeroed workgroup memory takes no threadgroup memory.
                    Err(e) if refuses_threadgroup_memory(&e, &p) => continue,
                    a => a.unwrap_or_else(|e| panic!("{stem} {kernel}: {e}")),
                };
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {kernel}: L3: {e}"));
            }
        }
    }
}

/// A select, a phi, a loop, a private array, comparisons and a threadgroup array of functions'
/// addresses call and compare as Metal's do, linked functions' and the caller's own alike; the
/// phi's branches write their side words.
#[test]
fn pointers_chosen_at_run_time_call_the_functions_they_hold() {
    let p = profile("moltenvk-m3").expect("profile");
    for fx in chosen_both_ways() {
        for (kernel, want) in SHAPES {
            let out = dispatch(&fx, kernel, 1, &p, &[(0, zeros()), (1, zeros())]);
            let all: Vec<u32> = (0..N).map(want).collect();
            assert_eq!(le_words(&out[0])[..N as usize], all, "{kernel}");
            if kernel == "fpc_phi" {
                let sides: Vec<u32> = (0..N).map(|t| 10 + t % 3).collect();
                assert_eq!(le_words(&out[1])[..N as usize], sides, "{kernel} side");
            }
        }
    }
}

/// A pointer loaded from a program-scope constant calls the function whose address the constant
/// holds, and a null one is null: an array of functions, linked ones' and the caller's own, one of
/// structs with a function beside a number, whose number reads as written, and arrays nested in
/// structs. Two such pointers compare as their functions, where none is called. Each kernel
/// validates on every committed profile.
#[test]
fn pointers_a_program_scope_constant_holds_call_their_functions() {
    let p = profile("moltenvk-m3").expect("profile");
    for fx in both_ways(TABLES, "functions_in_constants_unoptimized") {
        for (kernel, want) in HELD {
            let out = dispatch(&fx, kernel, 1, &p, &[(0, zeros())]);
            let all: Vec<u32> = (0..N).map(want).collect();
            assert_eq!(le_words(&out[0])[..N as usize], all, "{kernel}");
        }
        for (stem, p) in committed_profiles().expect("profiles") {
            for (kernel, _) in HELD {
                let a = compile(&fx, kernel, linked_names(kernel), 1, &p)
                    .unwrap_or_else(|e| panic!("{stem} {kernel}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {kernel}: L3: {e}"));
            }
        }
    }
}

/// A program-scope constant that holds the address of a visible function the pipeline does not link
/// needs that function, as Metal refuses the pipeline ("unresolved visible function reference"),
/// where the kernel reads the constant, and no other kernel of the module does.
#[test]
fn a_constant_of_functions_needs_each_function_it_holds() {
    let fx = (engine_fixture(TABLES), engine_fixture(FUNCTIONS));
    let p = profile("moltenvk-m3").expect("profile");
    for kernel in ["fpc_constant_table", "fpc_constant_steps"] {
        let got = compile(&fx, kernel, &["fpc_inc", "fpc_sq"], 1, &p).map(|_| ());
        let missing = RuntimeInput::LinkedFunction {
            symbol: DiagName::new("fpc_dbl"),
        };
        assert_eq!(got, Err(Error::NeedsInput(missing)), "{kernel}");
    }
    for (kernel, _) in HELD.iter().filter(|(k, _)| k.starts_with("fpc_own_")) {
        compile(&fx, kernel, &[], 1, &p).unwrap_or_else(|e| panic!("{kernel}: {e}"));
    }
}

/// A pointer converted to a 64-bit integer, written to device memory, read back by the
/// neighbouring thread and converted back calls its function. Its bits are its function's word
/// zero-extended, the same in every thread that holds the function: with no table read in the
/// stage, a word of the stage's own past the pipeline's handles (2 to 6), `fpc_inc`'s 7 and
/// `fpc_dbl`'s 8 in the order the stage takes their addresses. Metal's are its pipeline's own and
/// vary between pipelines, so only their sameness is Metal's.
#[test]
fn a_pointer_through_an_integer_is_its_word() {
    let fx = fixtures();
    let p = profile("moltenvk-m3").expect("profile");
    let out = dispatch(&fx, "fpc_int_back", 1, &p, &[(0, zeros()), (1, zeros())]);
    let all: Vec<u32> = (0..N)
        .map(|t| if t & 1 != 0 { dbl(t) } else { inc(t) })
        .collect();
    assert_eq!(le_words(&out[0])[..N as usize], all);
    let bits: Vec<u64> = out[1]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    let want: Vec<u64> = (0..N).map(|t| if t & 1 != 0 { 7 } else { 8 }).collect();
    assert_eq!(bits, want);
}

/// A table of the first `entries` functions of `names`, which the pipeline links, of the library
/// `functions`: their handles are words 2 and on.
fn table_of(functions: &[u8], names: &[&str], entries: u32) -> FunctionTableWords {
    let mut table = FunctionTableWords::new(entries);
    let lib = crate::library::Library::from_air(functions).expect("library");
    let linked = names
        .iter()
        .fold(crate::pipeline::LinkedFunctions::new(), |l, name| {
            l.with_function(lib.function(name).expect("function"))
        });
    for (i, name) in (0..entries).zip(names) {
        let f = crate::pipeline::LinkedFunction::new(lib.function(name).expect("function"));
        let handle = linked.function_handle(&f).expect("a handle");
        assert_eq!(handle.word(), i + 2, "{name}");
        assert!(table.set(i, Some(handle)));
    }
    table
}

/// A table's entry merged with a function's address, compared with one, and stored beside one
/// calls and compares as Metal's does: the table holds `fpc_inc`, `fpc_dbl` and `fpc_sq`, an
/// entry holding a function's handle equal to that function's address.
#[test]
fn table_entries_and_addresses_call_and_compare_alike() {
    let p = profile("moltenvk-m3").expect("profile");
    for fx in chosen_both_ways() {
        let table = table_of(&fx.1, &LINKED, 3);
        for kernel in ["fpc_table_mix", "fpc_table_store"] {
            let out = dispatch(&fx, kernel, 1, &p, &[(0, zeros()), (1, table.to_bytes())]);
            let all: Vec<u32> = (0..N)
                .map(|t| {
                    let e = (t % 3) as usize;
                    if kernel == "fpc_table_mix" {
                        let f = if t & 4 != 0 { e } else { 2 };
                        OPS[f](t) + if e == 0 { 1000 } else { 0 } + if f == 2 { 2000 } else { 0 }
                    } else {
                        OPS[if (t >> 1) & 1 != 0 { 2 } else { e }](t)
                    }
                })
                .collect();
            assert_eq!(le_words(&out[0])[..N as usize], all, "{kernel}");
        }
    }
}

/// Recursion through pointers each function chooses between the two reaches depth `2k - 1` at
/// `maxCallStackDepth` `k`, as plain Metal's does (at `k` 1, 2, 4 and
/// 8): the component's two 16-byte functions hold `2k` activations, the kernel's call and
/// `2k - 1` recursive calls. Thread `t` runs depth `t / 2` through `fpc_rec_odd` for odd `t`; past
/// the stack a call yields zero.
#[test]
fn recursion_through_chosen_pointers_reaches_metal_s_depth() {
    let fx = fixtures();
    let p = profile("moltenvk-m3").expect("profile");
    for k in [1, 2, 4, 8] {
        let (calls, reach) = (2 * k, 2 * k - 1);
        let depths: Vec<u8> = (0..N).flat_map(|t| (t / 2).to_le_bytes()).collect();
        let out = dispatch(&fx, "fpc_recurse", k, &p, &[(0, zeros()), (2, depths)]);
        let got = &le_words(&out[0])[..N as usize];
        let all: Vec<u32> = (0..N).map(|t| recursed(t & 1 != 0, t / 2, calls)).collect();
        assert_eq!(got, all, "k {k}");
        // Within the reach, the full recursion's answer.
        for t in 0..N.min(2 * reach + 2) {
            assert_eq!(
                got[t as usize],
                recursed(t & 1 != 0, t / 2, u32::MAX),
                "k {k} t {t}"
            );
        }
    }
}

/// The function thread `t` starts [`walked`] with, and [`swapped`] as its second.
fn start(t: u32) -> usize {
    if t & 1 != 0 {
        0
    } else {
        2
    }
}

/// What `fpp_walk(n, f)` answers, `f` by its position in [`OPS`].
fn walked(n: u32, f: usize) -> u32 {
    match n {
        0 => OPS[f](5),
        _ => OPS[f](n) + 3 * walked(n - 1, (n % 3) as usize),
    }
}

/// What `fpp_swap(n, f, g)` answers.
fn swapped(n: u32, f: usize, g: usize) -> u32 {
    match n {
        0 => OPS[f](3) + 1000 * u32::from(f == 1),
        _ => OPS[f](n) + 7 * swapped(n - 1, g, f),
    }
}

/// What `fpp_pick(n, f)` answers, no function for `None`.
fn picked(n: u32, f: Option<usize>) -> u32 {
    let Some(f) = f else { return 500 };
    let next = [Some(2), None, Some(0)][(n % 3) as usize];
    OPS[f](n) + 5 * if n == 0 { 0 } else { picked(n - 1, next) }
}

/// What `fpp_tables(n, a, b)` answers, one of the two tables none and the other [`OPS`], `given`
/// where that is `a`.
fn called_by_tables(n: u32, given: bool) -> u32 {
    let called = if given { OPS[(n % 3) as usize](n) } else { 40 };
    match n {
        0 => called,
        _ => called + 3 * called_by_tables(n - 1, !given),
    }
}

/// A table bound at a buffer index and the null table are one value to a program: chosen by the
/// thread, and passed on the other way round by each call of a recursion, on every committed
/// profile's lowering.
#[test]
fn a_bound_table_and_none_are_chosen_and_passed_on() {
    let fx = (engine_fixture(PASSED), engine_fixture(PASSED));
    let p = profile("moltenvk-m3").expect("profile");
    let table = table_of(&fx.1, &PASSING, 3);
    let kernels: [Shape; 2] = [
        ("fpp_table_or_none_dispatch", |t| {
            called_by_tables(t / 8, true)
        }),
        ("fpp_either_table", |t| match t & 1 {
            0 => 90 + t,
            _ => OPS[(t % 3) as usize](t),
        }),
    ];
    let depths: Vec<u8> = (0..N).flat_map(|t| (t / 8).to_le_bytes()).collect();
    for (kernel, want) in kernels {
        let buffers = [(0, zeros()), (1, table.to_bytes()), (2, depths.clone())];
        let out = dispatch_over(&fx, kernel, 8, &p, &buffers, &[none_read()]);
        let all: Vec<u32> = (0..N).map(want).collect();
        assert_eq!(le_words(&out[0])[..N as usize], all, "{kernel}");
    }
    for (stem, p) in committed_profiles().expect("profiles") {
        for kernel in [
            "fpp_table_or_none_dispatch",
            "fpp_either_table",
            "fpp_tables_dispatch",
        ] {
            let a = compile(&fx, kernel, linked_names(kernel), 8, &p)
                .unwrap_or_else(|e| panic!("{stem} {kernel}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {kernel}: L3: {e}"));
        }
    }
}

/// A table a kernel compiled without optimization stores to its own memory, copies and loads back
/// is the table it was given.
#[test]
fn a_table_kept_in_a_copy_is_the_table() {
    let fx = (
        engine_fixture("unoptimized_locals"),
        engine_fixture(FUNCTIONS),
    );
    let p = profile("moltenvk-m3").expect("profile");
    let table = table_of(&fx.1, &LINKED, 3).to_bytes();
    let out = dispatch(&fx, "abl_table", 1, &p, &[(0, zeros()), (1, table)]);
    let all: Vec<u32> = (0..N).map(|t| OPS[(t % 3) as usize](t)).collect();
    assert_eq!(le_words(&out[0])[..N as usize], all);
}

/// A table's entry kept in thread memory by code compiled without optimization is the entry's word
/// where it is loaded back, from a variable and from a struct passed by value.
#[test]
fn a_tables_entry_kept_in_memory_is_called() {
    let p = profile("moltenvk-m3").expect("profile");
    let fx = (
        engine_fixture("unoptimized_structs"),
        engine_fixture(FUNCTIONS),
    );
    let table = table_of(&fx.1, &LINKED, 3).to_bytes();
    let wants: [Shape; 2] = [
        ("abs_entry", |t| OPS[(t % 3) as usize](t)),
        ("abs_entry_in_struct", |t| {
            OPS[(t % 3) as usize](t) + 100 * (t & 1)
        }),
    ];
    for (kernel, want) in wants {
        let out = dispatch(&fx, kernel, 1, &p, &[(0, zeros()), (1, table.clone())]);
        let all: Vec<u32> = (0..N).map(want).collect();
        assert_eq!(le_words(&out[0])[..N as usize], all, "{kernel}");
    }
}

/// A table's entry that code compiled without optimization keeps in a variable is compared with none
/// in a pipeline that links no function too, where no entry can be one, on every committed profile.
#[test]
fn a_tables_entry_kept_in_memory_is_compared_where_nothing_is_linked() {
    let fx = (
        engine_fixture("fpc_table_entries"),
        engine_fixture(FUNCTIONS),
    );
    let table = FunctionTableWords::new(4).to_bytes();
    let want: Vec<u32> = (0..N).map(|t| 40 + t).collect();
    let kernel = "fpc_own_table_entry";
    for (stem, p) in committed_profiles().expect("profiles") {
        let a = compile(&fx, kernel, linked_names(kernel), 1, &p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let out = dispatch(&fx, kernel, 1, &p, &[(0, zeros()), (1, table.clone())]);
        assert_eq!(le_words(&out[0])[..N as usize], want, "{stem}");
    }
}

/// A function that recurses and passes on another function pointer each time calls, compares and
/// tests the one each of its calls was given, on every committed profile's lowering: one chosen by
/// the depth, two that change places, and one read from the thread's own array, which holds none
/// in one place.
#[test]
fn a_recursion_passes_on_the_pointer_it_chooses() {
    let fx = (engine_fixture(PASSED), engine_fixture(PASSED));
    let p = profile("moltenvk-m3").expect("profile");
    let kernels: [Shape; 3] = [
        ("fpp_walk_dispatch", |t| walked(t / 8, start(t))),
        ("fpp_swap_dispatch", |t| swapped(t / 8, 1, start(t))),
        ("fpp_pick_dispatch", |t| picked(t / 8, Some(1))),
    ];
    let depths: Vec<u8> = (0..N).flat_map(|t| (t / 8).to_le_bytes()).collect();
    for (kernel, want) in kernels {
        let out = dispatch(&fx, kernel, 8, &p, &[(0, zeros()), (2, depths.clone())]);
        let all: Vec<u32> = (0..N).map(want).collect();
        assert_eq!(le_words(&out[0])[..N as usize], all, "{kernel}");
    }
    for (stem, p) in committed_profiles().expect("profiles") {
        for (kernel, _) in kernels {
            let a = compile(&fx, kernel, linked_names(kernel), 8, &p)
                .unwrap_or_else(|e| panic!("{stem} {kernel}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {kernel}: L3: {e}"));
        }
    }
}

/// A visible function whose address a kernel takes and the pipeline does not link needs it, as
/// Metal refuses the pipeline ("unresolved visible function reference: fpc_dbl").
#[test]
fn an_unlinked_function_s_address_needs_it() {
    let fx = fixtures();
    let p = profile("moltenvk-m3").expect("profile");
    let needs = |symbol: &str| {
        Err(Error::NeedsInput(RuntimeInput::LinkedFunction {
            symbol: DiagName::new(symbol),
        }))
    };
    for (kernel, missing) in [
        ("fpc_select", "fpc_dbl"),
        ("fpc_threadgroup", "fpc_sq"),
        ("fpc_int_back", "fpc_dbl"),
    ] {
        let r = compile(&fx, kernel, &["fpc_inc"], 1, &p).map(|_| ());
        assert_eq!(r, needs(missing), "{kernel}");
    }
}

/// The recursion's stack is refused past `k` 8179, where Metal says "Compute pipeline exceeds
/// available stack space" (linked in `functions` or `private_functions` alike): two
/// 16-byte frames, 32 bytes a depth of Metal's 261728.
#[test]
fn the_recursion_s_stack_is_refused_where_metal_s_is() {
    let fx = fixtures();
    let p = profile("moltenvk-m3").expect("profile");
    let refused = Err(Error::LimitExceeded(Limit::CallStackBytes));
    let names = &LINKED[3..];
    assert_eq!(
        compile(&fx, "fpc_recurse", names, 8180, &p).map(|_| ()),
        refused
    );
    assert_ne!(
        compile(&fx, "fpc_recurse", names, 8179, &p).map(|_| ()),
        refused
    );
}
