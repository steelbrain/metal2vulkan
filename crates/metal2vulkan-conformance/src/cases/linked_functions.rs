//! Kernels that call functions their pipeline links, or whose own constants take no value
//! ([`crate::linked_runs`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`BY_NAME`] | calls resolved by name, a linked function calling another of the kernel's library; a pipeline that leaves a reference unresolved, which Metal refuses |
//! | [`OF_OTHER_TYPES`] | functions declared with one type and defined with another, where Metal passes each argument by position |
//! | [`THAT_SAMPLES`] | a function that samples the kernel's texture by a sampler its own library states |
//! | [`UNDER_ANOTHER_NAME`] | functions linked under `specializedName`, with a constant's value and without one, and one no reference names |
//! | [`COMPILED_TO_A_BINARY`] | functions linked in `binaryFunctions`: a table calls them beside and in place of the ones of `functions`, a function both lists hold and two of one name have a handle each, and a reference calls none of them, so one only they resolve is refused |
//! | [`ADDED_TO_A_STATE`] | binary functions added to a made state, once and twice, beside a function of `functions` and one of `binaryFunctions`: one the state links already, one of a linked function's name, none; and one not compiled to a binary, which Metal refuses |
//! | [`ONE_NAME_IN_A_TABLE`], [`ONE_NAME_REFERRED_TO`] | two libraries define a function of one name with other bodies: a table calls each through its own handle, one of them linked in `binaryFunctions`; a reference calls the one of `functions`, whichever library that is |
//! | [`TABLES_IN_ARGUMENT_BUFFERS`] | visible-function tables whose resource IDs an argument buffer holds: a member, an array, one of two chosen by the thread, a null entry and the null table |
//! | [`TABLES_PLAIN`] | the same, by kernels compiled without optimization, which copy a table out of its argument buffer and pass it by value |
//! | [`HELD_IN_STRUCTS`] | a function pointer and a table a linked function returns inside a struct, and a null table |
//! | [`PASSED_ON`] | a table and a function pointer an argument buffer gives, passed as arguments to a function called through another table |
//! | [`CHOSEN`] | functions called through pointers a kernel chose at run time among their addresses and a table's entries: by a select, a branch and a loop, out of thread and threadgroup arrays, compared, converted to an integer and back, and recursing; and the same of functions that are not visible |
//! | [`ON_DEEP_STACKS`] | a function that calls itself with 64 words live across each call, seven deep at most, on a stack of 8 calls and on one of 96 |
//! | [`IN_CONSTANTS`] | functions called through pointers a program-scope constant holds, at an index the run knows: an array of linked functions and one of functions that are not visible, structs with a function beside a number, arrays in structs, and an array with nulls, compared |
//! | [`CHOSEN_PLAIN`], [`IN_CONSTANTS_PLAIN`] | the kernels of [`CHOSEN`], and all but one of [`IN_CONSTANTS`], compiled without optimization, where each pointer to a function lies in a variable of the kernel's until it is compared or called |
//! | [`PASSED_DOWN`] | functions that recurse and pass on another function pointer each time: one chosen by the depth, two that change places, and one read from a thread's array that holds none in one place; the same of two tables that change places, one of them the null table, and a table chosen between a bound one and none |
//! | [`KEPT_IN_A_COPY`] | a table called through a copy of it, by a kernel compiled without optimization |
//! | [`ENTRY_KEPT`] | a table's entry kept in a variable, and in a struct passed by value, by kernels compiled without optimization |
//! | [`ENTRY_COMPARED`] | a table's entry kept in a variable and compared with none, by a kernel compiled without optimization: in a pipeline that links no function, and in one whose table holds one beside empty entries |
//! | [`UNSET_CONSTANTS`] | a kernel made with constant values that hold none of its own: the constant is undefined, and the argument it gates is absent; and the same kernels with a value |
//! | [`OVERLAPPING_SLOTS`] | a constant that puts two textures on one slot, which Metal refuses, and one that does not |
//! | [`OVERLAPPING_ARGUMENTS`] | two arguments at overlapping indices, each there by a constant: buffers, an argument buffer or a function table beside a buffer, samplers, a texture in an array's range, threadgroup memory, two no code uses; refused where both are there, made with either alone or none; arguments of four tables at one index; and a buffer whose index a constant sets, or no value does |
//! | [`BY_GROUP`] | calls through a table that name the groups of functions they may reach (MSL's `[[function_groups]]`): a statement of one group, one of two, a call of none; with the groups stated in `MTLLinkedFunctions` and without them |
//! | [`STRUCTURES_RETURNED`] | functions that return structures, called through a table and by reference, in a library with two structures of the same members under two names |
//! | [`UNREAD_ARGUMENTS`] | functions of a library whose metadata marks the arguments they do not read, as one built for macOS 12 does, each listed as a Core Image kernel too: an unread argument before, between and after the ones a function reads, a structure's address among them, and a function that reads none |
//!
//! No run makes a pipeline of a kernel that declares constants and was made by
//! `newFunctionWithName:`, where Metal ends the process.
//!
//! Every kernel runs at most eight threads, its loops four steps but for 64 over a call's own words,
//! and no table is called past its entries.

use crate::case::{call, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::linked_runs::{Defining, Linked, LinkedOutcome, LinkedRun, MadeBy, Recursion, Second};
use crate::recording::ShaderRef;
use crate::transcript::{Sites, Value};
use metal2vulkan::metal::DataType;

/// The cases' names.
pub const BY_NAME: &str = "linked-functions-by-name";
pub const OF_OTHER_TYPES: &str = "linked-functions-of-other-types";
pub const THAT_SAMPLES: &str = "linked-functions-that-sample";
pub const UNDER_ANOTHER_NAME: &str = "linked-functions-under-another-name";
pub const COMPILED_TO_A_BINARY: &str = "linked-functions-compiled-to-a-binary";
pub const ADDED_TO_A_STATE: &str = "linked-functions-added-to-a-state";
pub const ONE_NAME_IN_A_TABLE: &str = "linked-functions-of-one-name-in-a-table";
pub const ONE_NAME_REFERRED_TO: &str = "linked-functions-of-one-name-referred-to";
pub const TABLES_IN_ARGUMENT_BUFFERS: &str = "function-tables-in-argument-buffers";
pub const TABLES_PLAIN: &str = "function-tables-in-argument-buffers-without-optimization";
pub const HELD_IN_STRUCTS: &str = "functions-returned-in-structs";
pub const PASSED_ON: &str = "functions-passed-to-functions";
pub const CHOSEN: &str = "functions-chosen-at-run-time";
pub const ON_DEEP_STACKS: &str = "linked-functions-on-deep-stacks";
pub const IN_CONSTANTS: &str = "functions-held-in-program-scope-constants";
pub const CHOSEN_PLAIN: &str = "functions-chosen-without-optimization";
pub const IN_CONSTANTS_PLAIN: &str = "functions-in-constants-without-optimization";
pub const PASSED_DOWN: &str = "functions-passed-down-a-recursion";
pub const KEPT_IN_A_COPY: &str = "function-table-kept-in-a-copy";
pub const ENTRY_KEPT: &str = "function-table-entry-kept-in-memory";
pub const ENTRY_COMPARED: &str = "function-table-entry-compared-with-none";
pub const UNSET_CONSTANTS: &str = "function-constants-left-unset";
pub const OVERLAPPING_SLOTS: &str = "function-constants-overlapping-slots";
pub const OVERLAPPING_ARGUMENTS: &str = "function-constants-overlapping-arguments";
pub const BY_GROUP: &str = "linked-functions-by-group";
pub const STRUCTURES_RETURNED: &str = "structures-returned-through-a-function-table";
pub const UNREAD_ARGUMENTS: &str = "linked-functions-with-unread-arguments";

/// The threads of a dispatch, but for the kernels that write two words from one thread.
const THREADS: u32 = 8;

/// One case: the library of its kernels, the one of the functions they link, and its runs, each
/// under its site's name.
pub struct LinkedFunctions {
    name: &'static str,
    caller: &'static str,
    functions: &'static str,
    /// The second library of functions, where the case has one.
    another: Option<&'static str>,
    runs: fn() -> Vec<(String, LinkedRun)>,
}

/// The family.
pub fn all() -> [LinkedFunctions; 27] {
    [
        LinkedFunctions {
            name: BY_NAME,
            caller: "linked_visible_caller",
            functions: "linked_visible_functions",
            another: None,
            runs: by_name,
        },
        LinkedFunctions {
            name: OF_OTHER_TYPES,
            caller: "linked_signature_caller",
            functions: "linked_signature_functions",
            another: None,
            runs: of_other_types,
        },
        LinkedFunctions {
            name: THAT_SAMPLES,
            caller: "linked_visible_caller",
            functions: "linked_visible_functions",
            another: None,
            runs: that_samples,
        },
        LinkedFunctions {
            name: UNDER_ANOTHER_NAME,
            caller: "linked_specialized_caller",
            functions: "linked_specialized_functions",
            another: None,
            runs: under_another_name,
        },
        LinkedFunctions {
            name: COMPILED_TO_A_BINARY,
            caller: "visible_table_caller",
            functions: "visible_table_functions",
            another: None,
            runs: compiled_to_a_binary,
        },
        LinkedFunctions {
            name: ADDED_TO_A_STATE,
            caller: "visible_table_caller",
            functions: "visible_table_functions",
            another: Some("linked_other_functions"),
            runs: added_to_a_state,
        },
        LinkedFunctions {
            name: ONE_NAME_IN_A_TABLE,
            caller: "visible_table_caller",
            functions: "visible_table_functions",
            another: Some("linked_other_functions"),
            runs: one_name_in_a_table,
        },
        LinkedFunctions {
            name: ONE_NAME_REFERRED_TO,
            caller: "linked_visible_caller",
            functions: "linked_visible_functions",
            another: Some("linked_other_functions"),
            runs: one_name_referred_to,
        },
        LinkedFunctions {
            name: TABLES_IN_ARGUMENT_BUFFERS,
            caller: "uni_argument_tables",
            functions: "visible_table_functions",
            another: None,
            runs: tables_in_argument_buffers,
        },
        LinkedFunctions {
            name: TABLES_PLAIN,
            caller: "shader_programs/argument_tables_unoptimized",
            functions: "visible_table_functions",
            another: None,
            runs: tables_without_optimization,
        },
        LinkedFunctions {
            name: HELD_IN_STRUCTS,
            caller: "struct_call_caller",
            functions: "struct_call_functions",
            another: None,
            runs: held_in_structs,
        },
        LinkedFunctions {
            name: PASSED_ON,
            caller: "table_arguments",
            functions: "table_arguments",
            another: None,
            runs: passed_on,
        },
        LinkedFunctions {
            name: CHOSEN,
            caller: "fpc_chosen_pointers",
            functions: "fpc_pointer_functions",
            another: None,
            runs: chosen_at_run_time,
        },
        LinkedFunctions {
            name: ON_DEEP_STACKS,
            caller: "fpc_frames",
            functions: "fpc_frames",
            another: None,
            runs: on_deep_stacks,
        },
        LinkedFunctions {
            name: IN_CONSTANTS,
            caller: "fpc_constant_tables",
            functions: "fpc_pointer_functions",
            another: None,
            runs: held_in_constants,
        },
        LinkedFunctions {
            name: CHOSEN_PLAIN,
            caller: "shader_programs/functions_chosen_unoptimized",
            functions: "fpc_pointer_functions",
            another: None,
            runs: || one_frame(chosen_at_run_time()),
        },
        LinkedFunctions {
            name: IN_CONSTANTS_PLAIN,
            caller: "shader_programs/functions_in_constants_unoptimized",
            functions: "fpc_pointer_functions",
            another: None,
            runs: held_without_optimization,
        },
        LinkedFunctions {
            name: PASSED_DOWN,
            caller: "fpc_passed_pointers",
            functions: "fpc_passed_pointers",
            another: None,
            runs: passed_down,
        },
        LinkedFunctions {
            name: KEPT_IN_A_COPY,
            caller: "unoptimized_locals",
            functions: "fpc_pointer_functions",
            another: None,
            runs: kept_in_a_copy,
        },
        LinkedFunctions {
            name: ENTRY_KEPT,
            caller: "unoptimized_structs",
            functions: "fpc_pointer_functions",
            another: None,
            runs: entry_kept,
        },
        LinkedFunctions {
            name: ENTRY_COMPARED,
            caller: "fpc_table_entries",
            functions: "fpc_pointer_functions",
            another: None,
            runs: entry_compared,
        },
        LinkedFunctions {
            name: UNSET_CONSTANTS,
            caller: "unspecialized_stage_functions",
            functions: "unspecialized_stage_functions",
            another: None,
            runs: unset_constants,
        },
        LinkedFunctions {
            name: OVERLAPPING_SLOTS,
            caller: "overlapping_slots",
            functions: "overlapping_slots",
            another: None,
            runs: overlapping_slots,
        },
        LinkedFunctions {
            name: OVERLAPPING_ARGUMENTS,
            caller: "placed_arguments",
            functions: "placed_arguments",
            another: None,
            runs: overlapping_arguments,
        },
        LinkedFunctions {
            name: UNREAD_ARGUMENTS,
            caller: "exported_unread_caller",
            functions: "linked/exported_unread_functions",
            another: None,
            runs: unread_arguments,
        },
        LinkedFunctions {
            name: BY_GROUP,
            caller: "shader_programs/called_by_group",
            functions: "shader_programs/called_by_group",
            another: None,
            runs: by_group,
        },
        LinkedFunctions {
            name: STRUCTURES_RETURNED,
            caller: "shader_programs/bounced_structs",
            functions: "shader_programs/bounced_structs",
            another: None,
            runs: structures_returned,
        },
    ]
}

/// The kernel's words are a linked function's of `uint`s, its floats another's; the one of `uint`s
/// calls a function the kernel's own library defines.
fn by_name() -> Vec<(String, LinkedRun)> {
    let offset = Linked {
        defining: Defining::Caller,
        ..Linked::named("linked_offset")
    };
    let run = |linked| LinkedRun {
        linked,
        second: Second::Output,
        call_stack: Some(2),
        ..LinkedRun::new("linked_visible_caller", THREADS)
    };
    let (scale, blend) = (Linked::named("linked_scale"), Linked::named("linked_blend"));
    vec![
        (
            "all".to_owned(),
            run(vec![scale.clone(), blend.clone(), offset.clone()]),
        ),
        (
            "in-another-order".to_owned(),
            run(vec![offset.clone(), blend, scale.clone()]),
        ),
        ("one-unresolved".to_owned(), run(vec![scale, offset])),
    ]
}

/// The functions Metal calls whose declarations differ from their definitions, where every
/// parameter it reads has its bits: arguments past the parameters dropped, parameters past the
/// arguments that nothing reads, and values passed as their bits.
const OTHER_TYPES: [(&str, &str); 13] = [
    ("k_extra", "extra"),
    ("k_extra_two", "extra_two"),
    ("k_extra_pointer", "extra_pointer"),
    ("k_missing_unused", "missing_unused"),
    ("k_missing_pointer_unused", "missing_pointer_unused"),
    ("k_int_param", "int_param"),
    ("k_half2_param", "half2_param"),
    ("k_uint2_param", "uint2_param"),
    ("k_int_return", "int_return"),
    ("k_pair_for_floats", "pair_for_floats"),
    ("k_uints_for_floats", "uints_for_floats"),
    ("k_bytes_extra", "bytes_extra"),
    ("k_void_for_value", "void_for_value"),
];

/// `linked_sample` reads between the last texel and the first, which its sampler wraps to, and
/// between each two that follow.
fn that_samples() -> Vec<(String, LinkedRun)> {
    let texels = (0..4).flat_map(|x| [x as f32 * 2.0, 1.0, 8.0 - x as f32 * 4.0, 0.5]);
    let run = LinkedRun {
        linked: vec![Linked::named("linked_sample")],
        second: Second::Texels(texels.map(f32::to_bits).collect()),
        words: 16,
        ..LinkedRun::new("linked_visible_sampling", 4)
    };
    vec![("a-row".to_owned(), run)]
}

fn of_other_types() -> Vec<(String, LinkedRun)> {
    let arguments: Vec<u32> = [2.0f32, 3.0, 4.0, 5.0].map(f32::to_bits).to_vec();
    let run = |&(entry, function): &(&'static str, &'static str)| {
        let run = LinkedRun {
            linked: vec![Linked::named(function)],
            second: Second::Words(arguments.clone()),
            words: 2,
            ..LinkedRun::new(entry, 1)
        };
        (function.to_owned(), run)
    };
    OTHER_TYPES.iter().map(run).collect()
}

/// The fixture's one constant, `scale`, at 3.
fn scale() -> Vec<ConstantValue> {
    vec![ConstantValue {
        at: ConstantAt::Index(0),
        data_type: DataType::Float,
        bytes: 3.0f32.to_le_bytes().to_vec(),
    }]
}

fn under_another_name() -> Vec<(String, LinkedRun)> {
    let run = |entry, name, made| LinkedRun {
        linked: vec![Linked {
            made,
            ..Linked::named(name)
        }],
        ..LinkedRun::new(entry, THREADS)
    };
    let caller = "linked_specialized_caller";
    let custom = |values| MadeBy::Specialized("custom_fn", values);
    let runs = [
        ("base-of-3", run(caller, "base_fn", custom(scale()))),
        ("derived-of-3", run(caller, "derived_fn", custom(scale()))),
        ("guarded-of-3", run(caller, "guarded_fn", custom(scale()))),
        (
            "guarded-unset",
            run(caller, "guarded_fn", custom(Vec::new())),
        ),
        ("plain", run(caller, "plain_fn", custom(Vec::new()))),
        (
            "under-its-own-name-alone",
            run(caller, "base_fn", MadeBy::Constants(scale())),
        ),
        (
            "of-3-by-its-own-name",
            run(
                "linked_specialized_base",
                "base_fn",
                MadeBy::Constants(scale()),
            ),
        ),
        (
            "plain-by-its-own-name",
            run("linked_specialized_free", "plain_fn", MadeBy::Name),
        ),
        (
            "made-by-name-with-its-constant-unset",
            run("linked_specialized_guarded", "guarded_fn", MadeBy::Name),
        ),
    ];
    runs.map(|(site, run)| (site.to_owned(), run)).to_vec()
}

/// The two `Levels` the kernels of `exported_unread_caller` read, no two of their words alike: a
/// `uint4` gain, a `uint2` bias, and the 8 bytes that fill the structure.
const LEVELS: [u32; 16] = [
    101, 102, 103, 104, 105, 106, 107, 108, 201, 202, 203, 204, 205, 206, 207, 208,
];

fn unread_arguments() -> Vec<(String, LinkedRun)> {
    let run = |(entry, function): (&'static str, &'static str)| {
        let run = LinkedRun {
            linked: vec![Linked::named(function)],
            second: Second::Words(LEVELS.to_vec()),
            ..LinkedRun::new(entry, THREADS)
        };
        (function.to_owned(), run)
    };
    [
        ("exported_unread_between", "unread_between"),
        ("exported_unread_level", "unread_level"),
        ("exported_unread_all", "unread_all"),
    ]
    .map(run)
    .to_vec()
}

/// The group `sums` holds the functions at entries 0 and 1 of the table, `products` the one at 2.
fn by_group() -> Vec<(String, LinkedRun)> {
    let linked = ["group_add", "group_less", "group_times"].map(Linked::named);
    let run = |groups| LinkedRun {
        linked: linked.to_vec(),
        groups,
        tables: vec![vec![Some(0), Some(1), Some(2)]],
        second: Second::Table(0),
        ..LinkedRun::new("called_by_group", THREADS)
    };
    let stated = vec![("sums", vec![0, 1]), ("products", vec![2])];
    [
        ("groups-stated", run(stated)),
        ("no-groups", run(Vec::new())),
    ]
    .map(|(site, run)| (site.to_owned(), run))
    .to_vec()
}

/// The table holds the two functions that take a ray and return a hit, in either order.
fn structures_returned() -> Vec<(String, LinkedRun)> {
    let linked = ["rs_aimed", "rs_twice", "rs_thrice"].map(Linked::named);
    let run = |entries: [usize; 2]| LinkedRun {
        linked: linked.to_vec(),
        tables: vec![entries.map(Some).to_vec()],
        second: Second::Table(0),
        ..LinkedRun::new("bounced_structs", THREADS)
    };
    [("in-order", run([1, 2])), ("the-other-order", run([2, 1]))]
        .map(|(site, run)| (site.to_owned(), run))
        .to_vec()
}

/// `visible_table_dispatch` calls the entries of a table of the linked functions, in their order,
/// and `visible_pointer_dispatch` refers to `table_add` and `table_mul` by name.
fn compiled_to_a_binary() -> Vec<(String, LinkedRun)> {
    let (named, binary) = (Linked::named, Linked::binary);
    let called = |linked: Vec<Linked>| LinkedRun {
        tables: vec![(0..linked.len()).map(Some).collect()],
        linked,
        second: Second::Table(0),
        ..LinkedRun::new("visible_table_dispatch", THREADS)
    };
    let referred = |linked| LinkedRun {
        linked,
        call_stack: Some(2),
        ..LinkedRun::new("visible_pointer_dispatch", THREADS)
    };
    let of_one_name = Linked {
        made: MadeBy::Specialized("table_add", Vec::new()),
        ..binary("table_mul")
    };
    let (add, mul) = ("table_add", "table_mul");
    let runs = [
        (
            "table/beside-a-function",
            called(vec![named(add), binary(mul)]),
        ),
        ("table/alone", called(vec![binary(mul), binary(add)])),
        (
            "table/in-both-lists",
            called(vec![named(add), binary(add), binary(mul)]),
        ),
        (
            "table/two-of-one-name",
            called(vec![named(add), of_one_name.clone()]),
        ),
        (
            "reference/in-both-lists",
            referred(vec![named(add), named(mul), of_one_name]),
        ),
        (
            "reference/binary-alone",
            referred(vec![named(add), binary(mul)]),
        ),
    ];
    runs.map(|(site, run)| (site.to_owned(), run)).to_vec()
}

/// `visible_table_dispatch` over a table of every function its state links or was given after, in
/// that order. No run but the one Metal refuses names `table_half`: while a function compiled to a
/// binary lives, Metal's `newFunctionWithName:` answers that one.
fn added_to_a_state() -> Vec<(String, LinkedRun)> {
    let (named, binary) = (Linked::named, Linked::binary);
    let called = |linked: Vec<Linked>, added: Vec<Vec<Linked>>| {
        let entries = linked.len() + added.iter().flatten().count();
        LinkedRun {
            tables: vec![(0..entries).map(Some).collect()],
            linked,
            added,
            second: Second::Table(0),
            ..LinkedRun::new("visible_table_dispatch", THREADS)
        }
    };
    let (add, mul, sub) = ("table_add", "table_mul", "table_sub");
    let runs = [
        ("one", called(vec![named(add)], vec![vec![binary(mul)]])),
        (
            "two-in-two-calls",
            called(vec![named(add)], vec![vec![binary(mul)], vec![binary(sub)]]),
        ),
        (
            "beside-a-binary",
            called(vec![named(add), binary(sub)], vec![vec![binary(mul)]]),
        ),
        (
            "linked-already",
            called(vec![named(add), named(mul)], vec![vec![binary(add)]]),
        ),
        (
            "of-a-linked-name",
            called(vec![named(add)], vec![vec![binary(add).of_another()]]),
        ),
        ("none", called(vec![named(mul)], vec![Vec::new()])),
        (
            "not-compiled-to-a-binary",
            called(vec![named(add)], vec![vec![named("table_half")]]),
        ),
    ];
    runs.map(|(site, run)| (site.to_owned(), run)).to_vec()
}

/// `visible_table_dispatch` over tables of `table_add`, whose first library adds its two arguments
/// and whose second adds 100 besides.
fn one_name_in_a_table() -> Vec<(String, LinkedRun)> {
    let called = |linked: Vec<Linked>| LinkedRun {
        tables: vec![(0..linked.len()).map(Some).collect()],
        linked,
        second: Second::Table(0),
        ..LinkedRun::new("visible_table_dispatch", THREADS)
    };
    let (add, mul) = (Linked::named("table_add"), Linked::named("table_mul"));
    let (other, binary) = (
        add.clone().of_another(),
        Linked::binary("table_add").of_another(),
    );
    [
        ("other-alone", called(vec![other, mul.clone()])),
        ("other-in-binaries", called(vec![add, binary, mul])),
    ]
    .map(|(site, run)| (site.to_owned(), run))
    .to_vec()
}

/// `linked_visible_caller`, whose `linked_scale` is one library's or the other's.
fn one_name_referred_to() -> Vec<(String, LinkedRun)> {
    let offset = Linked {
        defining: Defining::Caller,
        ..Linked::named("linked_offset")
    };
    let run = |mut linked: Vec<Linked>| {
        linked.extend([Linked::named("linked_blend"), offset.clone()]);
        LinkedRun {
            linked,
            second: Second::Output,
            call_stack: Some(2),
            ..LinkedRun::new("linked_visible_caller", THREADS)
        }
    };
    let scale = Linked::named("linked_scale");
    let binary = Linked::binary("linked_scale");
    [
        ("first", run(vec![scale.clone()])),
        ("other", run(vec![scale.clone().of_another()])),
        (
            "first-beside-the-other-in-binaries",
            run(vec![scale.clone(), binary.clone().of_another()]),
        ),
        (
            "other-beside-the-first-in-binaries",
            run(vec![scale.of_another(), binary]),
        ),
    ]
    .map(|(site, run)| (site.to_owned(), run))
    .to_vec()
}

/// The tables of [`TABLES_IN_ARGUMENT_BUFFERS`]: two orders of `table_add` (0) and `table_mul`
/// (1), the second with a null entry between them.
fn tables() -> Vec<Vec<Option<usize>>> {
    vec![vec![Some(0), Some(1)], vec![Some(1), None, Some(0)]]
}

/// Each kernel, the byte of its argument buffer that holds the first resource ID, and the two
/// tables there.
const HELD: [(&str, usize, [Option<usize>; 2]); 7] = [
    ("argument_table_dispatch", 0, [Some(0), None]),
    ("argument_table_dispatch", 0, [Some(1), None]),
    ("argument_table_dispatch", 0, [None, Some(0)]),
    ("argument_table_array_dispatch", 8, [Some(0), Some(1)]),
    ("argument_table_array_dispatch", 8, [None, Some(1)]),
    ("argument_table_select", 0, [Some(0), Some(1)]),
    ("argument_table_select", 0, [Some(1), None]),
];

fn tables_in_argument_buffers() -> Vec<(String, LinkedRun)> {
    let name = |table: Option<usize>| table.map_or("null".to_owned(), |at| at.to_string());
    let run = |&(entry, at, ids): &(&'static str, usize, [Option<usize>; 2])| {
        let run = LinkedRun {
            linked: ["table_add", "table_mul"].map(Linked::named).to_vec(),
            tables: tables(),
            second: Second::TableIds { at, tables: ids },
            ..LinkedRun::new(entry, THREADS)
        };
        (format!("{entry}/{}-{}", name(ids[0]), name(ids[1])), run)
    };
    HELD.iter().map(run).collect()
}

/// [`tables_in_argument_buffers`], two frames deep: the kernels call the function that calls the
/// table's.
fn tables_without_optimization() -> Vec<(String, LinkedRun)> {
    let mut runs = tables_in_argument_buffers();
    for (_, run) in &mut runs {
        run.call_stack = Some(2);
    }
    runs
}

fn held_in_structs() -> Vec<(String, LinkedRun)> {
    let run = |entry: &'static str| {
        let linked = [
            "struct_add",
            "struct_mul",
            "held_call",
            "held_table",
            "no_table",
        ];
        let run = LinkedRun {
            linked: linked.map(Linked::named).to_vec(),
            tables: vec![vec![Some(0), Some(1)]],
            second: match entry {
                "held_table_dispatch" => Second::Table(0),
                _ => Second::Unbound,
            },
            ..LinkedRun::new(entry, THREADS)
        };
        (entry.to_owned(), run)
    };
    [
        "held_call_dispatch",
        "held_table_dispatch",
        "no_table_dispatch",
    ]
    .map(run)
    .to_vec()
}

/// The kernels of `table_arguments`: table 0 holds the two functions each calls, and table 1
/// `argument_add` and `argument_mul`.
fn passed_on() -> Vec<(String, LinkedRun)> {
    let run = |(entry, called): (&'static str, [&'static str; 2])| {
        let [first, second] = called;
        let linked = ["argument_add", "argument_mul", first, second];
        let run = LinkedRun {
            linked: linked.map(Linked::named).to_vec(),
            tables: vec![vec![Some(2), Some(3)], vec![Some(0), Some(1)]],
            second: Second::TableIds {
                at: 0,
                tables: [Some(0), Some(1)],
            },
            call_stack: Some(2),
            ..LinkedRun::new(entry, THREADS)
        };
        (entry.to_owned(), run)
    };
    [
        ("table_argument_dispatch", ["through_first", "through_last"]),
        (
            "pointer_argument_dispatch",
            ["through_pointer", "through_pointer_twice"],
        ),
    ]
    .map(run)
    .to_vec()
}

/// Each kernel that calls through a pointer it chose at run time among the addresses of linked
/// functions, and what lies at its buffer index 1; and the three whose functions are the module's
/// own and not visible, which link nothing.
fn chosen_at_run_time() -> Vec<(String, LinkedRun)> {
    let linked = ["fpc_inc", "fpc_dbl", "fpc_sq"].map(Linked::named);
    let run = |entry, second| LinkedRun {
        linked: linked.to_vec(),
        tables: vec![vec![Some(0), Some(1), Some(2)]],
        second,
        ..LinkedRun::new(entry, THREADS)
    };
    [
        run("fpc_select", Second::Unbound),
        run("fpc_phi", Second::Output),
        run("fpc_loop", Second::Unbound),
        run("fpc_private_array", Second::Unbound),
        run("fpc_compare", Second::Unbound),
        run("fpc_threadgroup", Second::Unbound),
        // The words hold the pointers' own bits, which Metal gives no value, so they are not read.
        run("fpc_int_back", Second::Words(vec![0; 2 * THREADS as usize])),
        run("fpc_table_mix", Second::Table(0)),
        run("fpc_table_store", Second::Table(0)),
        // Four calls deep at most, on a stack of eight.
        LinkedRun {
            linked: ["fpc_rec_even", "fpc_rec_odd"].map(Linked::named).to_vec(),
            recursion: Some(Recursion {
                call_stack: 8,
                depths: (0..THREADS).map(|tid| tid / 2).collect(),
            }),
            ..LinkedRun::new("fpc_recurse", THREADS)
        },
        LinkedRun::new("fpc_own_select", THREADS),
        LinkedRun::new("fpc_own_private_array", THREADS),
        LinkedRun::new("fpc_own_compare", THREADS),
    ]
    .map(|run| (run.entry.to_owned(), run))
    .to_vec()
}

/// The kernels of [`held_in_constants`] but `fpc_own_constant_pairs`, for which Metal on an M3 Max calls
/// another function than the constant names (the ledger's row of [`IN_CONSTANTS`]).
fn held_without_optimization() -> Vec<(String, LinkedRun)> {
    let mut runs = one_frame(held_in_constants());
    runs.retain(|(name, _)| name != "fpc_own_constant_pairs");
    runs
}

/// `runs` whose kernels call through one pointer, or none, a function that calls nothing: one frame
/// below the kernel, in AIR compiled without optimization too. A kernel that recurses states its own.
fn one_frame(runs: Vec<(String, LinkedRun)>) -> Vec<(String, LinkedRun)> {
    let stated = |(name, run): (String, LinkedRun)| {
        let call_stack = run.recursion.is_none().then_some(1);
        (name, LinkedRun { call_stack, ..run })
    };
    runs.into_iter().map(stated).collect()
}

/// `frames_nest88` over depths of 0 to 7, on a stack that holds eight calls and on one that holds 96.
/// Each call keeps an array of 256 bytes, so the second stack is past 24 KiB a thread.
fn on_deep_stacks() -> Vec<(String, LinkedRun)> {
    [8, 96]
        .map(|call_stack| {
            let run = LinkedRun {
                linked: vec![Linked::named("fr_nest88")],
                recursion: Some(Recursion {
                    call_stack,
                    depths: (0..THREADS).collect(),
                }),
                ..LinkedRun::new("frames_nest88", THREADS)
            };
            (format!("{call_stack}-calls"), run)
        })
        .to_vec()
}

/// The kernel that calls a table's functions through a copy of the table.
fn kept_in_a_copy() -> Vec<(String, LinkedRun)> {
    let run = LinkedRun {
        linked: ["fpc_inc", "fpc_dbl", "fpc_sq"].map(Linked::named).to_vec(),
        tables: vec![vec![Some(0), Some(1), Some(2)]],
        second: Second::Table(0),
        call_stack: Some(2),
        ..LinkedRun::new("abl_table", THREADS)
    };
    vec![(run.entry.to_owned(), run)]
}

/// The kernels that keep a table's entry in thread memory, and call it from there.
fn entry_kept() -> Vec<(String, LinkedRun)> {
    let run = |entry: &'static str| LinkedRun {
        linked: ["fpc_inc", "fpc_dbl", "fpc_sq"].map(Linked::named).to_vec(),
        tables: vec![vec![Some(0), Some(1), Some(2)]],
        second: Second::Table(0),
        call_stack: Some(2),
        ..LinkedRun::new(entry, THREADS)
    };
    ["abs_entry", "abs_entry_in_struct"]
        .map(|entry| (entry.to_owned(), run(entry)))
        .to_vec()
}

/// The kernel that compares a table's entry with none, and calls none: over a table of empty entries
/// where the pipeline links nothing, and over one that holds `fpc_inc` at every other place.
fn entry_compared() -> Vec<(String, LinkedRun)> {
    let run = |linked: Vec<Linked>, held: Option<usize>| LinkedRun {
        linked,
        tables: vec![vec![held, None, held, None]],
        second: Second::Table(0),
        ..LinkedRun::new("fpc_own_table_entry", THREADS)
    };
    vec![
        ("no-function-linked".to_owned(), run(Vec::new(), None)),
        (
            "one-linked".to_owned(),
            run(vec![Linked::named("fpc_inc")], Some(0)),
        ),
    ]
}

/// Each kernel that starts a recursion through functions that pass on a function pointer or two
/// tables, three calls deep at most on a stack of eight, and the one that chooses a table.
fn passed_down() -> Vec<(String, LinkedRun)> {
    let run = |entry, recursive, second| LinkedRun {
        tables: vec![vec![Some(0), Some(1), Some(2)], vec![Some(2), Some(0)]],
        second,
        linked: ["fpp_inc", "fpp_dbl", "fpp_sq", recursive]
            .map(Linked::named)
            .to_vec(),
        recursion: Some(Recursion {
            call_stack: 8,
            depths: (0..THREADS).map(|tid| tid / 2).collect(),
        }),
        ..LinkedRun::new(entry, THREADS)
    };
    [
        run("fpp_walk_dispatch", "fpp_walk", Second::Unbound),
        run("fpp_swap_dispatch", "fpp_swap", Second::Unbound),
        run("fpp_pick_dispatch", "fpp_pick", Second::Unbound),
        run(
            "fpp_tables_dispatch",
            "fpp_tables",
            Second::TableIds {
                at: 0,
                tables: [Some(0), Some(1)],
            },
        ),
        run("fpp_table_or_none_dispatch", "fpp_tables", Second::Table(0)),
        LinkedRun {
            recursion: None,
            ..run("fpp_either_table", "fpp_tables", Second::Table(0))
        },
    ]
    .map(|run| (run.entry.to_owned(), run))
    .to_vec()
}

/// Each kernel that calls through a pointer a program-scope constant holds: of linked functions, and
/// of the module's own, which link nothing.
fn held_in_constants() -> Vec<(String, LinkedRun)> {
    let linked = ["fpc_inc", "fpc_dbl", "fpc_sq"].map(Linked::named);
    let of_linked = |entry| LinkedRun {
        linked: linked.to_vec(),
        ..LinkedRun::new(entry, THREADS)
    };
    [
        of_linked("fpc_constant_table"),
        of_linked("fpc_constant_steps"),
        LinkedRun::new("fpc_own_constant_table", THREADS),
        LinkedRun::new("fpc_own_constant_pairs", THREADS),
        LinkedRun::new("fpc_own_constant_gaps", THREADS),
        LinkedRun::new("fpc_own_constant_matches", THREADS),
    ]
    .map(|run| (run.entry.to_owned(), run))
    .to_vec()
}

/// The word thread `tid` finds in the buffer the constant of `unspecialized_gate` gates.
fn extra() -> Vec<u32> {
    (0..THREADS).map(|tid| 0x100 + tid).collect()
}

fn unset_constants() -> Vec<(String, LinkedRun)> {
    let (guarded, gate) = ("unspecialized_guarded", "unspecialized_gate");
    let run = |entry, made| LinkedRun {
        made,
        second: match entry {
            "unspecialized_gate" => Second::Words(extra()),
            _ => Second::Unbound,
        },
        ..LinkedRun::new(entry, THREADS)
    };
    let set = |index, data_type, bytes: &[u8]| {
        MadeBy::Constants(vec![ConstantValue {
            at: ConstantAt::Index(index),
            data_type,
            bytes: bytes.to_vec(),
        }])
    };
    let none = || MadeBy::Constants(Vec::new());
    // `unspecialized_gate` reads its constant itself, whose value is undefined unset, so that run
    // makes the pipeline alone.
    let gate_unset = LinkedRun {
        threads: 0,
        ..run(gate, none())
    };
    let runs = [
        ("guarded/unset", run(guarded, none())),
        (
            "guarded/set",
            run(guarded, set(0, DataType::UInt, &5u32.to_le_bytes())),
        ),
        ("gate/unset", gate_unset),
        ("gate/set", run(gate, set(1, DataType::Bool, &[1]))),
    ];
    runs.map(|(site, run)| (site.to_owned(), run)).to_vec()
}

fn overlapping_slots() -> Vec<(String, LinkedRun)> {
    let at = |slot: u32| {
        let run = LinkedRun {
            made: MadeBy::Constants(vec![ConstantValue {
                at: ConstantAt::Index(0),
                data_type: DataType::UInt,
                bytes: slot.to_le_bytes().to_vec(),
            }]),
            ..LinkedRun::new("overlapping_slots", 0)
        };
        (format!("texture-at-{slot}-beside-1"), run)
    };
    [0, 1, 2].map(at).to_vec()
}

/// Every run makes the pipeline alone.
fn overlapping_arguments() -> Vec<(String, LinkedRun)> {
    let run = |entry, values| LinkedRun {
        made: MadeBy::Constants(values),
        ..LinkedRun::new(entry, 0)
    };
    let there = |index, value: bool| ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::Bool,
        bytes: vec![value.into()],
    };
    let mut runs = Vec::new();
    for entry in [
        "placed_buffers",
        "placed_unused",
        "placed_argument_buffer",
        "placed_table",
        "placed_samplers",
        "placed_texture_array",
        "placed_threadgroup",
    ] {
        for (row, first, second) in [
            ("neither", false, false),
            ("first", true, false),
            ("second", false, true),
            ("both", true, true),
        ] {
            let values = vec![there(0, first), there(1, second)];
            runs.push((format!("{entry}/{row}"), run(entry, values)));
        }
    }
    runs.push(("placed_apart".to_owned(), run("placed_apart", Vec::new())));
    for place in [None, Some(0u32), Some(1), Some(2)] {
        let entry = "placed_by_a_constant";
        let row = place.map_or("unset".to_owned(), |place| format!("at-{place}"));
        let value = place.map(|place| ConstantValue {
            at: ConstantAt::Index(2),
            data_type: DataType::UInt,
            bytes: place.to_le_bytes().to_vec(),
        });
        runs.push((
            format!("{entry}/{row}"),
            run(entry, value.into_iter().collect()),
        ));
    }
    runs
}

impl Case for LinkedFunctions {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let runs = (self.runs)();
        let mut entries: Vec<&str> = runs.iter().map(|(_, run)| run.entry).collect();
        entries.dedup();
        let mut shaders = Fixture::new(self.caller).shaders(&entries)?;
        if self.functions != self.caller {
            shaders.extend(Fixture::new(self.functions).shaders(&[self.functions])?);
        }
        if let Some(another) = self.another {
            shaders.extend(Fixture::new(another).shaders(&[another])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Fixture::new(self.caller).inputs()?;
        for mut input in Fixture::new(self.functions).inputs()? {
            input.name = format!("functions:{}", input.name);
            inputs.push(input);
        }
        if let Some(another) = self.another {
            for mut input in Fixture::new(another).inputs()? {
                input.name = format!("another:{}", input.name);
                inputs.push(input);
            }
        }
        for (site, run) in (self.runs)() {
            inputs.push(Input::bytes(format!("run:{site}"), &run.fingerprint()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let caller = Fixture::new(self.caller).library(side, sites, "library")?;
        let mut functions = vec![Fixture::new(self.functions).library(side, sites, "functions")?];
        if let Some(another) = self.another {
            functions.push(Fixture::new(another).library(side, sites, "another")?);
        }
        for (site, run) in (self.runs)() {
            let outcome: LinkedOutcome = call(
                sites,
                &format!("{site}/run"),
                side.linked_run(caller, &functions, &run),
                |_| Value::Absent,
            )?;
            sites.push(outcome.node(site));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::call_frames::{Library, Pipeline};
    use crate::transcript::Node;

    /// Each run's pipeline states a stack that holds its longest chain of calls.
    #[test]
    fn every_stack_holds_its_calls() {
        let library = |name: &'static str| {
            let bitcode = Fixture::new(name)
                .bitcode()
                .expect("a fixture that assembles");
            Library::of(&bitcode).unwrap_or_else(|why| panic!("{name}: {why}"))
        };
        let mut past = Vec::new();
        for case in all() {
            let caller = library(case.caller);
            let functions = [Some(case.functions), case.another].map(|name| name.map(library));
            let functions = functions.each_ref().map(Option::as_ref);
            for (site, run) in (case.runs)() {
                let held = Pipeline::run_holds(&caller, &functions, &run);
                past.extend(held.err().map(|why| format!("{}/{site}: {why}", case.name)));
            }
        }
        assert!(past.is_empty(), "{past:#?}");
    }

    /// What Metal's recording of `case` holds at `run`: its words, or `None` where the creation
    /// was refused.
    fn recorded(root: &Node, run: &str, buffer: &str) -> Option<Vec<u32>> {
        let node = (root.child(run)).unwrap_or_else(|| panic!("no {run}"));
        let refused = node
            .child("creation-refused")
            .expect("the creation's answer");
        if refused.observed.value == Value::Bool(true) {
            return None;
        }
        let words = node.child(buffer).expect("the words");
        let Value::Bytes(bytes) = &words.observed.value else {
            panic!("{run}: not bytes");
        };
        let words = bytes.as_chunks::<4>().0.iter();
        Some(words.map(|word| u32::from_le_bytes(*word)).collect())
    }

    /// The words each thread writes by `word`.
    fn each(word: impl Fn(u32) -> u32) -> Option<Vec<u32>> {
        Some((0..THREADS).map(word).collect())
    }

    /// The same of `float`s.
    fn floats(value: impl Fn(f32) -> f32) -> Option<Vec<u32>> {
        each(|tid| value(tid as f32).to_bits())
    }

    /// What Metal answers a run, worked out from the fixtures.
    fn expected(case: &str, site: &str, buffer: &str) -> Option<Vec<u32>> {
        match (case, site) {
            (BY_NAME, "one-unresolved") => None,
            (BY_NAME, _) if buffer == "second" => floats(|x| x * 0.5 + 1.0),
            (BY_NAME, _) => each(|x| x * 3 + (x & 7)),
            (OF_OTHER_TYPES, _) => {
                let word = match site {
                    "extra_two" => 0x4000_0000,
                    "int_param" => 0x4e80_8000,
                    "half2_param" => 0x4084_0000,
                    "uint2_param" | "uints_for_floats" => 0x4f00_4000,
                    "bytes_extra" => 0x4040_0000,
                    "void_for_value" => 7,
                    _ => 0x40a0_0000,
                };
                Some(vec![word, 0x5e47])
            }
            (THAT_SAMPLES, _) => {
                let sampled = [
                    [3.0, 1.0, 2.0, 0.5],
                    [1.0, 1.0, 6.0, 0.5],
                    [3.0, 1.0, 2.0, 0.5],
                    [5.0, 1.0, -2.0, 0.5],
                ];
                Some(sampled.concat().into_iter().map(f32::to_bits).collect())
            }
            (UNDER_ANOTHER_NAME, "base-of-3" | "of-3-by-its-own-name") => {
                floats(|x| (x + 5.0) * 3.0 + 1.0)
            }
            (UNDER_ANOTHER_NAME, "derived-of-3") => floats(|x| (x + 5.0) * 6.0),
            (UNDER_ANOTHER_NAME, "guarded-of-3") => floats(|x| (x + 5.0) * 3.0),
            (UNDER_ANOTHER_NAME, "guarded-unset") => floats(|x| x + 4.0),
            (UNDER_ANOTHER_NAME, "plain" | "plain-by-its-own-name") => floats(|x| x + 7.0),
            (UNDER_ANOTHER_NAME, _) => None,
            (COMPILED_TO_A_BINARY, "table/beside-a-function" | "table/two-of-one-name") => {
                each(|x| if x % 2 == 0 { x + 3 } else { x * 3 })
            }
            (COMPILED_TO_A_BINARY, "table/alone") => {
                each(|x| if x % 2 == 0 { x * 3 } else { x + 3 })
            }
            (COMPILED_TO_A_BINARY, "table/in-both-lists") => {
                each(|x| if x % 3 == 2 { x * 3 } else { x + 3 })
            }
            (COMPILED_TO_A_BINARY, "reference/in-both-lists") => each(|x| x + 5 + x * 2),
            (ADDED_TO_A_STATE, "not-compiled-to-a-binary") => None,
            (ADDED_TO_A_STATE, _) => each(|x| {
                let (add, mul, sub) = (x + 3, x * 3, x.wrapping_sub(3));
                let entries = match site {
                    "one" => vec![add, mul],
                    "two-in-two-calls" => vec![add, mul, sub],
                    "beside-a-binary" => vec![add, sub, mul],
                    "linked-already" => vec![add, mul, add],
                    "of-a-linked-name" => vec![add, add + 100],
                    _ => vec![mul],
                };
                entries[x as usize % entries.len()]
            }),
            (ONE_NAME_IN_A_TABLE, "other-alone") => {
                each(|x| if x % 2 == 0 { x + 103 } else { x * 3 })
            }
            (ONE_NAME_IN_A_TABLE, _) => each(|x| [x + 3, x + 103, x * 3][x as usize % 3]),
            (ONE_NAME_REFERRED_TO, _) if buffer == "second" => floats(|x| x * 0.5 + 1.0),
            (ONE_NAME_REFERRED_TO, "first" | "first-beside-the-other-in-binaries") => {
                each(|x| x * 3 + (x & 7))
            }
            (ONE_NAME_REFERRED_TO, _) => each(|x| x + 100),
            (HELD_IN_STRUCTS, "held_call_dispatch") => each(|x| match x % 2 {
                1 => x + 5 + (x << 16),
                _ => x * 5 + ((x * 3) << 16),
            }),
            (HELD_IN_STRUCTS, "held_table_dispatch") => each(|x| {
                let called = if x % 2 == 1 { x * 5 } else { x + 5 };
                called + (2 << 12) + ((x * 3) << 16)
            }),
            (HELD_IN_STRUCTS, _) => each(|x| !(x * 7)),
            (PASSED_ON, "table_argument_dispatch") => each(|x| match x % 2 {
                0 => x + 3,
                _ => x * 3 + 0x100,
            }),
            (PASSED_ON, _) => each(|x| {
                let op = |a: u32, b: u32| if (x >> 1) & 1 == 0 { a + b } else { a * b };
                match x % 2 {
                    0 => op(x, 5),
                    _ => op(op(x, 5), 7),
                }
            }),
            (CHOSEN | CHOSEN_PLAIN, _) => each(|x| chosen(site, buffer, x)),
            // `called_by_group`, whose groups change no answer.
            (BY_GROUP, _) => each(|x| {
                let call = |entry: u32, a: u32, b: u32| match entry {
                    0 => a.wrapping_add(b),
                    1 => a.wrapping_sub(b),
                    _ => a.wrapping_mul(b),
                };
                let word = call(x & 1, x * 100, 3).wrapping_add(x * 1000);
                let word = word ^ (call(x % 3, word, 7).wrapping_add(1) << 1);
                word.wrapping_add(call((x >> 1) % 3, word, x))
            }),
            (UNREAD_ARGUMENTS, "unread_between") => each(|x| x * 3 + 205),
            (UNREAD_ARGUMENTS, "unread_level") => each(|x| x * 203 + 206),
            (UNREAD_ARGUMENTS, _) => each(|x| x + 41),
            (ON_DEEP_STACKS, _) => each(|x| {
                // `fr_nest88`: each call's words, of its own depth, times their places.
                (0..=x).fold(0, |sum, n| {
                    (0..64).fold(sum, |sum: u32, j| {
                        let word = n * 64 + ((j * 7 + n) & 7) * 8 + ((j * 5 + n) & 7);
                        sum.wrapping_add(word * (j + 1))
                    })
                })
            }),
            (IN_CONSTANTS | IN_CONSTANTS_PLAIN, _) => each(|x| in_constants(site, x)),
            (KEPT_IN_A_COPY, _) | (ENTRY_KEPT, "abs_entry") => each(|x| op(x % 3, x)),
            (ENTRY_KEPT, _) => each(|x| op(x % 3, x) + 100 * (x & 1)),
            (ENTRY_COMPARED, "one-linked") => each(|x| if x % 2 == 0 { 7 } else { 40 + x }),
            (ENTRY_COMPARED, _) => each(|x| 40 + x),
            (PASSED_DOWN, "fpp_either_table") => each(|x| match x % 2 {
                0 => 90 + x,
                _ => op(x % 3, x),
            }),
            (PASSED_DOWN, _) => each(|x| passed_on(site, x / 2, x % 2)),
            (UNSET_CONSTANTS, "guarded/unset") => each(|_| 7),
            (UNSET_CONSTANTS, "guarded/set") => each(|_| 5),
            (UNSET_CONSTANTS, "gate/set") => Some(extra()),
            (STRUCTURES_RETURNED, _) => each(|x| {
                // `rs_twice` at an entry, or `rs_thrice`: a ray's three words and its `far`.
                let twice = if site == "in-order" { 0 } else { 1 };
                let hit = |entry: u32, [a, b, c, far]: [u32; 4]| match entry == twice {
                    true => [a * 2, b * 2, c * 2, far + 5],
                    false => [c * 3, a * 3, b * 3, far + a],
                };
                let aimed = |a: u32, b: u32| [a, b, a + b, a * b + 1];
                let [a, b, c, far] = hit(x & 1, aimed(x + 1, 7));
                let [a, b, c, far] = hit(x >> 1 & 1, [a + 1, b + 1, c + 1, far]);
                a + 100 * b + 10_000 * c + 1_000_000 * (far + aimed(c, far)[2])
            }),
            _ => None,
        }
    }

    /// What `fpc_inc`, `fpc_dbl` or `fpc_sq`, by `function`, returns.
    fn op(function: u32, x: u32) -> u32 {
        match function {
            0 => x + 1,
            1 => x * 2,
            _ => x * x,
        }
    }

    /// What thread `x` of an [`IN_CONSTANTS`] kernel writes.
    fn in_constants(site: &str, x: u32) -> u32 {
        match site {
            "fpc_constant_steps" => op(x % 3, x) + (x / 2 % 3 + 1) * 100,
            "fpc_own_constant_pairs" => match x >> 1 & 1 {
                0 => op(x & 1, x) + 10,
                // The second pair holds `own_sq` and `own_inc`; Metal calls the first at either
                // index (known-gaps-rt.tsv).
                _ => op(2, x) + 20,
            },
            "fpc_own_constant_gaps" => match x & 3 {
                0 => op(0, x) + 2000,
                2 => op(2, x),
                _ => 1000,
            },
            // The table's function and the one the gaps hold, and two functions that differ.
            "fpc_own_constant_matches" => {
                u32::from(matches!((x % 3, x >> 1 & 3), (0, 0) | (2, 2))) + 2
            }
            _ => op(x % 3, x),
        }
    }

    /// What a [`PASSED_DOWN`] kernel's thread writes that starts at depth `n`, `odd` for an odd
    /// thread.
    fn passed_on(site: &str, n: u32, odd: u32) -> u32 {
        let start = 2 - 2 * odd;
        match site {
            "fpp_walk_dispatch" => {
                // Each call's function, and what it calls it with: the depth, and 5 at the end.
                let called = |depth: u32| if depth == n { start } else { (depth + 1) % 3 };
                (1..=n).fold(op(called(0), 5), |rest, depth| {
                    op(called(depth), depth) + 3 * rest
                })
            }
            "fpp_swap_dispatch" => {
                let called = |depth: u32| if (n - depth) % 2 == 0 { 1 } else { start };
                let last = op(called(0), 3) + if called(0) == 1 { 1000 } else { 0 };
                (1..=n).fold(last, |rest, depth| op(called(depth), depth) + 7 * rest)
            }
            "fpp_tables_dispatch" => (0..=n).fold(0, |rest, depth| {
                let function = match (n - depth) % 2 {
                    0 => depth % 3,
                    _ => [2, 0][depth as usize % 2],
                };
                op(function, depth) + 3 * rest
            }),
            "fpp_table_or_none_dispatch" => (0..=n).fold(0, |rest, depth| match (n - depth) % 2 {
                0 => op(depth % 3, depth) + 3 * rest,
                _ => 40 + 3 * rest,
            }),
            _ => match n {
                0 => op(1, 0),
                // The first call finds no function for the next at depth 1, and `fpp_inc` at 2,
                // whose call finds none; at 3 it finds `fpp_sq`.
                1 => op(1, 1) + 5 * 500,
                2 => op(1, 2) + 5 * (op(0, 1) + 5 * 500),
                _ => op(1, 3) + 5 * (op(2, 2) + 5 * (op(0, 1) + 5 * 500)),
            },
        }
    }

    /// What thread `x` of a [`CHOSEN`] kernel writes.
    fn chosen(site: &str, buffer: &str, x: u32) -> u32 {
        let even = |other: u32| if x % 2 == 1 { 0 } else { other };
        match site {
            "fpc_select" | "fpc_own_select" => op(even(1), x),
            "fpc_phi" if buffer == "second" => 10 + x % 3,
            "fpc_phi" => op(x % 3, x + 5),
            "fpc_loop" => {
                (0..4)
                    .fold((0, x), |(function, x), _| {
                        let x = op(function, x);
                        (1 - x % 2, x)
                    })
                    .1
            }
            "fpc_private_array" | "fpc_own_private_array" => op(x % 3, x),
            "fpc_compare" | "fpc_own_compare" => {
                let [f, g] = [x % 4 % 3, x / 4 % 4 % 3];
                u32::from(f == g) + 2 * u32::from(f == 0) + 4 + 8 * u32::from(g == 2)
            }
            "fpc_threadgroup" => op(even(2), x),
            "fpc_recurse" => {
                // Each call adds its depth, twice it in `fpc_rec_odd`, and goes on through the
                // same function where bit 1 of the depth is clear, else through the other.
                (1..=x / 2)
                    .rev()
                    .fold((x % 2, 0), |(odd, sum), depth| {
                        (odd ^ (depth >> 1 & 1), sum + (1 + odd) * depth)
                    })
                    .1
            }
            "fpc_int_back" => op(1 - even(1), x),
            "fpc_table_mix" => {
                let entry = x % 3;
                let called = if x & 4 != 0 { entry } else { 2 };
                op(called, x) + 1000 * u32::from(entry == 0) + 2000 * u32::from(called == 2)
            }
            _ => op(if x & 2 == 0 { x % 3 } else { 2 }, x),
        }
    }

    /// Entry `at` of the table `table`, called with `(tid, k)`, as the kernels' `call_entry` does.
    fn called(table: Option<usize>, at: u32, tid: u32, k: u32) -> u32 {
        let Some(table) = table else {
            return 0xffff_ffff;
        };
        let entries = &tables()[table];
        match entries[at as usize % entries.len()] {
            None => 0xffff_fffd,
            Some(0) => tid + k,
            Some(_) => tid * k,
        }
    }

    /// Metal's words are the ones each run's functions give, and it refuses the runs that leave a
    /// reference or a constant without its function or value.
    #[test]
    fn metals_words_are_the_functions() {
        for case in all() {
            let recording = crate::recording::read(case.name).unwrap_or_else(|why| panic!("{why}"));
            let root = &recording.answers[0].outcomes[0].transcript.root;
            for (at, (site, run)) in (case.runs)().into_iter().enumerate() {
                let label = format!("{}: {site}", case.name);
                if case.name == OVERLAPPING_SLOTS {
                    let node = root.child(&site).expect("the run");
                    let refused = node.child("creation-refused").expect("the creation");
                    let overlaps = Value::Bool(site == "texture-at-1-beside-1");
                    assert_eq!(refused.observed.value, overlaps, "{label}");
                    continue;
                }
                if run.threads == 0 {
                    let node = root.child(&site).expect("the run");
                    let refused = node.child("creation-refused").expect("the creation");
                    let refuses = match site.split_once('/') {
                        Some(("placed_by_a_constant", row)) => row != "at-2",
                        Some((_, row)) => case.name == OVERLAPPING_ARGUMENTS && row == "both",
                        None => false,
                    };
                    assert_eq!(refused.observed.value, Value::Bool(refuses), "{label}");
                    assert!(node.child("words").is_none(), "{label}");
                    continue;
                }
                let want = match case.name {
                    TABLES_IN_ARGUMENT_BUFFERS | TABLES_PLAIN => each(|tid| {
                        let (entry, _, tables) = HELD[at];
                        match entry {
                            "argument_table_dispatch" => called(tables[0], tid, tid, 3),
                            "argument_table_array_dispatch" => {
                                called(tables[(tid & 1) as usize], tid >> 1, tid, 5)
                            }
                            _ => called(tables[(!tid & 1) as usize], tid >> 1, tid, 7),
                        }
                    }),
                    name => expected(name, &site, "words"),
                };
                assert_eq!(recorded(root, &site, "words"), want, "{label}");
                if run.second == Second::Output {
                    let want = expected(case.name, &site, "second");
                    assert_eq!(recorded(root, &site, "second"), want, "{label}");
                }
            }
        }
    }
}
