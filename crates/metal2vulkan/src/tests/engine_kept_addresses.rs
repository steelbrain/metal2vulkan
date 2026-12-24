//! The buffer slots whose address a function may keep (`Device::kept_buffer_addresses`): one
//! kernel for each way it keeps one, and one for each use that keeps none, on three vendors'
//! profiles, whose answers are the same. A consumer that moves a buffer reads a clear bit as proof
//! that no dispatch left an address of it anywhere, so each way has a kernel here that is red
//! where the answer misses it.

use crate::device::Device;
use crate::error::Error;
use crate::library::Library;
use crate::pipeline::testing::{device, engine_fixture, llvm_assemble_text};
use crate::pipeline::{FunctionDescriptor, LinkedFunctions, LoweringInputs, StageEntries};
use crate::Budget;

/// The profiles every answer is asked on.
const PROFILES: [&str; 3] = [
    "moltenvk-m3",
    "nvidia-rtx5080-laptop",
    "amd-780m-hawkpoint-radv",
];

/// The slots `kernel` of `library` may keep the address of, on `device`, asked twice of the same
/// entries.
fn kept(device: &Device, library: &Library, kernel: &str) -> Result<u32, Error> {
    let function = FunctionDescriptor::new(library.function(kernel).expect(kernel));
    let (inputs, entries) = (LoweringInputs::new(), StageEntries::new());
    let ask = || device.kept_buffer_addresses(&function, &inputs, &Budget::standard(), &entries);
    let first = ask()?;
    assert_eq!(ask()?, first, "{kernel}: asked again");
    Ok(first)
}

/// A module of kernels named by `kernels`, each with its body, and `rest` (helpers, declarations)
/// beside them. Every kernel takes three `device` buffers `%a`, `%b` and `%c` at slots 0 to 2,
/// threadgroup memory `%t` at threadgroup index 0, a table `%u` of three `device` buffers at slots
/// 3 to 5, and its thread's position `%i`.
fn module(kernels: &[(&str, &str)], rest: &str) -> Library {
    let mut text = String::from(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

"#,
    );
    let mut entries = Vec::new();
    for (at, (name, body)) in (100..).zip(kernels) {
        text += &format!(
            "define void @{name}(ptr addrspace(1) noundef %a, ptr addrspace(1) noundef %b, ptr addrspace(1) noundef %c, ptr addrspace(3) noundef %t, ptr noundef %u, i32 noundef %i) {{\n{body}  ret void\n}}\n\n"
        );
        text += &format!("!{at} = !{{ptr @{name}, !1, !2}}\n\n");
        entries.push(format!("!{at}"));
    }
    text += rest;
    text += &format!("\n!air.kernel = !{{{}}}\n", entries.join(", "));
    let buffer = |param: u32, slot: u32, count: u32, space: u32, name: &str| {
        format!(
            "!{{i32 {param}, !\"air.buffer\", !\"air.location_index\", i32 {slot}, i32 {count}, !\"air.read_write\", !\"air.address_space\", i32 {space}, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"{name}\"}}\n"
        )
    };
    text += "!1 = !{}\n!2 = !{!3, !4, !5, !6, !7, !8}\n";
    for (id, argument) in [
        (3, buffer(0, 0, 1, 1, "a")),
        (4, buffer(1, 1, 1, 1, "b")),
        (5, buffer(2, 2, 1, 1, "c")),
        (6, buffer(3, 0, 1, 3, "t")),
        (7, buffer(4, 3, 3, 1, "u")),
    ] {
        text += &format!("!{id} = {argument}");
    }
    text += r#"!8 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!air.version = !{!93}
!air.language_version = !{!94}
!93 = !{i32 2, i32 8, i32 0}
!94 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    Library::from_air(&llvm_assemble_text(&text)).expect("the kernels decode")
}

/// Each `(kernel, body, kept slots)` of `cases`, in one module with `rest`, on each profile.
fn answers(cases: &[(&str, &str, u32)], rest: &str) {
    let kernels: Vec<_> = (cases.iter())
        .map(|&(name, body, _)| (name, body))
        .collect();
    let library = module(&kernels, rest);
    for stem in PROFILES {
        let device = device(stem);
        for &(kernel, _, want) in cases {
            let kept = kept(&device, &library, kernel).unwrap_or_else(|e| {
                panic!("{stem}: {kernel}: {e}");
            });
            assert_eq!(kept, want, "{stem}: {kernel}: {kept:#b}, not {want:#b}");
        }
    }
}

/// Memory reads and writes through a pointer keep no address, whatever pointer it is: at an offset,
/// chosen between two buffers, chosen between a buffer and an address loaded from memory, or an
/// element of a table; nor does a comparison, an atomic, a copy of the memory, or a pointer held in
/// the function's own memory and loaded back. An address loaded from one buffer and stored into
/// another is no bound slot's.
#[test]
fn a_use_through_a_pointer_keeps_no_address() {
    answers(
        &[
            ("unused", "", 0),
            (
                "accessed",
                "  %x = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %a, i64 %x
  %v = load i32, ptr addrspace(1) %p, align 4
  %q = getelementptr inbounds i32, ptr addrspace(1) %b, i64 %x
  store i32 %v, ptr addrspace(1) %q, align 4
",
                0,
            ),
            (
                "compared",
                "  %x = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %a, i64 %x
  %same = icmp eq ptr addrspace(1) %p, %b
  %v = zext i1 %same to i32
  store i32 %v, ptr addrspace(1) %c, align 4
",
                0,
            ),
            (
                "chosen",
                "  %z = icmp eq i32 %i, 0
  %p = select i1 %z, ptr addrspace(1) %a, ptr addrspace(1) %b
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %c, align 4
",
                0,
            ),
            (
                "chosen_beside_a_loaded_address",
                "  %z = icmp eq i32 %i, 0
  %held = load ptr addrspace(1), ptr addrspace(1) %b, align 8
  %p = select i1 %z, ptr addrspace(1) %a, ptr addrspace(1) %held
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %c, align 4
",
                0,
            ),
            (
                "a_table_accessed",
                "  %e = getelementptr inbounds ptr addrspace(1), ptr %u, i64 1
  %p = load ptr addrspace(1), ptr %e, align 8
  store i32 %i, ptr addrspace(1) %p, align 4
",
                0,
            ),
            (
                "updated",
                "  %v = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %a, i32 1, i32 0, i32 2, i1 true)
  store i32 %v, ptr addrspace(1) %b, align 4
",
                0,
            ),
            (
                "copied",
                "  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %b, ptr addrspace(1) align 4 %a, i64 64, i1 false)
",
                0,
            ),
            (
                "held_in_private_memory",
                "  %cell = alloca ptr addrspace(1), align 8
  store ptr addrspace(1) %a, ptr %cell, align 8
  %p = load ptr addrspace(1), ptr %cell, align 8
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %b, align 4
",
                0,
            ),
            (
                "a_loaded_address_stored",
                "  %held = load ptr addrspace(1), ptr addrspace(1) %a, align 8
  store ptr addrspace(1) %held, ptr addrspace(1) %b, align 8
",
                0,
            ),
            (
                "accessed_by_a_helper",
                "  %p = call ptr addrspace(1) @past(ptr addrspace(1) %a, i32 %i)
  store i32 %i, ptr addrspace(1) %p, align 4
",
                0,
            ),
        ],
        r#"define internal ptr addrspace(1) @past(ptr addrspace(1) %p, i32 %i) {
  %x = zext i32 %i to i64
  %q = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %x
  ret ptr addrspace(1) %q
}

declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
"#,
    );
}

/// An address that becomes an integer or is stored into memory another function may read is kept: at
/// any offset, in `device` and in threadgroup memory, by a helper, and through the function's own
/// memory. Each buffer a kept pointer may be of is, and the buffer it is stored into is not.
#[test]
fn an_address_stored_or_made_an_integer_is_kept() {
    answers(
        &[
            (
                "an_integer",
                "  %n = ptrtoint ptr addrspace(1) %a to i64
  store i64 %n, ptr addrspace(1) %c, align 8
",
                0b001,
            ),
            (
                "an_integer_s_bits_observed",
                "  %n = ptrtoint ptr addrspace(1) %b to i64
  %low = trunc i64 %n to i32
  %bits = and i32 %low, 255
  store i32 %bits, ptr addrspace(1) %c, align 4
",
                0b010,
            ),
            (
                "stored_into_a_buffer",
                "  %x = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %b, i64 %x
  store ptr addrspace(1) %p, ptr addrspace(1) %a, align 8
",
                0b010,
            ),
            (
                "stored_into_itself",
                "  store ptr addrspace(1) %c, ptr addrspace(1) %c, align 8
",
                0b100,
            ),
            (
                "stored_into_threadgroup_memory",
                "  store ptr addrspace(1) %a, ptr addrspace(3) %t, align 8
  store i32 %i, ptr addrspace(1) %b, align 4
",
                0b001,
            ),
            (
                "either_stored",
                "  %z = icmp eq i32 %i, 0
  %p = select i1 %z, ptr addrspace(1) %a, ptr addrspace(1) %b
  store ptr addrspace(1) %p, ptr addrspace(1) %c, align 8
",
                0b011,
            ),
            (
                "stored_beside_a_loaded_address",
                "  %z = icmp eq i32 %i, 0
  %held = load ptr addrspace(1), ptr addrspace(1) %b, align 8
  %p = select i1 %z, ptr addrspace(1) %a, ptr addrspace(1) %held
  store ptr addrspace(1) %p, ptr addrspace(1) %c, align 8
",
                0b001,
            ),
            (
                "stored_from_private_memory",
                "  %cell = alloca ptr addrspace(1), align 8
  store ptr addrspace(1) %a, ptr %cell, align 8
  %p = load ptr addrspace(1), ptr %cell, align 8
  store ptr addrspace(1) %p, ptr addrspace(1) %b, align 8
",
                0b001,
            ),
            (
                "stored_by_a_helper",
                "  call void @hold(ptr addrspace(1) %c, ptr addrspace(1) %b)
",
                0b100,
            ),
            (
                "a_table_s_element_stored",
                "  %e = getelementptr inbounds ptr addrspace(1), ptr %u, i64 1
  %p = load ptr addrspace(1), ptr %e, align 8
  store ptr addrspace(1) %p, ptr addrspace(1) %a, align 8
",
                0b01_0000,
            ),
        ],
        r#"define internal void @hold(ptr addrspace(1) %p, ptr addrspace(1) %to) {
  store ptr addrspace(1) %p, ptr addrspace(1) %to, align 8
  ret void
}
"#,
    );
}

/// The function's own memory copied whole into a buffer takes the address it holds along.
#[test]
fn an_address_copied_out_of_private_memory_is_kept() {
    answers(
        &[(
            "copied_out",
            "  %cell = alloca [2 x ptr addrspace(1)], align 8
  store ptr addrspace(1) %a, ptr %cell, align 8
  %second = getelementptr inbounds [2 x ptr addrspace(1)], ptr %cell, i64 0, i64 1
  store ptr addrspace(1) %a, ptr %second, align 8
  call void @llvm.memcpy.p1.p0.i64(ptr addrspace(1) align 8 %b, ptr align 8 %cell, i64 16, i1 false)
",
            0b001,
        )],
        "declare void @llvm.memcpy.p1.p0.i64(ptr addrspace(1), ptr, i64, i1)\n",
    );
}

/// The buffers a kernel encodes into an indirect command are kept: a vertex and a fragment buffer,
/// a draw's indices, and a patch draw's three. The indirect command buffer's own slot is not, as
/// the kernel records into it through a handle.
#[test]
fn a_buffer_encoded_into_an_indirect_command_is_kept() {
    let library =
        Library::from_air(&engine_fixture("icb_encodes_read_buffers")).expect("the fixture");
    for stem in PROFILES {
        let device = device(stem);
        for (kernel, want) in [
            ("icb_reads_drawn_buffers", 0b1110),
            ("icb_reads_drawn_indices", 0b10),
            ("icb_reads_drawn_patches", 0b1110),
        ] {
            let kept =
                kept(&device, &library, kernel).unwrap_or_else(|e| panic!("{stem}: {kernel}: {e}"));
            assert_eq!(kept, want, "{stem}: {kernel}: {kept:#b}, not {want:#b}");
        }
    }
}

/// An operation that may keep the pointer it takes keeps it, though the function does no more with
/// it than hand it over: the buffer set into an intersection function table's slot, and an
/// intersection's function buffer, which the functions it runs read. No state is made of either
/// kernel today; the answer does not lean on that.
#[test]
fn a_buffer_handed_to_an_operation_that_may_keep_it_is_kept() {
    let table = |declaration: &str, body: &str| {
        let text = format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @k(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %scene, ptr addrspace(1) %table) {{
{body}  ret void
}}

{declaration}
!air.kernel = !{{!0}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}}
!5 = !{{i32 2, !"air.primitive_acceleration_structure", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}}
!6 = !{{i32 3, !"air.intersection_function_table", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.arg_type_name", !"intersection_function_table<>", !"air.arg_name", !"table"}}
!air.version = !{{!93}}
!air.language_version = !{{!94}}
!93 = !{{i32 2, i32 8, i32 0}}
!94 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
        );
        Library::from_air(&llvm_assemble_text(&text)).expect("the kernel decodes")
    };
    let filled = table(
        "declare void @air.set_buffer_intersection_function_table.p1i8(ptr addrspace(1), ptr addrspace(1), i32)",
        "  call void @air.set_buffer_intersection_function_table.p1i8(ptr addrspace(1) %table, ptr addrspace(1) %b, i32 0)
  store i32 0, ptr addrspace(1) %a, align 4
",
    );
    let result = "{ i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 }";
    let callee = "@air.intersect.intersection_function_buffer.triangle_data";
    let intersected = table(
        &format!("declare {result} {callee}(<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i32, i32)"),
        &format!("  %r = call {result} {callee}(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 1.0, ptr addrspace(1) %scene, ptr addrspace(1) %b, i64 64, i64 32, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false, i32 0, i32 1)
  %d = extractvalue {result} %r, 0
  store i32 %d, ptr addrspace(1) %a, align 4
"),
    );
    for stem in PROFILES {
        let device = device(stem);
        for (what, library) in [("filled", &filled), ("intersected", &intersected)] {
            let kept =
                kept(&device, library, "k").unwrap_or_else(|e| panic!("{stem}: {what}: {e}"));
            assert_eq!(kept, 0b10, "{stem}: {what}: {kept:#b}");
        }
    }
}

/// A pointer passed to a function that is not followed answers an error, as the compile does, and
/// never a clear bit: a caller takes every slot as kept.
#[test]
fn a_function_that_is_not_followed_is_no_clear_answer() {
    let library = module(
        &[(
            "passed",
            "  call void @elsewhere(ptr addrspace(1) %a)
",
        )],
        "declare void @elsewhere(ptr addrspace(1))\n",
    );
    for stem in PROFILES {
        let answer = kept(&device(stem), &library, "passed");
        assert!(answer.is_err(), "{stem}: {answer:?}");
    }
}

/// A recursion is followed through its activations, each of which passes on another pointer: one
/// that only accesses memory keeps no address, and one whose last activation stores the pointer
/// keeps it.
#[test]
fn a_recursion_is_followed() {
    let descends = |name: &str, last: &str| {
        format!(
            r#"define internal void @{name}(ptr addrspace(1) %p, ptr addrspace(1) %to, i32 %n) {{
  %end = icmp eq i32 %n, 0
  br i1 %end, label %last, label %more
more:
  %left = sub i32 %n, 1
  %q = getelementptr inbounds i32, ptr addrspace(1) %p, i64 1
  call void @{name}(ptr addrspace(1) %q, ptr addrspace(1) %to, i32 %left)
  br label %out
last:
{last}  br label %out
out:
  ret void
}}

"#
        )
    };
    let reads = "  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %to, align 4
";
    let holds = "  store ptr addrspace(1) %p, ptr addrspace(1) %to, align 8\n";
    answers(
        &[
            (
                "recurses",
                "  call void @reads(ptr addrspace(1) %a, ptr addrspace(1) %b, i32 %i)\n",
                0,
            ),
            (
                "recurses_and_stores",
                "  call void @holds(ptr addrspace(1) %a, ptr addrspace(1) %b, i32 %i)\n",
                0b001,
            ),
        ],
        &(descends("reads", reads) + &descends("holds", holds)),
    );
}

/// A linked function's code counts as the function's own: a visible function that stores the
/// pointer it is passed keeps it for the kernel that calls it. Without that function linked, the
/// call is not followed and the answer an error.
#[test]
fn a_linked_function_s_code_counts_as_the_function_s_own() {
    let caller = module(
        &[(
            "calls",
            "  call void @keeper.MTL_VISIBLE_FN_REF(ptr addrspace(1) %b, ptr addrspace(1) %c)
  store i32 %i, ptr addrspace(1) %a, align 4
",
        )],
        r#"declare void @keeper.MTL_VISIBLE_FN_REF(ptr addrspace(1), ptr addrspace(1)) section "air.externally_defined"

!air.visible_function_references = !{!50}
!50 = !{!"air.visible_function_reference", ptr @keeper.MTL_VISIBLE_FN_REF, !"keeper"}
"#,
    );
    let keeper = module(
        &[],
        r#"define void @keeper(ptr addrspace(1) noundef %p, ptr addrspace(1) noundef %to) {
  store ptr addrspace(1) %p, ptr addrspace(1) %to, align 8
  ret void
}

!air.visible = !{!50}
!50 = !{ptr @keeper, !1, !51}
!51 = !{!52, !53}
!52 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint*", !"air.arg_name", !"p"}
!53 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"uint*", !"air.arg_name", !"to"}
"#,
    );
    let alone = FunctionDescriptor::new(caller.function("calls").expect("the kernel"));
    let linked = LinkedFunctions::new().with_function(keeper.function("keeper").expect("it"));
    let linked = alone.clone().with_linked(linked);
    for stem in PROFILES {
        let device = device(stem);
        let ask = |function: &FunctionDescriptor| {
            let (inputs, entries) = (LoweringInputs::new(), StageEntries::new());
            device.kept_buffer_addresses(function, &inputs, &Budget::standard(), &entries)
        };
        assert_eq!(ask(&linked), Ok(0b010), "{stem}: linked");
        assert!(ask(&alone).is_err(), "{stem}: not linked");
    }
}
