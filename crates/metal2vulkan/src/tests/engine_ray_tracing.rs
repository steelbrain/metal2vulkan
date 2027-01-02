//! Ray intersection lowers through `VK_KHR_ray_query`.
//!
//! Every module is written here, assembled with `llvm-as`, and compiled by the engine for every
//! committed profile. A profile with `rayQuery`, `accelerationStructure`, and `bufferDeviceAddress`
//! translates an intersector over an entry argument's acceleration structure, and `spirv-val`
//! accepts the module for that profile; a profile without them refuses it as `RayTracing`, naming
//! what is missing, at the structure's argument. Refusals the device does not decide (an
//! intersection function table, motion, reading primitive data) are the same everywhere.
//!
//! The CPU interpreter (`spirv::interp`) cannot trace rays: it has no acceleration structure and
//! reports every ray query instruction unmodelled, so what the translation computes is measured
//! on a device (the measurement plan), not here.
//!
//! A structure's instance count is the consumer's push field: it translates on every profile, and
//! the interpreter runs it over the consumer's instantiated push bytes.

use crate::budget::{Budget, SPIRV_WORDS};
use crate::device::requirements::VkFeature;
use crate::device::DeviceProfile;
use crate::error::{
    Capability, DiagName, Error, Feature, Location, LowerFamily, Needs, Unsupported,
};
use crate::library::{FunctionConstantValues, FunctionStage, Library};
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode_linked, EntryRef, LinkedSource};
use crate::pipeline::testing::{
    compile, device, engine_fixture, llvm_assemble, llvm_assemble_text, meter, HEADER,
};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::spirv::testing::committed_profiles;

/// The version metadata every module below ends with.
const VERSIONS: &str = "!air.version = !{!90}\n!air.language_version = !{!91}\n\
                        !90 = !{i32 2, i32 8, i32 0}\n!91 = !{!\"Metal\", i32 4, i32 0, i32 0}\n";

/// The features a ray query translation needs.
const RAY_FEATURES: [VkFeature; 3] = [
    VkFeature::RayQuery,
    VkFeature::AccelerationStructure,
    VkFeature::BufferDeviceAddress,
];

/// `text` (after [`HEADER`]) assembled.
fn assemble(text: &str) -> Vec<u8> {
    llvm_assemble_text(&format!("{HEADER}{text}{VERSIONS}"))
}

/// A device buffer argument at parameter and `[[buffer]]` index `i`.
fn buffer(i: u32, access: &str, name: &str) -> String {
    format!(
        "!{{i32 {i}, !\"air.buffer\", !\"air.location_index\", i32 {i}, i32 1, !\"{access}\", \
         !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, \
         !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", \
         !\"air.arg_name\", !\"{name}\"}}"
    )
}

/// An acceleration-structure argument of `level` (`primitive` or `instance`) at parameter and
/// `[[buffer]]` index `i`.
fn structure(i: u32, level: &str) -> String {
    format!(
        "!{{i32 {i}, !\"air.{level}_acceleration_structure\", !\"air.location_index\", i32 {i}, \
         i32 1, !\"air.read\", !\"air.arg_type_name\", !\"acceleration_structure<>\", \
         !\"air.arg_name\", !\"scene\"}}"
    )
}

/// The primitive-level intersector of `triangle_data` (the shape Metal compiles
/// `intersector<triangle_data>` to) with constant settings.
const TRIANGLE_DATA: &str = "{ i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 }";

/// `k(device uint *out [[buffer(0)]], primitive_acceleration_structure scene [[buffer(1)]])`:
/// one ray through the null table with `settings` (nine `i32`s and `accept_any`), storing the
/// type, distance, primitive, barycentric `u`, and front face.
fn primitive_kernel(settings: &str) -> String {
    format!(
        "define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1) {{\n  %t = call ptr \
         addrspace(1) @air.get_null_intersection_function_table()\n  %r = call {TRIANGLE_DATA} \
         @air.intersect.triangle_data(<3 x float> <float 0.0, float 0.0, float -1.0>, <3 x \
         float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 100.0, ptr addrspace(1) %1, \
         ptr addrspace(1) %t, ptr null, i64 0, {settings})\n  %ty = extractvalue {TRIANGLE_DATA} \
         %r, 0\n  store i32 %ty, ptr addrspace(1) %0, align 4\n  %d = extractvalue \
         {TRIANGLE_DATA} %r, 1\n  %db = bitcast float %d to i32\n  %p1 = getelementptr i32, ptr \
         addrspace(1) %0, i64 1\n  store i32 %db, ptr addrspace(1) %p1, align 4\n  %pr = \
         extractvalue {TRIANGLE_DATA} %r, 2\n  %p2 = getelementptr i32, ptr addrspace(1) %0, \
         i64 2\n  store i32 %pr, ptr addrspace(1) %p2, align 4\n  %b = extractvalue \
         {TRIANGLE_DATA} %r, 5\n  %u = extractelement <2 x float> %b, i64 0\n  %ub = bitcast \
         float %u to i32\n  %p3 = getelementptr i32, ptr addrspace(1) %0, i64 3\n  store i32 \
         %ub, ptr addrspace(1) %p3, align 4\n  %f = extractvalue {TRIANGLE_DATA} %r, 6\n  %fz = \
         zext i1 %f to i32\n  %p4 = getelementptr i32, ptr addrspace(1) %0, i64 4\n  store i32 \
         %fz, ptr addrspace(1) %p4, align 4\n  ret void\n}}\n\ndeclare ptr addrspace(1) \
         @air.get_null_intersection_function_table()\ndeclare {TRIANGLE_DATA} \
         @air.intersect.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), \
         ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)\n\n\
         !air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4}}\n!3 = \
         {}\n!4 = {}\n",
        buffer(0, "air.read_write", "out"),
        structure(1, "primitive"),
    )
}

/// The instanced intersector with world-space data and triangle data.
const INSTANCED: &str = "{ i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 \
                         x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x \
                         float>, <3 x float>, <3 x float> }";

/// `k(device uint *out [[buffer(0)]], device const uint *s [[buffer(1)]],
/// instance_acceleration_structure scene [[buffer(2)]], uint tid [[thread_position_in_grid]])`:
/// one ray per thread whose mask, winding, culls, forced opacity, and accept-any come from `s`
/// at run time, storing the type, instance and user ids, front face, and one coordinate of each
/// transform.
fn instanced_kernel() -> String {
    let mut body = String::from(
        "define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, i32 %3) \
         {\n",
    );
    for (k, name) in ["mask", "wind", "tcull", "gcull", "ocull", "force", "any"]
        .iter()
        .enumerate()
    {
        body.push_str(&format!(
            "  %{name}.p = getelementptr i32, ptr addrspace(1) %1, i64 {k}\n  %{name} = load \
             i32, ptr addrspace(1) %{name}.p, align 4\n"
        ));
    }
    body.push_str(&format!(
        "  %anyb = icmp ne i32 %any, 0\n  %x = uitofp i32 %3 to float\n  %o = insertelement <3 \
         x float> <float 0.0, float 0.0, float -1.0>, float %x, i64 0\n  %t = call ptr \
         addrspace(1) @air.get_null_intersection_function_table()\n  %r = call {INSTANCED} \
         @air.intersect.instancing.triangle_data.world_space_data(<3 x float> %o, <3 x float> \
         <float 0.0, float 0.0, float 1.0>, float 0.0, float 100.0, ptr addrspace(1) %2, i32 \
         %mask, ptr addrspace(1) %t, ptr null, i64 0, i32 %wind, i32 %tcull, i32 %gcull, i32 \
         %ocull, i32 %force, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 %anyb)\n"
    ));
    for (k, field) in [0, 5, 6, 8, 9, 16].iter().enumerate() {
        let value = match field {
            0 | 5 | 6 => format!("  %v{k} = extractvalue {INSTANCED} %r, {field}\n"),
            8 => format!(
                "  %f{k} = extractvalue {INSTANCED} %r, 8\n  %v{k} = zext i1 %f{k} to i32\n"
            ),
            _ => format!(
                "  %c{k} = extractvalue {INSTANCED} %r, {field}\n  %e{k} = extractelement <3 x \
                 float> %c{k}, i64 1\n  %v{k} = bitcast float %e{k} to i32\n"
            ),
        };
        body.push_str(&value);
        body.push_str(&format!(
            "  %p{k} = getelementptr i32, ptr addrspace(1) %0, i64 {k}\n  store i32 %v{k}, ptr \
             addrspace(1) %p{k}, align 4\n"
        ));
    }
    format!(
        "{body}  ret void\n}}\n\ndeclare ptr addrspace(1) \
         @air.get_null_intersection_function_table()\ndeclare {INSTANCED} \
         @air.intersect.instancing.triangle_data.world_space_data(<3 x float>, <3 x float>, \
         float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, \
         i32, i32, i32, i32, i32, i1, i1)\n\n!air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 \
         = !{{}}\n!2 = !{{!3, !4, !5, !6}}\n!3 = {}\n!4 = {}\n!5 = {}\n!6 = !{{i32 3, \
         !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", \
         !\"tid\"}}\n",
        buffer(0, "air.read_write", "out"),
        buffer(1, "air.read", "s"),
        structure(2, "instance"),
    )
}

/// Whether `p` enables every feature a ray query translation needs.
fn traces(p: &DeviceProfile) -> bool {
    let enabled = &p.fields().enabled.features;
    RAY_FEATURES.iter().all(|f| enabled.contains(f))
}

/// The refusal of `entry` of `bitcode` on every committed profile that traces rays: the same on
/// each.
fn refusal(bitcode: &[u8], entry: &str) -> Unsupported {
    let mut first: Option<Unsupported> = None;
    for (stem, p) in committed_profiles().expect("committed profiles") {
        if !traces(&p) {
            continue;
        }
        let u = match compile(bitcode, entry, &p) {
            Err(Error::Unsupported(u)) => u,
            Err(other) => panic!("{entry} on {stem}: {other}"),
            Ok(_) => panic!("{entry} on {stem}: compiled"),
        };
        match &first {
            Some(f) => assert_eq!(&u, f, "{entry} on {stem}"),
            None => first = Some(u),
        }
    }
    first.expect("a committed profile that traces rays")
}

/// An intersector whose level is not its structure's (an instanced intersector over a
/// primitive structure) is refused, as ray tracing.
#[test]
fn intersector_level_follows_the_structure() {
    let text =
        instanced_kernel().replace("air.instance_acceleration", "air.primitive_acceleration");
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{u}");
    assert_eq!(
        u.symbol,
        Some(DiagName::new(
            "air.intersect.instancing.triangle_data.world_space_data"
        )),
        "{u}"
    );
}

/// `k(device uint *out [[buffer(0)]], primitive_acceleration_structure scene [[buffer(1)]],
/// intersection_function_table<triangle_data> t [[buffer(2)]])`: one ray through the table
/// argument, storing the type; `extra` reads the table otherwise.
fn table_kernel(extra: &str) -> String {
    format!(
        "define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2) {{\n  %r \
         = call {TRIANGLE_DATA} @air.intersect.triangle_data(<3 x float> zeroinitializer, <3 x \
         float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 1.0, ptr addrspace(1) %1, \
         ptr addrspace(1) %2, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, \
         i32 -1, i32 0, i1 false)\n  %d = extractvalue {TRIANGLE_DATA} %r, 0\n  store i32 %d, \
         ptr addrspace(1) %0, align 4\n{extra}  ret void\n}}\n\ndeclare {TRIANGLE_DATA} \
         @air.intersect.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), \
         ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)\n\n\
         !air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4, !5}}\n!3 = \
         {}\n!4 = {}\n!5 = !{{i32 2, !\"air.intersection_function_table\", \
         !\"air.location_index\", i32 2, i32 1, !\"air.read_write\", !\"air.arg_type_name\", \
         !\"intersection_function_table<triangle_data>\", !\"air.arg_name\", !\"t\"}}\n",
        buffer(0, "air.read_write", "out"),
        structure(1, "primitive"),
    )
}

/// An intersection function table argument read other than as an intersector's table (here
/// compared with null) is refused as an intersection function table at that reader.
#[test]
fn a_table_argument_read_otherwise_is_refused() {
    let extra = "  %q = icmp eq ptr addrspace(1) %2, null\n  %z = zext i1 %q to i32\n  %p = \
                 getelementptr i32, ptr addrspace(1) %0, i64 1\n  store i32 %z, ptr \
                 addrspace(1) %p, align 4\n";
    let bc = assemble(&table_kernel(extra));
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::IntersectionFunctionTable, "{u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{u}");
    assert_at_reader(&u);
}

/// `u` is located at an instruction of entry `k`.
fn assert_at_reader(u: &Unsupported) {
    match u.location.as_ref().and_then(Location::in_function) {
        Some((f, Some(_), Some(_))) => assert_eq!(f, &DiagName::new("k"), "{u}"),
        _ => panic!("not at an instruction of k: {u}"),
    }
}

/// A kernel that sets a buffer of its intersection function table argument
/// (`air.set_buffer_intersection_function_table`, the GPU debugger's table-restoring kernels) sets
/// what only an intersection function reads, and linking one is not implemented: an intersection
/// function table, not implemented, at the call on every profile.
#[test]
fn a_table_written_by_set_buffer_is_refused_at_the_call() {
    let text = format!(
        "define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1) {{\n  call void \
         @air.set_buffer_intersection_function_table.p1i8(ptr addrspace(1) %1, ptr addrspace(1) \
         %0, i32 0)\n  ret void\n}}\n\ndeclare void \
         @air.set_buffer_intersection_function_table.p1i8(ptr addrspace(1), ptr addrspace(1), \
         i32)\n\n!air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4}}\n\
         !3 = {}\n!4 = !{{i32 1, !\"air.intersection_function_table\", !\"air.location_index\", \
         i32 1, i32 1, !\"air.read_write\", !\"air.arg_type_name\", \
         !\"intersection_function_table<>\", !\"air.arg_name\", !\"t\"}}\n",
        buffer(0, "air.read", "data"),
    );
    let bc = assemble(&text);
    for (stem, p) in committed_profiles().expect("committed profiles") {
        let u = match compile(&bc, "k", &p) {
            Err(Error::Unsupported(u)) => u,
            Err(other) => panic!("{stem}: {other}"),
            Ok(_) => panic!("{stem}: compiled"),
        };
        assert_eq!(u.feature, Feature::IntersectionFunctionTable, "{stem}: {u}");
        assert_eq!(u.needs, Needs::NotImplemented, "{stem}: {u}");
        assert_at_reader(&u);
    }
}

/// A motion intersector is not representable (a ray query has no time), naming its callee.
#[test]
fn motion_is_not_representable() {
    let result = "{ i32, float, i32, i32, ptr addrspace(1) }";
    let text = format!(
        "define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1) {{\n  %t = call ptr \
         addrspace(1) @air.get_null_intersection_function_table()\n  %r = call {result} \
         @air.intersect.primitive_motion(<3 x float> zeroinitializer, <3 x float> <float 0.0, \
         float 0.0, float 1.0>, float 0.0, float 1.0, ptr addrspace(1) %1, float 0.5, ptr \
         addrspace(1) %t, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 \
         -1, i32 0, i1 false)\n  %d = extractvalue {result} %r, 0\n  store i32 %d, ptr \
         addrspace(1) %0, align 4\n  ret void\n}}\n\ndeclare ptr addrspace(1) \
         @air.get_null_intersection_function_table()\ndeclare {result} \
         @air.intersect.primitive_motion(<3 x float>, <3 x float>, float, float, ptr \
         addrspace(1), float, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, \
         i32, i32, i1)\n\n!air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = \
         !{{!3, !4}}\n!3 = {}\n!4 = {}\n",
        buffer(0, "air.read_write", "out"),
        structure(1, "primitive"),
    );
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotRepresentable, "{u}");
    assert_eq!(
        u.symbol,
        Some(DiagName::new("air.intersect.primitive_motion")),
        "{u}"
    );
}

/// The primitive kernel with `extra` (ending in `ret void`) in place of its `ret void`, after it
/// extracts the primitive-data pointer as `%pd`.
fn data_kernel(extra: &str) -> String {
    let settings = "i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false";
    primitive_kernel(settings).replace(
        "  ret void\n",
        &format!("  %pd = extractvalue {TRIANGLE_DATA} %r, 4\n{extra}"),
    )
}

/// The position of the instruction on the first line of `text`'s `@k` holding `needle`: its
/// block and its index there, counting the body's lines as instructions and labels as blocks.
fn position(text: &str, needle: &str) -> (u32, u32) {
    let body = text
        .split_once("define void @k(")
        .map(|(_, b)| b)
        .expect("a body");
    let (mut block, mut index) = (0, 0);
    for line in body.lines().skip(1) {
        if line.contains(needle) {
            return (block, index);
        }
        if line.starts_with("  ") {
            index += 1;
        } else if line.ends_with(':') {
            (block, index) = (block + 1, 0);
        }
    }
    panic!("{needle} is not in @k");
}

/// Reading an intersection's primitive data, which no Vulkan structure holds, is refused as ray
/// tracing at the reader: a load or an address computation through the pointer, a compare, a
/// conversion, a merge, a store into a buffer, and a store into thread memory whose bytes are read
/// back or may be (by a volatile load where read back: a plain one is the value stored,
/// `canon::forward`).
#[test]
fn reading_primitive_data_is_refused() {
    for (tag, extra, reader) in [
        (
            "data-loaded",
            "  %pw = load i32, ptr addrspace(1) %pd, align 4\n  %p5 = getelementptr i32, ptr \
             addrspace(1) %0, i64 5\n  store i32 %pw, ptr addrspace(1) %p5, align 4\n",
            "%pw = load",
        ),
        (
            "data-indexed",
            "  %pi = getelementptr i32, ptr addrspace(1) %pd, i64 1\n  %pw = load i32, ptr \
             addrspace(1) %pi, align 4\n  store i32 %pw, ptr addrspace(1) %0, align 4\n",
            "%pi = getelementptr",
        ),
        (
            "data-compared",
            "  %q = icmp eq ptr addrspace(1) %pd, null\n  %z = zext i1 %q to i32\n  store i32 \
             %z, ptr addrspace(1) %0, align 4\n",
            "%q = icmp",
        ),
        (
            "data-converted",
            "  %q = ptrtoint ptr addrspace(1) %pd to i64\n  %z = trunc i64 %q to i32\n  store \
             i32 %z, ptr addrspace(1) %0, align 4\n",
            "%q = ptrtoint",
        ),
        (
            "data-selected",
            "  %c = icmp ne i32 %ty, 0\n  %q = select i1 %c, ptr addrspace(1) %pd, ptr \
             addrspace(1) %0\n  store i32 1, ptr addrspace(1) %q, align 4\n",
            "%q = select",
        ),
        (
            "data-in-buffer",
            "  store ptr addrspace(1) %pd, ptr addrspace(1) %0, align 8\n",
            "store ptr addrspace(1) %pd",
        ),
        (
            "data-read-back",
            "  %cell = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %pd, ptr \
             %cell, align 8\n  %back = load volatile ptr addrspace(1), ptr %cell, align 8\n  %bw = load i32, ptr addrspace(1) %back, \
             align 4\n  store i32 %bw, ptr addrspace(1) %0, align 4\n",
            "store ptr addrspace(1) %pd",
        ),
        (
            // A byte offset nothing bounds may read the stored pointer.
            "data-maybe-read",
            "  %cell = alloca { ptr addrspace(1), i32 }, align 8\n  store ptr addrspace(1) %pd, \
             ptr %cell, align 8\n  %o = zext i32 %pr to i64\n  %at = getelementptr i8, ptr \
             %cell, i64 %o\n  %bw = load i32, ptr %at, align 4\n  store i32 %bw, ptr \
             addrspace(1) %0, align 4\n",
            "store ptr addrspace(1) %pd",
        ),
    ] {
        let text = data_kernel(&format!("{extra}  ret void\n"));
        let bc = assemble(&text);
        let u = refusal(&bc, "k");
        assert_eq!(u.feature, Feature::RayTracing, "{tag}: {u}");
        assert_eq!(u.needs, Needs::NotImplemented, "{tag}: {u}");
        let (block, index) = position(&text, reader);
        assert_eq!(block, 0, "{tag}: the reader is in the entry block");
        assert_eq!(
            u.location,
            Some(Location::function(
                DiagName::new("k"),
                Some(block),
                Some(index)
            )),
            "{tag}: {u}"
        );
    }
}

/// The record [`select_tree_kernel`] stores into and reads from: a pointer, then 64 words.
const TREE_RECORD: &str = "{ ptr addrspace(1), [64 x i32] }";

/// A read through a pointer that a loop carries is bounded by nothing: its range walk meets the
/// loop's phi again and ends, and the primitive-data store it may read is kept and refused at the
/// store, as ray tracing.
#[test]
fn a_pointer_cycle_bounds_nothing() {
    let text = data_kernel(&format!(
        "  %held = alloca {TREE_RECORD}, align 8\n  store ptr addrspace(1) %pd, ptr %held, align \
         8\n  %g0 = getelementptr inbounds {TREE_RECORD}, ptr %held, i64 0, i32 1, i64 0\n  br \
         label %loop\nloop:\n  %q = phi ptr [ %g0, %2 ], [ %qn, %loop ]\n  %v = load i32, ptr \
         %q, align 4\n  %qn = getelementptr i32, ptr %q, i64 1\n  %more = icmp ult i32 %v, 7\n  \
         br i1 %more, label %loop, label %done\ndone:\n  %o = getelementptr i32, ptr \
         addrspace(1) %0, i64 5\n  store i32 %v, ptr addrspace(1) %o, align 4\n  ret void\n"
    ));
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{u}");
    let (block, index) = position(&text, "store ptr addrspace(1) %pd");
    assert_eq!(
        u.location,
        Some(Location::function(
            DiagName::new("k"),
            Some(block),
            Some(index)
        )),
        "{u}"
    );
}

/// `k(device uint *out [[buffer(0)]], ...)` with `params` after `out` and their ABI metadata
/// `meta` (parameter 1 on), whose body is `body` (ending in `ret void`), with `decls` after it.
fn kernel_with(params: &str, meta: &[String], body: &str, decls: &str) -> String {
    let mut nodes = String::from("!3");
    let mut defs = format!("!3 = {}\n", buffer(0, "air.read_write", "out"));
    for (i, m) in meta.iter().enumerate() {
        nodes.push_str(&format!(", !{}", i + 4));
        defs.push_str(&format!("!{} = {m}\n", i + 4));
    }
    format!(
        "define void @k(ptr addrspace(1) %0{params}) {{\n{body}}}\n\n{decls}\n\n!air.kernel = \
         !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{{nodes}}}\n{defs}"
    )
}

/// A body calling `callee` of result type `result` with `args` after the null table `%t`, and
/// storing the result's type (member 0).
fn call_body(result: &str, callee: &str, args: &str) -> String {
    format!(
        "  %t = call ptr addrspace(1) @air.get_null_intersection_function_table()\n  %r = call \
         {result} @{callee}({args})\n  %d = extractvalue {result} %r, 0\n  store i32 %d, ptr \
         addrspace(1) %0, align 4\n  ret void\n"
    )
}

/// The declarations of the null table and of `callee`.
fn call_decls(result: &str, callee: &str, operands: &str) -> String {
    format!(
        "declare ptr addrspace(1) @air.get_null_intersection_function_table()\ndeclare {result} \
         @{callee}({operands})"
    )
}

/// The base operands of a primitive intersector over `%1`, before the table.
const RAY: &str = "<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, \
                   float 0.0, float 1.0";
/// The nine settings (a triangle geometry type) and accept-any.
const SETTINGS: &str = "i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false";
const SETTINGS_TYPES: &str = "i32, i32, i32, i32, i32, i32, i32, i32, i32, i1";

/// The refusal of `text` on every profile that traces rays: `feature`, not implemented, naming
/// `callee` when it is given.
fn assert_ray_refusal(tag: &str, text: &str, feature: Feature, callee: Option<&str>) {
    let bc = assemble(text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, feature, "{tag}: {u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{tag}: {u}");
    if let Some(callee) = callee {
        assert_eq!(u.symbol, Some(DiagName::new(callee)), "{tag}: {u}");
    }
}

/// An intersector with an intersection function buffer (Metal 4) runs intersection functions,
/// so it is an intersection function table refusal, naming the call.
#[test]
fn function_buffers_are_intersection_function_tables() {
    let result = "{ i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 }";
    let callee = "air.intersect.intersection_function_buffer.triangle_data";
    let args = format!(
        "{RAY}, ptr addrspace(1) %1, ptr addrspace(1) %2, i64 64, i64 8, ptr null, i64 0, \
         {SETTINGS}, i32 0, i32 1"
    );
    let operands = format!(
        "<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), i64, i64, \
         ptr, i64, {SETTINGS_TYPES}, i32, i32"
    );
    let text = kernel_with(
        ", ptr addrspace(1) %1, ptr addrspace(1) %2",
        &[
            structure(1, "primitive"),
            buffer(2, "air.read", "functions"),
        ],
        &call_body(result, callee, &args),
        &call_decls(result, callee, &operands),
    );
    assert_ray_refusal(
        "function-buffer",
        &text,
        Feature::IntersectionFunctionTable,
        Some(callee),
    );
}

/// Motion decides before an intersection function buffer: implementing the buffer would not make a
/// ray query trace in time, so the call is not representable.
#[test]
fn motion_through_a_function_buffer_is_not_representable() {
    let result = "{ i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 }";
    let callee = "air.intersect.intersection_function_buffer.triangle_data.primitive_motion";
    let args = format!(
        "{RAY}, ptr addrspace(1) %1, float 0.5, ptr addrspace(1) %2, i64 64, i64 8, ptr null, \
         i64 0, {SETTINGS}, i32 0, i32 1"
    );
    let operands = format!(
        "<3 x float>, <3 x float>, float, float, ptr addrspace(1), float, ptr addrspace(1), i64, \
         i64, ptr, i64, {SETTINGS_TYPES}, i32, i32"
    );
    let text = kernel_with(
        ", ptr addrspace(1) %1, ptr addrspace(1) %2",
        &[
            structure(1, "primitive"),
            buffer(2, "air.read", "functions"),
        ],
        &call_body(result, callee, &args),
        &call_decls(result, callee, &operands),
    );
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotRepresentable, "{u}");
    assert_eq!(u.symbol, Some(DiagName::new(callee)), "{u}");
}

/// Curves are ray tracing not implemented yet, refused at the call.
#[test]
fn curves_are_refused_at_the_call() {
    let result = "{ i32, float, i32, i32, ptr addrspace(1), float }";
    let callee = "air.intersect.curve_data";
    let args =
        format!("{RAY}, ptr addrspace(1) %1, ptr addrspace(1) %t, ptr null, i64 0, {SETTINGS}");
    let operands = format!(
        "<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), ptr, i64, \
         {SETTINGS_TYPES}"
    );
    let text = kernel_with(
        ", ptr addrspace(1) %1",
        &[structure(1, "primitive")],
        &call_body(result, callee, &args),
        &call_decls(result, callee, &operands),
    );
    assert_ray_refusal("curves", &text, Feature::RayTracing, Some(callee));
}

/// The multi-level intersector's result: the base fields and its instance count.
const MULTI_LEVEL: &str = "{ i32, float, i32, i32, ptr addrspace(1), i8 }";
const MULTI_LEVEL_CALLEE: &str = "air.intersect.multi_level_instancing";

/// `k(device uint *out [[buffer(0)]], instance_acceleration_structure scene [[buffer(1)]])` with
/// a multi-level intersector of `max_levels` (an `i8` operand, `%m` when computed) writing its
/// instance ids into thread arrays of two elements, storing the type, the instance count, the
/// instance id at a dynamic index (`type & 1`, so the ids' array is indexed at run time), and
/// the first user instance id.
fn multi_level_kernel(max_levels: &str, level: &str) -> String {
    let args = format!(
        "{RAY}, ptr addrspace(1) %1, i32 255, ptr addrspace(1) %t, ptr null, i64 0, i8 \
         {max_levels}, ptr %ids, ptr %users, {SETTINGS}, i1 false"
    );
    let operands = format!(
        "<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, \
         i64, i8, ptr, ptr, {SETTINGS_TYPES}, i1"
    );
    let body = format!(
        "  %ids = alloca [2 x i32], align 4\n  %users = alloca [2 x i32], align 4\n  %mw = load \
         i32, ptr addrspace(1) %0, align 4\n  %m = trunc i32 %mw to i8\n  %t = call ptr \
         addrspace(1) @air.get_null_intersection_function_table()\n  %r = call {MULTI_LEVEL} \
         @{MULTI_LEVEL_CALLEE}({args})\n  %ty = extractvalue {MULTI_LEVEL} %r, 0\n  store i32 \
         %ty, ptr addrspace(1) %0, align 4\n  %n = extractvalue {MULTI_LEVEL} %r, 5\n  %nw = \
         zext i8 %n to i32\n  %p1 = getelementptr i32, ptr addrspace(1) %0, i64 1\n  store i32 \
         %nw, ptr addrspace(1) %p1, align 4\n  %k = and i32 %ty, 1\n  %ke = zext i32 %k to \
         i64\n  %ip = getelementptr [2 x i32], ptr %ids, i64 0, i64 %ke\n  %id = load i32, ptr \
         %ip, align 4\n  %p2 = getelementptr i32, ptr addrspace(1) %0, i64 2\n  store i32 %id, \
         ptr addrspace(1) %p2, align 4\n  %user = load i32, ptr %users, align 4\n  %p3 = \
         getelementptr i32, ptr addrspace(1) %0, i64 3\n  store i32 %user, ptr addrspace(1) \
         %p3, align 4\n  ret void\n"
    );
    kernel_with(
        ", ptr addrspace(1) %1",
        &[structure(1, level)],
        &body,
        &call_decls(MULTI_LEVEL, MULTI_LEVEL_CALLEE, &operands),
    )
}

/// A multi-level intersector over a primitive structure is refused at the call, as ray tracing
/// not implemented (its level is not the structure's).
#[test]
fn multi_level_instancing_over_a_primitive_structure_is_refused() {
    assert_ray_refusal(
        "multi-level-primitive",
        &multi_level_kernel("3", "primitive"),
        Feature::RayTracing,
        Some(MULTI_LEVEL_CALLEE),
    );
}

/// The null table read other than as an intersector's table (compared, converted, or stored) is
/// an intersection function table refusal at the null table.
#[test]
fn a_null_table_read_otherwise_is_refused() {
    let result = "{ i32, float, i32, i32, ptr addrspace(1) }";
    let callee = "air.intersect";
    let args =
        format!("{RAY}, ptr addrspace(1) %1, ptr addrspace(1) %t, ptr null, i64 0, {SETTINGS}");
    let operands = format!(
        "<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), ptr, i64, \
         {SETTINGS_TYPES}"
    );
    let body = call_body(result, callee, &args);
    for (tag, read) in [
        (
            "table-compared",
            "  %q = icmp eq ptr addrspace(1) %t, null\n  %z = zext i1 %q to i32\n  store i32 %z, \
             ptr addrspace(1) %0, align 4\n",
        ),
        (
            "table-converted",
            "  %q = ptrtoint ptr addrspace(1) %t to i64\n  %z = trunc i64 %q to i32\n  store i32 \
             %z, ptr addrspace(1) %0, align 4\n",
        ),
        (
            "table-stored",
            "  store ptr addrspace(1) %t, ptr addrspace(1) %0, align 8\n",
        ),
    ] {
        let text = kernel_with(
            ", ptr addrspace(1) %1",
            &[structure(1, "primitive")],
            &body.replace("  ret void\n", &format!("{read}  ret void\n")),
            &call_decls(result, callee, &operands),
        );
        let bc = assemble(&text);
        let u = refusal(&bc, "k");
        assert_eq!(u.feature, Feature::IntersectionFunctionTable, "{tag}: {u}");
        assert_eq!(u.needs, Needs::NotImplemented, "{tag}: {u}");
        assert_eq!(
            u.location,
            Some(Location::function(DiagName::new("k"), Some(0), Some(0))),
            "{tag}: {u}"
        );
    }
}

/// A structure that is not one entry argument is ray tracing not implemented yet: an array of
/// structures (refused at its argument), a structure chosen at run time (at the choice, as the
/// handle's family), and a constant structure (at the call, naming it).
#[test]
fn structure_arrays_and_computed_structures_are_refused() {
    let result = "{ i32, float, i32, i32, ptr addrspace(1) }";
    let callee = "air.intersect";
    let operands = format!(
        "<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), ptr, i64, \
         {SETTINGS_TYPES}"
    );
    let array = structure(1, "primitive")
        .replace("i32 1, i32 1, !\"air.read\"", "i32 1, i32 2, !\"air.read\"")
        .replace(
            "acceleration_structure<>",
            "array<acceleration_structure<>, 2>",
        );
    let body = call_body(
        result,
        callee,
        &format!("{RAY}, ptr addrspace(1) %s, ptr addrspace(1) %t, ptr null, i64 0, {SETTINGS}"),
    )
    .replace(
        "  %t = call",
        "  %e = getelementptr ptr addrspace(1), ptr %1, i64 1\n  %s = load ptr addrspace(1), ptr \
         %e, align 8\n  %t = call",
    );
    let text = kernel_with(
        ", ptr %1",
        &[array],
        &body,
        &call_decls(result, callee, &operands),
    );
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{u}");
    assert_eq!(
        u.location,
        Some(Location::metadata(Some(DiagName::new("k")), Some(1), None)),
        "{u}"
    );

    let body = call_body(
        result,
        callee,
        &format!("{RAY}, ptr addrspace(1) %s, ptr addrspace(1) %t, ptr null, i64 0, {SETTINGS}"),
    )
    .replace(
        "  %t = call",
        "  %c = load i32, ptr addrspace(1) %0, align 4\n  %b = icmp ne i32 %c, 0\n  %s = select \
         i1 %b, ptr addrspace(1) %1, ptr addrspace(1) %2\n  %t = call",
    );
    let text = kernel_with(
        ", ptr addrspace(1) %1, ptr addrspace(1) %2",
        &[structure(1, "primitive"), structure(2, "primitive")],
        &body,
        &call_decls(result, callee, &operands),
    );
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{u}");
    assert_eq!(
        u.location,
        Some(Location::function(DiagName::new("k"), Some(0), Some(2))),
        "{u}"
    );

    let args =
        format!("{RAY}, ptr addrspace(1) null, ptr addrspace(1) %t, ptr null, i64 0, {SETTINGS}");
    let text = kernel_with(
        "",
        &[],
        &call_body(result, callee, &args),
        &call_decls(result, callee, &operands),
    );
    assert_ray_refusal("constant", &text, Feature::RayTracing, Some(callee));
}

/// Filling an intersection function table's buffer slot (the decoded
/// `air.set_buffer_intersection_function_table`) is an intersection function table refusal,
/// naming the call.
#[test]
fn the_table_setter_is_an_intersection_function_table() {
    let callee = "air.set_buffer_intersection_function_table.p1i8";
    let text = kernel_with(
        ", ptr addrspace(1) %1",
        &[buffer(1, "air.read", "source")],
        &format!(
            "  call void @{callee}(ptr addrspace(1) undef, ptr addrspace(1) %1, i32 0)\n  store \
             i32 0, ptr addrspace(1) %0, align 4\n  ret void\n"
        ),
        &format!("declare void @{callee}(ptr addrspace(1), ptr addrspace(1), i32)"),
    );
    let bc = assemble(&text);
    for (stem, p) in committed_profiles().expect("committed profiles") {
        let u = match compile(&bc, "k", &p) {
            Err(Error::Unsupported(u)) => u,
            Err(other) => panic!("{stem}: {other}"),
            Ok(_) => panic!("{stem}: compiled"),
        };
        assert_eq!(u.feature, Feature::IntersectionFunctionTable, "{stem}: {u}");
        assert_eq!(u.needs, Needs::NotImplemented, "{stem}: {u}");
        assert_eq!(u.symbol, Some(DiagName::new(callee)), "{stem}: {u}");
    }
}

/// The structure's other queries (an instance's primitive structure, the instance descriptors)
/// are not lowered: where the device traces rays they are refused `NotImplemented(RayTracing)`,
/// naming the call. A structure read by one is no count-only structure, so elsewhere its argument
/// is the device's refusal.
#[test]
fn a_structures_other_queries_stay_refused() {
    let callee = "air.get_primitive_acceleration_structure_instance_acceleration_structure";
    let text = format!(
        "define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1) {{\n  %n = call i32 \
         @air.get_instance_count_instance_acceleration_structure(ptr addrspace(1) %1)\n  store \
         i32 %n, ptr addrspace(1) %0, align 4\n  %c = call ptr addrspace(1) @{callee}(ptr \
         addrspace(1) %1, i32 0)\n  ret void\n}}\n\ndeclare i32 \
         @air.get_instance_count_instance_acceleration_structure(ptr addrspace(1))\ndeclare ptr \
         addrspace(1) @{callee}(ptr addrspace(1), i32)\n\n!air.kernel = !{{!0}}\n!0 = !{{ptr @k, \
         !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4}}\n!3 = {}\n!4 = {}\n",
        buffer(0, "air.read_write", "out"),
        structure(1, "instance"),
    );
    let bc = assemble(&text);
    let u = refusal(&bc, "k");
    assert_eq!(u.feature, Feature::RayTracing, "{u}");
    assert_eq!(u.needs, Needs::NotImplemented, "{u}");
    assert_eq!(u.symbol, Some(DiagName::new(callee)), "{u}");
    for (stem, p) in committed_profiles().expect("committed profiles") {
        if traces(&p) {
            continue;
        }
        match compile(&bc, "k", &p) {
            Err(Error::Unsupported(u)) => assert!(
                matches!(u.needs, Needs::AnyOf(_)) && u.feature == Feature::RayTracing,
                "{stem}: {u}"
            ),
            Err(other) => panic!("{stem}: {other}"),
            Ok(_) => panic!("{stem}: compiled"),
        }
    }
}

/// The declaration of `get_instance_count()`.
const COUNT_DECL: &str =
    "declare i32 @air.get_instance_count_instance_acceleration_structure(ptr addrspace(1))";

/// `%name = structure.get_instance_count()`.
fn count_of(name: &str, structure: &str) -> String {
    format!(
        "  %{name} = call i32 @air.get_instance_count_instance_acceleration_structure(ptr \
         addrspace(1) {structure})\n"
    )
}

/// A count of a structure that is not an entry argument has no slot the consumer knows, so it is
/// refused, typed, on every committed profile, never translated: through a `select` or a `phi`
/// of two arguments (where the device traces rays, the merge itself; elsewhere the arguments,
/// which then need their descriptors), through a `getelementptr` (a handle used as a pointer),
/// loaded from memory, and of a primitive structure (the count is an instance structure's).
#[test]
fn a_count_of_anything_but_an_instance_argument_is_refused() {
    let store = "  store i32 %n, ptr addrspace(1) %0, align 4\n  ret void\n";
    let two = [structure(1, "instance"), structure(2, "instance")];
    let two_params = ", ptr addrspace(1) %1, ptr addrspace(1) %2";
    let pick = "  %v = load i32, ptr addrspace(1) %0, align 4\n  %c = icmp eq i32 %v, 0\n";
    let call = "air.get_instance_count_instance_acceleration_structure";
    // (tag, kernel, where the device traces rays, elsewhere); `None` elsewhere: the argument's
    // ray-tracing refusal, naming the features the profile lacks.
    type Expect = (Feature, Needs);
    let cases: Vec<(&str, String, Expect, Option<Expect>)> = vec![
        (
            "select",
            kernel_with(
                two_params,
                &two,
                &format!(
                    "{pick}  %s = select i1 %c, ptr addrspace(1) %1, ptr addrspace(1) %2\n{}{store}",
                    count_of("n", "%s")
                ),
                COUNT_DECL,
            ),
            (Feature::RayTracing, Needs::NotImplemented),
            None,
        ),
        (
            "phi",
            kernel_with(
                two_params,
                &two,
                &format!(
                    "{pick}  br i1 %c, label %a, label %b\na:\n  br label %j\nb:\n  br label \
                     %j\nj:\n  %s = phi ptr addrspace(1) [ %1, %a ], [ %2, %b ]\n{}{store}",
                    count_of("n", "%s")
                ),
                COUNT_DECL,
            ),
            (
                Feature::Lowering(LowerFamily::Access),
                Needs::NotImplemented,
            ),
            None,
        ),
        (
            "gep",
            kernel_with(
                ", ptr addrspace(1) %1",
                &[structure(1, "instance")],
                &format!(
                    "  %s = getelementptr i8, ptr addrspace(1) %1, i64 0\n{}{store}",
                    count_of("n", "%s")
                ),
                COUNT_DECL,
            ),
            (Feature::HandleAsPointer, Needs::NotRepresentable),
            Some((Feature::HandleAsPointer, Needs::NotRepresentable)),
        ),
        (
            "load",
            kernel_with(
                "",
                &[],
                &format!(
                    "  %s = load ptr addrspace(1), ptr addrspace(1) %0, align 8\n{}{store}",
                    count_of("n", "%s")
                ),
                COUNT_DECL,
            ),
            (Feature::RayTracing, Needs::NotImplemented),
            Some((Feature::RayTracing, Needs::NotImplemented)),
        ),
        (
            "primitive",
            kernel_with(
                ", ptr addrspace(1) %1",
                &[structure(1, "primitive")],
                &format!("{}{store}", count_of("n", "%1")),
                COUNT_DECL,
            ),
            (Feature::RayTracing, Needs::NotImplemented),
            Some((Feature::RayTracing, Needs::NotImplemented)),
        ),
    ];
    for (tag, text, tracing, elsewhere) in cases {
        let bc = assemble(&text);
        for (stem, p) in committed_profiles().expect("committed profiles") {
            let u = match compile(&bc, "k", &p) {
                Err(Error::Unsupported(u)) => u,
                Err(other) => panic!("{tag} on {stem}: {other}"),
                Ok(_) => panic!("{tag} on {stem}: compiled"),
            };
            let want = if traces(&p) {
                Some(tracing.clone())
            } else {
                elsewhere.clone()
            };
            match want {
                Some((feature, needs)) => {
                    assert_eq!(
                        (u.feature.clone(), u.needs.clone()),
                        (feature, needs),
                        "{tag} on {stem}"
                    );
                }
                None => {
                    let missing: Vec<Capability> = RAY_FEATURES
                        .into_iter()
                        .filter(|f| !p.fields().enabled.features.contains(f))
                        .map(Capability::Feature)
                        .collect();
                    assert_eq!(u.feature, Feature::RayTracing, "{tag} on {stem}: {u}");
                    assert_eq!(u.needs, Needs::AnyOf(vec![missing]), "{tag} on {stem}: {u}");
                    assert_eq!(
                        u.location,
                        Some(Location::metadata(Some(DiagName::new("k")), Some(1), None)),
                        "{tag} on {stem}: {u}"
                    );
                }
            }
            if tag == "primitive" {
                assert_eq!(u.symbol, Some(DiagName::new(call)), "{tag} on {stem}: {u}");
            }
        }
    }
}

/// The public fixture whose one function is `[[intersection(triangle, instancing,
/// triangle_data)]] bool accept_near_second_vertex(float2 [[barycentric_coord]])`, as Apple's
/// compiler writes it.
fn hit_filter() -> Vec<u8> {
    llvm_assemble(&linked_dir().join("triangle_hit_filter.ll"))
}

/// The public modules a pipeline links.
fn linked_dir() -> std::path::PathBuf {
    metal2vulkan_devtools::fixtures_dir().join("linked")
}

/// A bitcode library lists an intersection function as one, and no function of a linked fixture
/// that holds none. It is no stage: a pipeline of it is the typed refusal a metallib's has, naming it, not
/// invalid input.
#[test]
fn a_library_lists_an_intersection_function() {
    let name = "accept_near_second_vertex";
    let lib = Library::from_air(&hit_filter()).expect("library");
    let listed: Vec<_> = lib.functions().map(|f| (f.name, f.stage)).collect();
    assert_eq!(listed, [(name, FunctionStage::Intersection)]);
    for file in std::fs::read_dir(linked_dir()).expect("fixtures") {
        let path = file.expect("fixture").path();
        let file = path.to_string_lossy();
        if !file.ends_with(".ll") || file.ends_with(".air.ll") {
            continue;
        }
        let lib = Library::from_air(&llvm_assemble(&path)).expect("library");
        let of_one = [
            "triangle_hit_filter.ll",
            "api_intersections.ll",
            "intersection_inputs.ll",
        ];
        assert_eq!(
            lib.functions()
                .any(|f| f.stage == FunctionStage::Intersection),
            of_one.iter().any(|name| file.ends_with(name)),
            "{file}"
        );
    }
    let f = lib.function(name).expect("listed");
    let properties = f.properties(&Budget::standard()).expect("properties");
    assert_eq!(
        properties.function_type(),
        crate::metal::FunctionType::Intersection
    );
    let want = Unsupported::not_implemented(Feature::Stage(6)).naming(DiagName::new(name));
    let d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(f)));
    assert_eq!(
        device("moltenvk-m3")
            .compile_compute_pipeline(&d, &Budget::standard())
            .map(|_| ()),
        Err(Error::Unsupported(want))
    );
}

/// Every fixture entry that takes an intersection function table is an intersection function table
/// refusal where the stage links an intersection function, on every profile that traces rays: the
/// entry's case is not implemented. Where it links none, a linked visible function being no entry
/// of such a table, the table lowers (it holds nulls and Metal's opaque function alone), and the
/// refusal left is the identity domains' of the structure, a resource bound through a descriptor.
#[test]
fn a_table_that_may_hold_an_intersection_function_is_refused() {
    let none = FunctionConstantValues::defaults();
    let (filter, visible) = (hit_filter(), engine_fixture("linked_visible_functions"));
    let filter = LinkedSource::new("accept_near_second_vertex", &filter, &none);
    let visible = LinkedSource::new("linked_scale", &visible, &none);
    let public = metal2vulkan_devtools::fixtures_dir();
    let mut taken = Vec::new();
    for dir in [public.clone(), public.join("engine")] {
        for file in std::fs::read_dir(&dir).expect("fixtures") {
            let path = file.expect("fixture").path();
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            let name = name.expect("a name");
            if !name.ends_with(".ll") || name.ends_with(".air.ll") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("fixture");
            if text.contains("!\"air.intersection_function_table\"") {
                taken.push((name, llvm_assemble(&path)));
            }
        }
    }
    taken.sort();
    assert!(taken.len() >= 3, "{}", taken.len());
    for (name, bitcode) in &taken {
        let mut traced = 0;
        for (stem, p) in committed_profiles().expect("committed profiles") {
            if !traces(&p) {
                continue;
            }
            traced += 1;
            let refused = |linked: &[LinkedSource<'_>]| {
                let r = compile_bitcode_linked(
                    bitcode,
                    EntryRef::Index(0),
                    (&none, linked),
                    &p,
                    &LowerInputs::new(),
                    &mut meter(),
                    SPIRV_WORDS,
                );
                match r {
                    Err(Error::Unsupported(u)) => (u.feature, u.needs),
                    r => panic!("{name} on {stem}: {:?}", r.map(|_| ())),
                }
            };
            for (linked, feature) in [
                (&[][..], Feature::IdentityDomains),
                (&[visible], Feature::IdentityDomains),
                (&[filter], Feature::IntersectionFunctionTable),
                (&[visible, filter], Feature::IntersectionFunctionTable),
            ] {
                let want = (feature, Needs::NotImplemented);
                assert_eq!(refused(linked), want, "{name} on {stem}");
            }
        }
        assert!(traced > 0, "{name}");
    }
}
