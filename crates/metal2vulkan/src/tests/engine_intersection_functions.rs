//! Intersection functions of a module beside its entry points.
//!
//! No pipeline of ours runs an intersection function, and one that takes what nothing here passes it
//! (the ray's payload, a buffer, a visible function table, an argument a function constant gates) is
//! refused where a pipeline would: as the pipeline's own function, and where the pipeline links it
//! and traces through a table. The other functions of its module are not. Every module is written
//! here and assembled with `llvm-as`.

use std::collections::BTreeMap;

use super::identity_harness::{bind_plan, no_region, push_block};
use crate::budget::{Budget, SPIRV_WORDS};
use crate::error::{DiagName, Error, Feature, Needs, Unsupported};
use crate::library::{FunctionConstantValues, FunctionStage, Library};
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode_linked, EntryRef, LinkedSource};
use crate::pipeline::testing::{
    device, interp_buffer, le_words, llvm_assemble_text, meter, typed_module, HEADER,
};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::spirv::interp::{run, Config, Resources};
use crate::spirv::testing::committed_profiles;

/// The attributes of an input node that is a resource at `[[buffer(0)]]`.
const PLACE: &str = "!\"air.location_index\", i32 0, i32 1, !\"air.read_write\", \
                     !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, \
                     !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", \
                     !\"air.arg_name\", !\"b\"";

/// Each input nothing here passes an intersection function: the type of its parameter, its node
/// after the parameter's number, and the role a refusal names, in the order that names the first
/// of several.
fn causes() -> [(&'static str, String, &'static str); 6] {
    let table = "!\"air.visible_function_table\", !\"air.location_index\", i32 0, i32 1, \
                 !\"air.read\", !\"air.arg_type_name\", !\"visible_function_table\", \
                 !\"air.arg_name\", !\"t\"";
    let payload = "!\"air.payload\", !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", \
                   i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"p\"";
    let user = "!\"air.user_data_buffer\", !\"air.read\", !\"air.arg_type_size\", i32 4, \
                !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", \
                !\"air.arg_name\", !\"u\"";
    let gated = "!\"air.function_constant\", !80, !\"air.primitive_id\", !\"air.arg_type_name\", \
                 !\"uint\", !\"air.arg_name\", !\"id\"";
    [
        ("ptr addrspace(5)", payload.to_owned(), "air.payload"),
        (
            "ptr addrspace(1)",
            format!("!\"air.buffer\", {PLACE}"),
            "air.buffer",
        ),
        (
            "ptr addrspace(2)",
            format!("!\"air.indirect_buffer\", {PLACE}")
                .replace("i32 1, !\"air.arg_type_size", "i32 2, !\"air.arg_type_size"),
            "air.indirect_buffer",
        ),
        ("ptr addrspace(1)", user.to_owned(), "air.user_data_buffer"),
        (
            "ptr addrspace(1)",
            table.to_owned(),
            "air.visible_function_table",
        ),
        ("i32", gated.to_owned(), "air.function_constant"),
    ]
}

/// A module of the kernel `k`, which stores 7 and traces through the intersection function table at
/// `[[buffer(2)]]` if `traces`, and of one intersection function `f` of a triangle for each of
/// `functions`, named `f0`, `f1` and on, with its inputs.
fn module(traces: bool, functions: &[Vec<(&str, String)>]) -> Vec<u8> {
    let (mut text, mut lists, mut nodes) = (String::new(), Vec::new(), String::new());
    for (i, inputs) in functions.iter().enumerate() {
        let types: Vec<_> = inputs.iter().map(|(ty, _)| *ty).collect();
        text.push_str(&format!(
            "define i1 @f{i}({}) {{\n  ret i1 true\n}}\n\n",
            types.join(", ")
        ));
        let at = 100 + i * 10;
        let list: Vec<_> = (0..inputs.len())
            .map(|k| format!("!{}", at + 2 + k))
            .collect();
        nodes.push_str(&format!(
            "!{at} = !{{ptr @f{i}, !10, !{}, !\"air.triangle\"}}\n!{} = !{{{}}}\n",
            at + 1,
            at + 1,
            list.join(", ")
        ));
        for (k, (_, node)) in inputs.iter().enumerate() {
            nodes.push_str(&format!("!{} = !{{i32 {k}, {node}}}\n", at + 2 + k));
        }
        lists.push(format!("!{at}"));
    }
    let (trace, result) = (
        "@air.intersect",
        "{ i32, float, i32, i32, ptr addrspace(1) }",
    );
    let (params, call, arguments) = match traces {
        true => (
            ", ptr addrspace(1) %s, ptr addrspace(1) %t",
            format!(
                "  %r = call {result} {trace}(<3 x float> zeroinitializer, <3 x float> <float 0.0, \
                 float 0.0, float 1.0>, float 0.0, float 1.0, ptr addrspace(1) %s, ptr \
                 addrspace(1) %t, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 \
                 -1, i32 -1, i32 0, i1 false)\n  %h = extractvalue {result} %r, 0\n  store i32 \
                 %h, ptr addrspace(1) %out, align 4\n"
            ),
            ", !4, !5",
        ),
        false => (
            "",
            "  store i32 7, ptr addrspace(1) %out, align 4\n".to_owned(),
            "",
        ),
    };
    llvm_assemble_text(&format!(
        "{HEADER}@c = internal addrspace(2) global i8 1\n\n{text}define void @k(ptr addrspace(1) \
         %out{params}) {{\n{call}  ret void\n}}\n\ndeclare {result} {trace}(<3 x float>, <3 x \
         float>, float, float, ptr addrspace(1), ptr addrspace(1), ptr, i64, i32, i32, i32, i32, \
         i32, i32, i32, i32, i32, i1)\n\n!air.kernel = !{{!0}}\n!air.intersection = \
         !{{{}}}\n!air.version = !{{!90}}\n!air.language_version = !{{!91}}\n!0 = !{{ptr @k, !1, \
         !2}}\n!1 = !{{}}\n!2 = !{{!3{arguments}}}\n!3 = !{{i32 0, !\"air.buffer\", {PLACE}}}\n\
         !4 = !{{i32 1, !\"air.primitive_acceleration_structure\", !\"air.location_index\", i32 \
         1, i32 1, !\"air.read\", !\"air.arg_type_name\", !\"acceleration_structure<>\", \
         !\"air.arg_name\", !\"s\"}}\n!5 = !{{i32 2, !\"air.intersection_function_table\", \
         !\"air.location_index\", i32 2, i32 1, !\"air.read_write\", !\"air.arg_type_name\", \
         !\"intersection_function_table<>\", !\"air.arg_name\", !\"t\"}}\n!10 = !{{!11}}\n!11 = \
         !{{!\"air.accept_intersection\", !\"air.arg_type_name\", !\"bool\"}}\n!80 = !{{ptr \
         addrspace(2) @c, !\"bool\", !\"c\"}}\n!90 = !{{i32 2, i32 8, i32 0}}\n!91 = \
         !{{!\"Metal\", i32 4, i32 0, i32 0}}\n{nodes}",
        lists.join(", ")
    ))
}

/// The refusal of a pipeline of `lib`'s function `name`.
fn pipeline_of(lib: &Library, name: &str) -> Unsupported {
    let f = lib.function(name).expect("listed");
    let d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(f)));
    match device("moltenvk-m3").compile_compute_pipeline(&d, &Budget::standard()) {
        Err(Error::Unsupported(u)) => u,
        r => panic!("{name}: {:?}", r.map(|_| ())),
    }
}

/// An intersection function with an input nothing here passes it takes none of its module's other
/// functions with it: the module's library lists them all, its kernel translates and answers, and
/// a pipeline of the function is refused as one of an intersection function, by that input.
#[test]
fn an_intersection_function_refuses_none_of_its_module() {
    let causes = causes();
    let functions: Vec<_> = (causes.iter())
        .map(|(ty, node, _)| vec![(*ty, node.clone())])
        .collect();
    let bitcode = module(false, &functions);
    let lib = Library::from_air(&bitcode).expect("library");
    let listed: Vec<_> = lib
        .functions()
        .map(|f| (f.name.to_owned(), f.stage))
        .collect();
    let mut want = vec![("k".to_owned(), FunctionStage::Kernel)];
    want.extend((0..causes.len()).map(|i| (format!("f{i}"), FunctionStage::Intersection)));
    assert_eq!(listed, want);
    for (i, (_, _, role)) in causes.iter().enumerate() {
        let name = DiagName::new(format!("f{i} ({role})"));
        let want = Unsupported::not_implemented(Feature::Stage(6)).naming(name);
        assert_eq!(pipeline_of(&lib, &format!("f{i}")), want);
    }
    for (stem, p) in committed_profiles().expect("committed profiles") {
        let (plan, m) = typed_module(&bitcode, "k", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let res = Resources {
            buffers: vec![interp_buffer(0, vec![0; 4])],
            push: push_block(&plan, no_region),
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([1, 1, 1])),
        };
        let res = bind_plan(&plan, res, &BTreeMap::new());
        let out = run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(le_words(&out.buffers[0]), [7], "{stem}");
    }
}

/// A function with several such inputs is refused by the same one whatever their order: the
/// payload, a buffer, a visible function table, then a gated argument.
#[test]
fn the_cause_does_not_depend_on_the_order_of_arguments() {
    let causes = causes();
    for (first, (_, _, role)) in causes.iter().enumerate() {
        let rest = causes.get(first..).expect("causes");
        let inputs = |reverse: bool| -> Vec<_> {
            let mut inputs: Vec<_> = rest
                .iter()
                .map(|(ty, node, _)| (*ty, node.clone()))
                .collect();
            if reverse {
                inputs.reverse();
            }
            inputs
        };
        let lib = Library::from_air(&module(false, &[inputs(false), inputs(true)]));
        let lib = lib.expect("library");
        for name in ["f0", "f1"] {
            let want = DiagName::new(format!("{name} ({role})"));
            assert_eq!(pipeline_of(&lib, name).symbol, Some(want));
        }
    }
}

/// A pipeline that links an intersection function and traces through a table is refused, since the
/// table may hold it: by the function, and by the input nothing here passes it.
#[test]
fn a_trace_through_a_table_is_refused_by_the_function_linked() {
    let causes = causes();
    let mut functions: Vec<_> = (causes.iter())
        .map(|(ty, node, _)| vec![(*ty, node.clone())])
        .collect();
    functions.push(Vec::new());
    let plain = functions.len() - 1;
    let bitcode = module(true, &functions);
    let none = FunctionConstantValues::defaults();
    let names: Vec<_> = (0..functions.len()).map(|i| format!("f{i}")).collect();
    let refused = |linked: &[usize]| {
        let linked: Vec<_> = (linked.iter())
            .map(|&i| LinkedSource::new(&names[i], &bitcode, &none))
            .collect();
        let r = compile_bitcode_linked(
            &bitcode,
            EntryRef::Index(0),
            (&none, &linked),
            &tracing(),
            &LowerInputs::new(),
            &mut meter(),
            SPIRV_WORDS,
        );
        match r {
            Err(Error::Unsupported(u)) => u,
            r => panic!("{:?}", r.map(|_| ())),
        }
    };
    let want = |name: String| {
        let u = Unsupported::not_implemented(Feature::IntersectionFunctionTable);
        (u.feature, u.needs, Some(DiagName::new(name)))
    };
    let of = |u: Unsupported| (u.feature, u.needs, u.symbol);
    assert_eq!(of(refused(&[plain])), want(format!("f{plain}")));
    for (i, (_, _, role)) in causes.iter().enumerate() {
        assert_eq!(of(refused(&[i])), want(format!("f{i} ({role})")));
        assert_eq!(of(refused(&[plain, i])), want(format!("f{i} ({role})")));
    }
}

/// A profile that traces rays.
fn tracing() -> crate::device::DeviceProfile {
    use crate::device::requirements::VkFeature;
    let traces = [VkFeature::RayQuery, VkFeature::AccelerationStructure];
    let mut all = committed_profiles()
        .expect("committed profiles")
        .into_iter();
    let found = all.find(|(_, p)| {
        let enabled = &p.fields().enabled.features;
        traces.iter().all(|f| enabled.contains(f))
    });
    found.expect("a profile that traces rays").1
}

/// A ray's payload space is refused where code points into it, not where a type names it.
#[test]
fn a_ray_s_payload_is_refused_where_it_is_read() {
    let text = |value: &str| {
        llvm_assemble_text(&format!(
            "{HEADER}%held = type {{ ptr addrspace(5), i32 }}\n\n@g = internal addrspace(2) \
             constant %held {{ ptr addrspace(5) null, i32 3 }}\n\ndefine void @k(ptr \
             addrspace(1) %out) {{\n  %a = alloca i32, align 4\n  store i32 7, ptr %a, align \
             4\n{value}  store i32 %v, ptr addrspace(1) %out, align 4\n  ret void\n}}\n\n\
             !air.kernel = !{{!0}}\n!air.version = !{{!90}}\n!air.language_version = !{{!91}}\n!0 \
             = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3}}\n!3 = !{{i32 0, !\"air.buffer\", \
             {PLACE}}}\n!90 = !{{i32 2, i32 8, i32 0}}\n!91 = !{{!\"Metal\", i32 4, i32 0, i32 \
             0}}\n"
        ))
    };
    let named = text(
        "  %q = getelementptr %held, ptr addrspace(2) @g, i64 0, i32 1\n  %v = load i32, ptr \
         addrspace(2) %q, align 4\n",
    );
    let used = text(
        "  %n = load i32, ptr %a, align 4\n  %p = getelementptr i32, ptr addrspace(5) null, i32 \
         %n\n  %v = load i32, ptr addrspace(5) %p, align 4\n",
    );
    for (stem, p) in committed_profiles().expect("committed profiles") {
        typed_module(&named, "k", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        match typed_module(&used, "k", &p) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(
                    (u.feature, u.needs),
                    (Feature::AddressSpace(5), Needs::NotImplemented)
                );
            }
            r => panic!("{stem}: {:?}", r.map(|_| ())),
        }
    }
}
