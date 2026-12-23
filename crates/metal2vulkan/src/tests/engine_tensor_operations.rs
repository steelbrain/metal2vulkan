//! Metal 4's tensors outside MetalPerformancePrimitives are refused as `Tensors`, not implemented,
//! and never as malformed input or an intrinsic nobody knows: the operations of a tensor made in the
//! function (the owned fixture `tensor_operations`), and a tensor bound as an argument or a member of
//! an argument buffer, whose metadata refuses the module that holds it. The metadata is as Apple's
//! compiler writes it for `tensor<device float, dextents<int, 2>>`. `llvm-as` assembles each; without
//! it the test skips visibly.

use crate::budget::SPIRV_WORDS;
use crate::error::{Error, Feature, Needs};
use crate::library::FunctionConstantValues;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{engine_dir, llvm_assemble, meter, profile, AssembleError, Scratch};

/// A kernel `tensor_argument` whose argument 0 is a tensor.
const ARGUMENT: &str = r#"
target triple = "air64_v28-apple-macosx26.0.0"
define void @tensor_argument(ptr addrspace(1) %0) {
  ret void
}
!air.kernel = !{!0}
!air.version = !{!4}
!0 = !{ptr @tensor_argument, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a"}
!4 = !{i32 2, i32 8, i32 0}
"#;

/// A kernel `tensor_member` whose argument 0 is an argument buffer of one tensor.
const MEMBER: &str = r#"
target triple = "air64_v28-apple-macosx26.0.0"
%struct.tensor_holder = type { ptr addrspace(1) }
define void @tensor_member(ptr addrspace(1) dereferenceable(8) %0) {
  %2 = getelementptr inbounds %struct.tensor_holder, ptr addrspace(1) %0, i64 0, i32 0
  ret void
}
!air.kernel = !{!0}
!air.version = !{!6}
!0 = !{ptr @tensor_member, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"tensor_holder", !"air.arg_name", !"held"}
!4 = !{i32 0, i32 8, i32 0, !"tensor<float, dextents<int, 2>>", !"a", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a"}
!6 = !{i32 2, i32 8, i32 0}
"#;

#[test]
fn every_form_of_a_tensor_is_refused_as_tensors() {
    let scratch = Scratch::new("m2v-tensors");
    let written = |name: &str, text: &str| {
        let path = scratch.path().join(name);
        std::fs::write(&path, text).expect("write the module");
        path
    };
    let profile = profile("moltenvk-m3").expect("profile");
    for (module, entry, text) in [
        (
            written("argument.ll", ARGUMENT),
            "tensor_argument",
            "unsupported: Tensors; needs NotImplemented at metadata of entry tensor_argument, \
             argument 0, key air.tensor",
        ),
        (
            written("member.ll", MEMBER),
            "tensor_member",
            "unsupported: Tensors; needs NotImplemented at metadata of entry tensor_member, \
             argument 0, key air.tensor",
        ),
        (
            engine_dir().join("tensor_operations.ll"),
            "tensor_elements",
            "unsupported: Tensors (air.get_data_pointer_private_tensor.s.i32.global); needs \
             NotImplemented at function tensor_elements, block ",
        ),
    ] {
        let bitcode = match llvm_assemble(&module) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{entry}: {error:?}"),
        };
        let refused = compile_bitcode(
            &bitcode,
            EntryRef::Name(entry),
            &FunctionConstantValues::defaults(),
            &profile,
            &LoweringInputs::new(),
            &mut meter(),
            SPIRV_WORDS,
        )
        .err()
        .unwrap_or_else(|| panic!("{entry}: translated"));
        let Error::Unsupported(u) = &refused else {
            panic!("{entry}: {refused}");
        };
        assert_eq!(u.feature, Feature::Tensors, "{entry}: {refused}");
        assert_eq!(u.needs, Needs::NotImplemented, "{entry}: {refused}");
        assert!(refused.to_string().starts_with(text), "{entry}: {refused}");
    }
}
