//! An explicit imageblock gated on a bool derived from a required constant the request leaves
//! without a value.
//!
//! Metal makes a function from a specialization that leaves a required constant out, and makes
//! and runs its pipeline (the probe `undefined_function_constant_values.m`, cases `ib/kib/*`).
//! What it computes from the constant is undefined and not emulated (docs/API.md, "Function
//! constants"). The kernel below is the probe's `kib` without its slice write, in the AIR Metal's
//! compiler writes for it: the static initializer stores `ib_mode == 0xffffffff` in the program-
//! scope bool `ib_on` and its normalized predicate, which gates the imageblock argument, and the
//! body branches on `ib_on == 0` to the buffer way (true) or to the imageblock way (false).
//!
//! With `ib_mode` left without a value the gate is undefined, so the argument is absent, and the
//! branch on the undefined bool takes its false way, the imageblock way: the request is refused
//! `Unsupported{Imageblocks}`, `ImageblockCause::Missing`, on every profile that takes threadgroup
//! memory. With `ib_mode` 0 or 0xffffffff the kernel compiles. Metal, given no value, ran `kib`'s
//! buffer way. A change to either answer shows here.
//!
//! `llvm-as` assembles the module; without it the tests skip visibly. No GPU is used.

use std::sync::Arc;

use crate::budget::SPIRV_WORDS;
use crate::device::DeviceProfile;
use crate::error::{Cause, Error, Feature, ImageblockCause};
use crate::library::{FunctionArtifact, FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{llvm_assemble, meter, AssembleError, Scratch};
use crate::spirv::testing::threadgroup_profiles;

/// The kernel (module docs). Argument 0 is the imageblock `block`, gated by `ib_on`; argument 1
/// `words`; argument 2 `lid`.
const MODULE: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { ptr addrspace(4) }

@_ZL6ib_mode.MTL_FC_INIT_40_j = linkonce_odr hidden addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
@_ZL5ib_on = internal unnamed_addr addrspace(2) global i8 0, align 1
@__metal_implicit_fc_pred_0 = internal addrspace(2) global i8 0, align 1
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @_GLOBAL__sub_I_, ptr null }]

define void @kib(%"struct.metal::_imageblock_base" %block, ptr addrspace(1) noundef %words, <2 x i16> noundef %lid) {
entry:
  %on = load i8, ptr addrspace(2) @_ZL5ib_on, align 1
  %off = icmp eq i8 %on, 0
  br i1 %off, label %buffer, label %cells

cells:
  %cell = tail call ptr addrspace(4) @air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)
  store <4 x float> <float 1.0, float 2.0, float 7.0, float 9.0>, ptr addrspace(4) %cell, align 16
  tail call void @air.wg.barrier(i32 8, i32 1)
  %first = tail call ptr addrspace(4) @air.imageblock_data(<2 x i16> zeroinitializer, i32 0, i16 0)
  %x = load float, ptr addrspace(4) %first, align 16
  %b = bitcast float %x to i32
  %w1 = getelementptr inbounds i32, ptr addrspace(1) %words, i64 1
  store i32 %b, ptr addrspace(1) %w1, align 4
  br label %done

buffer:
  store i32 5, ptr addrspace(1) %words, align 4
  br label %done

done:
  ret void
}

declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
declare void @air.wg.barrier(i32, i32)
declare i8 @air.normalize_function_constant_predicate.i8(i8)

define internal void @_GLOBAL__sub_I_() section "air.static_init" {
  %1 = load i32, ptr addrspace(2) @_ZL6ib_mode.MTL_FC_INIT_40_j, align 4
  %2 = icmp eq i32 %1, -1
  %3 = zext i1 %2 to i8
  store i8 %3, ptr addrspace(2) @_ZL5ib_on, align 1
  %4 = tail call i8 @air.normalize_function_constant_predicate.i8(i8 %3)
  store i8 %4, ptr addrspace(2) @__metal_implicit_fc_pred_0, align 1
  ret void
}

!air.kernel = !{!30}
!air.function_constants = !{!10}
!air.version = !{!20}
!air.language_version = !{!21}

!1 = !{}
!5 = !{ptr addrspace(2) @__metal_implicit_fc_pred_0, !"bool", !"ib_on"}
!10 = !{ptr addrspace(2) @_ZL6ib_mode.MTL_FC_INIT_40_j, !"uint", !"ib_mode", i32 40}
!11 = !{i32 0, !"air.function_constant", !5, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 16, !"air.struct_type_info", !12, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"imageblock<Cell, layout_explicit>", !"air.arg_name", !"block"}
!12 = !{i32 0, i32 16, i32 0, !"float4", !"colour"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"words"}
!14 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}
!22 = !{!11, !13, !14}
!30 = !{ptr @kib, !1, !22}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// [`MODULE`] assembled, or `None` (skipped visibly) without `llvm-as`.
fn module() -> Option<Vec<u8>> {
    let scratch = Scratch::new("m2v-undefined-imageblock-gate");
    let ll = scratch.path().join("undefined_imageblock_gate.ll");
    std::fs::write(&ll, MODULE).expect("write");
    match llvm_assemble(&ll) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the module: {why}"),
    }
}

/// `kib` compiled on `p` with `ib_mode` at `value`, or without a value for `None`.
fn compile(
    bc: &[u8],
    value: Option<u32>,
    p: &DeviceProfile,
) -> Result<Arc<FunctionArtifact>, Error> {
    let values = match value {
        Some(v) => FunctionConstantValues::defaults().with_index(
            40,
            FunctionConstantValue::new(DataType::UInt, v.to_le_bytes()),
        ),
        None => FunctionConstantValues::defaults(),
    };
    compile_bitcode(
        bc,
        EntryRef::Name("kib"),
        &values,
        p,
        &LoweringInputs::new(),
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// Without a value for `ib_mode` the imageblock way is taken with the imageblock absent: refused
/// `Imageblocks`, `Missing`, on every profile that takes threadgroup memory.
#[test]
fn an_imageblock_gated_on_a_constant_without_a_value_is_refused_missing() {
    let Some(bc) = module() else { return };
    for (stem, p) in threadgroup_profiles().expect("profiles") {
        match compile(&bc, None, &p) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::Imageblocks, "{stem}: {u}");
                assert_eq!(
                    u.cause,
                    Some(Cause::Imageblocks(ImageblockCause::Missing)),
                    "{stem}: {u}"
                );
            }
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
}

/// With `ib_mode` 0 (the buffer way, the imageblock absent) or 0xffffffff (the imageblock way, the
/// imageblock present) the kernel compiles on every profile that takes threadgroup memory.
#[test]
fn an_imageblock_gated_on_a_constant_with_a_value_compiles() {
    let Some(bc) = module() else { return };
    for (stem, p) in threadgroup_profiles().expect("profiles") {
        for v in [0, u32::MAX] {
            compile(&bc, Some(v), &p).unwrap_or_else(|e| panic!("{stem} ib_mode {v:#x}: {e}"));
        }
    }
}
