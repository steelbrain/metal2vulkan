; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"

@"vector_value.MTL_FC_INIT_0_Dv4_j" = internal addrspace(2) externally_initialized constant <4 x i32> undef, section "air.fc_initializer", align 16

define void @"kernel_vector_function_constant"(i32 addrspace(1)* %"output") {
  %1 = load <4 x i32>, <4 x i32> addrspace(2)* @"vector_value.MTL_FC_INIT_0_Dv4_j", align 16
  %2 = extractelement <4 x i32> %1, i64 0
  %3 = extractelement <4 x i32> %1, i64 1
  %4 = extractelement <4 x i32> %1, i64 2
  %5 = extractelement <4 x i32> %1, i64 3
  %6 = add i32 %2, %3
  %7 = add i32 %6, %4
  %8 = add i32 %7, %5
  store i32 %8, i32 addrspace(1)* %"output", align 4
  ret void
}

!air.kernel = !{!15}
!air.function_constants = !{!16}
!12 = !{}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}
!14 = !{!13}
!15 = !{void (i32 addrspace(1)*)* @"kernel_vector_function_constant", !12, !14}
!16 = !{<4 x i32> addrspace(2)* @"vector_value.MTL_FC_INIT_0_Dv4_j", !"uint4", !"vector_value", i32 0}
!air.version = !{!17}
!17 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!18}
!18 = !{!"Metal", i32 3, i32 1, i32 0}
