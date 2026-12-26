; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_stage_input_word.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"stage_input_word"(<3 x i32> %"input", i32 addrspace(1)* %"output") {
  %1 = extractelement <3 x i32> %"input", i64 0
  store i32 %1, i32 addrspace(1)* %"output", align 4
  ret void
}

!air.kernel = !{!20}
!16 = !{}
!17 = !{i32 0, !"air.stage_in", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"uint3", !"air.arg_name", !"input"}
!18 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!19 = !{!17, !18}
!20 = !{void (<3 x i32>, i32 addrspace(1)*)* @"stage_input_word", !16, !19}
!air.version = !{!21}
!21 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!22}
!22 = !{!"Metal", i32 4, i32 0, i32 0}
