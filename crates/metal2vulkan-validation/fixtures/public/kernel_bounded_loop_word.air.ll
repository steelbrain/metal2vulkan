; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_bounded_loop_word.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"bounded_loop_word"(i32 addrspace(1)* %"output", i32 addrspace(1)* %"count") {

"entry":
  %0 = load i32, i32 addrspace(1)* %"count", align 4
  br label %"loop"

"loop":
  %1 = phi i32 [ 0, %"entry" ], [ %6, %"body" ]
  %2 = phi i32 [ 0, %"entry" ], [ %5, %"body" ]
  %3 = icmp ult i32 %1, %0
  br i1 %3, label %"body", label %"exit"

"body":
  %4 = add i32 %1, 1
  %5 = add i32 %2, %4
  %6 = add i32 %1, 1
  br label %"loop"

"exit":
  store i32 %2, i32 addrspace(1)* %"output", align 4
  ret void
}

!air.kernel = !{!19}
!15 = !{}
!16 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!17 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"count"}
!18 = !{!16, !17}
!19 = !{void (i32 addrspace(1)*, i32 addrspace(1)*)* @"bounded_loop_word", !15, !18}
!air.version = !{!20}
!20 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!21}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
