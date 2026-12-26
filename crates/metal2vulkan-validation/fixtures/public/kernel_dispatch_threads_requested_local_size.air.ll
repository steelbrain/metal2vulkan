; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"kernel_dispatch_threads_requested_local_size"(i32 addrspace(1)* %"output", <3 x i32> %"gid", <3 x i32> %"local_size", <3 x i32> %"requested_size") {

"entry":
  %0 = extractelement <3 x i32> %"gid", i64 0
  %1 = extractelement <3 x i32> %"gid", i64 1
  %2 = mul i32 %1, 10
  %3 = add i32 %2, %0
  %4 = mul i32 %3, 2
  %5 = zext i32 %4 to i64
  %6 = extractelement <3 x i32> %"local_size", i64 0
  %7 = extractelement <3 x i32> %"local_size", i64 1
  %8 = mul i32 %7, 100
  %9 = add i32 %8, %6
  %10 = extractelement <3 x i32> %"requested_size", i64 0
  %11 = extractelement <3 x i32> %"requested_size", i64 1
  %12 = mul i32 %11, 100
  %13 = add i32 %12, %10
  %14 = getelementptr i32, i32 addrspace(1)* %"output", i64 %5
  store i32 %9, i32 addrspace(1)* %14, align 4
  %15 = add i64 %5, 1
  %16 = getelementptr i32, i32 addrspace(1)* %"output", i64 %15
  store i32 %13, i32 addrspace(1)* %16, align 4
  ret void
}

!air.kernel = !{!21}
!15 = !{}
!16 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}
!17 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3"}
!18 = !{i32 2, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3"}
!19 = !{i32 3, !"air.dispatch_threads_per_threadgroup", !"air.arg_type_name", !"uint3"}
!20 = !{!16, !17, !18, !19}
!21 = !{void (i32 addrspace(1)*, <3 x i32>, <3 x i32>, <3 x i32>)* @"kernel_dispatch_threads_requested_local_size", !15, !20}
!air.version = !{!22}
!22 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!23}
!23 = !{!"Metal", i32 3, i32 1, i32 0}
