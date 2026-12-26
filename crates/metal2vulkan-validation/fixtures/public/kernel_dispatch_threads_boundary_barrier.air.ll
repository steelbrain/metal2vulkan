; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"kernel_dispatch_threads_boundary_barrier"(i32 addrspace(1)* %"output", <3 x i32> %"gid", <3 x i32> %"local_size") {

"entry":
  tail call void (i32, i32) @"air.wg.barrier"(i32 0, i32 1)
  %0 = extractelement <3 x i32> %"gid", i64 0
  %1 = extractelement <3 x i32> %"gid", i64 1
  %2 = mul i32 %1, 10
  %3 = add i32 %2, %0
  %4 = zext i32 %3 to i64
  %5 = extractelement <3 x i32> %"local_size", i64 0
  %6 = extractelement <3 x i32> %"local_size", i64 1
  %7 = mul i32 %6, 100
  %8 = add i32 %7, %5
  %9 = getelementptr i32, i32 addrspace(1)* %"output", i64 %4
  store i32 %8, i32 addrspace(1)* %9, align 4
  ret void
}

declare void @"air.wg.barrier"(i32, i32)

!air.kernel = !{!18}
!13 = !{}
!14 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}
!15 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3"}
!16 = !{i32 2, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3"}
!17 = !{!14, !15, !16}
!18 = !{void (i32 addrspace(1)*, <3 x i32>, <3 x i32>)* @"kernel_dispatch_threads_boundary_barrier", !13, !17}
!air.version = !{!19}
!19 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!20}
!20 = !{!"Metal", i32 3, i32 1, i32 0}
