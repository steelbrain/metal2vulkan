; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"kernel_dispatch_threads_short_group_simd"(i32 addrspace(1)* %"output", <3 x i32> %"gid", i32 %"lane", i32 %"groups", i32 %"width", i32 %"group_index") {

"entry":
  %0 = extractelement <3 x i32> %"gid", i64 0
  %1 = extractelement <3 x i32> %"gid", i64 1
  %2 = mul i32 %1, 10
  %3 = add i32 %2, %0
  %4 = mul i32 %3, 3
  %5 = zext i32 %4 to i64
  %6 = mul i32 %"groups", 100
  %7 = add i32 %6, %"width"
  %8 = getelementptr i32, i32 addrspace(1)* %"output", i64 %5
  store i32 %"lane", i32 addrspace(1)* %8, align 4
  %9 = add i64 %5, 1
  %10 = getelementptr i32, i32 addrspace(1)* %"output", i64 %9
  store i32 %7, i32 addrspace(1)* %10, align 4
  %11 = add i64 %5, 2
  %12 = getelementptr i32, i32 addrspace(1)* %"output", i64 %11
  store i32 %"group_index", i32 addrspace(1)* %12, align 4
  ret void
}

!air.kernel = !{!28}
!20 = !{}
!21 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}
!22 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3"}
!23 = !{i32 2, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint"}
!24 = !{i32 3, !"air.simdgroups_per_threadgroup", !"air.arg_type_name", !"uint"}
!25 = !{i32 4, !"air.threads_per_simdgroup", !"air.arg_type_name", !"uint"}
!26 = !{i32 5, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint"}
!27 = !{!21, !22, !23, !24, !25, !26}
!28 = !{void (i32 addrspace(1)*, <3 x i32>, i32, i32, i32, i32)* @"kernel_dispatch_threads_short_group_simd", !20, !27}
!air.version = !{!29}
!29 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!30}
!30 = !{!"Metal", i32 3, i32 1, i32 0}
