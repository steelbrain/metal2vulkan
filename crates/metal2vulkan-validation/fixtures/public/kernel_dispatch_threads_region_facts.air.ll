; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"kernel_dispatch_threads_region_facts"(i32 addrspace(1)* %"output", <3 x i32> %"gid", i32 %"flat", <3 x i32> %"threads_per_grid", <3 x i32> %"groups_per_grid", <3 x i32> %"group_position") {

"entry":
  %0 = extractelement <3 x i32> %"gid", i64 0
  %1 = extractelement <3 x i32> %"gid", i64 1
  %2 = mul i32 %1, 10
  %3 = add i32 %2, %0
  %4 = mul i32 %3, 4
  %5 = zext i32 %4 to i64
  %6 = extractelement <3 x i32> %"threads_per_grid", i64 0
  %7 = extractelement <3 x i32> %"threads_per_grid", i64 1
  %8 = mul i32 %6, 10
  %9 = add i32 %8, %7
  %10 = extractelement <3 x i32> %"groups_per_grid", i64 0
  %11 = extractelement <3 x i32> %"groups_per_grid", i64 1
  %12 = mul i32 %10, 10
  %13 = add i32 %12, %11
  %14 = extractelement <3 x i32> %"group_position", i64 0
  %15 = extractelement <3 x i32> %"group_position", i64 1
  %16 = mul i32 %14, 10
  %17 = add i32 %16, %15
  %18 = getelementptr i32, i32 addrspace(1)* %"output", i64 %5
  store i32 %"flat", i32 addrspace(1)* %18, align 4
  %19 = add i64 %5, 1
  %20 = getelementptr i32, i32 addrspace(1)* %"output", i64 %19
  store i32 %9, i32 addrspace(1)* %20, align 4
  %21 = add i64 %5, 2
  %22 = getelementptr i32, i32 addrspace(1)* %"output", i64 %21
  store i32 %13, i32 addrspace(1)* %22, align 4
  %23 = add i64 %5, 3
  %24 = getelementptr i32, i32 addrspace(1)* %"output", i64 %23
  store i32 %17, i32 addrspace(1)* %24, align 4
  ret void
}

!air.kernel = !{!28}
!20 = !{}
!21 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}
!22 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3"}
!23 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint"}
!24 = !{i32 3, !"air.threads_per_grid", !"air.arg_type_name", !"uint3"}
!25 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3"}
!26 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3"}
!27 = !{!21, !22, !23, !24, !25, !26}
!28 = !{void (i32 addrspace(1)*, <3 x i32>, i32, <3 x i32>, <3 x i32>, <3 x i32>)* @"kernel_dispatch_threads_region_facts", !20, !27}
!air.version = !{!29}
!29 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!30}
!30 = !{!"Metal", i32 3, i32 1, i32 0}
