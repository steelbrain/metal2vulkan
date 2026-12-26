; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_large_vector_dynamic_lane"(i32 addrspace(1)* %0, i32 %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "no-builtins" {

"entry":
  %2 = and i32 %1, 7
  %3 = mul i32 %1, 5
  %4 = and i32 %3, 7
  %5 = add i32 %1, 1000
  %6 = insertelement <8 x i32> <i32 1, i32 11, i32 21, i32 31, i32 41, i32 51, i32 61, i32 71>, i32 %5, i32 %2
  %7 = extractelement <8 x i32> %6, i32 %4
  %8 = extractelement <8 x i32> %6, i32 %2
  %9 = shl i32 %1, 1
  %10 = zext i32 %9 to i64
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %10
  store i32 %7, i32 addrspace(1)* %11, align 4
  %12 = or i32 %9, 1
  %13 = zext i32 %12 to i64
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %13
  store i32 %8, i32 addrspace(1)* %14, align 4
  ret void
}

!air.kernel = !{!24}
!air.version = !{!25}
!air.language_version = !{!26}
!20 = !{}
!21 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!22 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!23 = !{!21, !22}
!24 = !{void (i32 addrspace(1)*, i32)* @"kernel_large_vector_dynamic_lane", !20, !23}
!25 = !{i32 2, i32 8, i32 0}
!26 = !{!"Metal", i32 3, i32 0, i32 0}
