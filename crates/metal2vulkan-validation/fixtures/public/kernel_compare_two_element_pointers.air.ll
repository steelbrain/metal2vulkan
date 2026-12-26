; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_compare_two_element_pointers.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"compare_two_element_pointers"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %"buf", float addrspace(1)* nocapture noundef "air-buffer-no-alias" %"out", i32 %"gid") {

"entry":
  %0 = zext i32 %"gid" to i64
  %1 = lshr i32 %"gid", 1
  %2 = shl i32 %1, 1
  %3 = zext i32 %2 to i64
  %4 = getelementptr inbounds float, float addrspace(1)* %"buf", i64 %0
  %5 = getelementptr inbounds float, float addrspace(1)* %"buf", i64 %3
  %6 = getelementptr inbounds float, float addrspace(1)* %"buf", i64 3
  %7 = load float, float addrspace(1)* %4, align 4
  %8 = load float, float addrspace(1)* %6, align 4
  %9 = icmp eq float addrspace(1)* %4, %5
  %10 = select i1 %9, float 0x4059000000000000, float 0x0000000000000000
  %11 = fadd float %10, %7
  %12 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %0
  store float %11, float addrspace(1)* %12, align 4
  %13 = icmp ne float addrspace(1)* %4, %6
  %14 = select i1 %13, float 0x408F400000000000, float 0x0000000000000000
  %15 = fadd float %14, %8
  %16 = add nuw nsw i32 %"gid", 8
  %17 = zext i32 %16 to i64
  %18 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %17
  store float %15, float addrspace(1)* %18, align 4
  ret void
}

!air.kernel = !{!25}
!20 = !{}
!21 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!22 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!23 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!24 = !{!21, !22, !23}
!25 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @"compare_two_element_pointers", !20, !24}
!air.version = !{!26}
!26 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!27}
!27 = !{!"Metal", i32 4, i32 0, i32 0}
