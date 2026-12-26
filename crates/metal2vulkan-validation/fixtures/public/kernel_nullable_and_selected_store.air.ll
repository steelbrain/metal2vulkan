; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_nullable_and_selected_store.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"nullable_and_selected_store"(float addrspace(1)* nocapture noundef "air-buffer-no-alias" %"c", float addrspace(1)* nocapture noundef "air-buffer-no-alias" %"out", i32 %"gid") {

"entry":
  %0 = zext i32 %"gid" to i64
  %1 = icmp ult i32 %"gid", 4
  %2 = getelementptr inbounds float, float addrspace(1)* %"c", i64 %0
  %3 = select i1 %1, float addrspace(1)* %2, float addrspace(1)* null
  %4 = icmp eq float addrspace(1)* %3, null
  %5 = select i1 %4, float 0x3FF0000000000000, float 0x0000000000000000
  %6 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %0
  store float %5, float addrspace(1)* %6, align 4
  %7 = select i1 %1, float addrspace(1)* %"c", float addrspace(1)* %"out"
  %8 = add nuw nsw i32 %"gid", 8
  %9 = zext i32 %8 to i64
  %10 = getelementptr inbounds float, float addrspace(1)* %7, i64 %9
  %11 = uitofp i32 %8 to float
  store float %11, float addrspace(1)* %10, align 4
  %12 = getelementptr inbounds float, float addrspace(1)* %"c", i64 %9
  %13 = load float, float addrspace(1)* %12, align 4
  %14 = add nuw nsw i32 %"gid", 16
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %15
  store float %13, float addrspace(1)* %16, align 4
  ret void
}

!air.kernel = !{!24}
!19 = !{}
!20 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!21 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!22 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!23 = !{!20, !21, !22}
!24 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @"nullable_and_selected_store", !19, !23}
!air.version = !{!25}
!25 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!26}
!26 = !{!"Metal", i32 4, i32 0, i32 0}
