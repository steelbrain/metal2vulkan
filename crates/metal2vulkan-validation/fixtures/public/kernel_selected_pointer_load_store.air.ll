; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_selected_pointer_load_store.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"selected_pointer_load_store"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %"a", float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %"b", float addrspace(1)* nocapture noundef "air-buffer-no-alias" %"out", i32 %"gid") {

"entry":
  %0 = zext i32 %"gid" to i64
  %1 = icmp ult i32 %"gid", 4
  %2 = getelementptr inbounds float, float addrspace(1)* %"a", i64 %0
  %3 = getelementptr inbounds float, float addrspace(1)* %"b", i64 %0
  %4 = select i1 %1, float addrspace(1)* %2, float addrspace(1)* %3
  %5 = load float, float addrspace(1)* %4, align 4
  %6 = add nuw nsw i32 %"gid", 8
  %7 = zext i32 %6 to i64
  %8 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %0
  %9 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %7
  %10 = select i1 %1, float addrspace(1)* %8, float addrspace(1)* %9
  store float %5, float addrspace(1)* %10, align 4
  %11 = select i1 %1, float addrspace(1)* %"b", float addrspace(1)* %"a"
  %12 = getelementptr inbounds float, float addrspace(1)* %11, i64 %0
  %13 = load float, float addrspace(1)* %12, align 4
  %14 = add nuw nsw i32 %"gid", 16
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %15
  store float %13, float addrspace(1)* %16, align 4
  ret void
}

!air.kernel = !{!28}
!22 = !{}
!23 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!24 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!25 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!26 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!27 = !{!23, !24, !25, !26}
!28 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32)* @"selected_pointer_load_store", !22, !27}
!air.version = !{!29}
!29 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!30}
!30 = !{!"Metal", i32 4, i32 0, i32 0}
