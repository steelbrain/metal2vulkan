; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_pointer_phi_between_two_buffers.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"pointer_phi_between_two_buffers"(i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %"a", i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %"b", i32 addrspace(1)* nocapture noundef "air-buffer-no-alias" %"out", i32 %"gid") {

"entry":
  %0 = icmp ult i32 %"gid", 4
  br i1 %0, label %"take_a", label %"take_b"

"take_a":
  br label %"merge"

"take_b":
  br label %"merge"

"merge":
  %1 = phi i32 addrspace(1)* [ %"a", %"take_a" ], [ %"b", %"take_b" ]
  %2 = phi i32 addrspace(1)* [ %"b", %"take_a" ], [ %"a", %"take_b" ]
  %3 = zext i32 %"gid" to i64
  %4 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %3
  %5 = load i32, i32 addrspace(1)* %4, align 4
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %3
  store i32 %5, i32 addrspace(1)* %6, align 4
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %3
  %8 = load i32, i32 addrspace(1)* %7, align 4
  %9 = add nuw nsw i32 %"gid", 8
  %10 = zext i32 %9 to i64
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %10
  store i32 %8, i32 addrspace(1)* %11, align 4
  %12 = sub nuw nsw i32 7, %"gid"
  %13 = zext i32 %12 to i64
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %13
  %15 = load i32, i32 addrspace(1)* %14, align 4
  %16 = add nuw nsw i32 %"gid", 16
  %17 = zext i32 %16 to i64
  %18 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %17
  store i32 %15, i32 addrspace(1)* %18, align 4
  ret void
}

!air.kernel = !{!27}
!21 = !{}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!23 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!24 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!25 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!26 = !{!22, !23, !24, !25}
!27 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"pointer_phi_between_two_buffers", !21, !26}
!air.version = !{!28}
!28 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!29}
!29 = !{!"Metal", i32 4, i32 0, i32 0}
