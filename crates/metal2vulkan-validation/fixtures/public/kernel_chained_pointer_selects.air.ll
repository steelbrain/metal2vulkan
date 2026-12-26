; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_chained_pointer_selects.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"chained_pointer_selects"(i32 addrspace(1)* nocapture noundef "air-buffer-no-alias" %"a", i32 addrspace(1)* nocapture noundef "air-buffer-no-alias" %"b", i32 addrspace(1)* nocapture noundef "air-buffer-no-alias" %"c", i32 addrspace(1)* nocapture noundef "air-buffer-no-alias" %"out", i32 %"gid") {

"entry":
  %0 = and i32 %"gid", 1
  %1 = icmp ne i32 %0, 0
  %2 = select i1 %1, i32 addrspace(1)* %"a", i32 addrspace(1)* %"b"
  %3 = icmp ult i32 %"gid", 4
  %4 = select i1 %3, i32 addrspace(1)* %2, i32 addrspace(1)* %"c"
  %5 = zext i32 %"gid" to i64
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %5
  %7 = load i32, i32 addrspace(1)* %6, align 4
  %8 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %5
  store i32 %7, i32 addrspace(1)* %8, align 4
  %9 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 1
  %10 = load i32, i32 addrspace(1)* %9, align 4
  %11 = add nuw nsw i32 %"gid", 8
  %12 = zext i32 %11 to i64
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %12
  store i32 %10, i32 addrspace(1)* %13, align 4
  %14 = add nuw nsw i32 %"gid", 500
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %12
  store i32 %14, i32 addrspace(1)* %15, align 4
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %"a", i64 %12
  %17 = load i32, i32 addrspace(1)* %16, align 4
  %18 = add nuw nsw i32 %"gid", 16
  %19 = zext i32 %18 to i64
  %20 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %19
  store i32 %17, i32 addrspace(1)* %20, align 4
  %21 = getelementptr inbounds i32, i32 addrspace(1)* %"b", i64 %12
  %22 = load i32, i32 addrspace(1)* %21, align 4
  %23 = add nuw nsw i32 %"gid", 24
  %24 = zext i32 %23 to i64
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %24
  store i32 %22, i32 addrspace(1)* %25, align 4
  %26 = getelementptr inbounds i32, i32 addrspace(1)* %"c", i64 %12
  %27 = load i32, i32 addrspace(1)* %26, align 4
  %28 = add nuw nsw i32 %"gid", 32
  %29 = zext i32 %28 to i64
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %29
  store i32 %27, i32 addrspace(1)* %30, align 4
  ret void
}

!air.kernel = !{!28}
!21 = !{}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!23 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!24 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"c"}
!25 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!26 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!27 = !{!22, !23, !24, !25, !26}
!28 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"chained_pointer_selects", !21, !27}
!air.version = !{!29}
!29 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!30}
!30 = !{!"Metal", i32 4, i32 0, i32 0}
