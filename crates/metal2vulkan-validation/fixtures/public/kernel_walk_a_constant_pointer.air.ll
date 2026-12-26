; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_walk_a_constant_pointer"(float addrspace(2)* %"src", float addrspace(1)* %"dst", i32 %"gid") {

"entry":
  br label %"outer"

"outer":
  %0 = phi i32 [ 0, %"entry" ], [ %12, %"latch" ]
  %1 = phi float addrspace(2)* [ %"src", %"entry" ], [ %8, %"latch" ]
  %2 = phi float [ 0x0000000000000000, %"entry" ], [ %11, %"latch" ]
  br label %"inner"

"inner":
  %3 = phi i32 [ 0, %"outer" ], [ %9, %"inner" ]
  %4 = phi float addrspace(2)* [ %1, %"outer" ], [ %8, %"inner" ]
  %5 = phi float [ %2, %"outer" ], [ %7, %"inner" ]
  %6 = load float, float addrspace(2)* %4, align 4
  %7 = fadd float %5, %6
  %8 = getelementptr inbounds float, float addrspace(2)* %4, i64 1
  %9 = add i32 %3, 1
  %10 = icmp sge i32 %9, 4
  br i1 %10, label %"latch", label %"inner"

"latch":
  %11 = phi float [ %7, %"inner" ]
  %12 = add i32 %0, 1
  %13 = icmp sge i32 %12, 2
  br i1 %13, label %"exit", label %"outer"

"exit":
  store float %11, float addrspace(1)* %"dst", align 4
  ret void
}

!air.kernel = !{!25}
!20 = !{}
!21 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}
!22 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}
!23 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!24 = !{!21, !22, !23}
!25 = !{void (float addrspace(2)*, float addrspace(1)*, i32)* @"kernel_walk_a_constant_pointer", !20, !24}
!air.version = !{!26}
!26 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!27}
!27 = !{!"Metal", i32 4, i32 0, i32 0}
