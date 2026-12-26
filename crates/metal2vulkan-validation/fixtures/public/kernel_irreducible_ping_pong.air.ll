; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_irreducible_ping_pong.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"irreducible_ping_pong"(i32 addrspace(1)* %"output", i32 addrspace(1)* %"input", i32 %"tid") {

"entry":
  %0 = zext i32 %"tid" to i64
  %1 = getelementptr inbounds i32, i32 addrspace(1)* %"input", i64 %0
  %2 = load i32, i32 addrspace(1)* %1, align 4
  %3 = and i32 %2, 1
  %4 = icmp eq i32 %3, 1
  br i1 %4, label %"b", label %"a"

"a":
  %5 = phi i32 [ 0, %"entry" ], [ %13, %"b" ]
  %6 = phi i32 [ 1, %"entry" ], [ %12, %"b" ]
  %7 = mul i32 %6, 3
  %8 = add i32 %5, 1
  %9 = icmp uge i32 %8, %2
  br i1 %9, label %"exit", label %"b"

"b":
  %10 = phi i32 [ 0, %"entry" ], [ %8, %"a" ]
  %11 = phi i32 [ 2, %"entry" ], [ %7, %"a" ]
  %12 = add i32 %11, 5
  %13 = add i32 %10, 1
  %14 = icmp uge i32 %13, %2
  br i1 %14, label %"exit", label %"a"

"exit":
  %15 = phi i32 [ %7, %"a" ], [ %12, %"b" ]
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %"output", i64 %0
  store i32 %15, i32 addrspace(1)* %16, align 4
  ret void
}

!air.kernel = !{!24}
!19 = !{}
!20 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!21 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"input"}
!22 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!23 = !{!20, !21, !22}
!24 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"irreducible_ping_pong", !19, !23}
!air.version = !{!25}
!25 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!26}
!26 = !{!"Metal", i32 4, i32 0, i32 0}
