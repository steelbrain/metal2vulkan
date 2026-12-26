; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_irreducible_three_buffers.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"irreducible_three_buffers"(i32 addrspace(1)* %"out0", i32 addrspace(1)* %"out1", i32 addrspace(1)* %"out2", i32 addrspace(1)* %"input", i32 %"tid") {

"entry":
  %0 = zext i32 %"tid" to i64
  %1 = getelementptr inbounds i32, i32 addrspace(1)* %"input", i64 %0
  %2 = load i32, i32 addrspace(1)* %1, align 4
  %3 = urem i32 %2, 3
  switch i32 %3, label %"a" [ i32 1, label %"b" i32 2, label %"c" ]

"a":
  %4 = phi i32 [ 0, %"entry" ], [ %19, %"c" ]
  %5 = phi i32 [ 10, %"entry" ], [ %18, %"c" ]
  %6 = mul i32 %5, 3
  %7 = add i32 %4, 1
  %8 = getelementptr inbounds i32, i32 addrspace(1)* %"out0", i64 %0
  %9 = icmp uge i32 %7, %2
  br i1 %9, label %"exit", label %"b"

"b":
  %10 = phi i32 [ 0, %"entry" ], [ %7, %"a" ]
  %11 = phi i32 [ 20, %"entry" ], [ %6, %"a" ]
  %12 = add i32 %11, 7
  %13 = add i32 %10, 1
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %"out1", i64 %0
  %15 = icmp uge i32 %13, %2
  br i1 %15, label %"exit", label %"c"

"c":
  %16 = phi i32 [ 0, %"entry" ], [ %13, %"b" ]
  %17 = phi i32 [ 30, %"entry" ], [ %12, %"b" ]
  %18 = xor i32 %17, 255
  %19 = add i32 %16, 1
  %20 = getelementptr inbounds i32, i32 addrspace(1)* %"out2", i64 %0
  %21 = icmp uge i32 %19, %2
  br i1 %21, label %"exit", label %"a"

"exit":
  %22 = phi i32 addrspace(1)* [ %8, %"a" ], [ %14, %"b" ], [ %20, %"c" ]
  %23 = phi i32 [ %6, %"a" ], [ %12, %"b" ], [ %18, %"c" ]
  store i32 %23, i32 addrspace(1)* %22, align 4
  ret void
}

!air.kernel = !{!29}
!22 = !{}
!23 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out0"}
!24 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out1"}
!25 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out2"}
!26 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"input"}
!27 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!28 = !{!23, !24, !25, !26, !27}
!29 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"irreducible_three_buffers", !22, !28}
!air.version = !{!30}
!30 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!31}
!31 = !{!"Metal", i32 4, i32 0, i32 0}
