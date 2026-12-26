; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_irreducible_three_way.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"irreducible_three_way"(i32 addrspace(1)* %"output", i32 addrspace(1)* %"input", i32 %"tid") {

"entry":
  %0 = zext i32 %"tid" to i64
  %1 = getelementptr inbounds i32, i32 addrspace(1)* %"input", i64 %0
  %2 = load i32, i32 addrspace(1)* %1, align 4
  %3 = shl i32 %"tid", 2
  %4 = zext i32 %3 to i64
  %5 = getelementptr inbounds i32, i32 addrspace(1)* %"output", i64 %4
  %6 = urem i32 %2, 3
  switch i32 %6, label %"a" [ i32 1, label %"b" i32 2, label %"c" ]

"a":
  %7 = phi i32 [ 0, %"entry" ], [ %22, %"c" ]
  %8 = phi i32 [ 10, %"entry" ], [ %21, %"c" ]
  %9 = mul i32 %8, 3
  %10 = add i32 %7, 1
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 0
  %12 = icmp uge i32 %10, %2
  br i1 %12, label %"exit", label %"b"

"b":
  %13 = phi i32 [ 0, %"entry" ], [ %10, %"a" ]
  %14 = phi i32 [ 20, %"entry" ], [ %9, %"a" ]
  %15 = add i32 %14, 7
  %16 = add i32 %13, 1
  %17 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 1
  %18 = icmp uge i32 %16, %2
  br i1 %18, label %"exit", label %"c"

"c":
  %19 = phi i32 [ 0, %"entry" ], [ %16, %"b" ]
  %20 = phi i32 [ 30, %"entry" ], [ %15, %"b" ]
  %21 = xor i32 %20, 255
  %22 = add i32 %19, 1
  %23 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 2
  %24 = icmp uge i32 %22, %2
  br i1 %24, label %"exit", label %"a"

"exit":
  %25 = phi i32 addrspace(1)* [ %11, %"a" ], [ %17, %"b" ], [ %23, %"c" ]
  %26 = phi i32 [ %9, %"a" ], [ %15, %"b" ], [ %21, %"c" ]
  store i32 %26, i32 addrspace(1)* %25, align 4
  ret void
}

!air.kernel = !{!24}
!19 = !{}
!20 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!21 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"input"}
!22 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!23 = !{!20, !21, !22}
!24 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"irreducible_three_way", !19, !23}
!air.version = !{!25}
!25 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!26}
!26 = !{!"Metal", i32 4, i32 0, i32 0}
