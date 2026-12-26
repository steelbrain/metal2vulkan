; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"escaping_pointer_integers"(i8 addrspace(1)* %"data", i8 addrspace(2)* %"constants", i64 addrspace(1)* %"output") {

"entry":
  %0 = getelementptr i8, i8 addrspace(1)* %"data", i64 12
  %1 = ptrtoint i8 addrspace(1)* %"data" to i64
  %2 = ptrtoint i8 addrspace(1)* %0 to i64
  %3 = sub i64 %2, %1
  %4 = getelementptr i64, i64 addrspace(1)* %"output", i64 1
  store i64 %3, i64 addrspace(1)* %4, align 8
  %5 = getelementptr i8, i8 addrspace(2)* %"constants", i64 28
  %6 = ptrtoint i8 addrspace(2)* %"constants" to i64
  %7 = ptrtoint i8 addrspace(2)* %5 to i64
  %8 = sub i64 %7, %6
  %9 = getelementptr i64, i64 addrspace(1)* %"output", i64 2
  store i64 %8, i64 addrspace(1)* %9, align 8
  %10 = getelementptr i8, i8 addrspace(1)* %"data", i64 12
  %11 = ptrtoint i8 addrspace(1)* %"data" to i32
  %12 = ptrtoint i8 addrspace(1)* %10 to i32
  %13 = sub i32 %12, %11
  %14 = zext i32 %13 to i64
  %15 = getelementptr i64, i64 addrspace(1)* %"output", i64 3
  store i64 %14, i64 addrspace(1)* %15, align 8
  %16 = getelementptr i8, i8 addrspace(2)* %"constants", i64 28
  %17 = ptrtoint i8 addrspace(2)* %"constants" to i32
  %18 = ptrtoint i8 addrspace(2)* %16 to i32
  %19 = sub i32 %18, %17
  %20 = zext i32 %19 to i64
  %21 = getelementptr i64, i64 addrspace(1)* %"output", i64 4
  store i64 %20, i64 addrspace(1)* %21, align 8
  ret void
}

!air.fragment = !{!23}
!18 = !{}
!19 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"data"}
!20 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"constants"}
!21 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"output"}
!22 = !{!19, !20, !21}
!23 = !{void (i8 addrspace(1)*, i8 addrspace(2)*, i64 addrspace(1)*)* @"escaping_pointer_integers", !18, !22}
!air.version = !{!24}
!24 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!25}
!25 = !{!"Metal", i32 4, i32 0, i32 0}
