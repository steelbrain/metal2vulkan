; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"vertex_narrow_attributes"(i8 %"byte", <2 x i16> %"words", i32 addrspace(1)* %"output", i32 %"vertex_id") {
  %1 = extractelement <2 x i16> %"words", i64 0
  %2 = extractelement <2 x i16> %"words", i64 1
  %3 = zext i8 %"byte" to i32
  %4 = zext i16 %1 to i32
  %5 = zext i16 %2 to i32
  %6 = add i32 %3, %4
  %7 = add i32 %6, %5
  %8 = zext i32 %"vertex_id" to i64
  %9 = getelementptr i32, i32 addrspace(1)* %"output", i64 %8
  store i32 %7, i32 addrspace(1)* %9, align 4
  ret void
}

!air.vertex = !{!22}
!16 = !{}
!17 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"uchar"}
!18 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"ushort2"}
!19 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}
!20 = !{i32 3, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!21 = !{!17, !18, !19, !20}
!22 = !{void (i8, <2 x i16>, i32 addrspace(1)*, i32)* @"vertex_narrow_attributes", !16, !21}
!air.version = !{!23}
!23 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!24}
!24 = !{!"Metal", i32 3, i32 1, i32 0}
