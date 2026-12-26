; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::texture2d" = type { i8 addrspace(1)* }

define void @"texture_array_width"(%"struct.metal::texture2d"* readonly nocapture %"textures", i32 addrspace(1)* writeonly nocapture noundef %"out") local_unnamed_addr convergent nounwind {

"entry":
  %0 = getelementptr %"struct.metal::texture2d", %"struct.metal::texture2d"* %"textures", i64 1, i32 0
  %1 = load i8 addrspace(1)*, i8 addrspace(1)** %0, align 8
  %2 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_width_texture_2d"(i8 addrspace(1)* readonly nocapture %1, i32 0) convergent readnone nounwind
  store i32 %2, i32 addrspace(1)* %"out", align 4
  ret void
}

declare i32 @"air.get_width_texture_2d"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr convergent readnone nounwind

!air.kernel = !{!24}
!20 = !{}
!21 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 2, !"air.sample", !"air.arg_type_name", !"array<texture2d<float, sample>, 2>", !"air.arg_name", !"textures"}
!22 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!23 = !{!21, !22}
!24 = !{void (%"struct.metal::texture2d"*, i32 addrspace(1)*)* @"texture_array_width", !20, !23}
!air.version = !{!25}
!25 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!26}
!26 = !{!"Metal", i32 4, i32 0, i32 0}
