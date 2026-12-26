; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define <{ float, i32 }> @"fragment_depth_stencil"() {
  %1 = insertvalue <{ float, i32 }> undef, float 0x3FE0000000000000, 0
  %2 = insertvalue <{ float, i32 }> %1, i32 7, 1
  ret <{ float, i32 }> %2
}

!air.fragment = !{!12}
!8 = !{!"air.depth", !"air.depth_qualifier", !"air.any", !"air.arg_type_name", !"float"}
!9 = !{!"air.stencil", !"air.arg_type_name", !"uint"}
!10 = !{!8, !9}
!11 = !{}
!12 = !{<{ float, i32 }> ()* @"fragment_depth_stencil", !10, !11}
!air.version = !{!13}
!13 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!14}
!14 = !{!"Metal", i32 3, i32 1, i32 0}
