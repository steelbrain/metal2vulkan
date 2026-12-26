; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "fragment_constant_color.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define <4 x float> @"fragment_constant_color"() {
  ret <4 x float> <float 0x3FD0000000000000, float 0x3FE0000000000000, float 0x3FE8000000000000, float 0x3FF0000000000000>
}

!air.fragment = !{!10}
!7 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!8 = !{!7}
!9 = !{}
!10 = !{<4 x float> ()* @"fragment_constant_color", !8, !9}
!air.version = !{!11}
!11 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!12}
!12 = !{!"Metal", i32 4, i32 0, i32 0}
