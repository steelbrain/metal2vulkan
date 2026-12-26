; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "fragment_varying_color.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define <4 x float> @"fragment_varying_color"(<4 x float> %"position", <2 x float> %"uv") {
  %1 = shufflevector <2 x float> %"uv", <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 undef, i32 undef>
  %2 = shufflevector <4 x float> %1, <4 x float> <float poison, float poison, float 0x3FE0000000000000, float 0x3FF0000000000000>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  ret <4 x float> %2
}

!air.fragment = !{!23}
!18 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!19 = !{!18}
!20 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!21 = !{i32 1, !"air.fragment_input", !"generated(2uvDv2_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!22 = !{!20, !21}
!23 = !{<4 x float> (<4 x float>, <2 x float>)* @"fragment_varying_color", !19, !22}
!air.version = !{!24}
!24 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!25}
!25 = !{!"Metal", i32 4, i32 0, i32 0}
