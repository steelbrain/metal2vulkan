; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "vertex_varying_triangle.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define <{ <4 x float>, <2 x float> }> @"vertex_varying_triangle"(<2 x float> %"position", <2 x float> %"uv") {
  %1 = shufflevector <2 x float> %"position", <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 undef, i32 undef>
  %2 = shufflevector <4 x float> %1, <4 x float> <float poison, float poison, float 0x0000000000000000, float 0x3FF0000000000000>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %3 = insertvalue <{ <4 x float>, <2 x float> }> undef, <4 x float> %2, 0
  %4 = insertvalue <{ <4 x float>, <2 x float> }> %3, <2 x float> %"uv", 1
  ret <{ <4 x float>, <2 x float> }> %4
}

!air.vertex = !{!20}
!14 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!15 = !{!"air.vertex_output", !"generated(2uvDv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!16 = !{!14, !15}
!17 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"position"}
!18 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!19 = !{!17, !18}
!20 = !{<{ <4 x float>, <2 x float> }> (<2 x float>, <2 x float>)* @"vertex_varying_triangle", !16, !19}
!air.version = !{!21}
!21 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!22}
!22 = !{!"Metal", i32 4, i32 0, i32 0}
