; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "fragment_center_flat.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define <4 x float> @"center_flat"(<4 x float> %"position", i32 %"id", float %"w") {
  %1 = uitofp i32 %"id" to float
  %2 = insertelement <4 x float> zeroinitializer, float %1, i32 0
  %3 = insertelement <4 x float> %2, float %"w", i32 1
  ret <4 x float> %3
}

!air.fragment = !{!28}
!22 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!23 = !{!22}
!24 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!25 = !{i32 1, !"air.fragment_input", !"user(id)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!26 = !{i32 2, !"air.fragment_input", !"user(w)", !"air.flat", !"air.center", !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
!27 = !{!24, !25, !26}
!28 = !{<4 x float> (<4 x float>, i32, float)* @"center_flat", !23, !27}
!air.version = !{!29}
!29 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!30}
!30 = !{!"Metal", i32 3, i32 1, i32 0}
