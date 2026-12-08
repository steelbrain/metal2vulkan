; Owned synthetic fixture, written by hand for this repository: a fragment function whose two
; varyings each state the interpolation keys air.center and air.flat and no other, a uint in that
; order and a float in the other. An integer input is flat whatever its keys say, so the float is
; the input that tells flat from smooth.
source_filename = "fragment_center_flat.ll"
target triple = "air64-apple-macosx14.0.0"

define <4 x float> @center_flat(<4 x float> %position, i32 %id, float %w) {
  %f = uitofp i32 %id to float
  %c0 = insertelement <4 x float> zeroinitializer, float %f, i32 0
  %color = insertelement <4 x float> %c0, float %w, i32 1
  ret <4 x float> %color
}

!air.fragment = !{!0}
!0 = !{ptr @center_flat, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"user(id)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!6 = !{i32 2, !"air.fragment_input", !"user(w)", !"air.flat", !"air.center", !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
