target datalayout = "e-p:64:64:64-i64:64-i128:128-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define internal <{ <4 x float>, <4 x float> }> @quad(i32 %vid, i32 %iid, <4 x float> %p) alwaysinline {
  %col = and i32 %vid, 1
  %row.bit = lshr i32 %vid, 1
  %row = and i32 %row.bit, 1
  %lane = and i32 %iid, 1
  %cx = uitofp i32 %col to float
  %cy = uitofp i32 %row to float
  %iy = uitofp i32 %lane to float
  %dx = fmul float %cx, 0.75
  %dy = fmul float %cy, 0.75
  %instance = fmul float %iy, 0.25
  %ox = extractelement <4 x float> %p, i32 0
  %oy = extractelement <4 x float> %p, i32 1
  %x = fadd float %ox, %dx
  %y0 = fadd float %oy, %dy
  %y = fadd float %y0, %instance
  %pos.x = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %pos = insertelement <4 x float> %pos.x, float %y, i32 1
  %color = shufflevector <4 x float> %p, <4 x float> <float 0.0, float 0.25, float 0.0, float 0.0>, <4 x i32> <i32 2, i32 3, i32 4, i32 5>
  %out.pos = insertvalue <{ <4 x float>, <4 x float> }> poison, <4 x float> %pos, 0
  %out = insertvalue <{ <4 x float>, <4 x float> }> %out.pos, <4 x float> %color, 1
  ret <{ <4 x float>, <4 x float> }> %out
}

define <{ <4 x float>, <4 x float> }> @constant_quad(i32 %vid, i32 %iid, ptr addrspace(2) readonly align 16 dereferenceable(16) %data, i32 %base.vertex, i32 %base.instance) {
  %params = load <4 x float>, ptr addrspace(2) %data, align 16
  %base = add i32 %base.vertex, %base.instance
  %lane = and i32 %base, 3
  %value = uitofp i32 %lane to float
  %tint = fmul float %value, 0.03125
  %green = extractelement <4 x float> %params, i32 3
  %marked = fadd float %green, %tint
  %p = insertelement <4 x float> %params, float %marked, i32 3
  %out = call <{ <4 x float>, <4 x float> }> @quad(i32 %vid, i32 %iid, <4 x float> %p)
  ret <{ <4 x float>, <4 x float> }> %out
}

define <{ <4 x float>, <4 x float> }> @bounded_quad(i32 %vid, i32 %iid, ptr addrspace(1) readonly %data) {
  %lane = and i32 %iid, 3
  %index = sub i32 %lane, 1
  %signed = sext i32 %index to i64
  %at = getelementptr i8, ptr addrspace(1) %data, i64 %signed
  %byte = load i8, ptr addrspace(1) %at, align 1
  %value = uitofp i8 %byte to float
  %red = fmul float %value, 0.00390625
  %p = insertelement <4 x float> <float -0.75, float -0.75, float 0.0, float 0.25>, float %red, i32 2
  %out = call <{ <4 x float>, <4 x float> }> @quad(i32 %vid, i32 %iid, <4 x float> %p)
  ret <{ <4 x float>, <4 x float> }> %out
}

define <4 x float> @quad_color(<4 x float> %color) {
  ret <4 x float> %color
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.vertex = !{!2, !3}
!air.fragment = !{!13}
!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{ptr @constant_quad, !4, !7}
!3 = !{ptr @bounded_quad, !4, !8}
!4 = !{!5, !6}
!5 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!6 = !{!"air.vertex_output", !"generated(5colorDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!7 = !{!9, !10, !11, !18, !19}
!8 = !{!9, !10, !12}
!9 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!10 = !{i32 1, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"iid"}
!11 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"data"}
!12 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"data"}
!13 = !{ptr @quad_color, !14, !16}
!14 = !{!15}
!15 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!16 = !{!17}
!17 = !{i32 0, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!18 = !{i32 3, !"air.base_vertex", !"air.arg_type_name", !"uint", !"air.arg_name", !"base_vertex"}
!19 = !{i32 4, !"air.base_instance", !"air.arg_type_name", !"uint", !"air.arg_name", !"base_instance"}
