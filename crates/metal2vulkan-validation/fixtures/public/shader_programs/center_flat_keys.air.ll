; Owned fixture, written by hand for this repository. A vertex function that hands its vertex's ID on
; as a float and as a uint, and two fragment functions whose inputs state the interpolation keys
; `air.center` and `air.flat` together, in one order and in the other: MSL's `[[flat]]` writes
; `air.flat` alone. `center_flat_keys.ll` is this text assembled and disassembled. Read by the
; conformance suite's `asked_more` family.
source_filename = "center_flat_keys.air.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, float, i32 }> @cfk_vertex(i32 %vid, <4 x float> addrspace(1)* nocapture readonly "air-buffer-no-alias" %corners) local_unnamed_addr #0 {
  %at = zext i32 %vid to i64
  %place = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %corners, i64 %at
  %position = load <4 x float>, <4 x float> addrspace(1)* %place, align 16
  %id = tail call fast float @air.convert.f.f32.u.i32(i32 %vid) #1
  %a = insertvalue <{ <4 x float>, float, i32 }> undef, <4 x float> %position, 0
  %b = insertvalue <{ <4 x float>, float, i32 }> %a, float %id, 1
  %c = insertvalue <{ <4 x float>, float, i32 }> %b, i32 %vid, 2
  ret <{ <4 x float>, float, i32 }> %c
}

declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

define <{ <4 x float>, <4 x i32> }> @cfk_center_first(<4 x float> %position, float %as_float, i32 %as_uint) local_unnamed_addr #0 {
  %f = insertelement <4 x float> <float undef, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %as_float, i64 0
  %u = insertelement <4 x i32> <i32 undef, i32 0, i32 0, i32 1>, i32 %as_uint, i64 0
  %a = insertvalue <{ <4 x float>, <4 x i32> }> undef, <4 x float> %f, 0
  %b = insertvalue <{ <4 x float>, <4 x i32> }> %a, <4 x i32> %u, 1
  ret <{ <4 x float>, <4 x i32> }> %b
}

define <{ <4 x float>, <4 x i32> }> @cfk_flat_first(<4 x float> %position, float %as_float, i32 %as_uint) local_unnamed_addr #0 {
  %f = insertelement <4 x float> <float undef, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %as_float, i64 0
  %u = insertelement <4 x i32> <i32 undef, i32 0, i32 0, i32 1>, i32 %as_uint, i64 0
  %a = insertvalue <{ <4 x float>, <4 x i32> }> undef, <4 x float> %f, 0
  %b = insertvalue <{ <4 x float>, <4 x i32> }> %a, <4 x i32> %u, 1
  ret <{ <4 x float>, <4 x i32> }> %b
}

attributes #0 = { nounwind }
attributes #1 = { nounwind readnone willreturn }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.vertex = !{!9}
!air.fragment = !{!17, !24}
!air.compile_options = !{!29, !30, !31}
!air.version = !{!32}
!air.language_version = !{!33}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 0]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{<{ <4 x float>, float, i32 }> (i32, <4 x float> addrspace(1)*)* @cfk_vertex, !10, !14}
!10 = !{!11, !12, !13}
!11 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!12 = !{!"air.vertex_output", !"generated(8as_floatf)", !"air.arg_type_name", !"float", !"air.arg_name", !"as_float"}
!13 = !{!"air.vertex_output", !"generated(7as_uintj)", !"air.arg_type_name", !"uint", !"air.arg_name", !"as_uint"}
!14 = !{!15, !16}
!15 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!16 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"corners"}
!17 = !{<{ <4 x float>, <4 x i32> }> (<4 x float>, float, i32)* @cfk_center_first, !18, !21}
!18 = !{!19, !20}
!19 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"as_float"}
!20 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"as_uint"}
!21 = !{!25, !22, !23}
!22 = !{i32 1, !"air.fragment_input", !"generated(8as_floatf)", !"air.center", !"air.flat", !"air.arg_type_name", !"float", !"air.arg_name", !"as_float"}
!23 = !{i32 2, !"air.fragment_input", !"generated(7as_uintj)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"as_uint"}
!24 = !{<{ <4 x float>, <4 x i32> }> (<4 x float>, float, i32)* @cfk_flat_first, !18, !26}
!25 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!26 = !{!25, !27, !28}
!27 = !{i32 1, !"air.fragment_input", !"generated(8as_floatf)", !"air.flat", !"air.center", !"air.arg_type_name", !"float", !"air.arg_name", !"as_float"}
!28 = !{i32 2, !"air.fragment_input", !"generated(7as_uintj)", !"air.flat", !"air.center", !"air.arg_type_name", !"uint", !"air.arg_name", !"as_uint"}
!29 = !{!"air.compile.denorms_disable"}
!30 = !{!"air.compile.fast_math_enable"}
!31 = !{!"air.compile.framebuffer_fetch_enable"}
!32 = !{i32 2, i32 8, i32 0}
!33 = !{!"Metal", i32 4, i32 0, i32 0}
