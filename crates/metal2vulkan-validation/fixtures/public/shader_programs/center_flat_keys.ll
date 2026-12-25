; Owned fixture: `center_flat_keys.air.ll` assembled by `xcrun metal-as` and disassembled by LLVM 21's
; `llvm-dis`; that text's head says what it holds. Not a file scripts/regen-air-fixtures writes.
source_filename = "center_flat_keys.air.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

; Function Attrs: nounwind
define <{ <4 x float>, float, i32 }> @cfk_vertex(i32 %vid, ptr addrspace(1) readonly captures(none) "air-buffer-no-alias" %corners) local_unnamed_addr #0 {
  %at = zext i32 %vid to i64
  %place = getelementptr inbounds <4 x float>, ptr addrspace(1) %corners, i64 %at
  %position = load <4 x float>, ptr addrspace(1) %place, align 16
  %id = tail call fast float @air.convert.f.f32.u.i32(i32 %vid) #1
  %a = insertvalue <{ <4 x float>, float, i32 }> undef, <4 x float> %position, 0
  %b = insertvalue <{ <4 x float>, float, i32 }> %a, float %id, 1
  %c = insertvalue <{ <4 x float>, float, i32 }> %b, i32 %vid, 2
  ret <{ <4 x float>, float, i32 }> %c
}

; Function Attrs: nounwind willreturn memory(none)
declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

; Function Attrs: nounwind
define <{ <4 x float>, <4 x i32> }> @cfk_center_first(<4 x float> %position, float %as_float, i32 %as_uint) local_unnamed_addr #0 {
  %f = insertelement <4 x float> <float undef, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %as_float, i64 0
  %u = insertelement <4 x i32> <i32 undef, i32 0, i32 0, i32 1>, i32 %as_uint, i64 0
  %a = insertvalue <{ <4 x float>, <4 x i32> }> undef, <4 x float> %f, 0
  %b = insertvalue <{ <4 x float>, <4 x i32> }> %a, <4 x i32> %u, 1
  ret <{ <4 x float>, <4 x i32> }> %b
}

; Function Attrs: nounwind
define <{ <4 x float>, <4 x i32> }> @cfk_flat_first(<4 x float> %position, float %as_float, i32 %as_uint) local_unnamed_addr #0 {
  %f = insertelement <4 x float> <float undef, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %as_float, i64 0
  %u = insertelement <4 x i32> <i32 undef, i32 0, i32 0, i32 1>, i32 %as_uint, i64 0
  %a = insertvalue <{ <4 x float>, <4 x i32> }> undef, <4 x float> %f, 0
  %b = insertvalue <{ <4 x float>, <4 x i32> }> %a, <4 x i32> %u, 1
  ret <{ <4 x float>, <4 x i32> }> %b
}

attributes #0 = { nounwind }
attributes #1 = { nounwind willreturn memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.vertex = !{!9}
!air.fragment = !{!17, !25}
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
!9 = !{ptr @cfk_vertex, !10, !14}
!10 = !{!11, !12, !13}
!11 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!12 = !{!"air.vertex_output", !"generated(8as_floatf)", !"air.arg_type_name", !"float", !"air.arg_name", !"as_float"}
!13 = !{!"air.vertex_output", !"generated(7as_uintj)", !"air.arg_type_name", !"uint", !"air.arg_name", !"as_uint"}
!14 = !{!15, !16}
!15 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!16 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"corners"}
!17 = !{ptr @cfk_center_first, !18, !21}
!18 = !{!19, !20}
!19 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"as_float"}
!20 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"as_uint"}
!21 = !{!22, !23, !24}
!22 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!23 = !{i32 1, !"air.fragment_input", !"generated(8as_floatf)", !"air.center", !"air.flat", !"air.arg_type_name", !"float", !"air.arg_name", !"as_float"}
!24 = !{i32 2, !"air.fragment_input", !"generated(7as_uintj)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"as_uint"}
!25 = !{ptr @cfk_flat_first, !18, !26}
!26 = !{!22, !27, !28}
!27 = !{i32 1, !"air.fragment_input", !"generated(8as_floatf)", !"air.flat", !"air.center", !"air.arg_type_name", !"float", !"air.arg_name", !"as_float"}
!28 = !{i32 2, !"air.fragment_input", !"generated(7as_uintj)", !"air.flat", !"air.center", !"air.arg_type_name", !"uint", !"air.arg_name", !"as_uint"}
!29 = !{!"air.compile.denorms_disable"}
!30 = !{!"air.compile.fast_math_enable"}
!31 = !{!"air.compile.framebuffer_fetch_enable"}
!32 = !{i32 2, i32 8, i32 0}
!33 = !{!"Metal", i32 4, i32 0, i32 0}
