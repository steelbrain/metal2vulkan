; metal2vulkan generated companion: a passthrough vertex function.
source_filename = "metal2vulkan-companion"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> @metal2vulkan_passthrough_vertex(i32 %vertex_id) {
  %ax.u = and i32 %vertex_id, 1
  %ay.u = lshr i32 %vertex_id, 1
  %ax = call float @air.convert.f.f32.u.i32(i32 %ax.u)
  %ay = call float @air.convert.f.f32.u.i32(i32 %ay.u)
  %px.s = fmul float %ax, 4.000000e+00
  %px = fadd float %px.s, -1.000000e+00
  %py.s = fmul float %ay, 4.000000e+00
  %py = fadd float %py.s, -1.000000e+00
  %u = fmul float %ax, 2.000000e+00
  %v = fmul float %ay, 2.000000e+00
  %u.h = fptrunc float %u to half
  %v.h = fptrunc float %v to half
  %position.x = insertelement <4 x float> <float poison, float poison, float 0.000000e0, float 1.000000e0>, float %px, i32 0
  %position = insertelement <4 x float> %position.x, float %py, i32 1
  %varying.0.u = insertelement <2 x float> <float poison, float poison>, float %u, i32 0
  %varying.0 = insertelement <2 x float> %varying.0.u, float %v, i32 1
  %varying.1.u = insertelement <2 x half> <half poison, half poison>, half %u.h, i32 0
  %varying.1 = insertelement <2 x half> %varying.1.u, half %v.h, i32 1
  %varying.3.u = insertelement <4 x float> <float poison, float poison, float 5.000000e-1, float 1.000000e0>, float %u, i32 0
  %varying.3 = insertelement <4 x float> %varying.3.u, float %v, i32 1
  %varying.4.u = insertelement <4 x float> <float poison, float poison, float 5.000000e-1, float 1.000000e0>, float %u, i32 0
  %varying.4 = insertelement <4 x float> %varying.4.u, float %v, i32 1
  %out.0 = insertvalue <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> undef, <4 x float> %position, 0
  %out.1 = insertvalue <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> %out.0, <2 x float> %varying.0, 1
  %out.2 = insertvalue <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> %out.1, <2 x half> %varying.1, 2
  %out.3 = insertvalue <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> %out.2, float 2.500000e-1, 3
  %out.4 = insertvalue <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> %out.3, <4 x float> %varying.3, 4
  %out.5 = insertvalue <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> %out.4, <4 x float> %varying.4, 5
  ret <{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> %out.5
}

declare float @air.convert.f.f32.u.i32(i32)

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!air.vertex = !{!15}
!air.compile_options = !{!16, !17, !18}
!air.version = !{!19}
!air.language_version = !{!20}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"metal2vulkan_position"}
!7 = !{!"air.vertex_output", !"generated(2uvDv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"metal2vulkan_varying_0"}
!8 = !{!"air.vertex_output", !"generated(5shadeDv2_Dh)", !"air.arg_type_name", !"half2", !"air.arg_name", !"metal2vulkan_varying_1"}
!9 = !{!"air.vertex_output", !"generated(4tonef)", !"air.arg_type_name", !"float", !"air.arg_name", !"metal2vulkan_varying_2"}
!10 = !{!"air.vertex_output", !"generated(7sampledDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"metal2vulkan_varying_3"}
!11 = !{!"air.vertex_output", !"generated(4edgeDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"metal2vulkan_varying_4"}
!12 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vertex_id"}
!13 = !{!6, !7, !8, !9, !10, !11}
!14 = !{!12}
!15 = !{<{ <4 x float>, <2 x float>, <2 x half>, float, <4 x float>, <4 x float> }> (i32)* @metal2vulkan_passthrough_vertex, !13, !14}
!16 = !{!"air.compile.denorms_disable"}
!17 = !{!"air.compile.fast_math_enable"}
!18 = !{!"air.compile.framebuffer_fetch_enable"}
!19 = !{i32 2, i32 8, i32 0}
!20 = !{!"Metal", i32 4, i32 0, i32 0}
