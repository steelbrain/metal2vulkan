; metal2vulkan generated companion: a passthrough vertex function.
source_filename = "metal2vulkan-companion"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, <4 x float> }> @metal2vulkan_passthrough_vertex(i32 %vertex_id) {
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
  %position.x = insertelement <4 x float> <float poison, float poison, float 0.000000e0, float 1.000000e0>, float %px, i32 0
  %position = insertelement <4 x float> %position.x, float %py, i32 1
  %varying.0.u = insertelement <4 x float> <float poison, float poison, float 5.000000e-1, float 1.000000e0>, float %u, i32 0
  %varying.0 = insertelement <4 x float> %varying.0.u, float %v, i32 1
  %out.0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %position, 0
  %out.1 = insertvalue <{ <4 x float>, <4 x float> }> %out.0, <4 x float> %varying.0, 1
  ret <{ <4 x float>, <4 x float> }> %out.1
}

declare float @air.convert.f.f32.u.i32(i32)

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!air.vertex = !{!11}
!air.compile_options = !{!12, !13, !14}
!air.version = !{!15}
!air.language_version = !{!16}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"metal2vulkan_position"}
!7 = !{!"air.vertex_output", !"generated(4tintDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"metal2vulkan_varying_0"}
!8 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vertex_id"}
!9 = !{!6, !7}
!10 = !{!8}
!11 = !{<{ <4 x float>, <4 x float> }> (i32)* @metal2vulkan_passthrough_vertex, !9, !10}
!12 = !{!"air.compile.denorms_disable"}
!13 = !{!"air.compile.fast_math_enable"}
!14 = !{!"air.compile.framebuffer_fetch_enable"}
!15 = !{i32 2, i32 8, i32 0}
!16 = !{!"Metal", i32 4, i32 0, i32 0}
