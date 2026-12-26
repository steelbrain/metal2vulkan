; metal2vulkan generated companion: an observer fragment function.
source_filename = "metal2vulkan-companion"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x i32> @metal2vulkan_observer_fragment(i32 %observed) {
  %color.0 = insertelement <4 x i32> <i32 poison, i32 0, i32 0, i32 1>, i32 %observed, i32 0
  ret <4 x i32> %color.0
}

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!air.fragment = !{!10}
!air.compile_options = !{!11, !12, !13}
!air.version = !{!14}
!air.language_version = !{!15}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!7 = !{i32 0, !"air.fragment_input", !"generated(5indexj)", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"observed"}
!8 = !{!6}
!9 = !{!7}
!10 = !{<4 x i32> (i32)* @metal2vulkan_observer_fragment, !8, !9}
!11 = !{!"air.compile.denorms_disable"}
!12 = !{!"air.compile.fast_math_enable"}
!13 = !{!"air.compile.framebuffer_fetch_enable"}
!14 = !{i32 2, i32 8, i32 0}
!15 = !{!"Metal", i32 4, i32 0, i32 0}
