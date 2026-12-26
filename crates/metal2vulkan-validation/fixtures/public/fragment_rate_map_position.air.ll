; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "-"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define <4 x float> @"fragment_rate_map_position"(<4 x float> %0, <2 x float> %1, <2 x float> addrspace(2)* align 8 dereferenceable(8) readonly nocapture noundef "air-buffer-no-alias" %2) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = extractelement <2 x float> %1, i64 1
  %5 = fsub reassoc nnan ninf nsz arcp contract afn float 0x3FF0000000000000, %4
  %6 = insertelement <2 x float> %1, float %5, i64 1
  %7 = load <2 x float>, <2 x float> addrspace(2)* %2, align 8
  %8 = fmul reassoc nnan ninf nsz arcp contract afn <2 x float> %7, %6
  %9 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>) @"air.fast_floor.v2f32"(<2 x float> %8) readnone nounwind willreturn
  %10 = shufflevector <2 x float> %9, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 undef, i32 undef>
  %11 = shufflevector <4 x float> %0, <4 x float> %10, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  ret <4 x float> %11
}

declare <2 x float> @"air.fast_floor.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!46, !47, !48, !49, !50, !51, !52, !53, !54}
!air.fragment = !{!61}
!air.compile_options = !{!62, !63, !64}
!llvm.ident = !{!65}
!air.version = !{!66}
!air.language_version = !{!67}
!46 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!47 = !{i32 1, !"wchar_size", i32 4}
!48 = !{i32 7, !"frame-pointer", i32 2}
!49 = !{i32 7, !"air.max_device_buffers", i32 31}
!50 = !{i32 7, !"air.max_constant_buffers", i32 31}
!51 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!52 = !{i32 7, !"air.max_textures", i32 128}
!53 = !{i32 7, !"air.max_read_write_textures", i32 8}
!54 = !{i32 7, !"air.max_samplers", i32 16}
!55 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!56 = !{!55}
!57 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!58 = !{i32 1, !"air.fragment_input", !"generated(2uvDv2_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!59 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"screen"}
!60 = !{!57, !58, !59}
!61 = !{<4 x float> (<4 x float>, <2 x float>, <2 x float> addrspace(2)*)* @"fragment_rate_map_position", !56, !60}
!62 = !{!"air.compile.denorms_disable"}
!63 = !{!"air.compile.fast_math_enable"}
!64 = !{!"air.compile.framebuffer_fetch_enable"}
!65 = !{!"Apple metal version 32023.921 (metalfe-32023.921.6)"}
!66 = !{i32 2, i32 8, i32 0}
!67 = !{!"Metal", i32 4, i32 0, i32 0}
