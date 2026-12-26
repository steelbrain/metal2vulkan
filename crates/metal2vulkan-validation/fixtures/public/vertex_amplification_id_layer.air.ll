; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "/tmp/amp/vertex_amplification_id_layer.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define <{ <4 x float>, i32, <4 x float> }> @"vertex_amplification_id_layer"(i32 noundef %0, i16 noundef %1) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = shl i32 %0, 1
  %4 = and i32 %3, 2
  %5 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %4) readnone nounwind willreturn
  %6 = insertelement <2 x float> undef, float %5, i64 0
  %7 = and i32 %0, 2
  %8 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %7) readnone nounwind willreturn
  %9 = insertelement <2 x float> %6, float %8, i64 1
  %10 = fmul reassoc nnan ninf nsz arcp contract afn <2 x float> %9, <float 0x4000000000000000, float 0x4000000000000000>
  %11 = fadd reassoc nnan ninf nsz arcp contract afn <2 x float> %10, <float 0xBFF0000000000000, float 0xBFF0000000000000>
  %12 = shufflevector <2 x float> %11, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 undef, i32 undef>
  %13 = shufflevector <4 x float> %12, <4 x float> <float poison, float poison, float 0x0000000000000000, float 0x3FF0000000000000>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %14 = zext i16 %1 to i32
  %15 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %1) readnone nounwind willreturn
  %16 = fadd reassoc nnan ninf nsz arcp contract afn float %15, 0x3FF4000000000000
  %17 = insertelement <4 x float> <float poison, float 0x4004000000000000, float 0x400E000000000000, float 0x4014000000000000>, float %16, i64 0
  %18 = insertvalue <{ <4 x float>, i32, <4 x float> }> undef, <4 x float> %13, 0
  %19 = insertvalue <{ <4 x float>, i32, <4 x float> }> %18, i32 %14, 1
  %20 = insertvalue <{ <4 x float>, i32, <4 x float> }> %19, <4 x float> %17, 2
  ret <{ <4 x float>, i32, <4 x float> }> %20
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.convert.f.f32.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50, !51}
!air.vertex = !{!59}
!air.compile_options = !{!60, !61, !62}
!llvm.ident = !{!63}
!air.version = !{!64}
!air.language_version = !{!65}
!air.source_file_name = !{!66}
!43 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!44 = !{i32 1, !"wchar_size", i32 4}
!45 = !{i32 7, !"frame-pointer", i32 2}
!46 = !{i32 7, !"air.max_device_buffers", i32 31}
!47 = !{i32 7, !"air.max_constant_buffers", i32 31}
!48 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!49 = !{i32 7, !"air.max_textures", i32 128}
!50 = !{i32 7, !"air.max_read_write_textures", i32 8}
!51 = !{i32 7, !"air.max_samplers", i32 16}
!52 = !{!"air.position", !"air.shared", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!53 = !{!"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!54 = !{!"air.vertex_output", !"user(locn0)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!55 = !{!52, !53, !54}
!56 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!57 = !{i32 1, !"air.amplification_id", !"air.arg_type_name", !"ushort", !"air.arg_name", !"amp"}
!58 = !{!56, !57}
!59 = !{<{ <4 x float>, i32, <4 x float> }> (i32, i16)* @"vertex_amplification_id_layer", !55, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!64 = !{i32 2, i32 8, i32 0}
!65 = !{!"Metal", i32 4, i32 0, i32 0}
!66 = !{!"/private/tmp/amp/vertex_amplification_id_layer.metal"}
