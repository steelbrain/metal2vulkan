; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/fragment_unclamped_lod_at_four_scales.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"__air_sampler_state" = internal addrspace(2) constant [2 x i64] [i64 34901797601036873, i64 0], align 8

define <4 x float> @"fragment_unclamped_lod_at_four_scales"(<4 x float> noundef %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, i8 addrspace(1)* %3, i8 addrspace(1)* %4) local_unnamed_addr convergent readonly nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = shufflevector <4 x float> %0, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %7 = fmul reassoc nnan ninf nsz arcp contract afn <2 x float> %6, <float 0x3FB0000000000000, float 0x3FB0000000000000>
  %8 = tail call reassoc nnan ninf nsz arcp contract afn float (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i32) @"air.calculate_unclamped_lod_texture_2d"(i8 addrspace(1)* readonly nocapture %1, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> %7, i32 0) convergent argmemonly readonly nounwind willreturn
  %9 = insertelement <4 x float> undef, float %8, i64 0
  %10 = tail call reassoc nnan ninf nsz arcp contract afn float (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i32) @"air.calculate_unclamped_lod_texture_2d"(i8 addrspace(1)* readonly nocapture %2, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> %7, i32 0) convergent argmemonly readonly nounwind willreturn
  %11 = insertelement <4 x float> %9, float %10, i64 1
  %12 = tail call reassoc nnan ninf nsz arcp contract afn float (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i32) @"air.calculate_unclamped_lod_texture_2d"(i8 addrspace(1)* readonly nocapture %3, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> %7, i32 0) convergent argmemonly readonly nounwind willreturn
  %13 = insertelement <4 x float> %11, float %12, i64 2
  %14 = tail call reassoc nnan ninf nsz arcp contract afn float (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i32) @"air.calculate_unclamped_lod_texture_2d"(i8 addrspace(1)* readonly nocapture %4, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> %7, i32 0) convergent argmemonly readonly nounwind willreturn
  %15 = insertelement <4 x float> %13, float %14, i64 3
  ret <4 x float> %15
}

declare float @"air.calculate_unclamped_lod_texture_2d"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!45, !46, !47, !48, !49, !50, !51, !52, !53}
!air.fragment = !{!62}
!air.compile_options = !{!63, !64, !65}
!air.sampler_states = !{!66}
!llvm.ident = !{!67}
!air.version = !{!68}
!air.language_version = !{!69}
!air.source_file_name = !{!70}
!45 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!46 = !{i32 1, !"wchar_size", i32 4}
!47 = !{i32 7, !"frame-pointer", i32 2}
!48 = !{i32 7, !"air.max_device_buffers", i32 31}
!49 = !{i32 7, !"air.max_constant_buffers", i32 31}
!50 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!51 = !{i32 7, !"air.max_textures", i32 128}
!52 = !{i32 7, !"air.max_read_write_textures", i32 8}
!53 = !{i32 7, !"air.max_samplers", i32 16}
!54 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!55 = !{!54}
!56 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!57 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t16"}
!58 = !{i32 2, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t64"}
!59 = !{i32 3, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t04"}
!60 = !{i32 4, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t32"}
!61 = !{!56, !57, !58, !59, !60}
!62 = !{<4 x float> (<4 x float>, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*)* @"fragment_unclamped_lod_at_four_scales", !55, !61}
!63 = !{!"air.compile.denorms_disable"}
!64 = !{!"air.compile.fast_math_enable"}
!65 = !{!"air.compile.framebuffer_fetch_enable"}
!66 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state"}
!67 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!68 = !{i32 2, i32 8, i32 0}
!69 = !{!"Metal", i32 4, i32 0, i32 0}
!70 = !{!"/private/tmp/lod/k.metal"}
