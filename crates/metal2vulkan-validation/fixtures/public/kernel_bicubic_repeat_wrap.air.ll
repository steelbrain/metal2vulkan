; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_bicubic_repeat_wrap.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"__air_sampler_state" = internal addrspace(2) constant [2 x i64] [i64 34901797601023122, i64 0], align 8
@"_ZL2kU" = internal unnamed_addr addrspace(2) constant [8 x float] [float 0x3FB0000000000000, float 0x3FC8000000000000, float 0x3FD4000000000000, float 0x3FDC000000000000, float 0x4008800000000000, float 0x4009800000000000, float 0x400A800000000000, float 0x400B800000000000], align 4

define void @"kernel_bicubic_repeat_wrap"(i8 addrspace(1)* readonly nocapture %0, <4 x float> addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent argmemonly nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = zext i32 %2 to i64
  %5 = getelementptr inbounds [8 x float], [8 x float] addrspace(2)* @"_ZL2kU", i64 0, i64 %4
  %6 = load float, float addrspace(2)* %5, align 4
  %7 = insertelement <2 x float> <float poison, float 0x3FDC000000000000>, float %6, i64 0
  %8 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i1, <2 x i32>, i1, float, float, i32) @"air.sample_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %0, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> %7, i1 true, <2 x i32> zeroinitializer, i1 true, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %9 = extractvalue { <4 x float>, i8 } %8, 0
  %10 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %1, i64 %4
  store <4 x float> %9, <4 x float> addrspace(1)* %10, align 16
  ret void
}

declare { <4 x float>, i8 } @"air.sample_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!45, !46, !47, !48, !49, !50, !51, !52, !53}
!air.kernel = !{!59}
!air.compile_options = !{!60, !61, !62}
!air.sampler_states = !{!63}
!llvm.ident = !{!64}
!air.version = !{!65}
!air.language_version = !{!66}
!air.source_file_name = !{!67}
!45 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!46 = !{i32 1, !"wchar_size", i32 4}
!47 = !{i32 7, !"frame-pointer", i32 2}
!48 = !{i32 7, !"air.max_device_buffers", i32 31}
!49 = !{i32 7, !"air.max_constant_buffers", i32 31}
!50 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!51 = !{i32 7, !"air.max_textures", i32 128}
!52 = !{i32 7, !"air.max_read_write_textures", i32 8}
!53 = !{i32 7, !"air.max_samplers", i32 16}
!54 = !{}
!55 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"src"}
!56 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!57 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!58 = !{!55, !56, !57}
!59 = !{void (i8 addrspace(1)*, <4 x float> addrspace(1)*, i32)* @"kernel_bicubic_repeat_wrap", !54, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state"}
!64 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!65 = !{i32 2, i32 8, i32 0}
!66 = !{!"Metal", i32 4, i32 0, i32 0}
!67 = !{!"kernel_bicubic_repeat_wrap.metal"}
