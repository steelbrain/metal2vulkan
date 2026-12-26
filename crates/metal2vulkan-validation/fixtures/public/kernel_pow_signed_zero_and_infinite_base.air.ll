; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_pow_signed_zero_and_infinite_base.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_pow_signed_zero_and_infinite_base"(<2 x float> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, <4 x float> addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = zext i32 %2 to i64
  %5 = getelementptr inbounds <2 x float>, <2 x float> addrspace(1)* %0, i64 %4
  %6 = load <2 x float>, <2 x float> addrspace(1)* %5, align 8
  %7 = extractelement <2 x float> %6, i64 0
  %8 = extractelement <2 x float> %6, i64 1
  %9 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.pow.f32"(float %7, float %8) readnone nounwind willreturn
  %10 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_pow.f32"(float %7, float %8) readnone nounwind willreturn
  %11 = fptrunc float %7 to half
  %12 = fptrunc float %8 to half
  %13 = tail call reassoc nnan ninf nsz arcp contract afn half (half, half) @"air.pow.f16"(half %11, half %12) readnone nounwind willreturn
  %14 = fpext half %13 to float
  %15 = insertelement <4 x float> <float poison, float poison, float poison, float 0x0000000000000000>, float %9, i64 0
  %16 = insertelement <4 x float> %15, float %10, i64 1
  %17 = insertelement <4 x float> %16, float %14, i64 2
  %18 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %1, i64 %4
  store <4 x float> %17, <4 x float> addrspace(1)* %18, align 16
  ret void
}

declare float @"air.pow.f32"(float, float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_pow.f32"(float, float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.pow.f16"(half, half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!42, !43, !44, !45, !46, !47, !48, !49, !50}
!air.kernel = !{!56}
!air.compile_options = !{!57, !58, !59}
!llvm.ident = !{!60}
!air.version = !{!61}
!air.language_version = !{!62}
!air.source_file_name = !{!63}
!42 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!43 = !{i32 1, !"wchar_size", i32 4}
!44 = !{i32 7, !"frame-pointer", i32 2}
!45 = !{i32 7, !"air.max_device_buffers", i32 31}
!46 = !{i32 7, !"air.max_constant_buffers", i32 31}
!47 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!48 = !{i32 7, !"air.max_textures", i32 128}
!49 = !{i32 7, !"air.max_read_write_textures", i32 8}
!50 = !{i32 7, !"air.max_samplers", i32 16}
!51 = !{}
!52 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"in"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!54 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!55 = !{!52, !53, !54}
!56 = !{void (<2 x float> addrspace(1)*, <4 x float> addrspace(1)*, i32)* @"kernel_pow_signed_zero_and_infinite_base", !51, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 4, i32 0, i32 0}
!63 = !{!"kernel_pow_signed_zero_and_infinite_base.metal"}
