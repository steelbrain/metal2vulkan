; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fast_tanh_range.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_fast_tanh_range"(float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = load float, float addrspace(1)* %1, align 4
  %4 = insertelement <4 x float> undef, float %3, i64 0
  %5 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  %6 = load float, float addrspace(1)* %5, align 4
  %7 = insertelement <4 x float> %4, float %6, i64 1
  %8 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  %9 = load float, float addrspace(1)* %8, align 4
  %10 = insertelement <4 x float> %7, float %9, i64 2
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  %12 = load float, float addrspace(1)* %11, align 4
  %13 = insertelement <4 x float> %10, float %12, i64 3
  %14 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  %15 = load float, float addrspace(1)* %14, align 4
  %16 = insertelement <4 x float> undef, float %15, i64 0
  %17 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  %18 = load float, float addrspace(1)* %17, align 4
  %19 = insertelement <4 x float> %16, float %18, i64 1
  %20 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  %21 = load float, float addrspace(1)* %20, align 4
  %22 = insertelement <4 x float> %19, float %21, i64 2
  %23 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  %24 = load float, float addrspace(1)* %23, align 4
  %25 = insertelement <4 x float> %22, float %24, i64 3
  %26 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (<4 x float>) @"air.fast_tanh.v4f32"(<4 x float> %13) readnone nounwind willreturn
  %27 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (<4 x float>) @"air.fast_tanh.v4f32"(<4 x float> %25) readnone nounwind willreturn
  %28 = extractelement <4 x float> %26, i64 0
  store float %28, float addrspace(1)* %0, align 4
  %29 = extractelement <4 x float> %26, i64 1
  %30 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  store float %29, float addrspace(1)* %30, align 4
  %31 = extractelement <4 x float> %26, i64 2
  %32 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  store float %31, float addrspace(1)* %32, align 4
  %33 = extractelement <4 x float> %26, i64 3
  %34 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  store float %33, float addrspace(1)* %34, align 4
  %35 = extractelement <4 x float> %27, i64 0
  %36 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  store float %35, float addrspace(1)* %36, align 4
  %37 = extractelement <4 x float> %27, i64 1
  %38 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  store float %37, float addrspace(1)* %38, align 4
  %39 = extractelement <4 x float> %27, i64 2
  %40 = getelementptr inbounds float, float addrspace(1)* %0, i64 6
  store float %39, float addrspace(1)* %40, align 4
  %41 = extractelement <4 x float> %27, i64 3
  %42 = getelementptr inbounds float, float addrspace(1)* %0, i64 7
  store float %41, float addrspace(1)* %42, align 4
  ret void
}

declare <4 x float> @"air.fast_tanh.v4f32"(<4 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!38, !39, !40, !41, !42, !43, !44, !45, !46}
!air.kernel = !{!51}
!air.compile_options = !{!52, !53, !54}
!llvm.ident = !{!55}
!air.version = !{!56}
!air.language_version = !{!57}
!air.source_file_name = !{!58}
!38 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!39 = !{i32 1, !"wchar_size", i32 4}
!40 = !{i32 7, !"frame-pointer", i32 2}
!41 = !{i32 7, !"air.max_device_buffers", i32 31}
!42 = !{i32 7, !"air.max_constant_buffers", i32 31}
!43 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!44 = !{i32 7, !"air.max_textures", i32 128}
!45 = !{i32 7, !"air.max_read_write_textures", i32 8}
!46 = !{i32 7, !"air.max_samplers", i32 16}
!47 = !{}
!48 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!49 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!50 = !{!48, !49}
!51 = !{void (float addrspace(1)*, float addrspace(1)*)* @"kernel_fast_tanh_range", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_fast_tanh_range.metal"}
