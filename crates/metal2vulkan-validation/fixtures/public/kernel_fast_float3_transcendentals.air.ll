; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fast_float3_transcendentals.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_fast_float3_transcendentals"(float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = load float, float addrspace(1)* %1, align 4
  %4 = insertelement <3 x float> undef, float %3, i64 0
  %5 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  %6 = load float, float addrspace(1)* %5, align 4
  %7 = insertelement <3 x float> %4, float %6, i64 1
  %8 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  %9 = load float, float addrspace(1)* %8, align 4
  %10 = insertelement <3 x float> %7, float %9, i64 2
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  %12 = load float, float addrspace(1)* %11, align 4
  %13 = insertelement <3 x float> undef, float %12, i64 0
  %14 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  %15 = load float, float addrspace(1)* %14, align 4
  %16 = insertelement <3 x float> %13, float %15, i64 1
  %17 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  %18 = load float, float addrspace(1)* %17, align 4
  %19 = insertelement <3 x float> %16, float %18, i64 2
  %20 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  %21 = load float, float addrspace(1)* %20, align 4
  %22 = insertelement <3 x float> undef, float %21, i64 0
  %23 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  %24 = load float, float addrspace(1)* %23, align 4
  %25 = insertelement <3 x float> %22, float %24, i64 1
  %26 = getelementptr inbounds float, float addrspace(1)* %1, i64 8
  %27 = load float, float addrspace(1)* %26, align 4
  %28 = insertelement <3 x float> %25, float %27, i64 2
  %29 = getelementptr inbounds float, float addrspace(1)* %1, i64 9
  %30 = load float, float addrspace(1)* %29, align 4
  %31 = insertelement <3 x float> undef, float %30, i64 0
  %32 = getelementptr inbounds float, float addrspace(1)* %1, i64 10
  %33 = load float, float addrspace(1)* %32, align 4
  %34 = insertelement <3 x float> %31, float %33, i64 1
  %35 = getelementptr inbounds float, float addrspace(1)* %1, i64 11
  %36 = load float, float addrspace(1)* %35, align 4
  %37 = insertelement <3 x float> %34, float %36, i64 2
  %38 = getelementptr inbounds float, float addrspace(1)* %1, i64 12
  %39 = load float, float addrspace(1)* %38, align 4
  %40 = insertelement <3 x float> undef, float %39, i64 0
  %41 = getelementptr inbounds float, float addrspace(1)* %1, i64 13
  %42 = load float, float addrspace(1)* %41, align 4
  %43 = insertelement <3 x float> %40, float %42, i64 1
  %44 = getelementptr inbounds float, float addrspace(1)* %1, i64 14
  %45 = load float, float addrspace(1)* %44, align 4
  %46 = insertelement <3 x float> %43, float %45, i64 2
  %47 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fast_log2.v3f32"(<3 x float> %10) readnone nounwind willreturn
  %48 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fast_log.v3f32"(<3 x float> %19) readnone nounwind willreturn
  %49 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fast_exp2.v3f32"(<3 x float> %28) readnone nounwind willreturn
  %50 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fast_rsqrt.v3f32"(<3 x float> %37) readnone nounwind willreturn
  %51 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fast_sin.v3f32"(<3 x float> %46) readnone nounwind willreturn
  %52 = extractelement <3 x float> %47, i64 0
  store float %52, float addrspace(1)* %0, align 4
  %53 = extractelement <3 x float> %47, i64 1
  %54 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  store float %53, float addrspace(1)* %54, align 4
  %55 = extractelement <3 x float> %47, i64 2
  %56 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  store float %55, float addrspace(1)* %56, align 4
  %57 = extractelement <3 x float> %48, i64 0
  %58 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  store float %57, float addrspace(1)* %58, align 4
  %59 = extractelement <3 x float> %48, i64 1
  %60 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  store float %59, float addrspace(1)* %60, align 4
  %61 = extractelement <3 x float> %48, i64 2
  %62 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  store float %61, float addrspace(1)* %62, align 4
  %63 = extractelement <3 x float> %49, i64 0
  %64 = getelementptr inbounds float, float addrspace(1)* %0, i64 6
  store float %63, float addrspace(1)* %64, align 4
  %65 = extractelement <3 x float> %49, i64 1
  %66 = getelementptr inbounds float, float addrspace(1)* %0, i64 7
  store float %65, float addrspace(1)* %66, align 4
  %67 = extractelement <3 x float> %49, i64 2
  %68 = getelementptr inbounds float, float addrspace(1)* %0, i64 8
  store float %67, float addrspace(1)* %68, align 4
  %69 = extractelement <3 x float> %50, i64 0
  %70 = getelementptr inbounds float, float addrspace(1)* %0, i64 9
  store float %69, float addrspace(1)* %70, align 4
  %71 = extractelement <3 x float> %50, i64 1
  %72 = getelementptr inbounds float, float addrspace(1)* %0, i64 10
  store float %71, float addrspace(1)* %72, align 4
  %73 = extractelement <3 x float> %50, i64 2
  %74 = getelementptr inbounds float, float addrspace(1)* %0, i64 11
  store float %73, float addrspace(1)* %74, align 4
  %75 = extractelement <3 x float> %51, i64 0
  %76 = getelementptr inbounds float, float addrspace(1)* %0, i64 12
  store float %75, float addrspace(1)* %76, align 4
  %77 = extractelement <3 x float> %51, i64 1
  %78 = getelementptr inbounds float, float addrspace(1)* %0, i64 13
  store float %77, float addrspace(1)* %78, align 4
  %79 = extractelement <3 x float> %51, i64 2
  %80 = getelementptr inbounds float, float addrspace(1)* %0, i64 14
  store float %79, float addrspace(1)* %80, align 4
  ret void
}

declare <3 x float> @"air.fast_log2.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.fast_log.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.fast_exp2.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.fast_rsqrt.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.fast_sin.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!51 = !{void (float addrspace(1)*, float addrspace(1)*)* @"kernel_fast_float3_transcendentals", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_fast_float3_transcendentals.metal"}
