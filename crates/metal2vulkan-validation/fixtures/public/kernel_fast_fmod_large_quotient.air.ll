; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fast_fmod_large_quotient.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_fast_fmod_large_quotient"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = load float, float addrspace(1)* %1, align 4
  %4 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  %5 = load float, float addrspace(1)* %4, align 4
  %6 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %3, float %5) readnone nounwind willreturn
  %7 = bitcast i32 addrspace(1)* %0 to float addrspace(1)*
  store float %6, float addrspace(1)* %7, align 4
  %8 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  %9 = load float, float addrspace(1)* %8, align 4
  %10 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  %11 = load float, float addrspace(1)* %10, align 4
  %12 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %9, float %11) readnone nounwind willreturn
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  %14 = bitcast i32 addrspace(1)* %13 to float addrspace(1)*
  store float %12, float addrspace(1)* %14, align 4
  %15 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  %16 = load float, float addrspace(1)* %15, align 4
  %17 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  %18 = load float, float addrspace(1)* %17, align 4
  %19 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %16, float %18) readnone nounwind willreturn
  %20 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  %21 = bitcast i32 addrspace(1)* %20 to float addrspace(1)*
  store float %19, float addrspace(1)* %21, align 4
  %22 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  %23 = load float, float addrspace(1)* %22, align 4
  %24 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  %25 = load float, float addrspace(1)* %24, align 4
  %26 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %23, float %25) readnone nounwind willreturn
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  %28 = bitcast i32 addrspace(1)* %27 to float addrspace(1)*
  store float %26, float addrspace(1)* %28, align 4
  %29 = getelementptr inbounds float, float addrspace(1)* %1, i64 8
  %30 = load float, float addrspace(1)* %29, align 4
  %31 = getelementptr inbounds float, float addrspace(1)* %1, i64 9
  %32 = load float, float addrspace(1)* %31, align 4
  %33 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %30, float %32) readnone nounwind willreturn
  %34 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  %35 = bitcast i32 addrspace(1)* %34 to float addrspace(1)*
  store float %33, float addrspace(1)* %35, align 4
  %36 = getelementptr inbounds float, float addrspace(1)* %1, i64 10
  %37 = load float, float addrspace(1)* %36, align 4
  %38 = getelementptr inbounds float, float addrspace(1)* %1, i64 11
  %39 = load float, float addrspace(1)* %38, align 4
  %40 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %37, float %39) readnone nounwind willreturn
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  %42 = bitcast i32 addrspace(1)* %41 to float addrspace(1)*
  store float %40, float addrspace(1)* %42, align 4
  %43 = getelementptr inbounds float, float addrspace(1)* %1, i64 12
  %44 = load float, float addrspace(1)* %43, align 4
  %45 = getelementptr inbounds float, float addrspace(1)* %1, i64 13
  %46 = load float, float addrspace(1)* %45, align 4
  %47 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %44, float %46) readnone nounwind willreturn
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  %49 = bitcast i32 addrspace(1)* %48 to float addrspace(1)*
  store float %47, float addrspace(1)* %49, align 4
  %50 = getelementptr inbounds float, float addrspace(1)* %1, i64 14
  %51 = load float, float addrspace(1)* %50, align 4
  %52 = getelementptr inbounds float, float addrspace(1)* %1, i64 15
  %53 = load float, float addrspace(1)* %52, align 4
  %54 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_fmod.f32"(float %51, float %53) readnone nounwind willreturn
  %55 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  %56 = bitcast i32 addrspace(1)* %55 to float addrspace(1)*
  store float %54, float addrspace(1)* %56, align 4
  %57 = getelementptr inbounds float, float addrspace(1)* %1, i64 16
  %58 = load float, float addrspace(1)* %57, align 4
  %59 = insertelement <2 x float> undef, float %58, i64 0
  %60 = getelementptr inbounds float, float addrspace(1)* %1, i64 17
  %61 = load float, float addrspace(1)* %60, align 4
  %62 = insertelement <2 x float> %59, float %61, i64 1
  %63 = getelementptr inbounds float, float addrspace(1)* %1, i64 18
  %64 = load float, float addrspace(1)* %63, align 4
  %65 = insertelement <2 x float> undef, float %64, i64 0
  %66 = getelementptr inbounds float, float addrspace(1)* %1, i64 19
  %67 = load float, float addrspace(1)* %66, align 4
  %68 = insertelement <2 x float> %65, float %67, i64 1
  %69 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, <2 x float>) @"air.fast_fmod.v2f32"(<2 x float> %62, <2 x float> %68) readnone nounwind willreturn
  %70 = getelementptr inbounds float, float addrspace(1)* %1, i64 20
  %71 = load float, float addrspace(1)* %70, align 4
  %72 = insertelement <2 x float> undef, float %71, i64 0
  %73 = getelementptr inbounds float, float addrspace(1)* %1, i64 21
  %74 = load float, float addrspace(1)* %73, align 4
  %75 = insertelement <2 x float> %72, float %74, i64 1
  %76 = getelementptr inbounds float, float addrspace(1)* %1, i64 22
  %77 = load float, float addrspace(1)* %76, align 4
  %78 = insertelement <2 x float> undef, float %77, i64 0
  %79 = getelementptr inbounds float, float addrspace(1)* %1, i64 23
  %80 = load float, float addrspace(1)* %79, align 4
  %81 = insertelement <2 x float> %78, float %80, i64 1
  %82 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, <2 x float>) @"air.fast_fmod.v2f32"(<2 x float> %75, <2 x float> %81) readnone nounwind willreturn
  %83 = bitcast <2 x float> %69 to <2 x i32>
  %84 = extractelement <2 x i32> %83, i64 0
  %85 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  store i32 %84, i32 addrspace(1)* %85, align 4
  %86 = extractelement <2 x i32> %83, i64 1
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 9
  store i32 %86, i32 addrspace(1)* %87, align 4
  %88 = bitcast <2 x float> %82 to <2 x i32>
  %89 = extractelement <2 x i32> %88, i64 0
  %90 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 10
  store i32 %89, i32 addrspace(1)* %90, align 4
  %91 = extractelement <2 x i32> %88, i64 1
  %92 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 11
  store i32 %91, i32 addrspace(1)* %92, align 4
  ret void
}

declare float @"air.fast_fmod.f32"(float, float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.fast_fmod.v2f32"(<2 x float>, <2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!39, !40, !41, !42, !43, !44, !45, !46, !47}
!air.kernel = !{!52}
!air.compile_options = !{!53, !54, !55}
!llvm.ident = !{!56}
!air.version = !{!57}
!air.language_version = !{!58}
!air.source_file_name = !{!59}
!39 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!40 = !{i32 1, !"wchar_size", i32 4}
!41 = !{i32 7, !"frame-pointer", i32 2}
!42 = !{i32 7, !"air.max_device_buffers", i32 31}
!43 = !{i32 7, !"air.max_constant_buffers", i32 31}
!44 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!45 = !{i32 7, !"air.max_textures", i32 128}
!46 = !{i32 7, !"air.max_read_write_textures", i32 8}
!47 = !{i32 7, !"air.max_samplers", i32 16}
!48 = !{}
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!51 = !{!49, !50}
!52 = !{void (i32 addrspace(1)*, float addrspace(1)*)* @"kernel_fast_fmod_large_quotient", !48, !51}
!53 = !{!"air.compile.denorms_disable"}
!54 = !{!"air.compile.fast_math_enable"}
!55 = !{!"air.compile.framebuffer_fetch_enable"}
!56 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!57 = !{i32 2, i32 8, i32 0}
!58 = !{!"Metal", i32 4, i32 0, i32 0}
!59 = !{!"kernel_fast_fmod_large_quotient.metal"}
