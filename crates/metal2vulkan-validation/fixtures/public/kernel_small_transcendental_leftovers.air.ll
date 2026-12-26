; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_small_transcendental_leftovers.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_small_transcendental_leftovers"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="32" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load float, float addrspace(1)* %0, align 4
  %5 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_sinh.f32"(float %4) readnone nounwind willreturn
  %6 = bitcast i32 addrspace(1)* %2 to float addrspace(1)*
  store float %5, float addrspace(1)* %6, align 4
  %7 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  %8 = load float, float addrspace(1)* %7, align 4
  %9 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_sinh.f32"(float %8) readnone nounwind willreturn
  %10 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 1
  %11 = bitcast i32 addrspace(1)* %10 to float addrspace(1)*
  store float %9, float addrspace(1)* %11, align 4
  %12 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_cosh.f32"(float %4) readnone nounwind willreturn
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 2
  %14 = bitcast i32 addrspace(1)* %13 to float addrspace(1)*
  store float %12, float addrspace(1)* %14, align 4
  %15 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_cosh.f32"(float %8) readnone nounwind willreturn
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 3
  %17 = bitcast i32 addrspace(1)* %16 to float addrspace(1)*
  store float %15, float addrspace(1)* %17, align 4
  %18 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  %19 = load float, float addrspace(1)* %18, align 4
  %20 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.round.f32"(float %19) readnone nounwind willreturn
  %21 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 4
  %22 = bitcast i32 addrspace(1)* %21 to float addrspace(1)*
  store float %20, float addrspace(1)* %22, align 4
  %23 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  %24 = load float, float addrspace(1)* %23, align 4
  %25 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.round.f32"(float %24) readnone nounwind willreturn
  %26 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 5
  %27 = bitcast i32 addrspace(1)* %26 to float addrspace(1)*
  store float %25, float addrspace(1)* %27, align 4
  %28 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  %29 = load float, float addrspace(1)* %28, align 4
  %30 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.round.f32"(float %29) readnone nounwind willreturn
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 6
  %32 = bitcast i32 addrspace(1)* %31 to float addrspace(1)*
  store float %30, float addrspace(1)* %32, align 4
  %33 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  %34 = load float, float addrspace(1)* %33, align 4
  %35 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.round.f32"(float %34) readnone nounwind willreturn
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 7
  %37 = bitcast i32 addrspace(1)* %36 to float addrspace(1)*
  store float %35, float addrspace(1)* %37, align 4
  %38 = load half, half addrspace(1)* %1, align 2
  %39 = insertelement <2 x half> undef, half %38, i64 0
  %40 = getelementptr inbounds half, half addrspace(1)* %1, i64 1
  %41 = load half, half addrspace(1)* %40, align 2
  %42 = insertelement <2 x half> %39, half %41, i64 1
  %43 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>) @"air.sqrt.v2f16"(<2 x half> %42) readnone nounwind willreturn
  %44 = getelementptr inbounds half, half addrspace(1)* %1, i64 2
  %45 = load half, half addrspace(1)* %44, align 2
  %46 = insertelement <2 x half> undef, half %45, i64 0
  %47 = getelementptr inbounds half, half addrspace(1)* %1, i64 3
  %48 = load half, half addrspace(1)* %47, align 2
  %49 = insertelement <2 x half> %46, half %48, i64 1
  %50 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>) @"air.sqrt.v2f16"(<2 x half> %49) readnone nounwind willreturn
  %51 = bitcast <2 x half> %43 to <2 x i16>
  %52 = extractelement <2 x i16> %51, i64 0
  %53 = zext i16 %52 to i32
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 8
  store i32 %53, i32 addrspace(1)* %54, align 4
  %55 = extractelement <2 x i16> %51, i64 1
  %56 = zext i16 %55 to i32
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 9
  store i32 %56, i32 addrspace(1)* %57, align 4
  %58 = bitcast <2 x half> %50 to <2 x i16>
  %59 = extractelement <2 x i16> %58, i64 0
  %60 = zext i16 %59 to i32
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 10
  store i32 %60, i32 addrspace(1)* %61, align 4
  %62 = extractelement <2 x i16> %58, i64 1
  %63 = zext i16 %62 to i32
  %64 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 11
  store i32 %63, i32 addrspace(1)* %64, align 4
  %65 = getelementptr inbounds half, half addrspace(1)* %1, i64 4
  %66 = load half, half addrspace(1)* %65, align 2
  %67 = insertelement <2 x half> undef, half %66, i64 0
  %68 = getelementptr inbounds half, half addrspace(1)* %1, i64 5
  %69 = load half, half addrspace(1)* %68, align 2
  %70 = insertelement <2 x half> %67, half %69, i64 1
  %71 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>) @"air.cos.v2f16"(<2 x half> %70) readnone nounwind willreturn
  %72 = bitcast <2 x half> %71 to <2 x i16>
  %73 = extractelement <2 x i16> %72, i64 0
  %74 = zext i16 %73 to i32
  %75 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 12
  store i32 %74, i32 addrspace(1)* %75, align 4
  %76 = extractelement <2 x i16> %72, i64 1
  %77 = zext i16 %76 to i32
  %78 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 13
  store i32 %77, i32 addrspace(1)* %78, align 4
  %79 = getelementptr inbounds half, half addrspace(1)* %1, i64 6
  %80 = load half, half addrspace(1)* %79, align 2
  %81 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.sinpi.f16"(half %80) readnone nounwind willreturn
  %82 = bitcast half %81 to i16
  %83 = zext i16 %82 to i32
  %84 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 14
  store i32 %83, i32 addrspace(1)* %84, align 4
  %85 = getelementptr inbounds half, half addrspace(1)* %1, i64 7
  %86 = load half, half addrspace(1)* %85, align 2
  %87 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.sinpi.f16"(half %86) readnone nounwind willreturn
  %88 = bitcast half %87 to i16
  %89 = zext i16 %88 to i32
  %90 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 15
  store i32 %89, i32 addrspace(1)* %90, align 4
  %91 = getelementptr inbounds half, half addrspace(1)* %1, i64 8
  %92 = load half, half addrspace(1)* %91, align 2
  %93 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.sinpi.f16"(half %92) readnone nounwind willreturn
  %94 = bitcast half %93 to i16
  %95 = zext i16 %94 to i32
  %96 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 16
  store i32 %95, i32 addrspace(1)* %96, align 4
  %97 = getelementptr inbounds half, half addrspace(1)* %1, i64 9
  %98 = load half, half addrspace(1)* %97, align 2
  %99 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.sinpi.f16"(half %98) readnone nounwind willreturn
  %100 = bitcast half %99 to i16
  %101 = zext i16 %100 to i32
  %102 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 17
  store i32 %101, i32 addrspace(1)* %102, align 4
  ret void
}

declare float @"air.fast_sinh.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_cosh.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.round.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x half> @"air.sqrt.v2f16"(<2 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x half> @"air.cos.v2f16"(<2 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.sinpi.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!41, !42, !43, !44, !45, !46, !47, !48, !49}
!air.kernel = !{!55}
!air.compile_options = !{!56, !57, !58}
!llvm.ident = !{!59}
!air.version = !{!60}
!air.language_version = !{!61}
!air.source_file_name = !{!62}
!41 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!42 = !{i32 1, !"wchar_size", i32 4}
!43 = !{i32 7, !"frame-pointer", i32 2}
!44 = !{i32 7, !"air.max_device_buffers", i32 31}
!45 = !{i32 7, !"air.max_constant_buffers", i32 31}
!46 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!47 = !{i32 7, !"air.max_textures", i32 128}
!48 = !{i32 7, !"air.max_read_write_textures", i32 8}
!49 = !{i32 7, !"air.max_samplers", i32 16}
!50 = !{}
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fin"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"hin"}
!53 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!54 = !{!51, !52, !53}
!55 = !{void (float addrspace(1)*, half addrspace(1)*, i32 addrspace(1)*)* @"kernel_small_transcendental_leftovers", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 4, i32 0, i32 0}
!62 = !{!"kernel_small_transcendental_leftovers.metal"}
