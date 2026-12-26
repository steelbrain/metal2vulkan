; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fast_variant_reach.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_fast_variant_reach"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = load float, float addrspace(1)* %0, align 4
  %4 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  %5 = load float, float addrspace(1)* %4, align 4
  %6 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  %7 = load float, float addrspace(1)* %6, align 4
  %8 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  %9 = load float, float addrspace(1)* %8, align 4
  %10 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  %11 = load float, float addrspace(1)* %10, align 4
  %12 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  %13 = load float, float addrspace(1)* %12, align 4
  %14 = getelementptr inbounds float, float addrspace(1)* %0, i64 6
  %15 = load float, float addrspace(1)* %14, align 4
  %16 = getelementptr inbounds float, float addrspace(1)* %0, i64 7
  %17 = load float, float addrspace(1)* %16, align 4
  %18 = getelementptr inbounds float, float addrspace(1)* %0, i64 8
  %19 = load float, float addrspace(1)* %18, align 4
  %20 = getelementptr inbounds float, float addrspace(1)* %0, i64 9
  %21 = load float, float addrspace(1)* %20, align 4
  %22 = getelementptr inbounds float, float addrspace(1)* %0, i64 10
  %23 = load float, float addrspace(1)* %22, align 4
  %24 = getelementptr inbounds float, float addrspace(1)* %0, i64 11
  %25 = load float, float addrspace(1)* %24, align 4
  %26 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp.f32"(float %3) readnone nounwind willreturn
  %27 = bitcast i32 addrspace(1)* %1 to float addrspace(1)*
  store float %26, float addrspace(1)* %27, align 4
  %28 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp.f32"(float %5) readnone nounwind willreturn
  %29 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  %30 = bitcast i32 addrspace(1)* %29 to float addrspace(1)*
  store float %28, float addrspace(1)* %30, align 4
  %31 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_powr.f32"(float %7, float %11) readnone nounwind willreturn
  %32 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 2
  %33 = bitcast i32 addrspace(1)* %32 to float addrspace(1)*
  store float %31, float addrspace(1)* %33, align 4
  %34 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fast_powr.f32"(float %9, float %13) readnone nounwind willreturn
  %35 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 3
  %36 = bitcast i32 addrspace(1)* %35 to float addrspace(1)*
  store float %34, float addrspace(1)* %36, align 4
  %37 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_log.f32"(float %15) readnone nounwind willreturn
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 4
  %39 = bitcast i32 addrspace(1)* %38 to float addrspace(1)*
  store float %37, float addrspace(1)* %39, align 4
  %40 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_log.f32"(float %17) readnone nounwind willreturn
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 5
  %42 = bitcast i32 addrspace(1)* %41 to float addrspace(1)*
  store float %40, float addrspace(1)* %42, align 4
  %43 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_rsqrt.f32"(float %19) readnone nounwind willreturn
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 6
  %45 = bitcast i32 addrspace(1)* %44 to float addrspace(1)*
  store float %43, float addrspace(1)* %45, align 4
  %46 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_rsqrt.f32"(float %21) readnone nounwind willreturn
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 7
  %48 = bitcast i32 addrspace(1)* %47 to float addrspace(1)*
  store float %46, float addrspace(1)* %48, align 4
  %49 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_sqrt.f32"(float %23) readnone nounwind willreturn
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 8
  %51 = bitcast i32 addrspace(1)* %50 to float addrspace(1)*
  store float %49, float addrspace(1)* %51, align 4
  %52 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_sqrt.f32"(float %25) readnone nounwind willreturn
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 9
  %54 = bitcast i32 addrspace(1)* %53 to float addrspace(1)*
  store float %52, float addrspace(1)* %54, align 4
  ret void
}

declare float @"air.fast_exp.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_powr.f32"(float, float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_log.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_rsqrt.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_sqrt.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!51 = !{!49, !50}
!52 = !{void (float addrspace(1)*, i32 addrspace(1)*)* @"kernel_fast_variant_reach", !48, !51}
!53 = !{!"air.compile.denorms_disable"}
!54 = !{!"air.compile.fast_math_enable"}
!55 = !{!"air.compile.framebuffer_fetch_enable"}
!56 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!57 = !{i32 2, i32 8, i32 0}
!58 = !{!"Metal", i32 4, i32 0, i32 0}
!59 = !{!"kernel_fast_variant_reach.metal"}
