; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_exp10_hits_the_round_powers.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_exp10_hits_the_round_powers"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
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
  %18 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp10.f32"(float %3) readnone nounwind willreturn
  store float %18, float addrspace(1)* %1, align 4
  %19 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp10.f32"(float %5) readnone nounwind willreturn
  %20 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  store float %19, float addrspace(1)* %20, align 4
  %21 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp10.f32"(float %7) readnone nounwind willreturn
  %22 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  store float %21, float addrspace(1)* %22, align 4
  %23 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp10.f32"(float %9) readnone nounwind willreturn
  %24 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  store float %23, float addrspace(1)* %24, align 4
  %25 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_exp10.f32"(float %11) readnone nounwind willreturn
  %26 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  store float %25, float addrspace(1)* %26, align 4
  %27 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_log10.f32"(float %13) readnone nounwind willreturn
  %28 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  store float %27, float addrspace(1)* %28, align 4
  %29 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_log10.f32"(float %15) readnone nounwind willreturn
  %30 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  store float %29, float addrspace(1)* %30, align 4
  %31 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_log10.f32"(float %7) readnone nounwind willreturn
  %32 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  store float %31, float addrspace(1)* %32, align 4
  %33 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_log10.f32"(float %17) readnone nounwind willreturn
  %34 = bitcast float %33 to i32
  %35 = and i32 %34, 2147483647
  %36 = icmp ugt i32 %35, 2139095040
  %37 = select reassoc nnan ninf nsz arcp contract afn i1 %36, float 0x3FF0000000000000, float 0x0000000000000000
  %38 = getelementptr inbounds float, float addrspace(1)* %1, i64 8
  store float %37, float addrspace(1)* %38, align 4
  ret void
}

declare float @"air.fast_exp10.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_log10.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!48 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!49 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!50 = !{!48, !49}
!51 = !{void (float addrspace(1)*, float addrspace(1)*)* @"kernel_exp10_hits_the_round_powers", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"/private/tmp/e10/kernel_exp10_hits_the_round_powers.metal"}
