; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fast_ldexp_range.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_fast_ldexp_range"(float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load float, float addrspace(1)* %1, align 4
  %5 = load i32, i32 addrspace(1)* %2, align 4
  %6 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %4, i32 %5) readnone nounwind willreturn
  store float %6, float addrspace(1)* %0, align 4
  %7 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  %8 = load float, float addrspace(1)* %7, align 4
  %9 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 1
  %10 = load i32, i32 addrspace(1)* %9, align 4
  %11 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %8, i32 %10) readnone nounwind willreturn
  %12 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  store float %11, float addrspace(1)* %12, align 4
  %13 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  %14 = load float, float addrspace(1)* %13, align 4
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 2
  %16 = load i32, i32 addrspace(1)* %15, align 4
  %17 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %14, i32 %16) readnone nounwind willreturn
  %18 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  store float %17, float addrspace(1)* %18, align 4
  %19 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  %20 = load float, float addrspace(1)* %19, align 4
  %21 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 3
  %22 = load i32, i32 addrspace(1)* %21, align 4
  %23 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %20, i32 %22) readnone nounwind willreturn
  %24 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  store float %23, float addrspace(1)* %24, align 4
  %25 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  %26 = load float, float addrspace(1)* %25, align 4
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 4
  %28 = load i32, i32 addrspace(1)* %27, align 4
  %29 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %26, i32 %28) readnone nounwind willreturn
  %30 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  store float %29, float addrspace(1)* %30, align 4
  %31 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  %32 = load float, float addrspace(1)* %31, align 4
  %33 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 5
  %34 = load i32, i32 addrspace(1)* %33, align 4
  %35 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %32, i32 %34) readnone nounwind willreturn
  %36 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  store float %35, float addrspace(1)* %36, align 4
  %37 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  %38 = load float, float addrspace(1)* %37, align 4
  %39 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 6
  %40 = load i32, i32 addrspace(1)* %39, align 4
  %41 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %38, i32 %40) readnone nounwind willreturn
  %42 = getelementptr inbounds float, float addrspace(1)* %0, i64 6
  store float %41, float addrspace(1)* %42, align 4
  %43 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  %44 = load float, float addrspace(1)* %43, align 4
  %45 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 7
  %46 = load i32, i32 addrspace(1)* %45, align 4
  %47 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i32) @"air.fast_ldexp.f32"(float %44, i32 %46) readnone nounwind willreturn
  %48 = getelementptr inbounds float, float addrspace(1)* %0, i64 7
  store float %47, float addrspace(1)* %48, align 4
  ret void
}

declare float @"air.fast_ldexp.f32"(float, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!40, !41, !42, !43, !44, !45, !46, !47, !48}
!air.kernel = !{!54}
!air.compile_options = !{!55, !56, !57}
!llvm.ident = !{!58}
!air.version = !{!59}
!air.language_version = !{!60}
!air.source_file_name = !{!61}
!40 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!41 = !{i32 1, !"wchar_size", i32 4}
!42 = !{i32 7, !"frame-pointer", i32 2}
!43 = !{i32 7, !"air.max_device_buffers", i32 31}
!44 = !{i32 7, !"air.max_constant_buffers", i32 31}
!45 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!46 = !{i32 7, !"air.max_textures", i32 128}
!47 = !{i32 7, !"air.max_read_write_textures", i32 8}
!48 = !{i32 7, !"air.max_samplers", i32 16}
!49 = !{}
!50 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!51 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fin"}
!52 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"iin"}
!53 = !{!50, !51, !52}
!54 = !{void (float addrspace(1)*, float addrspace(1)*, i32 addrspace(1)*)* @"kernel_fast_ldexp_range", !49, !53}
!55 = !{!"air.compile.denorms_disable"}
!56 = !{!"air.compile.fast_math_enable"}
!57 = !{!"air.compile.framebuffer_fetch_enable"}
!58 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!59 = !{i32 2, i32 8, i32 0}
!60 = !{!"Metal", i32 4, i32 0, i32 0}
!61 = !{!"kernel_fast_ldexp_range.metal"}
