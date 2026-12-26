; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_tanpi_has_poles_at_the_half_integers.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_tanpi_has_poles_at_the_half_integers"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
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
  %26 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %3) readnone nounwind willreturn
  store float %26, float addrspace(1)* %1, align 4
  %27 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %5) readnone nounwind willreturn
  %28 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  store float %27, float addrspace(1)* %28, align 4
  %29 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %7) readnone nounwind willreturn
  %30 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  store float %29, float addrspace(1)* %30, align 4
  %31 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %9) readnone nounwind willreturn
  %32 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  store float %31, float addrspace(1)* %32, align 4
  %33 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %11) readnone nounwind willreturn
  %34 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  store float %33, float addrspace(1)* %34, align 4
  %35 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %13) readnone nounwind willreturn
  %36 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  store float %35, float addrspace(1)* %36, align 4
  %37 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %15) readnone nounwind willreturn
  %38 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  store float %37, float addrspace(1)* %38, align 4
  %39 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %17) readnone nounwind willreturn
  %40 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  store float %39, float addrspace(1)* %40, align 4
  %41 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %19) readnone nounwind willreturn
  %42 = getelementptr inbounds float, float addrspace(1)* %1, i64 8
  store float %41, float addrspace(1)* %42, align 4
  %43 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %21) readnone nounwind willreturn
  %44 = getelementptr inbounds float, float addrspace(1)* %1, i64 9
  store float %43, float addrspace(1)* %44, align 4
  %45 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %23) readnone nounwind willreturn
  %46 = getelementptr inbounds float, float addrspace(1)* %1, i64 10
  store float %45, float addrspace(1)* %46, align 4
  %47 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_tanpi.f32"(float %25) readnone nounwind willreturn
  %48 = bitcast float %47 to i32
  %49 = and i32 %48, 2147483647
  %50 = icmp ugt i32 %49, 2139095040
  %51 = select reassoc nnan ninf nsz arcp contract afn i1 %50, float 0x3FF0000000000000, float 0x0000000000000000
  %52 = getelementptr inbounds float, float addrspace(1)* %1, i64 11
  store float %51, float addrspace(1)* %52, align 4
  %53 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %3) readnone nounwind willreturn
  %54 = getelementptr inbounds float, float addrspace(1)* %1, i64 12
  store float %53, float addrspace(1)* %54, align 4
  %55 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %5) readnone nounwind willreturn
  %56 = getelementptr inbounds float, float addrspace(1)* %1, i64 13
  store float %55, float addrspace(1)* %56, align 4
  %57 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %7) readnone nounwind willreturn
  %58 = getelementptr inbounds float, float addrspace(1)* %1, i64 14
  store float %57, float addrspace(1)* %58, align 4
  %59 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %9) readnone nounwind willreturn
  %60 = getelementptr inbounds float, float addrspace(1)* %1, i64 15
  store float %59, float addrspace(1)* %60, align 4
  %61 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %11) readnone nounwind willreturn
  %62 = getelementptr inbounds float, float addrspace(1)* %1, i64 16
  store float %61, float addrspace(1)* %62, align 4
  %63 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %13) readnone nounwind willreturn
  %64 = getelementptr inbounds float, float addrspace(1)* %1, i64 17
  store float %63, float addrspace(1)* %64, align 4
  %65 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %15) readnone nounwind willreturn
  %66 = getelementptr inbounds float, float addrspace(1)* %1, i64 18
  store float %65, float addrspace(1)* %66, align 4
  %67 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %17) readnone nounwind willreturn
  %68 = getelementptr inbounds float, float addrspace(1)* %1, i64 19
  store float %67, float addrspace(1)* %68, align 4
  %69 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %19) readnone nounwind willreturn
  %70 = getelementptr inbounds float, float addrspace(1)* %1, i64 20
  store float %69, float addrspace(1)* %70, align 4
  %71 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %21) readnone nounwind willreturn
  %72 = getelementptr inbounds float, float addrspace(1)* %1, i64 21
  store float %71, float addrspace(1)* %72, align 4
  %73 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %23) readnone nounwind willreturn
  %74 = getelementptr inbounds float, float addrspace(1)* %1, i64 22
  store float %73, float addrspace(1)* %74, align 4
  %75 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.tanpi.f32"(float %25) readnone nounwind willreturn
  %76 = bitcast float %75 to i32
  %77 = and i32 %76, 2147483647
  %78 = icmp ugt i32 %77, 2139095040
  %79 = select reassoc nnan ninf nsz arcp contract afn i1 %78, float 0x3FF0000000000000, float 0x0000000000000000
  %80 = getelementptr inbounds float, float addrspace(1)* %1, i64 23
  store float %79, float addrspace(1)* %80, align 4
  ret void
}

declare float @"air.fast_tanpi.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.tanpi.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!51 = !{void (float addrspace(1)*, float addrspace(1)*)* @"kernel_tanpi_has_poles_at_the_half_integers", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_tanpi_has_poles_at_the_half_integers.metal"}
