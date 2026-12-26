; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_exact_integer_ops.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_exact_integer_ops"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load i32, i32 addrspace(1)* %1, align 4
  %5 = insertelement <4 x i32> undef, i32 %4, i64 0
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  %7 = load i32, i32 addrspace(1)* %6, align 4
  %8 = insertelement <4 x i32> %5, i32 %7, i64 1
  %9 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 2
  %10 = load i32, i32 addrspace(1)* %9, align 4
  %11 = insertelement <4 x i32> %8, i32 %10, i64 2
  %12 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 3
  %13 = load i32, i32 addrspace(1)* %12, align 4
  %14 = insertelement <4 x i32> %11, i32 %13, i64 3
  %15 = tail call i32 (i32) @"air.reverse_bits.i32"(i32 %4) readnone nounwind willreturn
  store i32 %15, i32 addrspace(1)* %0, align 4
  %16 = tail call i32 (i32, i32) @"air.rotate.i32"(i32 %4, i32 %7) readnone nounwind willreturn
  %17 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  store i32 %16, i32 addrspace(1)* %17, align 4
  %18 = tail call <4 x i32> (<4 x i32>) @"air.popcount.v4i32"(<4 x i32> %14) readnone nounwind willreturn
  %19 = extractelement <4 x i32> %18, i64 0
  %20 = extractelement <4 x i32> %18, i64 1
  %21 = shl i32 %20, 8
  %22 = add i32 %21, %19
  %23 = extractelement <4 x i32> %18, i64 2
  %24 = shl i32 %23, 16
  %25 = add i32 %22, %24
  %26 = extractelement <4 x i32> %18, i64 3
  %27 = shl i32 %26, 24
  %28 = add i32 %25, %27
  %29 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %28, i32 addrspace(1)* %29, align 4
  %30 = insertelement <2 x i32> undef, i32 %4, i64 0
  %31 = insertelement <2 x i32> %30, i32 %7, i64 1
  %32 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 4
  %33 = load i32, i32 addrspace(1)* %32, align 4
  %34 = insertelement <2 x i32> undef, i32 %33, i64 0
  %35 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 5
  %36 = load i32, i32 addrspace(1)* %35, align 4
  %37 = insertelement <2 x i32> %34, i32 %36, i64 1
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 6
  %39 = load i32, i32 addrspace(1)* %38, align 4
  %40 = insertelement <2 x i32> undef, i32 %39, i64 0
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 7
  %42 = load i32, i32 addrspace(1)* %41, align 4
  %43 = insertelement <2 x i32> %40, i32 %42, i64 1
  %44 = tail call <2 x i32> (<2 x i32>, <2 x i32>, <2 x i32>) @"air.clamp.u.v2i32"(<2 x i32> %31, <2 x i32> %37, <2 x i32> %43) readnone nounwind willreturn
  %45 = extractelement <2 x i32> %44, i64 0
  %46 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %45, i32 addrspace(1)* %46, align 4
  %47 = extractelement <2 x i32> %44, i64 1
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %47, i32 addrspace(1)* %48, align 4
  %49 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 8
  %50 = load i32, i32 addrspace(1)* %49, align 4
  %51 = trunc i32 %50 to i16
  %52 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.s.i16"(i16 %51) readnone nounwind willreturn
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 9
  %54 = load i32, i32 addrspace(1)* %53, align 4
  %55 = trunc i32 %54 to i16
  %56 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.s.i16"(i16 %55) readnone nounwind willreturn
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 10
  %58 = load i32, i32 addrspace(1)* %57, align 4
  %59 = trunc i32 %58 to i16
  %60 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.s.i16"(i16 %59) readnone nounwind willreturn
  %61 = tail call reassoc nnan ninf nsz arcp contract afn half (half, half, half) @"air.fmedian3.f16"(half %52, half %56, half %60) readnone nounwind willreturn
  %62 = tail call i32 (half) @"air.convert.s.i32.f.f16"(half %61) readnone nounwind willreturn
  %63 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %62, i32 addrspace(1)* %63, align 4
  %64 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 11
  %65 = load i32, i32 addrspace(1)* %64, align 4
  %66 = trunc i32 %65 to i16
  %67 = tail call i16 (i16, i1) @"air.ctz.i16"(i16 %66, i1 false) readnone nounwind willreturn
  %68 = sext i16 %67 to i32
  %69 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  store i32 %68, i32 addrspace(1)* %69, align 4
  %70 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 12
  %71 = load i32, i32 addrspace(1)* %70, align 4
  %72 = trunc i32 %71 to i16
  %73 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 13
  %74 = load i32, i32 addrspace(1)* %73, align 4
  %75 = trunc i32 %74 to i16
  %76 = tail call i16 (i16, i16) @"air.max.s.i16"(i16 %72, i16 %75) readnone nounwind willreturn
  %77 = sext i16 %76 to i32
  %78 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  store i32 %77, i32 addrspace(1)* %78, align 4
  ret void
}

declare half @"air.convert.f.f16.s.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.convert.s.i32.f.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.reverse_bits.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.rotate.i32"(i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x i32> @"air.popcount.v4i32"(<4 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i32> @"air.clamp.u.v2i32"(<2 x i32>, <2 x i32>, <2 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.fmedian3.f16"(half, half, half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.ctz.i16"(i16, i1) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.max.s.i16"(i16, i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!53 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid", !"air.arg_unused"}
!54 = !{!51, !52, !53}
!55 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_exact_integer_ops", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 4, i32 0, i32 0}
!62 = !{!"/privatevalidation/fixtures/public/kernel_exact_integer_ops.metal"}
