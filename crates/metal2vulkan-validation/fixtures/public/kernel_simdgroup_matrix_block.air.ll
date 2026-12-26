; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simdgroup_matrix_block.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_simdgroup_matrix_block"(i8 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i8 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i8 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, i8 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3, i8 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %4, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %5, float addrspace(1)* nocapture noundef "air-buffer-no-alias" %6, half addrspace(1)* nocapture noundef "air-buffer-no-alias" %7, i32 noundef %8) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %10 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (i8 addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p1f32"(i8 addrspace(1)* readonly nocapture %0, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %11 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (i8 addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p1f32"(i8 addrspace(1)* readonly nocapture %1, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %12 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (i8 addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p1f32"(i8 addrspace(1)* readonly nocapture %2, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %13 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (i8 addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f16.p1f16"(i8 addrspace(1)* readonly nocapture %3, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %14 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (i8 addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f16.p1f16"(i8 addrspace(1)* readonly nocapture %4, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %15 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (float) @"air.simdgroup_matrix_8x8_init_diag.v64f32.f32"(float 0x3FF0000000000000) convergent nounwind willreturn
  %16 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (half) @"air.simdgroup_matrix_8x8_init_diag.v64f16.f16"(half 0xH4000) convergent nounwind willreturn
  %17 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (<64 x float>, <64 x float>, <64 x float>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"(<64 x float> %10, <64 x float> %11, <64 x float> %12) convergent nounwind willreturn
  %18 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (<64 x half>, <64 x float>, <64 x float>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f32.v64f32"(<64 x half> %13, <64 x float> %15, <64 x float> %12) convergent nounwind willreturn
  %19 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (<64 x float>, <64 x float>, <64 x float>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"(<64 x float> %10, <64 x float> %15, <64 x float> %12) convergent nounwind willreturn
  %20 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (<64 x half>, <64 x half>, <64 x half>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16"(<64 x half> %13, <64 x half> %16, <64 x half> %14) convergent nounwind willreturn
  %21 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (<64 x float>, <64 x half>, <64 x float>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f32.v64f16.v64f32"(<64 x float> %10, <64 x half> %16, <64 x float> %12) convergent nounwind willreturn
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %17, float addrspace(1)* writeonly nocapture %6, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %22 = getelementptr inbounds float, float addrspace(1)* %6, i64 64
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %18, float addrspace(1)* writeonly nocapture %22, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %23 = getelementptr inbounds float, float addrspace(1)* %6, i64 128
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %19, float addrspace(1)* writeonly nocapture %23, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  tail call void (<64 x half>, half addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f16.p1f16"(<64 x half> %20, half addrspace(1)* writeonly nocapture %7, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %24 = getelementptr inbounds half, half addrspace(1)* %7, i64 64
  tail call void (<64 x half>, half addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f16.p1f16"(<64 x half> %21, half addrspace(1)* writeonly nocapture %24, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  tail call void (i32, i32) @"air.wg.barrier"(i32 1, i32 1) convergent nounwind willreturn
  %25 = zext i32 %8 to i64
  %26 = getelementptr inbounds float, float addrspace(1)* %6, i64 %25
  %27 = bitcast float addrspace(1)* %26 to i32 addrspace(1)*
  %28 = load i32, i32 addrspace(1)* %27, align 4
  %29 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %25
  store i32 %28, i32 addrspace(1)* %29, align 4
  %30 = add i32 %8, 32
  %31 = zext i32 %30 to i64
  %32 = getelementptr inbounds float, float addrspace(1)* %6, i64 %31
  %33 = bitcast float addrspace(1)* %32 to i32 addrspace(1)*
  %34 = load i32, i32 addrspace(1)* %33, align 4
  %35 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %31
  store i32 %34, i32 addrspace(1)* %35, align 4
  %36 = add i32 %8, 64
  %37 = zext i32 %36 to i64
  %38 = getelementptr inbounds float, float addrspace(1)* %6, i64 %37
  %39 = bitcast float addrspace(1)* %38 to i32 addrspace(1)*
  %40 = load i32, i32 addrspace(1)* %39, align 4
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %37
  store i32 %40, i32 addrspace(1)* %41, align 4
  %42 = add i32 %8, 96
  %43 = zext i32 %42 to i64
  %44 = getelementptr inbounds float, float addrspace(1)* %6, i64 %43
  %45 = bitcast float addrspace(1)* %44 to i32 addrspace(1)*
  %46 = load i32, i32 addrspace(1)* %45, align 4
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %43
  store i32 %46, i32 addrspace(1)* %47, align 4
  %48 = add i32 %8, 128
  %49 = zext i32 %48 to i64
  %50 = getelementptr inbounds float, float addrspace(1)* %6, i64 %49
  %51 = bitcast float addrspace(1)* %50 to i32 addrspace(1)*
  %52 = load i32, i32 addrspace(1)* %51, align 4
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %49
  store i32 %52, i32 addrspace(1)* %53, align 4
  %54 = add i32 %8, 160
  %55 = zext i32 %54 to i64
  %56 = getelementptr inbounds float, float addrspace(1)* %6, i64 %55
  %57 = bitcast float addrspace(1)* %56 to i32 addrspace(1)*
  %58 = load i32, i32 addrspace(1)* %57, align 4
  %59 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %55
  store i32 %58, i32 addrspace(1)* %59, align 4
  %60 = getelementptr inbounds half, half addrspace(1)* %7, i64 %25
  %61 = bitcast half addrspace(1)* %60 to i16 addrspace(1)*
  %62 = load i16, i16 addrspace(1)* %61, align 2
  %63 = zext i16 %62 to i32
  %64 = add i32 %8, 192
  %65 = zext i32 %64 to i64
  %66 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %65
  store i32 %63, i32 addrspace(1)* %66, align 4
  %67 = getelementptr inbounds half, half addrspace(1)* %7, i64 %31
  %68 = bitcast half addrspace(1)* %67 to i16 addrspace(1)*
  %69 = load i16, i16 addrspace(1)* %68, align 2
  %70 = zext i16 %69 to i32
  %71 = add i32 %8, 224
  %72 = zext i32 %71 to i64
  %73 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %72
  store i32 %70, i32 addrspace(1)* %73, align 4
  %74 = getelementptr inbounds half, half addrspace(1)* %7, i64 %37
  %75 = bitcast half addrspace(1)* %74 to i16 addrspace(1)*
  %76 = load i16, i16 addrspace(1)* %75, align 2
  %77 = zext i16 %76 to i32
  %78 = add i32 %8, 256
  %79 = zext i32 %78 to i64
  %80 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %79
  store i32 %77, i32 addrspace(1)* %80, align 4
  %81 = getelementptr inbounds half, half addrspace(1)* %7, i64 %43
  %82 = bitcast half addrspace(1)* %81 to i16 addrspace(1)*
  %83 = load i16, i16 addrspace(1)* %82, align 2
  %84 = zext i16 %83 to i32
  %85 = add i32 %8, 288
  %86 = zext i32 %85 to i64
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %86
  store i32 %84, i32 addrspace(1)* %87, align 4
  ret void
}

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_load.v64f32.p1f32"(i8 addrspace(1)* readonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent readonly nounwind willreturn nofree mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_load.v64f16.p1f16"(i8 addrspace(1)* readonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent readonly nounwind willreturn nofree mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_init_diag.v64f32.f32"(float) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_init_diag.v64f16.f16"(half) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"(<64 x float>, <64 x float>, <64 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f32.v64f32"(<64 x half>, <64 x float>, <64 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16"(<64 x half>, <64 x half>, <64 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f32.v64f16.v64f32"(<64 x float>, <64 x half>, <64 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare void @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float>, float addrspace(1)* writeonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent writeonly nounwind willreturn mustprogress

declare void @"air.simdgroup_matrix_8x8_store.v64f16.p1f16"(<64 x half>, half addrspace(1)* writeonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent writeonly nounwind willreturn mustprogress

!llvm.module.flags = !{!51, !52, !53, !54, !55, !56, !57, !58, !59}
!air.kernel = !{!71}
!air.compile_options = !{!72, !73, !74}
!llvm.ident = !{!75}
!air.version = !{!76}
!air.language_version = !{!77}
!air.source_file_name = !{!78}
!51 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!52 = !{i32 1, !"wchar_size", i32 4}
!53 = !{i32 7, !"frame-pointer", i32 2}
!54 = !{i32 7, !"air.max_device_buffers", i32 31}
!55 = !{i32 7, !"air.max_constant_buffers", i32 31}
!56 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!57 = !{i32 7, !"air.max_textures", i32 128}
!58 = !{i32 7, !"air.max_read_write_textures", i32 8}
!59 = !{i32 7, !"air.max_samplers", i32 16}
!60 = !{}
!61 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fa"}
!62 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fb"}
!63 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fc"}
!64 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"ha"}
!65 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"hc"}
!66 = !{i32 5, !"air.buffer", !"air.location_index", i32 5, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!67 = !{i32 6, !"air.buffer", !"air.location_index", i32 6, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fs"}
!68 = !{i32 7, !"air.buffer", !"air.location_index", i32 7, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"hs"}
!69 = !{i32 8, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!70 = !{!61, !62, !63, !64, !65, !66, !67, !68, !69}
!71 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, float addrspace(1)*, half addrspace(1)*, i32)* @"kernel_simdgroup_matrix_block", !60, !70}
!72 = !{!"air.compile.denorms_disable"}
!73 = !{!"air.compile.fast_math_enable"}
!74 = !{!"air.compile.framebuffer_fetch_enable"}
!75 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!76 = !{i32 2, i32 8, i32 0}
!77 = !{!"Metal", i32 4, i32 0, i32 0}
!78 = !{!"kernel_simdgroup_matrix_block.metal"}
