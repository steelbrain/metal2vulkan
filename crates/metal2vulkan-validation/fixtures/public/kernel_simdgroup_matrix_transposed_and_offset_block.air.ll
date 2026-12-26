; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simdgroup_matrix_transposed_and_offset_block.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZZ51kernel_simdgroup_matrix_transposed_and_offset_blockPU9MTLdeviceKfPU9MTLdevicefjE2ta" = internal addrspace(3) global [256 x float] undef, align 4

define void @"kernel_simdgroup_matrix_transposed_and_offset_block"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent nounwind mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = icmp ult i32 %2, 256
  br i1 %4, label %16, label %5

5:
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  %6 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> ([256 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([256 x float] addrspace(3)* readonly nocapture @"_ZZ51kernel_simdgroup_matrix_transposed_and_offset_blockPU9MTLdeviceKfPU9MTLdevicefjE2ta", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %7 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> ([256 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([256 x float] addrspace(3)* readonly nocapture @"_ZZ51kernel_simdgroup_matrix_transposed_and_offset_blockPU9MTLdeviceKfPU9MTLdevicefjE2ta", <2 x i64> <i64 8, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %8 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> ([256 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([256 x float] addrspace(3)* readonly nocapture @"_ZZ51kernel_simdgroup_matrix_transposed_and_offset_blockPU9MTLdeviceKfPU9MTLdevicefjE2ta", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 3, i64 2>) convergent readonly nounwind willreturn
  %9 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> ([256 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([256 x float] addrspace(3)* readonly nocapture @"_ZZ51kernel_simdgroup_matrix_transposed_and_offset_blockPU9MTLdeviceKfPU9MTLdevicefjE2ta", <2 x i64> <i64 8, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 2, i64 3>) convergent readonly nounwind willreturn
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %6, float addrspace(1)* writeonly nocapture %1, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %10 = getelementptr inbounds float, float addrspace(1)* %1, i64 64
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %7, float addrspace(1)* writeonly nocapture %10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 128
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %8, float addrspace(1)* writeonly nocapture %11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %12 = getelementptr inbounds float, float addrspace(1)* %1, i64 192
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %9, float addrspace(1)* writeonly nocapture %12, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %13 = getelementptr inbounds float, float addrspace(1)* %1, i64 256
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %6, float addrspace(1)* writeonly nocapture %13, <2 x i64> <i64 8, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  %14 = getelementptr inbounds float, float addrspace(1)* %1, i64 432
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %6, float addrspace(1)* writeonly nocapture %14, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 3, i64 2>) convergent writeonly nounwind willreturn
  %15 = getelementptr inbounds float, float addrspace(1)* %1, i64 608
  tail call void (<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float> %6, float addrspace(1)* writeonly nocapture %15, <2 x i64> <i64 8, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 2, i64 3>) convergent writeonly nounwind willreturn
  ret void

16:
  %17 = phi i32 [ %22, %16 ], [ %2, %3 ]
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds float, float addrspace(1)* %0, i64 %18
  %20 = load float, float addrspace(1)* %19, align 4
  %21 = getelementptr inbounds [256 x float], [256 x float] addrspace(3)* @"_ZZ51kernel_simdgroup_matrix_transposed_and_offset_blockPU9MTLdeviceKfPU9MTLdevicefjE2ta", i64 0, i64 %18
  store float %20, float addrspace(3)* %21, align 4
  %22 = add nuw nsw i32 %17, 32
  %23 = icmp ult i32 %17, 224
  br i1 %23, label %16, label %5, !llvm.loop !64
}

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([256 x float] addrspace(3)* readonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent readonly nounwind willreturn nofree mustprogress

declare void @"air.simdgroup_matrix_8x8_store.v64f32.p1f32"(<64 x float>, float addrspace(1)* writeonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent writeonly nounwind willreturn mustprogress

!llvm.module.flags = !{!42, !43, !44, !45, !46, !47, !48, !49, !50}
!air.kernel = !{!56}
!air.compile_options = !{!57, !58, !59}
!llvm.ident = !{!60}
!air.version = !{!61}
!air.language_version = !{!62}
!air.source_file_name = !{!63}
!42 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!43 = !{i32 1, !"wchar_size", i32 4}
!44 = !{i32 7, !"frame-pointer", i32 2}
!45 = !{i32 7, !"air.max_device_buffers", i32 31}
!46 = !{i32 7, !"air.max_constant_buffers", i32 31}
!47 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!48 = !{i32 7, !"air.max_textures", i32 128}
!49 = !{i32 7, !"air.max_read_write_textures", i32 8}
!50 = !{i32 7, !"air.max_samplers", i32 16}
!51 = !{}
!52 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fa"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!54 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!55 = !{!52, !53, !54}
!56 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @"kernel_simdgroup_matrix_transposed_and_offset_block", !51, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 3, i32 1, i32 0}
!63 = !{!"kernel_simdgroup_matrix_transposed_and_offset_block.metal"}
!65 = !{!"llvm.loop.mustprogress"}
!64 = distinct !{!64, !65}
