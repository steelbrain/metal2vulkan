; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simdgroup_matrix_threadgroup_block.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ta" = internal addrspace(3) global [128 x float] undef, align 4
@"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2tb" = internal addrspace(3) global [128 x float] undef, align 4
@"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2th" = internal addrspace(3) global [128 x half] undef, align 2
@"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ts" = internal addrspace(3) global [128 x float] undef, align 4
@"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE3ths" = internal addrspace(3) global [128 x half] undef, align 2

define void @"kernel_simdgroup_matrix_threadgroup_block"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %3, i32 noundef %4) local_unnamed_addr convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = icmp ult i32 %4, 128
  br i1 %6, label %14, label %7

7:
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  %8 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> ([128 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([128 x float] addrspace(3)* readonly nocapture @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ta", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %9 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> ([128 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([128 x float] addrspace(3)* readonly nocapture @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2tb", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %10 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> ([128 x half] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_load.v64f16.p3f16"([128 x half] addrspace(3)* readonly nocapture @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2th", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) convergent readonly nounwind willreturn
  %11 = tail call reassoc nnan ninf nsz arcp contract afn <64 x float> (<64 x float>, <64 x float>, <64 x float>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"(<64 x float> %8, <64 x float> %9, <64 x float> %8) convergent nounwind willreturn
  %12 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (half) @"air.simdgroup_matrix_8x8_init_diag.v64f16.f16"(half 0xH4000) convergent nounwind willreturn
  %13 = tail call reassoc nnan ninf nsz arcp contract afn <64 x half> (<64 x half>, <64 x half>, <64 x half>) @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16"(<64 x half> %10, <64 x half> %12, <64 x half> %10) convergent nounwind willreturn
  tail call void (<64 x float>, [128 x float] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f32.p3f32"(<64 x float> %11, [128 x float] addrspace(3)* writeonly nocapture @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ts", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  tail call void (<64 x half>, [128 x half] addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>) @"air.simdgroup_matrix_8x8_store.v64f16.p3f16"(<64 x half> %13, [128 x half] addrspace(3)* writeonly nocapture @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE3ths", <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) convergent writeonly nounwind willreturn
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  br i1 %6, label %31, label %30

14:
  %15 = phi i32 [ %28, %14 ], [ %4, %5 ]
  %16 = zext i32 %15 to i64
  %17 = getelementptr inbounds float, float addrspace(1)* %0, i64 %16
  %18 = load float, float addrspace(1)* %17, align 4
  %19 = getelementptr inbounds [128 x float], [128 x float] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ta", i64 0, i64 %16
  store float %18, float addrspace(3)* %19, align 4
  %20 = getelementptr inbounds float, float addrspace(1)* %1, i64 %16
  %21 = load float, float addrspace(1)* %20, align 4
  %22 = getelementptr inbounds [128 x float], [128 x float] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2tb", i64 0, i64 %16
  store float %21, float addrspace(3)* %22, align 4
  %23 = getelementptr inbounds half, half addrspace(1)* %2, i64 %16
  %24 = load half, half addrspace(1)* %23, align 2
  %25 = getelementptr inbounds [128 x half], [128 x half] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2th", i64 0, i64 %16
  store half %24, half addrspace(3)* %25, align 2
  %26 = getelementptr inbounds [128 x float], [128 x float] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ts", i64 0, i64 %16
  store float 0x0000000000000000, float addrspace(3)* %26, align 4
  %27 = getelementptr inbounds [128 x half], [128 x half] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE3ths", i64 0, i64 %16
  store half 0xH0000, half addrspace(3)* %27, align 2
  %28 = add nuw nsw i32 %15, 32
  %29 = icmp ult i32 %15, 96
  br i1 %29, label %14, label %7, !llvm.loop !69

30:
  ret void

31:
  %32 = phi i32 [ %45, %31 ], [ %4, %7 ]
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds [128 x float], [128 x float] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE2ts", i64 0, i64 %33
  %35 = bitcast float addrspace(3)* %34 to i32 addrspace(3)*
  %36 = load i32, i32 addrspace(3)* %35, align 4
  %37 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %33
  store i32 %36, i32 addrspace(1)* %37, align 4
  %38 = getelementptr inbounds [128 x half], [128 x half] addrspace(3)* @"_ZZ41kernel_simdgroup_matrix_threadgroup_blockPU9MTLdeviceKfS0_PU9MTLdeviceKDhPU9MTLdevicejjE3ths", i64 0, i64 %33
  %39 = bitcast half addrspace(3)* %38 to i16 addrspace(3)*
  %40 = load i16, i16 addrspace(3)* %39, align 2
  %41 = zext i16 %40 to i32
  %42 = add nuw nsw i32 %32, 128
  %43 = zext i32 %42 to i64
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %43
  store i32 %41, i32 addrspace(1)* %44, align 4
  %45 = add nuw nsw i32 %32, 32
  %46 = icmp ult i32 %32, 96
  br i1 %46, label %31, label %30, !llvm.loop !71
}

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_load.v64f32.p3f32"([128 x float] addrspace(3)* readonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent readonly nounwind willreturn nofree mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_load.v64f16.p3f16"([128 x half] addrspace(3)* readonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent readonly nounwind willreturn nofree mustprogress

declare <64 x float> @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"(<64 x float>, <64 x float>, <64 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_init_diag.v64f16.f16"(half) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <64 x half> @"air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16"(<64 x half>, <64 x half>, <64 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare void @"air.simdgroup_matrix_8x8_store.v64f32.p3f32"(<64 x float>, [128 x float] addrspace(3)* writeonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent writeonly nounwind willreturn mustprogress

declare void @"air.simdgroup_matrix_8x8_store.v64f16.p3f16"(<64 x half>, [128 x half] addrspace(3)* writeonly nocapture, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr convergent writeonly nounwind willreturn mustprogress

!llvm.module.flags = !{!45, !46, !47, !48, !49, !50, !51, !52, !53}
!air.kernel = !{!61}
!air.compile_options = !{!62, !63, !64}
!llvm.ident = !{!65}
!air.version = !{!66}
!air.language_version = !{!67}
!air.source_file_name = !{!68}
!45 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!46 = !{i32 1, !"wchar_size", i32 4}
!47 = !{i32 7, !"frame-pointer", i32 2}
!48 = !{i32 7, !"air.max_device_buffers", i32 31}
!49 = !{i32 7, !"air.max_constant_buffers", i32 31}
!50 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!51 = !{i32 7, !"air.max_textures", i32 128}
!52 = !{i32 7, !"air.max_read_write_textures", i32 8}
!53 = !{i32 7, !"air.max_samplers", i32 16}
!54 = !{}
!55 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fa"}
!56 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fb"}
!57 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"ha"}
!58 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!59 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!60 = !{!55, !56, !57, !58, !59}
!61 = !{void (float addrspace(1)*, float addrspace(1)*, half addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_simdgroup_matrix_threadgroup_block", !54, !60}
!62 = !{!"air.compile.denorms_disable"}
!63 = !{!"air.compile.fast_math_enable"}
!64 = !{!"air.compile.framebuffer_fetch_enable"}
!65 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!66 = !{i32 2, i32 8, i32 0}
!67 = !{!"Metal", i32 3, i32 1, i32 0}
!68 = !{!"kernel_simdgroup_matrix_threadgroup_block.metal"}
!70 = !{!"llvm.loop.mustprogress"}
!69 = distinct !{!69, !70}
!72 = !{!"llvm.loop.mustprogress"}
!71 = distinct !{!71, !72}
