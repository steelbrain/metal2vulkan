; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_copy_a_float_run.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Blob" = type { i32, [3 x float] }

define void @"copy_a_float_run"(%"struct.Blob" addrspace(1)* nocapture noundef "air-buffer-no-alias" %"blobs") {

"entry":
  %0 = alloca [3 x float], i32 1, align 4
  %1 = getelementptr inbounds [3 x float], [3 x float]* %0, i64 0, i64 0
  %2 = getelementptr inbounds %"struct.Blob", %"struct.Blob" addrspace(1)* %"blobs", i64 0, i32 1, i64 0
  call void (float*, float addrspace(1)*, i64, i1) @"llvm.memcpy.p0.p1.i64"(float* align 4 dereferenceable(12) nonnull noundef %1, float addrspace(1)* align 4 dereferenceable(12) noundef %2, i64 12, i1 false)
  %3 = getelementptr inbounds %"struct.Blob", %"struct.Blob" addrspace(1)* %"blobs", i64 1, i32 1, i64 0
  call void (float addrspace(1)*, float*, i64, i1) @"llvm.memcpy.p1.p0.i64"(float addrspace(1)* align 4 dereferenceable(12) noundef %3, float* align 4 dereferenceable(12) nonnull noundef %1, i64 12, i1 false)
  ret void
}

declare void @"llvm.memcpy.p0.p1.i64"(float* noalias writeonly nocapture, float addrspace(1)* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

declare void @"llvm.memcpy.p1.p0.i64"(float addrspace(1)* noalias writeonly nocapture, float* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

!air.kernel = !{!18}
!15 = !{}
!16 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Blob", !"air.arg_name", !"blobs"}
!17 = !{!16}
!18 = !{void (%"struct.Blob" addrspace(1)*)* @"copy_a_float_run", !15, !17}
!air.version = !{!19}
!19 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!20}
!20 = !{!"Metal", i32 4, i32 0, i32 0}
