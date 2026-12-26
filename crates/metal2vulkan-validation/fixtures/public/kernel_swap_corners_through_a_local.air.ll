; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_swap_corners_through_a_local.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Corner" = type { <2 x float>, float }

define void @"swap_corners_through_a_local"(%"struct.Corner" addrspace(1)* nocapture noundef "air-buffer-no-alias" %"items") {

"entry":
  %0 = alloca %"struct.Corner", i32 1, align 8
  %1 = getelementptr inbounds %"struct.Corner", %"struct.Corner" addrspace(1)* %"items", i64 0
  %2 = getelementptr inbounds %"struct.Corner", %"struct.Corner" addrspace(1)* %"items", i64 1
  call void (%"struct.Corner"*, %"struct.Corner" addrspace(1)*, i64, i1) @"llvm.memcpy.p0.p1.i64"(%"struct.Corner"* align 8 dereferenceable(16) nonnull noundef %0, %"struct.Corner" addrspace(1)* align 8 dereferenceable(16) noundef %1, i64 16, i1 false)
  call void (%"struct.Corner" addrspace(1)*, %"struct.Corner" addrspace(1)*, i64, i1) @"llvm.memcpy.p1.p1.i64"(%"struct.Corner" addrspace(1)* align 8 dereferenceable(16) noundef %1, %"struct.Corner" addrspace(1)* align 8 dereferenceable(16) noundef %2, i64 16, i1 false)
  call void (%"struct.Corner" addrspace(1)*, %"struct.Corner"*, i64, i1) @"llvm.memcpy.p1.p0.i64"(%"struct.Corner" addrspace(1)* align 8 dereferenceable(16) noundef %2, %"struct.Corner"* align 8 dereferenceable(16) nonnull noundef %0, i64 16, i1 false)
  ret void
}

declare void @"llvm.memcpy.p0.p1.i64"(%"struct.Corner"* noalias writeonly nocapture, %"struct.Corner" addrspace(1)* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

declare void @"llvm.memcpy.p1.p1.i64"(%"struct.Corner" addrspace(1)* noalias writeonly nocapture, %"struct.Corner" addrspace(1)* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

declare void @"llvm.memcpy.p1.p0.i64"(%"struct.Corner" addrspace(1)* noalias writeonly nocapture, %"struct.Corner"* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

!air.kernel = !{!25}
!21 = !{}
!22 = !{i32 0, i32 8, i32 0, !"float2", !"v", i32 8, i32 4, i32 0, !"float", !"f"}
!23 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !22, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Corner", !"air.arg_name", !"items"}
!24 = !{!23}
!25 = !{void (%"struct.Corner" addrspace(1)*)* @"swap_corners_through_a_local", !21, !24}
!air.version = !{!26}
!26 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!27}
!27 = !{!"Metal", i32 4, i32 0, i32 0}
