; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_zero_a_struct_prefix.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Box" = type { <2 x float>, float, float }

define void @"zero_a_struct_prefix"(i8 addrspace(2)* align 8 dereferenceable(16) readonly noundef "air-buffer-no-alias" %"src", float addrspace(1)* nocapture noundef "air-buffer-no-alias" %"out") {

"entry":
  %0 = alloca %"struct.Box", i32 1, align 8
  %1 = alloca %"struct.Box", i32 1, align 8
  call void (%"struct.Box"*, i8 addrspace(2)*, i64, i1) @"llvm.memcpy.p0.p2.i64"(%"struct.Box"* align 8 dereferenceable(16) nonnull noundef %0, i8 addrspace(2)* align 8 dereferenceable(16) noundef %"src", i64 16, i1 false)
  call void (%"struct.Box"*, i8 addrspace(2)*, i64, i1) @"llvm.memcpy.p0.p2.i64"(%"struct.Box"* align 8 dereferenceable(16) nonnull noundef %1, i8 addrspace(2)* align 8 dereferenceable(16) noundef %"src", i64 16, i1 false)
  call void (%"struct.Box"*, i8, i64, i1) @"llvm.memset.p0.i64"(%"struct.Box"* align 8 dereferenceable(4) nonnull noundef %0, i8 0, i64 4, i1 false)
  call void (%"struct.Box"*, i8, i64, i1) @"llvm.memset.p0.i64"(%"struct.Box"* align 8 dereferenceable(12) nonnull noundef %1, i8 0, i64 12, i1 false)
  %2 = getelementptr inbounds %"struct.Box", %"struct.Box"* %0, i64 0, i32 0
  %3 = load <2 x float>, <2 x float>* %2, align 8
  %4 = extractelement <2 x float> %3, i64 0
  %5 = extractelement <2 x float> %3, i64 1
  %6 = getelementptr inbounds %"struct.Box", %"struct.Box"* %0, i64 0, i32 1
  %7 = load float, float* %6, align 4
  %8 = getelementptr inbounds %"struct.Box", %"struct.Box"* %0, i64 0, i32 2
  %9 = load float, float* %8, align 4
  %10 = getelementptr inbounds %"struct.Box", %"struct.Box"* %1, i64 0, i32 0
  %11 = load <2 x float>, <2 x float>* %10, align 8
  %12 = extractelement <2 x float> %11, i64 0
  %13 = extractelement <2 x float> %11, i64 1
  %14 = getelementptr inbounds %"struct.Box", %"struct.Box"* %1, i64 0, i32 1
  %15 = load float, float* %14, align 4
  %16 = getelementptr inbounds %"struct.Box", %"struct.Box"* %1, i64 0, i32 2
  %17 = load float, float* %16, align 4
  %18 = getelementptr inbounds float, float addrspace(1)* %"out", i64 0
  store float %4, float addrspace(1)* %18, align 4
  %19 = getelementptr inbounds float, float addrspace(1)* %"out", i64 1
  store float %5, float addrspace(1)* %19, align 4
  %20 = getelementptr inbounds float, float addrspace(1)* %"out", i64 2
  store float %7, float addrspace(1)* %20, align 4
  %21 = getelementptr inbounds float, float addrspace(1)* %"out", i64 3
  store float %9, float addrspace(1)* %21, align 4
  %22 = getelementptr inbounds float, float addrspace(1)* %"out", i64 4
  store float %12, float addrspace(1)* %22, align 4
  %23 = getelementptr inbounds float, float addrspace(1)* %"out", i64 5
  store float %13, float addrspace(1)* %23, align 4
  %24 = getelementptr inbounds float, float addrspace(1)* %"out", i64 6
  store float %15, float addrspace(1)* %24, align 4
  %25 = getelementptr inbounds float, float addrspace(1)* %"out", i64 7
  store float %17, float addrspace(1)* %25, align 4
  %26 = getelementptr inbounds float, float addrspace(1)* %"out", i64 8
  call void (float addrspace(1)*, i8, i64, i1) @"llvm.memset.p1.i64"(float addrspace(1)* align 4 dereferenceable(16) noundef %26, i8 0, i64 16, i1 false)
  ret void
}

declare void @"llvm.memcpy.p0.p2.i64"(%"struct.Box"* noalias writeonly nocapture, i8 addrspace(2)* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

declare void @"llvm.memset.p0.i64"(%"struct.Box"* writeonly nocapture, i8, i64, i1 immarg) argmemonly writeonly nounwind willreturn nofree nosync nocallback

declare void @"llvm.memset.p1.i64"(float addrspace(1)* writeonly nocapture, i8, i64, i1 immarg) argmemonly writeonly nounwind willreturn nofree nosync nocallback

!air.kernel = !{!32}
!27 = !{}
!28 = !{i32 0, i32 8, i32 0, !"float2", !"v", i32 8, i32 4, i32 0, !"float", !"f1", i32 12, i32 4, i32 0, !"float", !"f2"}
!29 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !28, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Box", !"air.arg_name", !"src"}
!30 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!31 = !{!29, !30}
!32 = !{void (i8 addrspace(2)*, float addrspace(1)*)* @"zero_a_struct_prefix", !27, !31}
!air.version = !{!33}
!33 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!34}
!34 = !{!"Metal", i32 4, i32 0, i32 0}
