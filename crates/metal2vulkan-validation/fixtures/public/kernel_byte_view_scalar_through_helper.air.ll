; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_byte_view_scalar_through_helper.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.record_view" = type { i8 addrspace(1)* }

define void @"kernel_byte_view_scalar_through_helper"(i8 addrspace(1)* noundef "air-buffer-no-alias" %0, <4 x float> addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = alloca %"struct.record_view", i32 1, align 8
  %5 = bitcast %"struct.record_view"* %4 to i8*
  %6 = getelementptr inbounds %"struct.record_view", %"struct.record_view"* %4, i64 0, i32 0
  store i8 addrspace(1)* %0, i8 addrspace(1)** %6, align 8
  %7 = shl i32 %2, 4
  %8 = call reassoc nnan ninf nsz arcp contract afn fastcc <4 x float> (%"struct.record_view"*, i32) @"_ZL11read_recordRK11record_viewj"(%"struct.record_view"* align 8 dereferenceable(8) nonnull noundef %4, i32 noundef %7) nobuiltin "no-builtins"
  %9 = zext i32 %2 to i64
  %10 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %1, i64 %9
  store <4 x float> %8, <4 x float> addrspace(1)* %10, align 16
  ret void
}

define internal fastcc <4 x float> @"_ZL11read_recordRK11record_viewj"(%"struct.record_view"* align 8 dereferenceable(8) readonly nocapture nonnull noundef %0, i32 noundef %1) unnamed_addr readonly noinline nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = getelementptr inbounds %"struct.record_view", %"struct.record_view"* %0, i64 0, i32 0
  %4 = load i8 addrspace(1)*, i8 addrspace(1)** %3, align 8
  %5 = zext i32 %1 to i64
  %6 = getelementptr inbounds i8, i8 addrspace(1)* %4, i64 %5
  %7 = bitcast i8 addrspace(1)* %6 to float addrspace(1)*
  %8 = load float, float addrspace(1)* %7, align 4
  %9 = insertelement <4 x float> undef, float %8, i64 0
  %10 = getelementptr inbounds i8, i8 addrspace(1)* %6, i64 4
  %11 = bitcast i8 addrspace(1)* %10 to float addrspace(1)*
  %12 = load float, float addrspace(1)* %11, align 4
  %13 = insertelement <4 x float> %9, float %12, i64 1
  %14 = getelementptr inbounds i8, i8 addrspace(1)* %6, i64 8
  %15 = bitcast i8 addrspace(1)* %14 to float addrspace(1)*
  %16 = load float, float addrspace(1)* %15, align 4
  %17 = insertelement <4 x float> %13, float %16, i64 2
  %18 = getelementptr inbounds i8, i8 addrspace(1)* %6, i64 12
  %19 = bitcast i8 addrspace(1)* %18 to float addrspace(1)*
  %20 = load float, float addrspace(1)* %19, align 4
  %21 = insertelement <4 x float> %17, float %20, i64 3
  ret <4 x float> %21
}



!llvm.module.flags = !{!47, !48, !49, !50, !51, !52, !53, !54, !55}
!air.kernel = !{!61}
!air.compile_options = !{!62, !63, !64}
!llvm.ident = !{!65}
!air.version = !{!66}
!air.language_version = !{!67}
!air.source_file_name = !{!68}
!47 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!48 = !{i32 1, !"wchar_size", i32 4}
!49 = !{i32 7, !"frame-pointer", i32 2}
!50 = !{i32 7, !"air.max_device_buffers", i32 31}
!51 = !{i32 7, !"air.max_constant_buffers", i32 31}
!52 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!53 = !{i32 7, !"air.max_textures", i32 128}
!54 = !{i32 7, !"air.max_read_write_textures", i32 8}
!55 = !{i32 7, !"air.max_samplers", i32 16}
!56 = !{}
!57 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"src"}
!58 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!59 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!60 = !{!57, !58, !59}
!61 = !{void (i8 addrspace(1)*, <4 x float> addrspace(1)*, i32)* @"kernel_byte_view_scalar_through_helper", !56, !60}
!62 = !{!"air.compile.denorms_disable"}
!63 = !{!"air.compile.fast_math_enable"}
!64 = !{!"air.compile.framebuffer_fetch_enable"}
!65 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!66 = !{i32 2, i32 8, i32 0}
!67 = !{!"Metal", i32 4, i32 0, i32 0}
!68 = !{!"kernel_byte_view_scalar_through_helper.metal"}
