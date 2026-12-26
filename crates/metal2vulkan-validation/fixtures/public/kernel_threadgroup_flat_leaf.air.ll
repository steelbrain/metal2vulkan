; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "k.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Bucket" = type { i32, i32, i32, i32 }

define void @"kernel_threadgroup_flat_leaf"(%"struct.Bucket" addrspace(3)* nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %2, i32 %3) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = zext i32 %3 to i64
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %5
  %7 = load i32, i32 addrspace(1)* %6, align 4
  %8 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %5, i32 0
  store i32 %7, i32 addrspace(3)* %8, align 4
  %9 = add i32 %7, 1
  %10 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %5, i32 1
  store i32 %9, i32 addrspace(3)* %10, align 4
  %11 = add i32 %7, 2
  %12 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %5, i32 2
  store i32 %11, i32 addrspace(3)* %12, align 4
  %13 = add i32 %7, 3
  %14 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %5, i32 3
  store i32 %13, i32 addrspace(3)* %14, align 4
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  %15 = add i32 %3, 1
  %16 = and i32 %15, 7
  %17 = zext i32 %16 to i64
  %18 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %17
  %19 = add i32 %3, 8
  %20 = zext i32 %19 to i64
  %21 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %20
  %22 = bitcast %"struct.Bucket" addrspace(3)* %21 to i8 addrspace(3)*
  %23 = bitcast %"struct.Bucket" addrspace(3)* %18 to i8 addrspace(3)*
  tail call void (i8 addrspace(3)*, i8 addrspace(3)*, i64, i1) @"llvm.memcpy.p3.p3.i64"(i8 addrspace(3)* align 4 dereferenceable(16) noundef %22, i8 addrspace(3)* align 4 dereferenceable(16) noundef %23, i64 16, i1 false)
  %24 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %21, i64 0, i32 0
  %25 = load i32, i32 addrspace(3)* %24, align 4
  %26 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %20, i32 1
  %27 = load i32, i32 addrspace(3)* %26, align 4
  %28 = shl i32 %27, 1
  %29 = add i32 %28, %25
  %30 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %20, i32 2
  %31 = load i32, i32 addrspace(3)* %30, align 4
  %32 = shl i32 %31, 2
  %33 = add i32 %29, %32
  %34 = getelementptr inbounds %"struct.Bucket", %"struct.Bucket" addrspace(3)* %0, i64 %20, i32 3
  %35 = load i32, i32 addrspace(3)* %34, align 4
  %36 = shl i32 %35, 3
  %37 = add i32 %33, %36
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %5
  store i32 %37, i32 addrspace(1)* %38, align 4
  ret void
}

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare void @"llvm.memcpy.p3.p3.i64"(i8 addrspace(3)* noalias writeonly nocapture, i8 addrspace(3)* noalias readonly nocapture, i64, i1 immarg) argmemonly nounwind willreturn nofree nosync nocallback

!llvm.module.flags = !{!49, !50, !51, !52, !53, !54, !55, !56, !57}
!air.kernel = !{!65}
!air.compile_options = !{!66, !67, !68}
!llvm.ident = !{!69}
!air.version = !{!70}
!air.language_version = !{!71}
!air.source_file_name = !{!72}
!49 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!50 = !{i32 1, !"wchar_size", i32 4}
!51 = !{i32 7, !"frame-pointer", i32 2}
!52 = !{i32 7, !"air.max_device_buffers", i32 31}
!53 = !{i32 7, !"air.max_constant_buffers", i32 31}
!54 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!55 = !{i32 7, !"air.max_textures", i32 128}
!56 = !{i32 7, !"air.max_read_write_textures", i32 8}
!57 = !{i32 7, !"air.max_samplers", i32 16}
!58 = !{}
!59 = !{i32 0, i32 4, i32 0, !"uint", !"a", i32 4, i32 4, i32 0, !"uint", !"b", i32 8, i32 4, i32 0, !"uint", !"c", i32 12, i32 4, i32 0, !"uint", !"d"}
!60 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.struct_type_info", !59, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Bucket", !"air.arg_name", !"tile"}
!61 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!62 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!63 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!64 = !{!60, !61, !62, !63}
!65 = !{void (%"struct.Bucket" addrspace(3)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_threadgroup_flat_leaf", !58, !64}
!66 = !{!"air.compile.denorms_disable"}
!67 = !{!"air.compile.fast_math_enable"}
!68 = !{!"air.compile.framebuffer_fetch_enable"}
!69 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!70 = !{i32 2, i32 8, i32 0}
!71 = !{!"Metal", i32 3, i32 0, i32 0}
!72 = !{!"/private/tmp/fx2/k.metal"}
