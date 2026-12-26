; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_device_address_field_atomic.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.cache" = type { float addrspace(1)*, i8 addrspace(1)* }

define void @"kernel_device_address_field_atomic"(float addrspace(1)* noundef "air-buffer-no-alias" %0, i8 addrspace(1)* noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = alloca %"struct.cache", i32 1, align 8
  %6 = bitcast %"struct.cache"* %5 to i8*
  %7 = getelementptr inbounds %"struct.cache", %"struct.cache"* %5, i64 0, i32 0
  store float addrspace(1)* %0, float addrspace(1)** %7, align 8
  %8 = getelementptr inbounds %"struct.cache", %"struct.cache"* %5, i64 0, i32 1
  store i8 addrspace(1)* %1, i8 addrspace(1)** %8, align 8
  %9 = call fastcc i32 (%"struct.cache"*, i32) @"_ZL5claimRK5cachej"(%"struct.cache"* align 8 dereferenceable(16) nonnull noundef %5, i32 noundef %3) nobuiltin "no-builtins"
  %10 = zext i32 %3 to i64
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %10
  store i32 %9, i32 addrspace(1)* %11, align 4
  ret void
}

define internal fastcc i32 @"_ZL5claimRK5cachej"(%"struct.cache"* align 8 dereferenceable(16) readonly nocapture nonnull noundef %0, i32 noundef %1) unnamed_addr noinline nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = alloca i32, i32 1, align 4
  %4 = getelementptr inbounds %"struct.cache", %"struct.cache"* %0, i64 0, i32 0
  %5 = load float addrspace(1)*, float addrspace(1)** %4, align 8
  %6 = zext i32 %1 to i64
  %7 = getelementptr inbounds float, float addrspace(1)* %5, i64 %6
  %8 = add i32 %1, 100
  %9 = bitcast i32* %3 to i8*
  store i32 0, i32* %3, align 4
  %10 = bitcast float addrspace(1)* %7 to i8 addrspace(1)*
  %11 = call i32 (i8 addrspace(1)*, i32*, i32, i32, i32, i32, i1) @"air.atomic.global.cmpxchg.weak.i32"(i8 addrspace(1)* nocapture %10, i32* nocapture nonnull %3, i32 %8, i32 0, i32 0, i32 2, i1 true) nounwind willreturn
  %12 = load i32, i32* %3, align 4
  ret i32 %12
}

declare i32 @"air.atomic.global.cmpxchg.weak.i32"(i8 addrspace(1)* nocapture, i32* nocapture, i32, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress



!llvm.module.flags = !{!49, !50, !51, !52, !53, !54, !55, !56, !57}
!air.kernel = !{!64}
!air.compile_options = !{!65, !66, !67}
!llvm.ident = !{!68}
!air.version = !{!69}
!air.language_version = !{!70}
!air.source_file_name = !{!71}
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
!59 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"slots"}
!60 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"aux"}
!61 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!62 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!63 = !{!59, !60, !61, !62}
!64 = !{void (float addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_device_address_field_atomic", !58, !63}
!65 = !{!"air.compile.denorms_disable"}
!66 = !{!"air.compile.fast_math_enable"}
!67 = !{!"air.compile.framebuffer_fetch_enable"}
!68 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!69 = !{i32 2, i32 8, i32 0}
!70 = !{!"Metal", i32 4, i32 0, i32 0}
!71 = !{!"kernel_device_address_field_atomic.metal"}
