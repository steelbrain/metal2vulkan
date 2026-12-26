; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_device_address_contended_atomic.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.cache" = type { float addrspace(1)*, i32 addrspace(1)* }

define void @"kernel_device_address_contended_atomic"(float addrspace(1)* noundef "air-buffer-no-alias" %0, i32 addrspace(1)* noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = alloca %"struct.cache", i32 1, align 8
  %5 = bitcast %"struct.cache"* %4 to i8*
  %6 = getelementptr inbounds %"struct.cache", %"struct.cache"* %4, i64 0, i32 0
  store float addrspace(1)* %0, float addrspace(1)** %6, align 8
  %7 = getelementptr inbounds %"struct.cache", %"struct.cache"* %4, i64 0, i32 1
  store i32 addrspace(1)* %1, i32 addrspace(1)** %7, align 8
  %8 = and i32 %2, 3
  call fastcc void (%"struct.cache"*, i32) @"_ZL4bumpRK5cachej"(%"struct.cache"* align 8 dereferenceable(16) nonnull noundef %4, i32 noundef %8) nobuiltin "no-builtins"
  %9 = zext i32 %2 to i64
  %10 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %9
  store i32 %8, i32 addrspace(1)* %10, align 4
  ret void
}

define internal fastcc void @"_ZL4bumpRK5cachej"(%"struct.cache"* align 8 dereferenceable(16) readonly nocapture nonnull noundef %0, i32 noundef %1) unnamed_addr noinline nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = getelementptr inbounds %"struct.cache", %"struct.cache"* %0, i64 0, i32 0
  %4 = load float addrspace(1)*, float addrspace(1)** %3, align 8
  %5 = zext i32 %1 to i64
  %6 = getelementptr inbounds float, float addrspace(1)* %4, i64 %5
  %7 = bitcast float addrspace(1)* %6 to i8 addrspace(1)*
  %8 = tail call i32 (i8 addrspace(1)*, i32, i32, i32, i1) @"air.atomic.global.add.u.i32"(i8 addrspace(1)* nocapture %7, i32 1, i32 0, i32 2, i1 true) nounwind willreturn
  ret void
}

declare i32 @"air.atomic.global.add.u.i32"(i8 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress



!llvm.module.flags = !{!46, !47, !48, !49, !50, !51, !52, !53, !54}
!air.kernel = !{!60}
!air.compile_options = !{!61, !62, !63}
!llvm.ident = !{!64}
!air.version = !{!65}
!air.language_version = !{!66}
!air.source_file_name = !{!67}
!46 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!47 = !{i32 1, !"wchar_size", i32 4}
!48 = !{i32 7, !"frame-pointer", i32 2}
!49 = !{i32 7, !"air.max_device_buffers", i32 31}
!50 = !{i32 7, !"air.max_constant_buffers", i32 31}
!51 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!52 = !{i32 7, !"air.max_textures", i32 128}
!53 = !{i32 7, !"air.max_read_write_textures", i32 8}
!54 = !{i32 7, !"air.max_samplers", i32 16}
!55 = !{}
!56 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"slots"}
!57 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"seen"}
!58 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!59 = !{!56, !57, !58}
!60 = !{void (float addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_device_address_contended_atomic", !55, !59}
!61 = !{!"air.compile.denorms_disable"}
!62 = !{!"air.compile.fast_math_enable"}
!63 = !{!"air.compile.framebuffer_fetch_enable"}
!64 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!65 = !{i32 2, i32 8, i32 0}
!66 = !{!"Metal", i32 4, i32 0, i32 0}
!67 = !{!"/private/tmp/mkfix/kernel_device_address_contended_atomic.metal"}
