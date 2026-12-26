; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_aliased_pointer_merge_load.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"load_through_an_aliased_pointer_merge"(i8 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i8 addrspace(1)* readonly nocapture "air-buffer-no-alias" %1, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %2, i32 addrspace(2)* align 4 dereferenceable(4) readonly nocapture "air-buffer-no-alias" %3, i32 %4) local_unnamed_addr nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = getelementptr inbounds i8, i8 addrspace(1)* %0, i64 8
  %7 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 4
  %8 = load i32, i32 addrspace(2)* %3, align 4
  %9 = and i32 %4, 31
  %10 = shl nuw i32 1, %9
  %11 = and i32 %8, %10
  %12 = icmp eq i32 %11, 0
  %13 = select i1 %12, i8 addrspace(1)* %7, i8 addrspace(1)* %6
  %14 = bitcast i8 addrspace(1)* %13 to float addrspace(1)*
  %15 = zext i32 %4 to i64
  %16 = getelementptr inbounds float, float addrspace(1)* %14, i64 %15
  %17 = load float, float addrspace(1)* %16, align 4
  %18 = getelementptr inbounds float, float addrspace(1)* %2, i64 %15
  store float %17, float addrspace(1)* %18, align 4
  ret void
}

!llvm.module.flags = !{!46, !47, !48, !49, !50, !51, !52, !53, !54}
!air.kernel = !{!62}
!air.compile_options = !{!63, !64, !65}
!llvm.ident = !{!66}
!air.version = !{!67}
!air.language_version = !{!68}
!air.source_file_name = !{!69}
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
!56 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}
!57 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"b"}
!58 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!59 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"pick"}
!60 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!61 = !{!56, !57, !58, !59, !60}
!62 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32)* @"load_through_an_aliased_pointer_merge", !55, !61}
!63 = !{!"air.compile.denorms_disable"}
!64 = !{!"air.compile.fast_math_enable"}
!65 = !{!"air.compile.framebuffer_fetch_enable"}
!66 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!67 = !{i32 2, i32 8, i32 0}
!68 = !{!"Metal", i32 3, i32 0, i32 0}
!69 = !{!"kernel_aliased_pointer_merge_load.metal"}
