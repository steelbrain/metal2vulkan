; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_nullable_pointer_merge_gep.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"gep_through_a_nullable_pointer_merge"(float addrspace(1)* readonly "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 addrspace(2)* align 4 dereferenceable(4) readonly nocapture "air-buffer-no-alias" %2, i32 %3) local_unnamed_addr nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = load i32, i32 addrspace(2)* %2, align 4
  %6 = icmp eq i32 %5, 0
  %7 = and i32 %3, 3
  %8 = zext i32 %7 to i64
  %9 = getelementptr inbounds float, float addrspace(1)* %0, i64 %8
  %10 = select i1 %6, float addrspace(1)* null, float addrspace(1)* %9
  %11 = zext i32 %3 to i64
  %12 = getelementptr inbounds float, float addrspace(1)* %10, i64 %11
  %13 = load float, float addrspace(1)* %12, align 4
  %14 = icmp eq float addrspace(1)* %10, null
  %15 = select reassoc nnan ninf nsz arcp contract afn i1 %14, float 0xBFF0000000000000, float %13
  %16 = getelementptr inbounds float, float addrspace(1)* %1, i64 %11
  store float %15, float addrspace(1)* %16, align 4
  ret void
}

!llvm.module.flags = !{!44, !45, !46, !47, !48, !49, !50, !51, !52}
!air.kernel = !{!59}
!air.compile_options = !{!60, !61, !62}
!llvm.ident = !{!63}
!air.version = !{!64}
!air.language_version = !{!65}
!air.source_file_name = !{!66}
!44 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!45 = !{i32 1, !"wchar_size", i32 4}
!46 = !{i32 7, !"frame-pointer", i32 2}
!47 = !{i32 7, !"air.max_device_buffers", i32 31}
!48 = !{i32 7, !"air.max_constant_buffers", i32 31}
!49 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!50 = !{i32 7, !"air.max_textures", i32 128}
!51 = !{i32 7, !"air.max_read_write_textures", i32 8}
!52 = !{i32 7, !"air.max_samplers", i32 16}
!53 = !{}
!54 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"bias"}
!55 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!56 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"has_bias"}
!57 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!58 = !{!54, !55, !56, !57}
!59 = !{void (float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32)* @"gep_through_a_nullable_pointer_merge", !53, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!64 = !{i32 2, i32 8, i32 0}
!65 = !{!"Metal", i32 3, i32 0, i32 0}
!66 = !{!"kernel_nullable_pointer_merge_gep.metal"}
