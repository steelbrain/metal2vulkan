; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_merge_buffers_of_two_element_widths.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"merge_buffers_of_two_element_widths"(i8 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %2, i32 addrspace(2)* align 4 dereferenceable(4) readonly nocapture "air-buffer-no-alias" %3, i32 %4) local_unnamed_addr nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = and i32 %4, 1
  %7 = load i32, i32 addrspace(2)* %3, align 4
  %8 = icmp eq i32 %6, %7
  %9 = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
  %10 = select i1 %8, i32 addrspace(1)* %9, i32 addrspace(1)* %1
  %11 = zext i32 %4 to i64
  %12 = getelementptr inbounds i32, i32 addrspace(1)* %10, i64 %11
  %13 = load i32, i32 addrspace(1)* %12, align 4
  %14 = shl i32 %4, 1
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %15
  store i32 %13, i32 addrspace(1)* %16, align 4
  %17 = xor i32 %4, 7
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds i32, i32 addrspace(1)* %10, i64 %18
  %20 = load i32, i32 addrspace(1)* %19, align 4
  %21 = or i32 %14, 1
  %22 = zext i32 %21 to i64
  %23 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %22
  store i32 %20, i32 addrspace(1)* %23, align 4
  ret void
}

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
!55 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"bytes"}
!56 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"words"}
!57 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!58 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"pick"}
!59 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!60 = !{!55, !56, !57, !58, !59}
!61 = !{void (i8 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(2)*, i32)* @"merge_buffers_of_two_element_widths", !54, !60}
!62 = !{!"air.compile.denorms_disable"}
!63 = !{!"air.compile.fast_math_enable"}
!64 = !{!"air.compile.framebuffer_fetch_enable"}
!65 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!66 = !{i32 2, i32 8, i32 0}
!67 = !{!"Metal", i32 3, i32 0, i32 0}
!68 = !{!"kernel_merge_buffers_of_two_element_widths.metal"}
