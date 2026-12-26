; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "g.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_selected_load_across_two_buffers"(i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %1, i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %2, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %3, i32 %4) local_unnamed_addr nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = zext i32 %4 to i64
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %6
  %8 = load i32, i32 addrspace(1)* %7, align 4
  %9 = icmp ne i32 %8, 0
  %10 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %6
  %11 = select i1 %9, i32 addrspace(1)* %10, i32 addrspace(1)* %1
  %12 = getelementptr inbounds i32, i32 addrspace(1)* %10, i64 1
  %13 = select i1 %9, i32 addrspace(1)* %12, i32 addrspace(1)* %1
  %14 = load i32, i32 addrspace(1)* %11, align 4
  %15 = load i32, i32 addrspace(1)* %13, align 4
  %16 = mul i32 %15, 3
  %17 = add i32 %16, %14
  %18 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %6
  store i32 %17, i32 addrspace(1)* %18, align 4
  ret void
}

!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50, !51}
!air.kernel = !{!59}
!air.compile_options = !{!60, !61, !62}
!llvm.ident = !{!63}
!air.version = !{!64}
!air.language_version = !{!65}
!air.source_file_name = !{!66}
!43 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!44 = !{i32 1, !"wchar_size", i32 4}
!45 = !{i32 7, !"frame-pointer", i32 2}
!46 = !{i32 7, !"air.max_device_buffers", i32 31}
!47 = !{i32 7, !"air.max_constant_buffers", i32 31}
!48 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!49 = !{i32 7, !"air.max_textures", i32 128}
!50 = !{i32 7, !"air.max_read_write_textures", i32 8}
!51 = !{i32 7, !"air.max_samplers", i32 16}
!52 = !{}
!53 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!54 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!55 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"pick"}
!56 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!57 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!58 = !{!53, !54, !55, !56, !57}
!59 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_selected_load_across_two_buffers", !52, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!64 = !{i32 2, i32 8, i32 0}
!65 = !{!"Metal", i32 3, i32 0, i32 0}
!66 = !{!"/private/tmp/fx3/g.metal"}
