; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_byte_and_halfword_views.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_byte_and_halfword_views"(i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = bitcast i32 addrspace(1)* %0 to i8 addrspace(1)*
  %5 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  %6 = bitcast i32 addrspace(1)* %5 to i16 addrspace(1)*
  %7 = zext i32 %2 to i64
  %8 = getelementptr inbounds i8, i8 addrspace(1)* %4, i64 %7
  %9 = load i8, i8 addrspace(1)* %8, align 1
  %10 = zext i8 %9 to i32
  %11 = getelementptr inbounds i16, i16 addrspace(1)* %6, i64 %7
  %12 = load i16, i16 addrspace(1)* %11, align 2
  %13 = zext i16 %12 to i32
  %14 = shl nuw i32 %13, 16
  %15 = or i32 %14, %10
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %7
  store i32 %15, i32 addrspace(1)* %16, align 4
  ret void
}

!llvm.module.flags = !{!39, !40, !41, !42, !43, !44, !45, !46, !47}
!air.kernel = !{!53}
!air.compile_options = !{!54, !55, !56}
!llvm.ident = !{!57}
!air.version = !{!58}
!air.language_version = !{!59}
!air.source_file_name = !{!60}
!39 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!40 = !{i32 1, !"wchar_size", i32 4}
!41 = !{i32 7, !"frame-pointer", i32 2}
!42 = !{i32 7, !"air.max_device_buffers", i32 31}
!43 = !{i32 7, !"air.max_constant_buffers", i32 31}
!44 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!45 = !{i32 7, !"air.max_textures", i32 128}
!46 = !{i32 7, !"air.max_read_write_textures", i32 8}
!47 = !{i32 7, !"air.max_samplers", i32 16}
!48 = !{}
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"o"}
!51 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!52 = !{!49, !50, !51}
!53 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_byte_and_halfword_views", !48, !52}
!54 = !{!"air.compile.denorms_disable"}
!55 = !{!"air.compile.fast_math_enable"}
!56 = !{!"air.compile.framebuffer_fetch_enable"}
!57 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!58 = !{i32 2, i32 8, i32 0}
!59 = !{!"Metal", i32 4, i32 0, i32 0}
!60 = !{!"kernel_byte_and_halfword_views.metal"}
