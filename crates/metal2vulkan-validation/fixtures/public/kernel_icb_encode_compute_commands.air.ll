; The typed-pointer spelling of the .ll beside this file, the command buffer's handle of the
; opaque type Metal's compiler gives it.
source_filename = "-"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._command_buffer_t = type opaque
%"struct.metal::command_buffer" = type { %struct._command_buffer_t addrspace(1)* }
%"struct.Commands" = type { %"struct.metal::command_buffer" }

define void @"kernel_icb_encode_compute_commands"(%"struct.Commands" addrspace(1)* align 8 dereferenceable(8) readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = getelementptr inbounds %"struct.Commands", %"struct.Commands" addrspace(1)* %0, i64 0, i32 0, i32 0
  %6 = load %struct._command_buffer_t addrspace(1)*, %struct._command_buffer_t addrspace(1)* addrspace(1)* %5, align 8
  %7 = bitcast i32 addrspace(1)* %1 to i8 addrspace(1)*
  tail call void (%struct._command_buffer_t addrspace(1)*, i32, i8 addrspace(1)*, i64, i32) @"air.set_kernel_buffer_compute_command.p1i8"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3, i8 addrspace(1)* %7, i64 -1, i32 0) nounwind willreturn
  tail call void (%struct._command_buffer_t addrspace(1)*, i32, i32, i32) @"air.set_threadgroup_memory_length_compute_command"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3, i32 16, i32 0) nounwind willreturn
  %8 = add i32 %3, 1
  %9 = insertelement <3 x i32> <i32 poison, i32 1, i32 1>, i32 %8, i64 0
  tail call void (%struct._command_buffer_t addrspace(1)*, i32, <3 x i32>, <3 x i32>) @"air.concurrent_dispatch_threadgroups_compute_command"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3, <3 x i32> %9, <3 x i32> <i32 32, i32 1, i32 1>) nounwind willreturn
  tail call void (%struct._command_buffer_t addrspace(1)*, i32) @"air.set_barrier_compute_command"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3) nounwind willreturn
  %10 = zext i32 %3 to i64
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %10
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = mul i32 %12, 3
  %14 = add i32 %13, 7
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %10
  store i32 %14, i32 addrspace(1)* %15, align 4
  ret void
}

declare void @"air.set_threadgroup_memory_length_compute_command"(%struct._command_buffer_t addrspace(1)* nocapture, i32, i32, i32) local_unnamed_addr nounwind willreturn mustprogress

declare void @"air.concurrent_dispatch_threadgroups_compute_command"(%struct._command_buffer_t addrspace(1)* nocapture, i32, <3 x i32>, <3 x i32>) local_unnamed_addr nounwind willreturn mustprogress

declare void @"air.set_barrier_compute_command"(%struct._command_buffer_t addrspace(1)* nocapture, i32) local_unnamed_addr nounwind willreturn mustprogress

declare void @"air.set_kernel_buffer_compute_command.p1i8"(%struct._command_buffer_t addrspace(1)* nocapture, i32, i8 addrspace(1)*, i64, i32) local_unnamed_addr nounwind willreturn mustprogress

!llvm.module.flags = !{!49, !50, !51, !52, !53, !54, !55, !56, !57}
!air.kernel = !{!66}
!air.compile_options = !{!67, !68, !69}
!llvm.ident = !{!70}
!air.version = !{!71}
!air.language_version = !{!72}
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
!59 = !{i32 0, !"air.command_buffer", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"command_buffer", !"air.arg_name", !"commands"}
!60 = !{i32 0, i32 8, i32 0, !"command_buffer", !"commands", !"air.indirect_argument", !59}
!61 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !60, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Commands", !"air.arg_name", !"encoder"}
!62 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"data"}
!63 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!64 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!65 = !{!61, !62, !63, !64}
!66 = !{void (%"struct.Commands" addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_icb_encode_compute_commands", !58, !65}
!67 = !{!"air.compile.denorms_disable"}
!68 = !{!"air.compile.fast_math_enable"}
!69 = !{!"air.compile.framebuffer_fetch_enable"}
!70 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!71 = !{i32 2, i32 8, i32 0}
!72 = !{!"Metal", i32 4, i32 0, i32 0}
