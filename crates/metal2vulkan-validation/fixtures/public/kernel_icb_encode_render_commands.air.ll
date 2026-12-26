; The typed-pointer spelling of the .ll beside this file, the command buffer's handle of the
; opaque type Metal's compiler gives it.
source_filename = "-"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._command_buffer_t = type opaque
%"struct.metal::command_buffer" = type { %struct._command_buffer_t addrspace(1)* }
%"struct.Commands" = type { %"struct.metal::command_buffer" }

define void @"kernel_icb_encode_render_commands"(%"struct.Commands" addrspace(1)* align 8 dereferenceable(8) readonly nocapture noundef "air-buffer-no-alias" %0, i8 addrspace(1)* noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = getelementptr inbounds %"struct.Commands", %"struct.Commands" addrspace(1)* %0, i64 0, i32 0, i32 0
  %6 = load %struct._command_buffer_t addrspace(1)*, %struct._command_buffer_t addrspace(1)* addrspace(1)* %5, align 8
  %7 = bitcast i8 addrspace(1)* %1 to i8 addrspace(1)*
  tail call void (%struct._command_buffer_t addrspace(1)*, i32, i8 addrspace(1)*, i64, i32) @"air.set_vertex_buffer_render_command.p1i8"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3, i8 addrspace(1)* %7, i64 -1, i32 0) nounwind willreturn
  tail call void (%struct._command_buffer_t addrspace(1)*, i32, i8 addrspace(1)*, i32) @"air.set_fragment_buffer_render_command.p1i8"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3, i8 addrspace(1)* %7, i32 1) nounwind willreturn
  %8 = mul i32 %3, 3
  tail call void (%struct._command_buffer_t addrspace(1)*, i32, i32, i32, i32, i32, i32) @"air.draw_primitives_render_command"(%struct._command_buffer_t addrspace(1)* nocapture %6, i32 %3, i32 3, i32 %8, i32 3, i32 1, i32 0) nounwind willreturn
  %9 = mul i32 %3, 5
  %10 = add i32 %9, 2
  %11 = zext i32 %3 to i64
  %12 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %11
  store i32 %10, i32 addrspace(1)* %12, align 4
  ret void
}

declare void @"air.draw_primitives_render_command"(%struct._command_buffer_t addrspace(1)* nocapture, i32, i32, i32, i32, i32, i32) local_unnamed_addr nounwind willreturn mustprogress

declare void @"air.set_vertex_buffer_render_command.p1i8"(%struct._command_buffer_t addrspace(1)* nocapture, i32, i8 addrspace(1)*, i64, i32) local_unnamed_addr nounwind willreturn mustprogress

declare void @"air.set_fragment_buffer_render_command.p1i8"(%struct._command_buffer_t addrspace(1)* nocapture, i32, i8 addrspace(1)*, i32) local_unnamed_addr nounwind willreturn mustprogress

!llvm.module.flags = !{!50, !51, !52, !53, !54, !55, !56, !57, !58}
!air.kernel = !{!67}
!air.compile_options = !{!68, !69, !70}
!llvm.ident = !{!71}
!air.version = !{!72}
!air.language_version = !{!73}
!50 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!51 = !{i32 1, !"wchar_size", i32 4}
!52 = !{i32 7, !"frame-pointer", i32 2}
!53 = !{i32 7, !"air.max_device_buffers", i32 31}
!54 = !{i32 7, !"air.max_constant_buffers", i32 31}
!55 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!56 = !{i32 7, !"air.max_textures", i32 128}
!57 = !{i32 7, !"air.max_read_write_textures", i32 8}
!58 = !{i32 7, !"air.max_samplers", i32 16}
!59 = !{}
!60 = !{i32 0, !"air.command_buffer", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"command_buffer", !"air.arg_name", !"commands"}
!61 = !{i32 0, i32 8, i32 0, !"command_buffer", !"commands", !"air.indirect_argument", !60}
!62 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !61, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Commands", !"air.arg_name", !"encoder"}
!63 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"vertices"}
!64 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!65 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!66 = !{!62, !63, !64, !65}
!67 = !{void (%"struct.Commands" addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_icb_encode_render_commands", !59, !66}
!68 = !{!"air.compile.denorms_disable"}
!69 = !{!"air.compile.fast_math_enable"}
!70 = !{!"air.compile.framebuffer_fetch_enable"}
!71 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!72 = !{i32 2, i32 8, i32 0}
!73 = !{!"Metal", i32 4, i32 0, i32 0}
