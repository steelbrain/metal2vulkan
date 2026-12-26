; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_icb_encode_plain_setters_air_2_5.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx13.0.0"

%"struct.metal::command_buffer" = type { i8 addrspace(1)* }
%"struct.Commands" = type { %"struct.metal::command_buffer" }

define void @"encode_plain_compute_commands"(%"struct.Commands" addrspace(1)* %"encoder", i8 addrspace(1)* %"data", i8 addrspace(2)* %"params", i32 addrspace(1)* %"out", i32 %"tid") {
  %1 = getelementptr inbounds %"struct.Commands", %"struct.Commands" addrspace(1)* %"encoder", i64 0, i32 0, i32 0
  %2 = load i8 addrspace(1)*, i8 addrspace(1)* addrspace(1)* %1, align 8
  call void (i8 addrspace(1)*, i32, i8 addrspace(1)*, i32) @"air.set_kernel_buffer_compute_command.p1i8"(i8 addrspace(1)* %2, i32 %"tid", i8 addrspace(1)* %"data", i32 0)
  call void (i8 addrspace(1)*, i32, i8 addrspace(2)*, i32) @"air.set_kernel_buffer_compute_command.p2i8"(i8 addrspace(1)* %2, i32 %"tid", i8 addrspace(2)* %"params", i32 1)
  %3 = mul i32 %"tid", 3
  %4 = add i32 %3, 7
  %5 = zext i32 %"tid" to i64
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %5
  store i32 %4, i32 addrspace(1)* %6, align 4
  ret void
}

define void @"encode_plain_render_commands"(%"struct.Commands" addrspace(1)* %"encoder", i8 addrspace(1)* %"vertices", i8 addrspace(2)* %"params", i32 addrspace(1)* %"out", i32 %"tid") {
  %1 = getelementptr inbounds %"struct.Commands", %"struct.Commands" addrspace(1)* %"encoder", i64 0, i32 0, i32 0
  %2 = load i8 addrspace(1)*, i8 addrspace(1)* addrspace(1)* %1, align 8
  call void (i8 addrspace(1)*, i32, i8 addrspace(1)*, i32) @"air.set_vertex_buffer_render_command.p1i8"(i8 addrspace(1)* %2, i32 %"tid", i8 addrspace(1)* %"vertices", i32 0)
  call void (i8 addrspace(1)*, i32, i8 addrspace(2)*, i32) @"air.set_vertex_buffer_render_command.p2i8"(i8 addrspace(1)* %2, i32 %"tid", i8 addrspace(2)* %"params", i32 1)
  %3 = mul i32 %"tid", 5
  %4 = add i32 %3, 2
  %5 = zext i32 %"tid" to i64
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %"out", i64 %5
  store i32 %4, i32 addrspace(1)* %6, align 4
  ret void
}

declare void @"air.set_kernel_buffer_compute_command.p1i8"(i8 addrspace(1)*, i32, i8 addrspace(1)*, i32)

declare void @"air.set_kernel_buffer_compute_command.p2i8"(i8 addrspace(1)*, i32, i8 addrspace(2)*, i32)

declare void @"air.set_vertex_buffer_render_command.p1i8"(i8 addrspace(1)*, i32, i8 addrspace(1)*, i32)

declare void @"air.set_vertex_buffer_render_command.p2i8"(i8 addrspace(1)*, i32, i8 addrspace(2)*, i32)

!air.kernel = !{!46, !49}
!air.version = !{!50}
!air.language_version = !{!51}
!37 = !{}
!38 = !{i32 0, !"air.command_buffer", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"command_buffer", !"air.arg_name", !"commands"}
!39 = !{i32 0, i32 8, i32 0, !"command_buffer", !"commands", !"air.indirect_argument", !38}
!40 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !39, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Commands", !"air.arg_name", !"encoder"}
!41 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"data"}
!42 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"params"}
!43 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!44 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!45 = !{!40, !41, !42, !43, !44}
!46 = !{void (%"struct.Commands" addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, i32 addrspace(1)*, i32)* @"encode_plain_compute_commands", !37, !45}
!47 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"vertices"}
!48 = !{!40, !47, !42, !43, !44}
!49 = !{void (%"struct.Commands" addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, i32 addrspace(1)*, i32)* @"encode_plain_render_commands", !37, !48}
!50 = !{i32 2, i32 5, i32 0}
!51 = !{!"Metal", i32 2, i32 4, i32 0}
