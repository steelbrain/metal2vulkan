; metal2vulkan generated companion: the generated stages of a mesh render pipeline.
source_filename = "metal2vulkan-companion"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._mesh_grid_properties_t = type opaque
%struct.metal2vulkan_payload = type { [8 x i32] }

define void @metal2vulkan_payload_object(%struct.metal2vulkan_payload addrspace(6)* %payload, %struct._mesh_grid_properties_t addrspace(3)* %grid, i32 %tid) {
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %launch, label %done
  launch:
  %word.0.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 0
  store i32 11, i32 addrspace(6)* %word.0.at, align 4
  %word.1.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 1
  store i32 12, i32 addrspace(6)* %word.1.at, align 4
  %word.2.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 2
  store i32 13, i32 addrspace(6)* %word.2.at, align 4
  %word.3.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 3
  store i32 14, i32 addrspace(6)* %word.3.at, align 4
  %word.4.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 4
  store i32 1, i32 addrspace(6)* %word.4.at, align 4
  %word.5.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 5
  store i32 0, i32 addrspace(6)* %word.5.at, align 4
  %word.6.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 6
  store i32 0, i32 addrspace(6)* %word.6.at, align 4
  %word.7.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 7
  store i32 0, i32 addrspace(6)* %word.7.at, align 4
  call void @air.set_threadgroups_per_grid_mesh_properties(%struct._mesh_grid_properties_t addrspace(3)* %grid, <3 x i32> <i32 2, i32 1, i32 1>)
  br label %done
  done:
  ret void
}

declare void @air.set_threadgroups_per_grid_mesh_properties(%struct._mesh_grid_properties_t addrspace(3)*, <3 x i32>)

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!air.object = !{!12}
!air.compile_options = !{!13, !14, !15}
!air.version = !{!16}
!air.language_version = !{!17}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{i32 0, i32 4, i32 8, !"uint", !"words"}
!7 = !{i32 0, !"air.payload", !"air.struct_type_info", !6, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"metal2vulkan_payload", !"air.arg_name", !"payload"}
!8 = !{i32 1, !"air.mesh_grid_properties", !"air.arg_type_name", !"mesh_grid_properties", !"air.arg_name", !"grid"}
!9 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!10 = !{}
!11 = !{!7, !8, !9}
!12 = !{void (%struct.metal2vulkan_payload addrspace(6)*, %struct._mesh_grid_properties_t addrspace(3)*, i32)* @metal2vulkan_payload_object, !10, !11}
!13 = !{!"air.compile.denorms_disable"}
!14 = !{!"air.compile.fast_math_enable"}
!15 = !{!"air.compile.framebuffer_fetch_enable"}
!16 = !{i32 2, i32 8, i32 0}
!17 = !{!"Metal", i32 4, i32 0, i32 0}
