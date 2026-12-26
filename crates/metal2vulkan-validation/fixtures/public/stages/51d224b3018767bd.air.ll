; metal2vulkan generated companion: the generated stages of a mesh render pipeline.
source_filename = "metal2vulkan-companion"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._mesh_grid_properties_t = type opaque
%struct.metal2vulkan_payload = type { [16 x i32] }

define void @metal2vulkan_payload_object(%struct.metal2vulkan_payload addrspace(6)* %payload, %struct._mesh_grid_properties_t addrspace(3)* %grid, i32 %tid) {
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %launch, label %done
  launch:
  %word.0.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 0
  store i32 -1082130432, i32 addrspace(6)* %word.0.at, align 4
  %word.1.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 1
  store i32 -1082130432, i32 addrspace(6)* %word.1.at, align 4
  %word.2.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 2
  store i32 1056964608, i32 addrspace(6)* %word.2.at, align 4
  %word.3.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 3
  store i32 1065353216, i32 addrspace(6)* %word.3.at, align 4
  %word.4.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 4
  store i32 1077936128, i32 addrspace(6)* %word.4.at, align 4
  %word.5.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 5
  store i32 -1082130432, i32 addrspace(6)* %word.5.at, align 4
  %word.6.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 6
  store i32 1056964608, i32 addrspace(6)* %word.6.at, align 4
  %word.7.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 7
  store i32 1065353216, i32 addrspace(6)* %word.7.at, align 4
  %word.8.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 8
  store i32 -1082130432, i32 addrspace(6)* %word.8.at, align 4
  %word.9.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 9
  store i32 1077936128, i32 addrspace(6)* %word.9.at, align 4
  %word.10.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 10
  store i32 1056964608, i32 addrspace(6)* %word.10.at, align 4
  %word.11.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 11
  store i32 1065353216, i32 addrspace(6)* %word.11.at, align 4
  %word.12.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 12
  store i32 -1082130432, i32 addrspace(6)* %word.12.at, align 4
  %word.13.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 13
  store i32 -1082130432, i32 addrspace(6)* %word.13.at, align 4
  %word.14.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 14
  store i32 1056964608, i32 addrspace(6)* %word.14.at, align 4
  %word.15.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 15
  store i32 1065353216, i32 addrspace(6)* %word.15.at, align 4
  call void @air.set_threadgroups_per_grid_mesh_properties(%struct._mesh_grid_properties_t addrspace(3)* %grid, <3 x i32> <i32 1, i32 1, i32 1>)
  br label %done
  done:
  ret void
}

define <4 x float> @metal2vulkan_observer_fragment(<2 x float> %observed) {
  %lane.0 = extractelement <2 x float> %observed, i32 0
  %color.0 = insertelement <4 x float> <float poison, float poison, float 0.000000e0, float 1.000000e0>, float %lane.0, i32 0
  %lane.1 = extractelement <2 x float> %observed, i32 1
  %color.1 = insertelement <4 x float> %color.0, float %lane.1, i32 1
  ret <4 x float> %color.1
}

declare void @air.set_threadgroups_per_grid_mesh_properties(%struct._mesh_grid_properties_t addrspace(3)*, <3 x i32>)

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!air.object = !{!12}
!air.fragment = !{!17}
!air.compile_options = !{!18, !19, !20}
!air.version = !{!21}
!air.language_version = !{!22}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{i32 0, i32 4, i32 16, !"uint", !"words"}
!7 = !{i32 0, !"air.payload", !"air.struct_type_info", !6, !"air.arg_type_size", i32 64, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"metal2vulkan_payload", !"air.arg_name", !"payload"}
!8 = !{i32 1, !"air.mesh_grid_properties", !"air.arg_type_name", !"mesh_grid_properties", !"air.arg_name", !"grid"}
!9 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!10 = !{}
!11 = !{!7, !8, !9}
!12 = !{void (%struct.metal2vulkan_payload addrspace(6)*, %struct._mesh_grid_properties_t addrspace(3)*, i32)* @metal2vulkan_payload_object, !10, !11}
!13 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!14 = !{i32 0, !"air.fragment_input", !"generated(2pcDv2_f)", !"air.flat", !"air.arg_type_name", !"float2", !"air.arg_name", !"observed"}
!15 = !{!13}
!16 = !{!14}
!17 = !{<4 x float> (<2 x float>)* @metal2vulkan_observer_fragment, !15, !16}
!18 = !{!"air.compile.denorms_disable"}
!19 = !{!"air.compile.fast_math_enable"}
!20 = !{!"air.compile.framebuffer_fetch_enable"}
!21 = !{i32 2, i32 8, i32 0}
!22 = !{!"Metal", i32 4, i32 0, i32 0}
