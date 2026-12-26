; metal2vulkan generated companion: the generated stages of a mesh render pipeline.
source_filename = "metal2vulkan-companion"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._mesh_t = type opaque
%struct.metal2vulkan_payload = type { [8 x i32] }

define void @metal2vulkan_observer_mesh(%struct._mesh_t addrspace(7)* %out, %struct.metal2vulkan_payload addrspace(6)* %payload, i32 %tid, <3 x i32> %group, <3 x i32> %groups) {
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %draw, label %done
  draw:
  %x = extractelement <3 x i32> %group, i32 0
  %xs = extractelement <3 x i32> %groups, i32 0
  %y = extractelement <3 x i32> %group, i32 1
  %ys = extractelement <3 x i32> %groups, i32 1
  %z = extractelement <3 x i32> %group, i32 2
  %zs = extractelement <3 x i32> %groups, i32 2
  %row.yz = mul i32 %ys, %z
  %row.y = add i32 %y, %row.yz
  %row.xy = mul i32 %xs, %row.y
  %row = add i32 %x, %row.xy
  %row.f = call float @air.convert.f.f32.u.i32(i32 %row)
  %row.c = fadd float %row.f, 5.000000e-01
  %row.s = fmul float %row.c, 0x3FD0000000000000
  %cy = fsub float 1.000000e+00, %row.s
  %y.lo = fsub float %cy, 0x3FB0000000000000
  %y.hi = fadd float %cy, 0x3FC8000000000000
  %word.0.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 0
  %word.0 = load i32, i32 addrspace(6)* %word.0.at, align 4
  %word.1.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 1
  %word.1 = load i32, i32 addrspace(6)* %word.1.at, align 4
  %word.2.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 2
  %word.2 = load i32, i32 addrspace(6)* %word.2.at, align 4
  %word.3.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 3
  %word.3 = load i32, i32 addrspace(6)* %word.3.at, align 4
  %word.4.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 4
  %word.4 = load i32, i32 addrspace(6)* %word.4.at, align 4
  %word.5.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 5
  %word.5 = load i32, i32 addrspace(6)* %word.5.at, align 4
  %word.6.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 6
  %word.6 = load i32, i32 addrspace(6)* %word.6.at, align 4
  %word.7.at = getelementptr inbounds %struct.metal2vulkan_payload, %struct.metal2vulkan_payload addrspace(6)* %payload, i64 0, i32 0, i64 7
  %word.7 = load i32, i32 addrspace(6)* %word.7.at, align 4
  %v.0.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFEE000000000000, i32 0
  %v.0 = insertelement <4 x float> %v.0.x, float %y.lo, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 0, <4 x float> %v.0)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 0, i8 0)
  %v.1.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFE6000000000000, i32 0
  %v.1 = insertelement <4 x float> %v.1.x, float %y.lo, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 1, <4 x float> %v.1)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 1, i8 1)
  %v.2.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFEE000000000000, i32 0
  %v.2 = insertelement <4 x float> %v.2.x, float %y.hi, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 2, <4 x float> %v.2)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 2, i8 2)
  %d.0.0 = insertelement <4 x i32> undef, i32 %xs, i32 0
  %d.0.1 = insertelement <4 x i32> %d.0.0, i32 %ys, i32 1
  %d.0.2 = insertelement <4 x i32> %d.0.1, i32 %zs, i32 2
  %d.0.3 = insertelement <4 x i32> %d.0.2, i32 %row, i32 3
  call void @air.set_primitive_data_mesh.v4i32(%struct._mesh_t addrspace(7)* %out, i32 0, i32 0, <4 x i32> %d.0.3)
  %v.3.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFE6000000000000, i32 0
  %v.3 = insertelement <4 x float> %v.3.x, float %y.lo, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 3, <4 x float> %v.3)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 3, i8 3)
  %v.4.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFDC000000000000, i32 0
  %v.4 = insertelement <4 x float> %v.4.x, float %y.lo, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 4, <4 x float> %v.4)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 4, i8 4)
  %v.5.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFE6000000000000, i32 0
  %v.5 = insertelement <4 x float> %v.5.x, float %y.hi, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 5, <4 x float> %v.5)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 5, i8 5)
  %d.1.0 = insertelement <4 x i32> undef, i32 %word.0, i32 0
  %d.1.1 = insertelement <4 x i32> %d.1.0, i32 %word.1, i32 1
  %d.1.2 = insertelement <4 x i32> %d.1.1, i32 %word.2, i32 2
  %d.1.3 = insertelement <4 x i32> %d.1.2, i32 %word.3, i32 3
  call void @air.set_primitive_data_mesh.v4i32(%struct._mesh_t addrspace(7)* %out, i32 0, i32 1, <4 x i32> %d.1.3)
  %v.6.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFDC000000000000, i32 0
  %v.6 = insertelement <4 x float> %v.6.x, float %y.lo, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 6, <4 x float> %v.6)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 6, i8 6)
  %v.7.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFC8000000000000, i32 0
  %v.7 = insertelement <4 x float> %v.7.x, float %y.lo, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 7, <4 x float> %v.7)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 7, i8 7)
  %v.8.x = insertelement <4 x float> <float poison, float poison, float 5.000000e-01, float 1.000000e+00>, float 0xBFDC000000000000, i32 0
  %v.8 = insertelement <4 x float> %v.8.x, float %y.hi, i32 1
  call void @air.set_position_mesh(%struct._mesh_t addrspace(7)* %out, i32 8, <4 x float> %v.8)
  call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* %out, i32 8, i8 8)
  %d.2.0 = insertelement <4 x i32> undef, i32 %word.4, i32 0
  %d.2.1 = insertelement <4 x i32> %d.2.0, i32 %word.5, i32 1
  %d.2.2 = insertelement <4 x i32> %d.2.1, i32 %word.6, i32 2
  %d.2.3 = insertelement <4 x i32> %d.2.2, i32 %word.7, i32 3
  call void @air.set_primitive_data_mesh.v4i32(%struct._mesh_t addrspace(7)* %out, i32 0, i32 2, <4 x i32> %d.2.3)
  call void @air.set_primitive_count_mesh(%struct._mesh_t addrspace(7)* %out, i32 3)
  br label %done
  done:
  ret void
}

define <4 x i32> @metal2vulkan_observer_fragment(<4 x i32> %observed) {
  %lane.0 = extractelement <4 x i32> %observed, i32 0
  %color.0 = insertelement <4 x i32> <i32 poison, i32 poison, i32 poison, i32 poison>, i32 %lane.0, i32 0
  %lane.1 = extractelement <4 x i32> %observed, i32 1
  %color.1 = insertelement <4 x i32> %color.0, i32 %lane.1, i32 1
  %lane.2 = extractelement <4 x i32> %observed, i32 2
  %color.2 = insertelement <4 x i32> %color.1, i32 %lane.2, i32 2
  %lane.3 = extractelement <4 x i32> %observed, i32 3
  %color.3 = insertelement <4 x i32> %color.2, i32 %lane.3, i32 3
  ret <4 x i32> %color.3
}

declare float @air.convert.f.f32.u.i32(i32)

declare void @air.set_position_mesh(%struct._mesh_t addrspace(7)*, i32, <4 x float>)

declare void @air.set_index_mesh(%struct._mesh_t addrspace(7)*, i32, i8)

declare void @air.set_primitive_data_mesh.v4i32(%struct._mesh_t addrspace(7)*, i32, i32, <4 x i32>)

declare void @air.set_primitive_count_mesh(%struct._mesh_t addrspace(7)*, i32)

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!air.mesh = !{!19}
!air.fragment = !{!24}
!air.compile_options = !{!25, !26, !27}
!air.version = !{!28}
!air.language_version = !{!29}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!7 = !{!"air.mesh_primitive_data", i32 0, !"generated(8observedDv4_j)", !"air.arg_type_name", !"uint4", !"air.arg_name", !"observed"}
!8 = !{!6}
!9 = !{!7}
!10 = !{!"air.mesh_type_info", !8, !9, i32 9, i32 3, !"air.triangle"}
!11 = !{i32 0, i32 4, i32 8, !"uint", !"words"}
!12 = !{i32 0, !"air.mesh", !10, !"air.arg_type_name", !"mesh<metal2vulkan_vertex, metal2vulkan_primitive, 9, 3, triangle>", !"air.arg_name", !"out"}
!13 = !{i32 1, !"air.payload", !"air.struct_type_info", !11, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"metal2vulkan_payload", !"air.arg_name", !"payload"}
!14 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!15 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"group"}
!16 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"groups"}
!17 = !{}
!18 = !{!12, !13, !14, !15, !16}
!19 = !{void (%struct._mesh_t addrspace(7)*, %struct.metal2vulkan_payload addrspace(6)*, i32, <3 x i32>, <3 x i32>)* @metal2vulkan_observer_mesh, !17, !18}
!20 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!21 = !{i32 0, !"air.fragment_input", !"generated(8observedDv4_j)", !"air.flat", !"air.arg_type_name", !"uint4", !"air.arg_name", !"observed"}
!22 = !{!20}
!23 = !{!21}
!24 = !{<4 x i32> (<4 x i32>)* @metal2vulkan_observer_fragment, !22, !23}
!25 = !{!"air.compile.denorms_disable"}
!26 = !{!"air.compile.fast_math_enable"}
!27 = !{!"air.compile.framebuffer_fetch_enable"}
!28 = !{i32 2, i32 8, i32 0}
!29 = !{!"Metal", i32 4, i32 0, i32 0}
