; The typed-pointer spelling of the .ll beside this file: the same instructions, with the casts
; between two types of one address that opaque pointers leave out.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._instance_acceleration_structure_t = type opaque
%struct._intersection_function_table_t = type opaque

define void @instance_as_world_space(%struct._instance_acceleration_structure_t addrspace(1)* %acceleration_structure, %struct._intersection_function_table_t addrspace(1)* %intersection_table, i32 addrspace(1)* %output) {
  %hit = call { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.world_space_data(<3 x float> <float 0.0, float 0.0, float 1.0>, <3 x float> <float 0.0, float 0.0, float -1.0>, float 0.0, float 10.0, %struct._instance_acceleration_structure_t addrspace(1)* %acceleration_structure, i32 255, %struct._intersection_function_table_t addrspace(1)* %intersection_table, i8* null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %type = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 0
  %distance = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 1
  store i32 %type, i32 addrspace(1)* %output, align 4
  %distance_slot = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 1
  %distance_slot.float = bitcast i32 addrspace(1)* %distance_slot to float addrspace(1)*
  store float %distance, float addrspace(1)* %distance_slot.float, align 4
  %world_to_object_0 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 7
  %world_to_object_1 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 8
  %world_to_object_2 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 9
  %world_to_object_3 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 10
  %object_to_world_0 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 11
  %object_to_world_1 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 12
  %object_to_world_2 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 13
  %object_to_world_3 = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 14
  %w2o0 = call float @air.dot.v3f32(<3 x float> %world_to_object_0, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %w2o1 = call float @air.dot.v3f32(<3 x float> %world_to_object_1, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %w2o2 = call float @air.dot.v3f32(<3 x float> %world_to_object_2, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %w2o3 = call float @air.dot.v3f32(<3 x float> %world_to_object_3, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %o2w0 = call float @air.dot.v3f32(<3 x float> %object_to_world_0, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %o2w1 = call float @air.dot.v3f32(<3 x float> %object_to_world_1, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %o2w2 = call float @air.dot.v3f32(<3 x float> %object_to_world_2, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %o2w3 = call float @air.dot.v3f32(<3 x float> %object_to_world_3, <3 x float> <float 1.0, float 2.0, float 4.0>)
  %slot2 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 2
  %slot2.float = bitcast i32 addrspace(1)* %slot2 to float addrspace(1)*
  store float %w2o0, float addrspace(1)* %slot2.float, align 4
  %slot3 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 3
  %slot3.float = bitcast i32 addrspace(1)* %slot3 to float addrspace(1)*
  store float %w2o1, float addrspace(1)* %slot3.float, align 4
  %slot4 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 4
  %slot4.float = bitcast i32 addrspace(1)* %slot4 to float addrspace(1)*
  store float %w2o2, float addrspace(1)* %slot4.float, align 4
  %slot5 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 5
  %slot5.float = bitcast i32 addrspace(1)* %slot5 to float addrspace(1)*
  store float %w2o3, float addrspace(1)* %slot5.float, align 4
  %slot6 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 6
  %slot6.float = bitcast i32 addrspace(1)* %slot6 to float addrspace(1)*
  store float %o2w0, float addrspace(1)* %slot6.float, align 4
  %slot7 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 7
  %slot7.float = bitcast i32 addrspace(1)* %slot7 to float addrspace(1)*
  store float %o2w1, float addrspace(1)* %slot7.float, align 4
  %slot8 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 8
  %slot8.float = bitcast i32 addrspace(1)* %slot8 to float addrspace(1)*
  store float %o2w2, float addrspace(1)* %slot8.float, align 4
  %slot9 = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 9
  %slot9.float = bitcast i32 addrspace(1)* %slot9 to float addrspace(1)*
  store float %o2w3, float addrspace(1)* %slot9.float, align 4
  ret void
}

declare float @air.dot.v3f32(<3 x float>, <3 x float>)
declare { i32, float, i32, i32, i8 addrspace(1)*, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.world_space_data(<3 x float>, <3 x float>, float, float, %struct._instance_acceleration_structure_t addrspace(1)*, i32, %struct._intersection_function_table_t addrspace(1)*, i8*, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)

!air.kernel = !{!0}
!0 = !{void (%struct._instance_acceleration_structure_t addrspace(1)*, %struct._intersection_function_table_t addrspace(1)*, i32 addrspace(1)*)* @instance_as_world_space, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 5, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>", !"air.arg_name", !"acceleration_structure"}
!4 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 6, i32 1, !"air.read_write", !"air.arg_type_name", !"intersection_function_table<instancing, world_space_data>", !"air.arg_name", !"intersection_table"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 40, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!air.version = !{!6}
!6 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!7}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
