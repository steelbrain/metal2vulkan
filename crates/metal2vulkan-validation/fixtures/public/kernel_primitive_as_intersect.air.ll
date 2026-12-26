; The typed-pointer spelling of the .ll beside this file: the same instructions, with the casts
; between two types of one address that opaque pointers leave out.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct._primitive_acceleration_structure_t = type opaque
%struct._intersection_function_table_t = type opaque

define void @primitive_as_intersect(%struct._primitive_acceleration_structure_t addrspace(1)* %acceleration_structure, i32 addrspace(1)* %output) {
  %table = call %struct._intersection_function_table_t addrspace(1)* @air.get_null_intersection_function_table()
  %hit = call { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } @air.intersect.triangle_data(<3 x float> <float 0.0, float 0.0, float 1.0>, <3 x float> <float 0.0, float 0.0, float -1.0>, float 0.0, float 10.0, %struct._primitive_acceleration_structure_t addrspace(1)* %acceleration_structure, %struct._intersection_function_table_t addrspace(1)* %table, i8* null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false)
  %type = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } %hit, 0
  %distance = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } %hit, 1
  %primitive_id = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } %hit, 2
  %barycentrics = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } %hit, 5
  %front = extractvalue { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } %hit, 6
  store i32 %type, i32 addrspace(1)* %output, align 4
  %distance_slot = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 1
  %distance_slot.float = bitcast i32 addrspace(1)* %distance_slot to float addrspace(1)*
  store float %distance, float addrspace(1)* %distance_slot.float, align 4
  %primitive_slot = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 2
  store i32 %primitive_id, i32 addrspace(1)* %primitive_slot, align 4
  %bary_x = extractelement <2 x float> %barycentrics, i64 0
  %bary_x_slot = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 3
  %bary_x_slot.float = bitcast i32 addrspace(1)* %bary_x_slot to float addrspace(1)*
  store float %bary_x, float addrspace(1)* %bary_x_slot.float, align 4
  %bary_y = extractelement <2 x float> %barycentrics, i64 1
  %bary_y_slot = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 4
  %bary_y_slot.float = bitcast i32 addrspace(1)* %bary_y_slot to float addrspace(1)*
  store float %bary_y, float addrspace(1)* %bary_y_slot.float, align 4
  %front32 = zext i1 %front to i32
  %front_slot = getelementptr inbounds i32, i32 addrspace(1)* %output, i64 5
  store i32 %front32, i32 addrspace(1)* %front_slot, align 4
  ret void
}

declare %struct._intersection_function_table_t addrspace(1)* @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, i8 addrspace(1)*, <2 x float>, i1 } @air.intersect.triangle_data(<3 x float>, <3 x float>, float, float, %struct._primitive_acceleration_structure_t addrspace(1)*, %struct._intersection_function_table_t addrspace(1)*, i8*, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)

!air.kernel = !{!0}
!0 = !{void (%struct._primitive_acceleration_structure_t addrspace(1)*, i32 addrspace(1)*)* @primitive_as_intersect, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.primitive_acceleration_structure", !"air.location_index", i32 5, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"acceleration_structure"}
!4 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 24, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!air.version = !{!5}
!5 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!6}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
