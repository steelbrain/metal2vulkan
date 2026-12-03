; Authored task/mesh quad probe: consecutive groups of four read their first
; lane. Each stage has its own output buffer and emits one empty mesh group.
target datalayout = "e-p:64:64-i64:64-n8:16:32:64"
target triple = "air64_v28-apple-macosx26.0.0"

define void @object_subgroups(ptr addrspace(6) %payload, ptr addrspace(3) %grid,
                              ptr addrspace(1) %result, i32 %tid) {
  %value = call i32 @air.quad_broadcast.u.i32(i32 %tid, i16 0)
  %at = zext i32 %tid to i64
  %to = getelementptr i32, ptr addrspace(1) %result, i64 %at
  store i32 %value, ptr addrspace(1) %to, align 4
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %emit, label %end
emit:
  call void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3) %grid, <3 x i32> <i32 1, i32 1, i32 1>)
  br label %end
end:
  ret void
}
define void @mesh_subgroups(ptr addrspace(7) %output, ptr addrspace(6) %payload,
                            ptr addrspace(1) %result, i32 %tid) {
  %value = call i32 @air.quad_broadcast.u.i32(i32 %tid, i16 0)
  %at = zext i32 %tid to i64
  %to = getelementptr i32, ptr addrspace(1) %result, i64 %at
  store i32 %value, ptr addrspace(1) %to, align 4
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %empty, label %end
empty:
  call void @air.set_primitive_count_mesh(ptr addrspace(7) %output, i32 0)
  br label %end
end:
  ret void
}
declare i32 @air.quad_broadcast.u.i32(i32, i16) convergent
declare void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3), <3 x i32>)
declare void @air.set_primitive_count_mesh(ptr addrspace(7), i32)

!air.object = !{!0}
!air.mesh = !{!20}
!air.version = !{!30}
!air.language_version = !{!31}
!0 = !{ptr @object_subgroups, !1, !2}
!1 = !{}
!2 = !{!3, !5, !6, !7}
!3 = !{i32 0, !"air.payload", !"air.struct_type_info", !4, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"SubgroupPayload", !"air.arg_name", !"payload"}
!4 = !{i32 0, i32 4, i32 0, !"uint", !"word"}
!5 = !{i32 1, !"air.mesh_grid_properties", !"air.arg_type_name", !"mesh_grid_properties", !"air.arg_name", !"grid"}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"result"}
!7 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!20 = !{ptr @mesh_subgroups, !1, !21}
!21 = !{!22, !25, !6, !7}
!22 = !{i32 0, !"air.mesh", !23, !"air.arg_type_name", !"mesh<Position, void, 3, 1, triangle>", !"air.arg_name", !"output"}
!23 = !{!"air.mesh_type_info", !24, !1, i32 3, i32 1, !"air.triangle"}
!24 = !{!26}
!25 = !{i32 1, !"air.payload", !"air.struct_type_info", !4, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"SubgroupPayload", !"air.arg_name", !"payload"}
!26 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!30 = !{i32 2, i32 8, i32 0}
!31 = !{!"Metal", i32 3, i32 0, i32 0}
