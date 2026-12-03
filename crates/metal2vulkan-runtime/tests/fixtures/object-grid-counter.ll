; Authored counter: one atomic update per object invocation, no emitted mesh.
target datalayout = "e-p:64:64-i64:64-n8:16:32:64"
target triple = "air64_v28-apple-macosx26.0.0"
define void @object_grid_counter(ptr addrspace(6) %payload, ptr addrspace(3) %grid, ptr addrspace(1) %result) {
  %old = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %result, i32 1, i32 0, i32 2, i1 true)
  call void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3) %grid, <3 x i32> zeroinitializer)
  ret void
}
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1),i32,i32,i32,i1)
declare void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3),<3 x i32>)
!air.object = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @object_grid_counter,!1,!2}
!1 = !{}
!2 = !{!3,!5,!6}
!3 = !{i32 0,!"air.payload",!"air.struct_type_info",!4,!"air.arg_type_size",i32 4,!"air.arg_type_align_size",i32 4,!"air.arg_type_name",!"CounterPayload",!"air.arg_name",!"payload"}
!4 = !{i32 0,i32 4,i32 0,!"uint",!"word"}
!5 = !{i32 1,!"air.mesh_grid_properties",!"air.arg_type_name",!"mesh_grid_properties",!"air.arg_name",!"grid"}
!6 = !{i32 2,!"air.buffer",!"air.location_index",i32 0,i32 1,!"air.read_write",!"air.address_space",i32 1,!"air.arg_type_size",i32 4,!"air.arg_type_align_size",i32 4,!"air.arg_type_name",!"uint",!"air.arg_name",!"result"}
!9 = !{i32 2,i32 8,i32 0}
!10 = !{!"Metal",i32 3,i32 0,i32 0}
