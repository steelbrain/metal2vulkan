; Authored consumer fixture: copy all eight words of an object's payload to
; mesh buffer 0, without rasterization. No toolchain or guest shader was harvested.
target datalayout = "e-p:64:64-i64:64-n8:16:32:64"
target triple = "air64_v28-apple-macosx26.0.0"

define void @mesh_memory_receiver(ptr addrspace(7) %output, ptr addrspace(6) %payload,
                                 ptr addrspace(1) %result, i32 %tid) {
entry:
  %live = icmp ult i32 %tid, 8
  br i1 %live, label %copy, label %finish
copy:
  %at = zext i32 %tid to i64
  %from = getelementptr i32, ptr addrspace(6) %payload, i64 %at
  %word = load i32, ptr addrspace(6) %from, align 4
  %to = getelementptr i32, ptr addrspace(1) %result, i64 %at
  store i32 %word, ptr addrspace(1) %to, align 4
  br label %finish
finish:
  %first = icmp eq i32 %tid, 0
  br i1 %first, label %empty, label %end
empty:
  call void @air.set_primitive_count_mesh(ptr addrspace(7) %output, i32 0)
  br label %end
end:
  ret void
}
declare void @air.set_primitive_count_mesh(ptr addrspace(7), i32)

!air.mesh = !{!0}
!air.version = !{!12}
!air.language_version = !{!13}
!0 = !{ptr @mesh_memory_receiver, !1, !2}
!1 = !{}
!2 = !{!3, !7, !9, !10}
!3 = !{i32 0, !"air.mesh", !4, !"air.arg_type_name", !"mesh<Position, void, 3, 1, triangle>", !"air.arg_name", !"output"}
!4 = !{!"air.mesh_type_info", !5, !1, i32 3, i32 1, !"air.triangle"}
!5 = !{!6}
!6 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!7 = !{i32 1, !"air.payload", !"air.struct_type_info", !8, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"ObjectMemoryPayload", !"air.arg_name", !"payload"}
!8 = !{i32 0, i32 32, i32 0, !"uint[8]", !"words"}
!9 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"result"}
!10 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!12 = !{i32 2, i32 8, i32 0}
!13 = !{!"Metal", i32 3, i32 0, i32 0}
