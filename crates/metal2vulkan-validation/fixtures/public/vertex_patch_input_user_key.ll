; Owned synthetic fixture: a post-tessellation vertex function whose air.patch_input location and
; control-point field location carry the user key (generated(__air_placeholder__)) that
; metalfe-32023.35 writes after them. Written by hand; not derived from a third-party metallib.
source_filename = "vertex_patch_input_user_key.ll"
target triple = "air64-apple-macosx14.0.0"

define void @patch_input_user_key(ptr %cp, i32 %tag, i32 %patch, ptr addrspace(1) %out) {
  %point = call { <4 x i8> } @control_point_fetch(i32 0, ptr %cp)
  %color = extractvalue { <4 x i8> } %point, 0
  %dst = getelementptr inbounds <4 x i8>, ptr addrspace(1) %out, i32 %patch
  store <4 x i8> %color, ptr addrspace(1) %dst, align 4
  %tagdst = getelementptr inbounds i32, ptr addrspace(1) %out, i32 8
  store i32 %tag, ptr addrspace(1) %tagdst, align 4
  ret void
}

declare { <4 x i8> } @control_point_fetch(i32, ptr) section "air.externally_defined"

!air.vertex = !{!0}
!0 = !{ptr @patch_input_user_key, !1, !2, !9}
!1 = !{}
!2 = !{!3, !6, !7, !8}
!3 = !{i32 0, !"air.patch_control_point_input", !4, !5}
!4 = !{!"air.patch_control_point_function", ptr @control_point_fetch}
!5 = !{!"air.location_index", i32 0, i32 1, !"generated(__air_placeholder__)", !"air.arg_type_name", !"uchar4", !"air.arg_name", !"color"}
!6 = !{i32 1, !"air.patch_input", !"air.location_index", i32 2, i32 1, !"generated(__air_placeholder__)", !"air.arg_type_name", !"uint", !"air.arg_name", !"tag"}
!7 = !{i32 2, !"air.patch_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"patch"}
!8 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!9 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 3}
