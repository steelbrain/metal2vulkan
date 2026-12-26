; The typed-pointer spelling of the .ll beside this file: the same instructions, with the casts
; between two types of one address that opaque pointers leave out.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @subword_reinterpret_roundtrip(i32 addrspace(1)* noundef readonly nocapture "air-buffer-no-alias" %in, i32 addrspace(1)* noundef nocapture "air-buffer-no-alias" %out, i32 %gid) {
entry:
  %i = zext i32 %gid to i64
  %pin = getelementptr inbounds i32, i32 addrspace(1)* %in, i64 %i
  %cast1 = bitcast i32 addrspace(1)* %pin to <2 x i16> addrspace(1)*
  %v = load <2 x i16>, <2 x i16> addrspace(1)* %cast1, align 4
  %lo = extractelement <2 x i16> %v, i64 0
  %hi = extractelement <2 x i16> %v, i64 1
  %lo32 = zext i16 %lo to i32
  %hi32 = zext i16 %hi to i32
  %o0 = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %i
  store i32 %lo32, i32 addrspace(1)* %o0, align 4
  %k = add nuw nsw i32 %gid, 8
  %ki = zext i32 %k to i64
  %o1 = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %ki
  store i32 %hi32, i32 addrspace(1)* %o1, align 4
  %w = shufflevector <2 x i16> %v, <2 x i16> poison, <2 x i32> <i32 1, i32 0>
  %m = add nuw nsw i32 %gid, 16
  %mi = zext i32 %m to i64
  %o2 = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %mi
  %cast2 = bitcast i32 addrspace(1)* %o2 to <2 x i16> addrspace(1)*
  store <2 x i16> %w, <2 x i16> addrspace(1)* %cast2, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @subword_reinterpret_roundtrip, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!air.version = !{!6}
!6 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!7}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
