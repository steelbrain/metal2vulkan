; The typed-pointer spelling of the .ll beside this file: the same instructions, with the casts
; between two types of one address that opaque pointers leave out.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.Pair = type { float, i32 }
%struct.Row = type { [4 x float], float }
%struct.Cfg = type { %struct.Pair, float }
%struct.Params = type { %struct.Row, %struct.Cfg }

define void @memcpy_struct_prefix_locals(%struct.Params addrspace(2)* %params, float addrspace(1)* %out, i32 %gid) {
entry:
  %rows = alloca [4 x float], align 4
  %pair = alloca %struct.Pair, align 4
  %prow = getelementptr inbounds %struct.Params, %struct.Params addrspace(2)* %params, i64 0, i32 0
  %cast1 = bitcast [4 x float]* %rows to i8*
  %cast2 = bitcast %struct.Row addrspace(2)* %prow to i8 addrspace(2)*
  call void @llvm.memcpy.p0i8.p2i8.i64(i8* align 4 %cast1, i8 addrspace(2)* align 4 %cast2, i64 16, i1 false)
  %pcfg = getelementptr inbounds %struct.Params, %struct.Params addrspace(2)* %params, i64 0, i32 1
  %cast3 = bitcast %struct.Pair* %pair to i8*
  %cast4 = bitcast %struct.Cfg addrspace(2)* %pcfg to i8 addrspace(2)*
  call void @llvm.memcpy.p0i8.p2i8.i64(i8* align 4 %cast3, i8 addrspace(2)* align 4 %cast4, i64 8, i1 false)
  %isrow = icmp ult i32 %gid, 4
  br i1 %isrow, label %rowpath, label %cfgpath

rowpath:
  %idx = zext i32 %gid to i64
  %rp = getelementptr inbounds [4 x float], [4 x float]* %rows, i64 0, i64 %idx
  %rv = load float, float* %rp, align 4
  br label %merge

cfgpath:
  %isf = icmp eq i32 %gid, 4
  %pf = getelementptr inbounds %struct.Pair, %struct.Pair* %pair, i64 0, i32 0
  %fv = load float, float* %pf, align 4
  %pi = getelementptr inbounds %struct.Pair, %struct.Pair* %pair, i64 0, i32 1
  %iv = load i32, i32* %pi, align 4
  %ivf = sitofp i32 %iv to float
  %cv = select i1 %isf, float %fv, float %ivf
  br label %merge

merge:
  %v = phi float [ %rv, %rowpath ], [ %cv, %cfgpath ]
  %slot = zext i32 %gid to i64
  %op = getelementptr inbounds float, float addrspace(1)* %out, i64 %slot
  store float %v, float addrspace(1)* %op, align 4
  ret void
}

declare void @llvm.memcpy.p0i8.p2i8.i64(i8* nocapture writeonly, i8 addrspace(2)* nocapture readonly, i64, i1 immarg)

!air.kernel = !{!0}
!0 = !{void (%struct.Params addrspace(2)*, float addrspace(1)*, i32)* @memcpy_struct_prefix_locals, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Params", !"air.arg_name", !"params"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!air.version = !{!6}
!6 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!7}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
