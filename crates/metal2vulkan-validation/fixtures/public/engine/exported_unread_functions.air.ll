; Written by hand: Apple's compiler of today marks no unread argument of a visible function, as
; libraries built for macOS 12 do. The three visible functions `exported_unread_caller.metal` calls, each
; listed among the Core Image kernels too, with `air.arg_unused` on every argument it does not read.
; The module also holds what a Core Image library of that time does beside them: the flag of
; position-independent code, and the list of the constants given their values from outside it.
; `exported_unread_functions.ll` is the disassembly of what `xcrun metal-as` makes of this text.
source_filename = "-"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v24-apple-macosx12.0.0"

%struct.Levels = type { <4 x i32>, <2 x i32>, [8 x i8] }

; A constant whose value a list of the module says comes from outside it. Nothing here reads it.
@unread_table = internal addrspace(2) externally_initialized constant float addrspace(1)* null, align 8

define i32 @unread_between(i32 %0, <4 x float> %1, i32 %2) local_unnamed_addr #0 {
  %4 = mul i32 %0, 3
  %5 = add i32 %4, %2
  ret i32 %5
}

define i32 @unread_level(i32 %0, %struct.Levels addrspace(2)* nocapture readnone align 16 dereferenceable(32) %1, %struct.Levels addrspace(2)* nocapture readonly align 16 dereferenceable(32) %2) local_unnamed_addr #1 {
  %4 = getelementptr inbounds %struct.Levels, %struct.Levels addrspace(2)* %2, i64 0, i32 0
  %5 = load <4 x i32>, <4 x i32> addrspace(2)* %4, align 16
  %6 = extractelement <4 x i32> %5, i64 2
  %7 = mul i32 %6, %0
  %8 = getelementptr inbounds %struct.Levels, %struct.Levels addrspace(2)* %2, i64 0, i32 1
  %9 = load <2 x i32>, <2 x i32> addrspace(2)* %8, align 16
  %10 = extractelement <2 x i32> %9, i64 1
  %11 = add i32 %7, %10
  ret i32 %11
}

define i32 @unread_all(i32 %0, <4 x float> %1, %struct.Levels addrspace(2)* nocapture readnone align 16 dereferenceable(32) %2) local_unnamed_addr #0 {
  ret i32 41
}

attributes #0 = { mustprogress nofree norecurse nosync nounwind readnone willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind readnone willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.visible = !{!21, !31, !41}
!air.ci = !{!23, !33, !43}
!air.external_initializations = !{!47}
!air.compile_options = !{!44, !45, !46}
!air.version = !{!48}
!air.language_version = !{!49}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 8, !"PIC Level", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{!"air.visible_output", !"air.arg_type_name", !"uint"}
!10 = !{!9}
!11 = !{!"air.ci_builtin", !"air.arg_type_name", !"uint"}
!12 = !{!11}
!13 = !{i32 0, i32 16, i32 0, !"uint4", !"gain", i32 16, i32 8, i32 0, !"uint2", !"bias"}
!14 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!15 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread", !"air.arg_unused"}
!16 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!17 = !{i32 0, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!18 = !{i32 1, !"air.ci_builtin", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread", !"air.arg_unused"}
!19 = !{i32 2, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!20 = !{!14, !15, !16}
!21 = !{i32 (i32, <4 x float>, i32)* @unread_between, !10, !20}
!22 = !{!17, !18, !19}
!23 = !{i32 (i32, <4 x float>, i32)* @unread_between, !12, !22}
!24 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!25 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread", !"air.arg_unused"}
!26 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"Levels", !"air.arg_name", !"levels"}
!27 = !{i32 0, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!28 = !{i32 1, !"air.ci_pointer", !"air.read", !"air.struct_type_info", !13, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread", !"air.arg_unused"}
!29 = !{i32 2, !"air.ci_pointer", !"air.read", !"air.struct_type_info", !13, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Levels", !"air.arg_name", !"levels"}
!30 = !{!24, !25, !26}
!31 = !{i32 (i32, %struct.Levels addrspace(2)*, %struct.Levels addrspace(2)*)* @unread_level, !10, !30}
!32 = !{!27, !28, !29}
!33 = !{i32 (i32, %struct.Levels addrspace(2)*, %struct.Levels addrspace(2)*)* @unread_level, !12, !32}
!34 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"unread_a", !"air.arg_unused"}
!35 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread_b", !"air.arg_unused"}
!36 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread_c", !"air.arg_unused"}
!37 = !{i32 0, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"unread_a", !"air.arg_unused"}
!38 = !{i32 1, !"air.ci_builtin", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread_b", !"air.arg_unused"}
!39 = !{i32 2, !"air.ci_pointer", !"air.read", !"air.struct_type_info", !13, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread_c", !"air.arg_unused"}
!40 = !{!34, !35, !36}
!41 = !{i32 (i32, <4 x float>, %struct.Levels addrspace(2)*)* @unread_all, !10, !40}
!42 = !{!37, !38, !39}
!43 = !{i32 (i32, <4 x float>, %struct.Levels addrspace(2)*)* @unread_all, !12, !42}
!44 = !{!"air.compile.denorms_disable"}
!45 = !{!"air.compile.fast_math_enable"}
!46 = !{!"air.compile.framebuffer_fetch_enable"}
!47 = !{!"air.externally_initialized", float addrspace(1)* addrspace(2)* @unread_table, !"float *", !"unread_table"}
!48 = !{i32 2, i32 4, i32 0}
!49 = !{!"Metal", i32 2, i32 4, i32 0}
