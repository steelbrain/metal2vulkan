; The disassembly of `xcrun metal-as` of exported_unread_functions.air.ll, which is written by hand.
; ModuleID = '<stdin>'
source_filename = "-"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v24-apple-macosx12.0.0"

%struct.Levels = type { <4 x i32>, <2 x i32>, [8 x i8] }

@unread_table = internal addrspace(2) externally_initialized constant ptr addrspace(1) null, align 8

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define i32 @unread_between(i32 %0, <4 x float> %1, i32 %2) local_unnamed_addr #0 {
  %4 = mul i32 %0, 3
  %5 = add i32 %4, %2
  ret i32 %5
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define i32 @unread_level(i32 %0, ptr addrspace(2) readnone align 16 captures(none) dereferenceable(32) %1, ptr addrspace(2) readonly align 16 captures(none) dereferenceable(32) %2) local_unnamed_addr #1 {
  %4 = getelementptr inbounds %struct.Levels, ptr addrspace(2) %2, i64 0, i32 0
  %5 = load <4 x i32>, ptr addrspace(2) %4, align 16
  %6 = extractelement <4 x i32> %5, i64 2
  %7 = mul i32 %6, %0
  %8 = getelementptr inbounds %struct.Levels, ptr addrspace(2) %2, i64 0, i32 1
  %9 = load <2 x i32>, ptr addrspace(2) %8, align 16
  %10 = extractelement <2 x i32> %9, i64 1
  %11 = add i32 %7, %10
  ret i32 %11
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define i32 @unread_all(i32 %0, <4 x float> %1, ptr addrspace(2) readnone align 16 captures(none) dereferenceable(32) %2) local_unnamed_addr #0 {
  ret i32 41
}

attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.visible = !{!9, !16, !20}
!air.ci = !{!25, !32, !37}
!air.external_initializations = !{!42}
!air.compile_options = !{!43, !44, !45}
!air.version = !{!46}
!air.language_version = !{!47}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 8, !"PIC Level", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @unread_between, !10, !12}
!10 = !{!11}
!11 = !{!"air.visible_output", !"air.arg_type_name", !"uint"}
!12 = !{!13, !14, !15}
!13 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!14 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread", !"air.arg_unused"}
!15 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!16 = !{ptr @unread_level, !10, !17}
!17 = !{!13, !18, !19}
!18 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread", !"air.arg_unused"}
!19 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"Levels", !"air.arg_name", !"levels"}
!20 = !{ptr @unread_all, !10, !21}
!21 = !{!22, !23, !24}
!22 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"unread_a", !"air.arg_unused"}
!23 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread_b", !"air.arg_unused"}
!24 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread_c", !"air.arg_unused"}
!25 = !{ptr @unread_between, !26, !28}
!26 = !{!27}
!27 = !{!"air.ci_builtin", !"air.arg_type_name", !"uint"}
!28 = !{!29, !30, !31}
!29 = !{i32 0, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!30 = !{i32 1, !"air.ci_builtin", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread", !"air.arg_unused"}
!31 = !{i32 2, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!32 = !{ptr @unread_level, !26, !33}
!33 = !{!29, !34, !36}
!34 = !{i32 1, !"air.ci_pointer", !"air.read", !"air.struct_type_info", !35, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread", !"air.arg_unused"}
!35 = !{i32 0, i32 16, i32 0, !"uint4", !"gain", i32 16, i32 8, i32 0, !"uint2", !"bias"}
!36 = !{i32 2, !"air.ci_pointer", !"air.read", !"air.struct_type_info", !35, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Levels", !"air.arg_name", !"levels"}
!37 = !{ptr @unread_all, !26, !38}
!38 = !{!39, !40, !41}
!39 = !{i32 0, !"air.ci_builtin", !"air.arg_type_name", !"uint", !"air.arg_name", !"unread_a", !"air.arg_unused"}
!40 = !{i32 1, !"air.ci_builtin", !"air.arg_type_name", !"float4", !"air.arg_name", !"unread_b", !"air.arg_unused"}
!41 = !{i32 2, !"air.ci_pointer", !"air.read", !"air.struct_type_info", !35, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Levels", !"air.arg_name", !"unread_c", !"air.arg_unused"}
!42 = !{!"air.externally_initialized", ptr addrspace(2) @unread_table, !"float *", !"unread_table"}
!43 = !{!"air.compile.denorms_disable"}
!44 = !{!"air.compile.fast_math_enable"}
!45 = !{!"air.compile.framebuffer_fetch_enable"}
!46 = !{i32 2, i32 4, i32 0}
!47 = !{!"Metal", i32 2, i32 4, i32 0}
