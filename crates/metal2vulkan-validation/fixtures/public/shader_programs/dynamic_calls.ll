; Owned fixture: `dynamic_calls.air.ll` as Apple's linker leaves it, disassembled by LLVM 21's
; `llvm-dis`; that text's head says what it holds. Not a file scripts/regen-air-fixtures writes.
source_filename = "dc_calls"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx27.0.0"

@air.dyld_lib_table = hidden global [1 x { i32, i32 }] [{ i32, i32 } { i32 0, i32 55 }], section "air.dyld_lib_table"
@air.dyld_str_table = hidden global [56 x i8] c"/metal2vulkan/conformance/libdynamic_functions.metallib\00", section "air.dyld_str_table"
@air.dyld_flat_table = hidden global [2 x ptr] [ptr @_Z6df_sumj, ptr @_Z10df_productj], section "air.dyld_flat_table"
@llvm.used = appending global [3 x ptr] [ptr @air.dyld_flat_table, ptr @air.dyld_lib_table, ptr @air.dyld_str_table], section "llvm.metadata"

; Function Attrs: convergent mustprogress nounwind
define void @dc_calls(ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = and i32 %1, 1
  %4 = icmp ne i32 %3, 0
  %5 = select i1 %4, ptr @_Z6df_sumj, ptr @_Z10df_productj
  %6 = select i1 %4, ptr @_ZL7own_sumj, ptr @_ZL11own_productj
  %7 = tail call i32 @_Z6df_sumj(i32 noundef %1) #4
  %8 = tail call i32 @_Z10df_productj(i32 noundef %1) #4
  %9 = add i32 %8, %7
  %10 = insertelement <4 x i32> undef, i32 %9, i64 0
  %11 = tail call i32 %5(i32 noundef %1) #4
  %12 = insertelement <4 x i32> %10, i32 %11, i64 1
  %13 = tail call fastcc i32 @_ZL7appliedPFjjEj(i32 noundef %1) #5
  %14 = insertelement <4 x i32> %12, i32 %13, i64 2
  %15 = tail call i32 %6(i32 noundef %1) #4
  %16 = insertelement <4 x i32> %14, i32 %15, i64 3
  %17 = zext i32 %1 to i64
  %18 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %0, i64 %17
  store <4 x i32> %16, ptr addrspace(1) %18, align 16, !tbaa !20, !alias.scope !23
  ret void
}

; Function Attrs: convergent mustprogress noinline nounwind
define internal fastcc i32 @_ZL7appliedPFjjEj(i32 noundef %0) unnamed_addr #1 {
  %2 = tail call i32 @_Z6df_sumj(i32 noundef %0) #4
  ret i32 %2
}

; Function Attrs: convergent
declare i32 @_Z6df_sumj(i32 noundef) local_unnamed_addr #2

; Function Attrs: convergent
declare i32 @_Z10df_productj(i32 noundef) local_unnamed_addr #2

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none)
define internal i32 @_ZL7own_sumj(i32 noundef %0) unnamed_addr #3 {
  %2 = add i32 %0, 5
  ret i32 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none)
define internal i32 @_ZL11own_productj(i32 noundef %0) unnamed_addr #3 {
  %2 = mul i32 %0, 9
  ret i32 %2
}

attributes #0 = { convergent mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { convergent mustprogress noinline nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #2 = { convergent "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #3 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #4 = { convergent nobuiltin nounwind "no-builtins" }
attributes #5 = { convergent nobuiltin "no-builtins" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!llvm.ident = !{!9}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!air.kernel = !{!15}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 3]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{!"Apple metal version 32023.928 (metalfe-32023.928.1)"}
!10 = !{i32 2, i32 9, i32 0}
!11 = !{!"Metal", i32 4, i32 0, i32 0}
!12 = !{!"air.compile.denorms_disable"}
!13 = !{!"air.compile.fast_math_enable"}
!14 = !{!"air.compile.framebuffer_fetch_enable"}
!15 = !{ptr @dc_calls, !16, !17}
!16 = !{}
!17 = !{!18, !19}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"out"}
!19 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}
!20 = !{!21, !21, i64 0}
!21 = !{!"omnipotent char", !22, i64 0}
!22 = !{!"Simple C++ TBAA"}
!23 = !{!24}
!24 = distinct !{!24, !25, !"air-alias-scope-arg(0)"}
!25 = distinct !{!25, !"air-alias-scopes(dc_calls)"}
