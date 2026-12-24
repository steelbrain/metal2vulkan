; Owned fixture: a kernel whose calls reach a dynamic library's functions (`dynamic_functions.metal`),
; by name and through their addresses. Read by the conformance suite's `shader_programs` family.
; Written for this repository; no third-party source. Not a file scripts/regen-air-fixtures writes:
; `dynamic_calls.ll` is this text as Apple's linker leaves it, with the tables of what it imports, so
; the two are one shader before and after its link. This text is `xcrun metal -S -emit-llvm
; -mmacosx-version-min=26.0` of the source below; the other is `xcrun metal-as` of it, linked by
; `xcrun metal` with dynamic_functions made a dynamic library of the install name the table holds,
; and disassembled by LLVM 21's `llvm-dis`. The compiler makes `applied`'s call a direct one.
;
;   #include <metal_stdlib>
;   using namespace metal;
;
;   extern uint df_sum(uint);
;   extern uint df_product(uint);
;   using operation = uint(uint);
;
;   [[gnu::noinline]] static uint applied(operation *f, uint x) { return f(x); }
;
;   [[gnu::noinline]] static uint own_sum(uint x) { return x + 5; }
;   [[gnu::noinline]] static uint own_product(uint x) { return x * 9; }
;
;   // Four words a thread: both functions by name; the one the thread picks; the address of one given
;   // to a function that calls it; and the same pick between two functions of the kernel's library.
;   kernel void dc_calls(device uint4 *out [[buffer(0)]], uint at [[thread_position_in_grid]]) {
;       operation *picked = (at & 1) ? df_sum : df_product;
;       operation *own = (at & 1) ? own_sum : own_product;
;       out[at] = uint4(df_sum(at) + df_product(at), picked(at), applied(df_sum, at), own(at));
;   }
source_filename = "-"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

; Function Attrs: convergent mustprogress nounwind
define void @dc_calls(<4 x i32> addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = and i32 %1, 1
  %4 = icmp ne i32 %3, 0
  %5 = select i1 %4, i32 (i32)* @_Z6df_sumj, i32 (i32)* @_Z10df_productj
  %6 = select i1 %4, i32 (i32)* @_ZL7own_sumj, i32 (i32)* @_ZL11own_productj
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
  %18 = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %0, i64 %17
  store <4 x i32> %16, <4 x i32> addrspace(1)* %18, align 16, !tbaa !20, !alias.scope !23
  ret void
}

; Function Attrs: convergent
declare i32 @_Z6df_sumj(i32 noundef) local_unnamed_addr #1

; Function Attrs: convergent
declare i32 @_Z10df_productj(i32 noundef) local_unnamed_addr #1

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind readnone willreturn
define internal i32 @_ZL7own_sumj(i32 noundef %0) unnamed_addr #2 {
  %2 = add i32 %0, 5
  ret i32 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind readnone willreturn
define internal i32 @_ZL11own_productj(i32 noundef %0) unnamed_addr #2 {
  %2 = mul i32 %0, 9
  ret i32 %2
}

; Function Attrs: convergent mustprogress noinline nounwind
define internal fastcc i32 @_ZL7appliedPFjjEj(i32 noundef %0) unnamed_addr #3 {
  %2 = tail call i32 @_Z6df_sumj(i32 noundef %0) #4
  ret i32 %2
}

attributes #0 = { convergent mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { convergent "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #2 = { mustprogress nofree noinline norecurse nosync nounwind readnone willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #3 = { convergent mustprogress noinline nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #4 = { convergent nobuiltin nounwind "no-builtins" }
attributes #5 = { convergent nobuiltin "no-builtins" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.kernel = !{!9}
!air.compile_options = !{!14, !15, !16}
!llvm.ident = !{!17}
!air.version = !{!18}
!air.language_version = !{!19}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 3]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{void (<4 x i32> addrspace(1)*, i32)* @dc_calls, !10, !11}
!10 = !{}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"out"}
!13 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}
!14 = !{!"air.compile.denorms_disable"}
!15 = !{!"air.compile.fast_math_enable"}
!16 = !{!"air.compile.framebuffer_fetch_enable"}
!17 = !{!"Apple metal version 32023.928 (metalfe-32023.928.1)"}
!18 = !{i32 2, i32 8, i32 0}
!19 = !{!"Metal", i32 4, i32 0, i32 0}
!20 = !{!21, !21, i64 0}
!21 = !{!"omnipotent char", !22, i64 0}
!22 = !{!"Simple C++ TBAA"}
!23 = !{!24}
!24 = distinct !{!24, !25, !"air-alias-scope-arg(0)"}
!25 = distinct !{!25, !"air-alias-scopes(dc_calls)"}
