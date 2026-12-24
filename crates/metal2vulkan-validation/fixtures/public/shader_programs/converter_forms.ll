; Owned fixture: `converter_forms.air.ll` assembled by `xcrun metal-as` and disassembled by LLVM 21's
; `llvm-dis`; that text's head says what it holds. Not a file scripts/regen-air-fixtures writes.
source_filename = "converter_forms.air.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.0"

%struct.CvOut = type <{ <4 x float>, i32, float }>

@kept = internal thread_local unnamed_addr global i32 7, align 4

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
define %struct.CvOut @cv_stack(i32 noundef %0) local_unnamed_addr #0 {
  %slot = alloca %struct.CvOut, align 16
  store %struct.CvOut zeroinitializer, ptr %slot, align 16
  %2 = icmp eq i32 %0, 1
  %3 = select fast i1 %2, float 3.000000e+00, float -1.000000e+00
  %4 = icmp eq i32 %0, 2
  %5 = select fast i1 %4, float 3.000000e+00, float -1.000000e+00
  %6 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %3, i64 0
  %7 = insertelement <4 x float> %6, float %5, i64 1
  %8 = mul i32 %0, 11
  %9 = add i32 %8, 11
  %10 = tail call fast float @air.convert.f.f32.u.i32(i32 %0) #10
  %11 = fmul fast float %10, 1.000000e+01
  %12 = fadd fast float %11, 1.000000e+01
  %p0 = getelementptr inbounds %struct.CvOut, ptr %slot, i32 0, i32 0
  store <4 x float> %7, ptr %p0, align 16
  %p1 = getelementptr inbounds %struct.CvOut, ptr %slot, i32 0, i32 1
  store i32 %9, ptr %p1, align 16
  %p2 = getelementptr inbounds %struct.CvOut, ptr %slot, i32 0, i32 2
  store float %12, ptr %p2, align 4
  %whole = load %struct.CvOut, ptr %slot, align 16
  ret %struct.CvOut %whole
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
define <4 x float> @cv_flat(<4 x float> %0, i32 %1, float %2) local_unnamed_addr #2 {
  %4 = tail call fast float @air.convert.f.f32.u.i32(i32 %1) #10
  %5 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %4, i64 0
  %6 = insertelement <4 x float> %5, float %2, i64 1
  ret <4 x float> %6
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @cv_kept(ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr #3 {
  %first = load volatile i32, ptr @kept, align 4
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %first, ptr addrspace(1) %4, align 4
  %triple = mul i32 %1, 3
  %own = add i32 %triple, 1
  store volatile i32 %own, ptr @kept, align 4
  tail call void @air.wg.barrier(i32 0, i32 5, i32 1) #11
  %again = call i32 @read_kept()
  %5 = add i32 %1, 32
  %6 = zext i32 %5 to i64
  %7 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %6
  store i32 %again, ptr addrspace(1) %7, align 4
  ret void
}

; Function Attrs: noinline nounwind
define internal i32 @read_kept() #4 {
  %1 = load volatile i32, ptr @kept, align 4
  ret i32 %1
}

; Function Attrs: nounwind
define void @cv_latch(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr #5 {
entry:
  %3 = zext i32 %2 to i64
  %4 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  %5 = load i32, ptr addrspace(1) %4, align 4
  br label %outer

outer:                                            ; preds = %both, %entry
  %i = phi i32 [ 0, %entry ], [ %i.next, %both ]
  %held = phi i32 [ %5, %entry ], [ %next, %both ]
  %i.more = icmp ult i32 %i, 3
  br i1 %i.more, label %inner, label %done

inner:                                            ; preds = %both, %outer
  %j = phi i32 [ 0, %outer ], [ %j.next, %both ]
  %value = phi i32 [ %held, %outer ], [ %next, %both ]
  %low = and i32 %value, 1
  %odd = icmp eq i32 %low, 1
  br i1 %odd, label %tripled, label %both

tripled:                                          ; preds = %inner
  %three = mul i32 %value, 3
  br label %both

both:                                             ; preds = %tripled, %inner
  %taken = phi i32 [ %three, %tripled ], [ %value, %inner ]
  %sum = add i32 %taken, 5
  %next = xor i32 %sum, %j
  %j.next = add nuw nsw i32 %j, 1
  %i.next = add nuw nsw i32 %i, 1
  %j.more = icmp ult i32 %j.next, 4
  br i1 %j.more, label %inner, label %outer

done:                                             ; preds = %outer
  %6 = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %3
  store i32 %held, ptr addrspace(1) %6, align 4
  ret void
}

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(read)
define <{ <4 x float>, <4 x float>, <4 x float> }> @cv_patch(ptr %0, <4 x float> %1, <3 x float> noundef %2) local_unnamed_addr #6 {
  %4 = extractelement <3 x float> %2, i64 1
  %5 = fmul fast float %4, 4.000000e+00
  %6 = fadd fast float %5, -1.000000e+00
  %7 = extractelement <3 x float> %2, i64 2
  %8 = fmul fast float %7, 4.000000e+00
  %9 = fadd fast float %8, -1.000000e+00
  %10 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %6, i64 0
  %11 = insertelement <4 x float> %10, float %9, i64 1
  %12 = tail call { <4 x float> } @_Z5Point.MTL_CONTROL_POINT_FN(i32 1, ptr %0) #12
  %13 = extractvalue { <4 x float> } %12, 0
  %14 = insertvalue <{ <4 x float>, <4 x float>, <4 x float> }> undef, <4 x float> %11, 0
  %15 = insertvalue <{ <4 x float>, <4 x float>, <4 x float> }> %14, <4 x float> %13, 1
  %16 = insertvalue <{ <4 x float>, <4 x float>, <4 x float> }> %15, <4 x float> %1, 2
  ret <{ <4 x float>, <4 x float>, <4 x float> }> %16
}

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(read)
declare { <4 x float> } @_Z5Point.MTL_CONTROL_POINT_FN(i32, ptr) local_unnamed_addr #7 section "air.externally_defined"

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none)
define <4 x float> @cv_patch_words(<4 x float> %0, <4 x float> %1, <4 x float> %2) local_unnamed_addr #8 {
  %4 = fmul fast <4 x float> %1, splat (float 2.560000e+02)
  %5 = fadd fast <4 x float> %4, %2
  ret <4 x float> %5
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr #9

attributes #0 = { mustprogress nofree nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #2 = { mustprogress nofree nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #3 = { convergent mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #4 = { noinline nounwind }
attributes #5 = { nounwind }
attributes #6 = { convergent mustprogress nofree nounwind willreturn memory(read) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #7 = { convergent mustprogress nofree nounwind willreturn memory(read) }
attributes #8 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #9 = { convergent mustprogress nounwind willreturn }
attributes #10 = { nounwind willreturn memory(none) }
attributes #11 = { convergent nounwind willreturn }
attributes #12 = { convergent nounwind willreturn memory(read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8, !9, !10, !11, !12}
!air.vertex = !{!13, !20}
!air.fragment = !{!31, !38}
!air.kernel = !{!42, !47}
!air.compile_options = !{!52, !53, !54}
!llvm.ident = !{!55}
!air.version = !{!56}
!air.language_version = !{!57}
!air.source_file_name = !{!58}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 3]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{i32 7, !"agx.allow_mismatched_component_counts", i32 1}
!10 = !{i32 1, !"irc.version_major", i32 3}
!11 = !{i32 1, !"irc.version_minor", i32 0}
!12 = !{i32 1, !"irc.version_patch", i32 0}
!13 = !{ptr @cv_stack, !14, !18}
!14 = !{!15, !16, !17}
!15 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!16 = !{!"air.vertex_output", !"generated(2idj)", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!17 = !{!"air.vertex_output", !"generated(1wf)", !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
!18 = !{!19}
!19 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!20 = !{ptr @cv_patch, !21, !24, !30}
!21 = !{!15, !22, !23}
!22 = !{!"air.vertex_output", !"generated(3oneDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"one"}
!23 = !{!"air.vertex_output", !"generated(4codeDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"code"}
!24 = !{!25, !28, !29}
!25 = !{i32 0, !"air.patch_control_point_input", !26, !27}
!26 = !{!"air.patch_control_point_function", ptr @_Z5Point.MTL_CONTROL_POINT_FN}
!27 = !{!"air.location_index", i32 0, i32 1, !"generated(__air_placeholder__)", !"air.arg_type_name", !"float4", !"air.arg_name", !"one"}
!28 = !{i32 1, !"air.patch_input", !"air.location_index", i32 1, i32 1, !"generated(__air_placeholder__)", !"air.arg_type_name", !"float4", !"air.arg_name", !"code"}
!29 = !{i32 2, !"air.position_in_patch", !"air.arg_type_name", !"float3", !"air.arg_name", !"at"}
!30 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 3}
!31 = !{ptr @cv_flat, !32, !34}
!32 = !{!33}
!33 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!34 = !{!35, !36, !37}
!35 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!36 = !{i32 1, !"air.fragment_input", !"generated(2idj)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!37 = !{i32 2, !"air.fragment_input", !"generated(1wf)", !"air.flat", !"air.center", !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
!38 = !{ptr @cv_patch_words, !32, !39}
!39 = !{!35, !40, !41}
!40 = !{i32 1, !"air.fragment_input", !"generated(3oneDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"one"}
!41 = !{i32 2, !"air.fragment_input", !"generated(4codeDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"code"}
!42 = !{ptr @cv_kept, !43, !44}
!43 = !{}
!44 = !{!45, !46}
!45 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!46 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!47 = !{ptr @cv_latch, !43, !48}
!48 = !{!49, !50, !51}
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!51 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.928 (metalfe-32023.928.1)"}
!56 = !{i32 2, i32 9, i32 0}
!57 = !{!"Metal", i32 3, i32 1, i32 0}
!58 = !{!"converter_forms.air.ll"}
