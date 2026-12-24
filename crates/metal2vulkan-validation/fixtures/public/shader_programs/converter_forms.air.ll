; Owned fixture, edited by hand from the text of shaders of our own: forms that compilers of AIR
; other than the current `metal` front end write. `converter_forms.ll` is this text assembled and
; disassembled. Read by the conformance suite's `drawn_words` and `shader_programs` families.
; - The module's flags `agx.allow_mismatched_component_counts` and `irc.version_*`.
; - `cv_stack` builds its result in a stack slot: the whole struct zeroed, its members stored, and
;   the whole loaded.
; - `cv_flat`'s inputs state `air.center` and `air.flat`, in either order.
; - `cv_patch`'s attributes carry a user key after their location.
; - `cv_kept` keeps a word in a thread-local global.
; - `cv_latch`'s inner loop's branch is the outer loop's back edge too: 12 turns.
source_filename = "converter_forms.air.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.0"

%struct._patch_control_point_t = type opaque
%struct.CvOut = type <{ <4 x float>, i32, float }>

@kept = internal thread_local unnamed_addr global i32 7, align 4

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
define %struct.CvOut @cv_stack(i32 noundef %0) local_unnamed_addr #0 {
  %slot = alloca %struct.CvOut, align 16
  store %struct.CvOut zeroinitializer, %struct.CvOut* %slot, align 16
  %2 = icmp eq i32 %0, 1
  %3 = select fast i1 %2, float 3.000000e+00, float -1.000000e+00
  %4 = icmp eq i32 %0, 2
  %5 = select fast i1 %4, float 3.000000e+00, float -1.000000e+00
  %6 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %3, i64 0
  %7 = insertelement <4 x float> %6, float %5, i64 1
  %8 = mul i32 %0, 11
  %9 = add i32 %8, 11
  %10 = tail call fast float @air.convert.f.f32.u.i32(i32 %0) #9
  %11 = fmul fast float %10, 1.000000e+01
  %12 = fadd fast float %11, 1.000000e+01
  %p0 = getelementptr inbounds %struct.CvOut, %struct.CvOut* %slot, i32 0, i32 0
  store <4 x float> %7, <4 x float>* %p0, align 16
  %p1 = getelementptr inbounds %struct.CvOut, %struct.CvOut* %slot, i32 0, i32 1
  store i32 %9, i32* %p1, align 16
  %p2 = getelementptr inbounds %struct.CvOut, %struct.CvOut* %slot, i32 0, i32 2
  store float %12, float* %p2, align 4
  %whole = load %struct.CvOut, %struct.CvOut* %slot, align 16
  ret %struct.CvOut %whole
}

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
define <4 x float> @cv_flat(<4 x float> %0, i32 %1, float %2) local_unnamed_addr #2 {
  %4 = tail call fast float @air.convert.f.f32.u.i32(i32 %1) #9
  %5 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %4, i64 0
  %6 = insertelement <4 x float> %5, float %2, i64 1
  ret <4 x float> %6
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @cv_kept(i32 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr #3 {
  %first = load volatile i32, i32* @kept, align 4
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %3
  store i32 %first, i32 addrspace(1)* %4, align 4
  %triple = mul i32 %1, 3
  %own = add i32 %triple, 1
  store volatile i32 %own, i32* @kept, align 4
  tail call void @air.wg.barrier(i32 0, i32 5, i32 1) #10
  %again = call i32 @read_kept()
  %5 = add i32 %1, 32
  %6 = zext i32 %5 to i64
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %6
  store i32 %again, i32 addrspace(1)* %7, align 4
  ret void
}

define internal i32 @read_kept() #12 {
  %1 = load volatile i32, i32* @kept, align 4
  ret i32 %1
}

; Function Attrs: argmemonly mustprogress nofree norecurse nosync nounwind willreturn
define void @cv_latch(i32 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, i32 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr #13 {
entry:
  %3 = zext i32 %2 to i64
  %4 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %3
  %5 = load i32, i32 addrspace(1)* %4, align 4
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
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %3
  store i32 %held, i32 addrspace(1)* %6, align 4
  ret void
}

; Function Attrs: convergent mustprogress nofree nounwind readonly willreturn
define <{ <4 x float>, <4 x float>, <4 x float> }> @cv_patch(%struct._patch_control_point_t* %0, <4 x float> %1, <3 x float> noundef %2) local_unnamed_addr #5 {
  %4 = extractelement <3 x float> %2, i64 1
  %5 = fmul fast float %4, 4.000000e+00
  %6 = fadd fast float %5, -1.000000e+00
  %7 = extractelement <3 x float> %2, i64 2
  %8 = fmul fast float %7, 4.000000e+00
  %9 = fadd fast float %8, -1.000000e+00
  %10 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %6, i64 0
  %11 = insertelement <4 x float> %10, float %9, i64 1
  %12 = tail call { <4 x float> } @_Z5Point.MTL_CONTROL_POINT_FN(i32 1, %struct._patch_control_point_t* %0) #11
  %13 = extractvalue { <4 x float> } %12, 0
  %14 = insertvalue <{ <4 x float>, <4 x float>, <4 x float> }> undef, <4 x float> %11, 0
  %15 = insertvalue <{ <4 x float>, <4 x float>, <4 x float> }> %14, <4 x float> %13, 1
  %16 = insertvalue <{ <4 x float>, <4 x float>, <4 x float> }> %15, <4 x float> %1, 2
  ret <{ <4 x float>, <4 x float>, <4 x float> }> %16
}

; Function Attrs: convergent mustprogress nofree nounwind readonly willreturn
declare { <4 x float> } @_Z5Point.MTL_CONTROL_POINT_FN(i32, %struct._patch_control_point_t*) local_unnamed_addr #6 section "air.externally_defined"

; Function Attrs: mustprogress nofree norecurse nosync nounwind readnone willreturn
define <4 x float> @cv_patch_words(<4 x float> %0, <4 x float> %1, <4 x float> %2) local_unnamed_addr #7 {
  %4 = fmul fast <4 x float> %1, <float 2.560000e+02, float 2.560000e+02, float 2.560000e+02, float 2.560000e+02>
  %5 = fadd fast <4 x float> %4, %2
  ret <4 x float> %5
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr #8

attributes #0 = { mustprogress nofree nosync nounwind readnone willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync nounwind readnone willreturn }
attributes #2 = { mustprogress nofree nosync nounwind readnone willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #3 = { convergent mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #4 = { argmemonly mustprogress nofree norecurse nosync nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #5 = { convergent mustprogress nofree nounwind readonly willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #6 = { convergent mustprogress nofree nounwind readonly willreturn }
attributes #7 = { mustprogress nofree norecurse nosync nounwind readnone willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #8 = { convergent mustprogress nounwind willreturn }
attributes #9 = { nounwind readnone willreturn }
attributes #10 = { convergent nounwind willreturn }
attributes #11 = { convergent nounwind readonly willreturn }
attributes #12 = { noinline nounwind }
attributes #13 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8, !67, !68, !69, !70}
!air.vertex = !{!9, !16}
!air.fragment = !{!27, !34}
!air.kernel = !{!38, !43}
!air.compile_options = !{!48, !49, !50}
!llvm.ident = !{!51}
!air.version = !{!52}
!air.language_version = !{!53}
!air.source_file_name = !{!54}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 3]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{%struct.CvOut (i32)* @cv_stack, !10, !14}
!10 = !{!11, !12, !13}
!11 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!12 = !{!"air.vertex_output", !"generated(2idj)", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!13 = !{!"air.vertex_output", !"generated(1wf)", !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
!14 = !{!15}
!15 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!16 = !{<{ <4 x float>, <4 x float>, <4 x float> }> (%struct._patch_control_point_t*, <4 x float>, <3 x float>)* @cv_patch, !17, !20, !26}
!17 = !{!11, !18, !19}
!18 = !{!"air.vertex_output", !"generated(3oneDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"one"}
!19 = !{!"air.vertex_output", !"generated(4codeDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"code"}
!20 = !{!21, !24, !25}
!21 = !{i32 0, !"air.patch_control_point_input", !22, !23}
!22 = !{!"air.patch_control_point_function", { <4 x float> } (i32, %struct._patch_control_point_t*)* @_Z5Point.MTL_CONTROL_POINT_FN}
!23 = !{!"air.location_index", i32 0, i32 1, !"generated(__air_placeholder__)", !"air.arg_type_name", !"float4", !"air.arg_name", !"one"}
!24 = !{i32 1, !"air.patch_input", !"air.location_index", i32 1, i32 1, !"generated(__air_placeholder__)", !"air.arg_type_name", !"float4", !"air.arg_name", !"code"}
!25 = !{i32 2, !"air.position_in_patch", !"air.arg_type_name", !"float3", !"air.arg_name", !"at"}
!26 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 3}
!27 = !{<4 x float> (<4 x float>, i32, float)* @cv_flat, !28, !30}
!28 = !{!29}
!29 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!30 = !{!31, !32, !33}
!31 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!32 = !{i32 1, !"air.fragment_input", !"generated(2idj)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!33 = !{i32 2, !"air.fragment_input", !"generated(1wf)", !"air.flat", !"air.center", !"air.arg_type_name", !"float", !"air.arg_name", !"w"}
!34 = !{<4 x float> (<4 x float>, <4 x float>, <4 x float>)* @cv_patch_words, !28, !35}
!35 = !{!31, !36, !37}
!36 = !{i32 1, !"air.fragment_input", !"generated(3oneDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"one"}
!37 = !{i32 2, !"air.fragment_input", !"generated(4codeDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"code"}
!38 = !{void (i32 addrspace(1)*, i32)* @cv_kept, !39, !40}
!39 = !{}
!40 = !{!41, !42}
!41 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!42 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!43 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @cv_latch, !39, !44}
!44 = !{!45, !46, !47}
!45 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!46 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!47 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!48 = !{!"air.compile.denorms_disable"}
!49 = !{!"air.compile.fast_math_enable"}
!50 = !{!"air.compile.framebuffer_fetch_enable"}
!51 = !{!"Apple metal version 32023.928 (metalfe-32023.928.1)"}
!52 = !{i32 2, i32 9, i32 0}
!53 = !{!"Metal", i32 3, i32 1, i32 0}
!54 = !{!"converter_forms.air.ll"}
!67 = !{i32 7, !"agx.allow_mismatched_component_counts", i32 1}
!68 = !{i32 1, !"irc.version_major", i32 3}
!69 = !{i32 1, !"irc.version_minor", i32 0}
!70 = !{i32 1, !"irc.version_patch", i32 0}
