; Owned fixture, hand-written from our own source and today's compiler's output for that source.
; Samplers and textures copied as their 64-bit integer bits and merged at a join, the form an older
; Metal frontend writes for
;
;   sampler s = cond ? samplers[slot[gid] & 3] : fallback;   // fallback: a constexpr sampler
;
; Each branch's handle is copied as an integer: an element of a sampler array, read at a run-time
; index, as a plain i64 load through its address, the constexpr sampler as the `ptrtoint` of its
; state. The integers are merged in a `phi` (or a `select`), and the merged integer is turned back
; into a sampler with `inttoptr` at its use. Today's frontend loads and merges the pointers
; instead; no MSL it compiles spells this, so the text is written by hand, after the module today's
; compiler writes for that source (`kernel_handle_word_joins.air.ll` is its typed-pointer twin,
; which Metal runs).
;
; - `sampler_word_join`: odd threads sample through `samplers[slot[gid] & 3]`, even threads
;   through the constexpr sampler (nearest, clamp to edge), at the coordinate `uv[gid]`: a branch
;   and a `phi` of the two integers. The array is an `array<sampler, 1>`, since the authored cases
;   bind a sampler array at its first slot only, and their slot values make the index 0;
;   `engine_handle_words` compiles the same entries over an `array<sampler, 8>`.
; - `sampler_word_select`: the same choice as a `select` of the two integers.
; - `texture_word_join`: odd threads read `ts[slot[gid] & 3]`, even threads `other`: a `phi` of a
;   texture-array element's integer and the `ptrtoint` of a texture parameter.
; - `sampler_pointer_join`: the form today's frontend writes for `sampler_word_join`, a `phi` of the
;   element's sampler pointer and the constexpr sampler's state.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v23-apple-macosx11.0.0"

%"struct.metal::sampler" = type { ptr addrspace(2) }
%"struct.metal::texture2d" = type { ptr addrspace(1) }

@__air_sampler_state = internal addrspace(2) constant i64 -9188470239253757879, align 8

define void @sampler_word_join(ptr addrspace(1) %t, ptr readonly byval([1 x ptr addrspace(2)]) captures(none) %samplers, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %slot, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %uv, ptr addrspace(1) writeonly captures(none) "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #0 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  br i1 %pick, label %element, label %join

element:
  %slotp = getelementptr inbounds i8, ptr addrspace(2) %slot, i64 %i
  %slotv = load i8, ptr addrspace(2) %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %elemp = getelementptr inbounds [1 x %"struct.metal::sampler"], ptr %samplers, i64 0, i64 %k
  %word = load i64, ptr %elemp, align 8
  br label %join

join:
  %bits = phi i64 [ %word, %element ], [ ptrtoint (ptr addrspace(2) @__air_sampler_state to i64), %entry ]
  %s = inttoptr i64 %bits to ptr addrspace(2)
  %uvp = getelementptr inbounds <2 x float>, ptr addrspace(2) %uv, i64 %i
  %c = load <2 x float>, ptr addrspace(2) %uvp, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %t, ptr addrspace(2) readonly captures(none) %s, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %v, ptr addrspace(1) %outp, align 16
  ret void
}

define void @sampler_word_select(ptr addrspace(1) %t, ptr readonly byval([1 x ptr addrspace(2)]) captures(none) %samplers, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %slot, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %uv, ptr addrspace(1) writeonly captures(none) "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #0 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  %slotp = getelementptr inbounds i8, ptr addrspace(2) %slot, i64 %i
  %slotv = load i8, ptr addrspace(2) %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %elemp = getelementptr inbounds [1 x %"struct.metal::sampler"], ptr %samplers, i64 0, i64 %k
  %word = load i64, ptr %elemp, align 8
  %bits = select i1 %pick, i64 %word, i64 ptrtoint (ptr addrspace(2) @__air_sampler_state to i64)
  %s = inttoptr i64 %bits to ptr addrspace(2)
  %uvp = getelementptr inbounds <2 x float>, ptr addrspace(2) %uv, i64 %i
  %c = load <2 x float>, ptr addrspace(2) %uvp, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %t, ptr addrspace(2) readonly captures(none) %s, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %v, ptr addrspace(1) %outp, align 16
  ret void
}

define void @texture_word_join(ptr readonly byval([4 x ptr addrspace(1)]) captures(none) %ts, ptr addrspace(1) %other, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %slot, ptr addrspace(1) writeonly captures(none) "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #1 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  %otherbits = ptrtoint ptr addrspace(1) %other to i64
  br i1 %pick, label %element, label %join

element:
  %slotp = getelementptr inbounds i8, ptr addrspace(2) %slot, i64 %i
  %slotv = load i8, ptr addrspace(2) %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %elemp = getelementptr inbounds [4 x %"struct.metal::texture2d"], ptr %ts, i64 0, i64 %k
  %word = load i64, ptr %elemp, align 8
  br label %join

join:
  %bits = phi i64 [ %word, %element ], [ %otherbits, %entry ]
  %tex = inttoptr i64 %bits to ptr addrspace(1)
  %x = and i32 %gid, 3
  %y = lshr i32 %gid, 2
  %y3 = and i32 %y, 3
  %xy0 = insertelement <2 x i32> undef, i32 %x, i64 0
  %xy = insertelement <2 x i32> %xy0, i32 %y3, i64 1
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %tex, <2 x i32> %xy, i32 0, i32 0) #3
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %v, ptr addrspace(1) %outp, align 16
  ret void
}

define void @sampler_pointer_join(ptr addrspace(1) %t, ptr readonly byval([1 x ptr addrspace(2)]) captures(none) %samplers, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %slot, ptr addrspace(2) readonly captures(none) "air-buffer-no-alias" %uv, ptr addrspace(1) writeonly captures(none) "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #0 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  br i1 %pick, label %element, label %join

element:
  %slotp = getelementptr inbounds i8, ptr addrspace(2) %slot, i64 %i
  %slotv = load i8, ptr addrspace(2) %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %elemp = getelementptr inbounds [1 x %"struct.metal::sampler"], ptr %samplers, i64 0, i64 %k, i32 0
  %elem = load ptr addrspace(2), ptr %elemp, align 8
  br label %join

join:
  %s = phi ptr addrspace(2) [ %elem, %element ], [ @__air_sampler_state, %entry ]
  %uvp = getelementptr inbounds <2 x float>, ptr addrspace(2) %uv, i64 %i
  %c = load <2 x float>, ptr addrspace(2) %uvp, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %t, ptr addrspace(2) readonly captures(none) %s, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %v, ptr addrspace(1) %outp, align 16
  ret void
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none), ptr addrspace(2) readonly captures(none), <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr #4

declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none), <2 x i32>, i32, i32) local_unnamed_addr #5

attributes #0 = { convergent mustprogress nofree nounwind willreturn }
attributes #1 = { mustprogress nofree nounwind willreturn }
attributes #2 = { convergent nounwind willreturn memory(argmem: read) }
attributes #3 = { nounwind willreturn memory(argmem: read) }
attributes #4 = { convergent mustprogress nofree nounwind willreturn memory(argmem: read) }
attributes #5 = { mustprogress nofree nounwind willreturn memory(argmem: read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6}
!air.kernel = !{!7, !16, !17, !20}
!air.compile_options = !{!26, !27, !28}
!air.sampler_states = !{!29}
!air.version = !{!30}
!air.language_version = !{!31}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{i32 1, !"wchar_size", i32 4}
!7 = !{ptr @sampler_word_join, !8, !9}
!8 = !{}
!9 = !{!10, !11, !12, !13, !14, !15}
!10 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!11 = !{i32 1, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"array<sampler, 1>", !"air.arg_name", !"samplers"}
!12 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"slot"}
!13 = !{i32 3, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!14 = !{i32 4, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!15 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!16 = !{ptr @sampler_word_select, !8, !9}
!17 = !{ptr @texture_word_join, !8, !18}
!18 = !{!19, !21, !22, !23, !24}
!19 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 4, !"air.sample", !"air.arg_type_name", !"array<texture2d<float, sample>, 4>", !"air.arg_name", !"ts"}
!20 = !{ptr @sampler_pointer_join, !8, !9}
!21 = !{i32 1, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"other"}
!22 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"slot"}
!23 = !{i32 3, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!24 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!26 = !{!"air.compile.denorms_disable"}
!27 = !{!"air.compile.fast_math_enable"}
!28 = !{!"air.compile.framebuffer_fetch_enable"}
!29 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
!30 = !{i32 2, i32 3, i32 0}
!31 = !{!"Metal", i32 2, i32 3, i32 0}
