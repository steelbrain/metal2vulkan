; Owned fixture, hand-written: the typed-pointer twin of kernel_handle_word_joins.ll (its header says
; what each entry does), in the dialect `xcrun metal-as` assembles, which Metal runs.
source_filename = "kernel_handle_word_joins"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v23-apple-macosx11.0.0"

%struct._sampler_t = type opaque
%struct._texture_2d_t = type opaque
%"struct.metal::sampler" = type { %struct._sampler_t addrspace(2)* }
%"struct.metal::texture2d" = type { %struct._texture_2d_t addrspace(1)* }

@__air_sampler_state = internal addrspace(2) constant i64 -9188470239253757879, align 8

define void @sampler_word_join(%struct._texture_2d_t addrspace(1)* %t, [1 x %struct._sampler_t addrspace(2)*]* nocapture readonly byval([1 x %struct._sampler_t addrspace(2)*]) %samplers, i8 addrspace(2)* nocapture readonly "air-buffer-no-alias" %slot, <2 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias" %uv, <4 x float> addrspace(1)* nocapture writeonly "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #0 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  br i1 %pick, label %element, label %join

element:
  %slotp = getelementptr inbounds i8, i8 addrspace(2)* %slot, i64 %i
  %slotv = load i8, i8 addrspace(2)* %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %arr = bitcast [1 x %struct._sampler_t addrspace(2)*]* %samplers to [1 x %"struct.metal::sampler"]*
  %elemp = getelementptr inbounds [1 x %"struct.metal::sampler"], [1 x %"struct.metal::sampler"]* %arr, i64 0, i64 %k
  %wordp = bitcast %"struct.metal::sampler"* %elemp to i64*
  %word = load i64, i64* %wordp, align 8
  br label %join

join:
  %bits = phi i64 [ %word, %element ], [ ptrtoint (i64 addrspace(2)* @__air_sampler_state to i64), %entry ]
  %s = inttoptr i64 %bits to %struct._sampler_t addrspace(2)*
  %uvp = getelementptr inbounds <2 x float>, <2 x float> addrspace(2)* %uv, i64 %i
  %c = load <2 x float>, <2 x float> addrspace(2)* %uvp, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %t, %struct._sampler_t addrspace(2)* nocapture readonly %s, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i64 %i
  store <4 x float> %v, <4 x float> addrspace(1)* %outp, align 16
  ret void
}

define void @sampler_word_select(%struct._texture_2d_t addrspace(1)* %t, [1 x %struct._sampler_t addrspace(2)*]* nocapture readonly byval([1 x %struct._sampler_t addrspace(2)*]) %samplers, i8 addrspace(2)* nocapture readonly "air-buffer-no-alias" %slot, <2 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias" %uv, <4 x float> addrspace(1)* nocapture writeonly "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #0 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  %slotp = getelementptr inbounds i8, i8 addrspace(2)* %slot, i64 %i
  %slotv = load i8, i8 addrspace(2)* %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %arr = bitcast [1 x %struct._sampler_t addrspace(2)*]* %samplers to [1 x %"struct.metal::sampler"]*
  %elemp = getelementptr inbounds [1 x %"struct.metal::sampler"], [1 x %"struct.metal::sampler"]* %arr, i64 0, i64 %k
  %wordp = bitcast %"struct.metal::sampler"* %elemp to i64*
  %word = load i64, i64* %wordp, align 8
  %bits = select i1 %pick, i64 %word, i64 ptrtoint (i64 addrspace(2)* @__air_sampler_state to i64)
  %s = inttoptr i64 %bits to %struct._sampler_t addrspace(2)*
  %uvp = getelementptr inbounds <2 x float>, <2 x float> addrspace(2)* %uv, i64 %i
  %c = load <2 x float>, <2 x float> addrspace(2)* %uvp, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %t, %struct._sampler_t addrspace(2)* nocapture readonly %s, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i64 %i
  store <4 x float> %v, <4 x float> addrspace(1)* %outp, align 16
  ret void
}

define void @texture_word_join([4 x %struct._texture_2d_t addrspace(1)*]* nocapture readonly byval([4 x %struct._texture_2d_t addrspace(1)*]) %ts, %struct._texture_2d_t addrspace(1)* %other, i8 addrspace(2)* nocapture readonly "air-buffer-no-alias" %slot, <4 x float> addrspace(1)* nocapture writeonly "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #1 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  %otherbits = ptrtoint %struct._texture_2d_t addrspace(1)* %other to i64
  br i1 %pick, label %element, label %join

element:
  %slotp = getelementptr inbounds i8, i8 addrspace(2)* %slot, i64 %i
  %slotv = load i8, i8 addrspace(2)* %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %arr = bitcast [4 x %struct._texture_2d_t addrspace(1)*]* %ts to [4 x %"struct.metal::texture2d"]*
  %elemp = getelementptr inbounds [4 x %"struct.metal::texture2d"], [4 x %"struct.metal::texture2d"]* %arr, i64 0, i64 %k
  %wordp = bitcast %"struct.metal::texture2d"* %elemp to i64*
  %word = load i64, i64* %wordp, align 8
  br label %join

join:
  %bits = phi i64 [ %word, %element ], [ %otherbits, %entry ]
  %tex = inttoptr i64 %bits to %struct._texture_2d_t addrspace(1)*
  %x = and i32 %gid, 3
  %y = lshr i32 %gid, 2
  %y3 = and i32 %y, 3
  %xy0 = insertelement <2 x i32> undef, i32 %x, i64 0
  %xy = insertelement <2 x i32> %xy0, i32 %y3, i64 1
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %tex, <2 x i32> %xy, i32 0, i32 0) #3
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i64 %i
  store <4 x float> %v, <4 x float> addrspace(1)* %outp, align 16
  ret void
}

define void @sampler_pointer_join(%struct._texture_2d_t addrspace(1)* %t, [1 x %struct._sampler_t addrspace(2)*]* nocapture readonly byval([1 x %struct._sampler_t addrspace(2)*]) %samplers, i8 addrspace(2)* nocapture readonly "air-buffer-no-alias" %slot, <2 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias" %uv, <4 x float> addrspace(1)* nocapture writeonly "air-buffer-no-alias" %out, i32 %gid) local_unnamed_addr #0 {
entry:
  %i = zext i32 %gid to i64
  %odd = and i32 %gid, 1
  %pick = icmp ne i32 %odd, 0
  br i1 %pick, label %element, label %join

element:
  %slotp = getelementptr inbounds i8, i8 addrspace(2)* %slot, i64 %i
  %slotv = load i8, i8 addrspace(2)* %slotp, align 1
  %k8 = and i8 %slotv, 3
  %k = zext i8 %k8 to i64
  %arr = bitcast [1 x %struct._sampler_t addrspace(2)*]* %samplers to [1 x %"struct.metal::sampler"]*
  %elemp = getelementptr inbounds [1 x %"struct.metal::sampler"], [1 x %"struct.metal::sampler"]* %arr, i64 0, i64 %k, i32 0
  %elem = load %struct._sampler_t addrspace(2)*, %struct._sampler_t addrspace(2)** %elemp, align 8
  br label %join

join:
  %s = phi %struct._sampler_t addrspace(2)* [ %elem, %element ], [ bitcast (i64 addrspace(2)* @__air_sampler_state to %struct._sampler_t addrspace(2)*), %entry ]
  %uvp = getelementptr inbounds <2 x float>, <2 x float> addrspace(2)* %uv, i64 %i
  %c = load <2 x float>, <2 x float> addrspace(2)* %uvp, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %t, %struct._sampler_t addrspace(2)* nocapture readonly %s, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %outp = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i64 %i
  store <4 x float> %v, <4 x float> addrspace(1)* %outp, align 16
  ret void
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr #4

declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly, <2 x i32>, i32, i32) local_unnamed_addr #5

attributes #0 = { convergent mustprogress nofree nounwind willreturn }
attributes #1 = { mustprogress nofree nounwind willreturn }
attributes #2 = { argmemonly convergent nounwind readonly willreturn }
attributes #3 = { argmemonly nounwind readonly willreturn }
attributes #4 = { argmemonly convergent mustprogress nofree nounwind readonly willreturn }
attributes #5 = { argmemonly mustprogress nofree nounwind readonly willreturn }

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
!7 = !{void (%struct._texture_2d_t addrspace(1)*, [1 x %struct._sampler_t addrspace(2)*]*, i8 addrspace(2)*, <2 x float> addrspace(2)*, <4 x float> addrspace(1)*, i32)* @sampler_word_join, !8, !9}
!8 = !{}
!9 = !{!10, !11, !12, !13, !14, !15}
!10 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!11 = !{i32 1, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"array<sampler, 1>", !"air.arg_name", !"samplers"}
!12 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"slot"}
!13 = !{i32 3, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!14 = !{i32 4, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!15 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!16 = !{void (%struct._texture_2d_t addrspace(1)*, [1 x %struct._sampler_t addrspace(2)*]*, i8 addrspace(2)*, <2 x float> addrspace(2)*, <4 x float> addrspace(1)*, i32)* @sampler_word_select, !8, !9}
!17 = !{void ([4 x %struct._texture_2d_t addrspace(1)*]*, %struct._texture_2d_t addrspace(1)*, i8 addrspace(2)*, <4 x float> addrspace(1)*, i32)* @texture_word_join, !8, !18}
!18 = !{!19, !21, !22, !23, !24}
!19 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 4, !"air.sample", !"air.arg_type_name", !"array<texture2d<float, sample>, 4>", !"air.arg_name", !"ts"}
!20 = !{void (%struct._texture_2d_t addrspace(1)*, [1 x %struct._sampler_t addrspace(2)*]*, i8 addrspace(2)*, <2 x float> addrspace(2)*, <4 x float> addrspace(1)*, i32)* @sampler_pointer_join, !8, !9}
!21 = !{i32 1, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"other"}
!22 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"slot"}
!23 = !{i32 3, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!24 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!26 = !{!"air.compile.denorms_disable"}
!27 = !{!"air.compile.fast_math_enable"}
!28 = !{!"air.compile.framebuffer_fetch_enable"}
!29 = !{!"air.sampler_state", i64 addrspace(2)* @__air_sampler_state}
!30 = !{i32 2, i32 3, i32 0}
!31 = !{!"Metal", i32 2, i32 3, i32 0}
