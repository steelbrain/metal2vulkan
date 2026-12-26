; The disassembly of `xcrun metal-as` of counted_by_constants_macos13.air.ll, which is written by hand.
; ModuleID = '<stdin>'
source_filename = "-"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v25-apple-macosx13.0.0"

@first.constant = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
@count.constant = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
@gate.constant = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@first = internal addrspace(2) global i32 0, align 4
@after = internal addrspace(2) global i32 0, align 4
@far = internal addrspace(2) global i32 0, align 4
@farther = internal addrspace(2) global i32 0, align 4
@count = internal addrspace(2) global i32 0, align 4
@gate = internal addrspace(2) global i8 0, align 1
@gate.predicate = internal addrspace(2) global i8 0, align 1
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @initialize, ptr null }]

; Function Attrs: mustprogress nounwind willreturn
define internal void @initialize() #0 section "air.static_init" {
  %1 = load i32, ptr addrspace(2) @first.constant, align 4
  store i32 %1, ptr addrspace(2) @first, align 4
  %2 = add i32 %1, 8
  store i32 %2, ptr addrspace(2) @after, align 4
  %3 = add i32 %1, 32
  store i32 %3, ptr addrspace(2) @far, align 4
  %4 = add i32 %1, 40
  store i32 %4, ptr addrspace(2) @farther, align 4
  %5 = load i32, ptr addrspace(2) @count.constant, align 4
  store i32 %5, ptr addrspace(2) @count, align 4
  %6 = load i8, ptr addrspace(2) @gate.constant, align 1
  store i8 %6, ptr addrspace(2) @gate, align 1
  %7 = tail call i8 @air.normalize_function_constant_predicate.i8(i8 %6) #1
  store i8 %7, ptr addrspace(2) @gate.predicate, align 1
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
define void @counted_buffers(ptr addrspace(1) "air-buffer-no-alias" %out, ptr readonly captures(none) %tables, ptr readonly captures(none) %gated_tables, ptr readonly captures(none) %unused, ptr readonly captures(none) %gated_unused, i32 %at) #0 {
  %count.held = load i32, ptr addrspace(2) @count, align 4
  %count.few = icmp ult i32 %count.held, 4
  %count.read = select i1 %count.few, i32 %count.held, i32 4
  %gate.held = load i8, ptr addrspace(2) @gate, align 1
  %gated = icmp ne i8 %gate.held, 0
  %at.wide = zext i32 %at to i64
  %at.four = add i32 %at, 4
  %at.last = zext i32 %at.four to i64
  br label %one

one:                                              ; preds = %0
  %one.none = icmp eq i32 %count.read, 0
  br i1 %one.none, label %one.end, label %one.body

one.body:                                         ; preds = %one.body, %one
  %one.n = phi i32 [ 0, %one ], [ %one.next, %one.body ]
  %one.sum = phi i32 [ 0, %one ], [ %one.new, %one.body ]
  %one.at = zext i32 %one.n to i64
  %one.slot = getelementptr inbounds ptr addrspace(1), ptr %tables, i64 %one.at
  %one.bytes = load ptr addrspace(1), ptr %one.slot, align 8
  %one.words = bitcast ptr addrspace(1) %one.bytes to ptr addrspace(1)
  %one.from = getelementptr inbounds i32, ptr addrspace(1) %one.words, i64 %at.wide
  %one.word = load i32, ptr addrspace(1) %one.from, align 4
  %one.new = add i32 %one.sum, %one.word
  %one.to = getelementptr inbounds i32, ptr addrspace(1) %one.words, i64 %at.last
  store i32 %one.new, ptr addrspace(1) %one.to, align 4
  %one.next = add i32 %one.n, 1
  %one.done = icmp eq i32 %one.next, %count.read
  br i1 %one.done, label %one.end, label %one.body

one.end:                                          ; preds = %one.body, %one
  %one.all = phi i32 [ 0, %one ], [ %one.new, %one.body ]
  br i1 %gated, label %two, label %end

two:                                              ; preds = %one.end
  %two.none = icmp eq i32 %count.read, 0
  br i1 %two.none, label %two.end, label %two.body

two.body:                                         ; preds = %two.body, %two
  %two.n = phi i32 [ 0, %two ], [ %two.next, %two.body ]
  %two.sum = phi i32 [ %one.all, %two ], [ %two.new, %two.body ]
  %two.at = zext i32 %two.n to i64
  %two.slot = getelementptr inbounds ptr addrspace(1), ptr %gated_tables, i64 %two.at
  %two.bytes = load ptr addrspace(1), ptr %two.slot, align 8
  %two.words = bitcast ptr addrspace(1) %two.bytes to ptr addrspace(1)
  %two.from = getelementptr inbounds i32, ptr addrspace(1) %two.words, i64 %at.wide
  %two.word = load i32, ptr addrspace(1) %two.from, align 4
  %two.new = add i32 %two.sum, %two.word
  %two.to = getelementptr inbounds i32, ptr addrspace(1) %two.words, i64 %at.last
  store i32 %two.new, ptr addrspace(1) %two.to, align 4
  %two.next = add i32 %two.n, 1
  %two.done = icmp eq i32 %two.next, %count.read
  br i1 %two.done, label %two.end, label %two.body

two.end:                                          ; preds = %two.body, %two
  %two.all = phi i32 [ %one.all, %two ], [ %two.new, %two.body ]
  br label %end

end:                                              ; preds = %two.end, %one.end
  %sum = phi i32 [ %one.all, %one.end ], [ %two.all, %two.end ]
  %to = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %at.wide
  store i32 %sum, ptr addrspace(1) %to, align 4
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
define void @counted_textures(ptr addrspace(1) writeonly captures(none) "air-buffer-no-alias" %out, ptr readonly captures(none) %sampled, ptr readonly captures(none) %placed, ptr readonly captures(none) %gated_sampled, ptr readonly captures(none) %gated_placed, ptr readonly captures(none) %gated_read, <2 x i32> %at) #0 {
  %count.held = load i32, ptr addrspace(2) @count, align 4
  %count.few = icmp ult i32 %count.held, 4
  %count.read = select i1 %count.few, i32 %count.held, i32 4
  %gate.held = load i8, ptr addrspace(2) @gate, align 1
  %gated = icmp ne i8 %gate.held, 0
  br label %one

one:                                              ; preds = %0
  %one.none = icmp eq i32 %count.read, 0
  br i1 %one.none, label %one.end, label %one.body

one.body:                                         ; preds = %one.body, %one
  %one.n = phi i32 [ 0, %one ], [ %one.next, %one.body ]
  %one.sum = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  %one.at = zext i32 %one.n to i64
  %one.slot = getelementptr inbounds ptr addrspace(1), ptr %sampled, i64 %one.at
  %one.texture = load ptr addrspace(1), ptr %one.slot, align 8
  %one.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %one.texture, <2 x i32> %at, i32 0, i32 0) #2
  %one.texel = extractvalue { <4 x float>, i8 } %one.read, 0
  %one.new = fadd fast <4 x float> %one.sum, %one.texel
  %one.next = add i32 %one.n, 1
  %one.done = icmp eq i32 %one.next, %count.read
  br i1 %one.done, label %one.end, label %one.body

one.end:                                          ; preds = %one.body, %one
  %one.all = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  br label %two

two:                                              ; preds = %one.end
  %two.none = icmp eq i32 %count.read, 0
  br i1 %two.none, label %two.end, label %two.body

two.body:                                         ; preds = %two.body, %two
  %two.n = phi i32 [ 0, %two ], [ %two.next, %two.body ]
  %two.sum = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  %two.at = zext i32 %two.n to i64
  %two.slot = getelementptr inbounds ptr addrspace(1), ptr %placed, i64 %two.at
  %two.texture = load ptr addrspace(1), ptr %two.slot, align 8
  %two.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %two.texture, <2 x i32> %at, i32 0, i32 0) #2
  %two.texel = extractvalue { <4 x float>, i8 } %two.read, 0
  %two.new = fadd fast <4 x float> %two.sum, %two.texel
  %two.next = add i32 %two.n, 1
  %two.done = icmp eq i32 %two.next, %count.read
  br i1 %two.done, label %two.end, label %two.body

two.end:                                          ; preds = %two.body, %two
  %two.all = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  br i1 %gated, label %three, label %end

three:                                            ; preds = %two.end
  %three.none = icmp eq i32 %count.read, 0
  br i1 %three.none, label %three.end, label %three.body

three.body:                                       ; preds = %three.body, %three
  %three.n = phi i32 [ 0, %three ], [ %three.next, %three.body ]
  %three.sum = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  %three.at = zext i32 %three.n to i64
  %three.slot = getelementptr inbounds ptr addrspace(1), ptr %gated_sampled, i64 %three.at
  %three.texture = load ptr addrspace(1), ptr %three.slot, align 8
  %three.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %three.texture, <2 x i32> %at, i32 0, i32 0) #2
  %three.texel = extractvalue { <4 x float>, i8 } %three.read, 0
  %three.new = fadd fast <4 x float> %three.sum, %three.texel
  %three.next = add i32 %three.n, 1
  %three.done = icmp eq i32 %three.next, %count.read
  br i1 %three.done, label %three.end, label %three.body

three.end:                                        ; preds = %three.body, %three
  %three.all = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  br label %four

four:                                             ; preds = %three.end
  %four.none = icmp eq i32 %count.read, 0
  br i1 %four.none, label %four.end, label %four.body

four.body:                                        ; preds = %four.body, %four
  %four.n = phi i32 [ 0, %four ], [ %four.next, %four.body ]
  %four.sum = phi <4 x float> [ %three.all, %four ], [ %four.new, %four.body ]
  %four.at = zext i32 %four.n to i64
  %four.slot = getelementptr inbounds ptr addrspace(1), ptr %gated_placed, i64 %four.at
  %four.texture = load ptr addrspace(1), ptr %four.slot, align 8
  %four.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %four.texture, <2 x i32> %at, i32 0, i32 0) #2
  %four.texel = extractvalue { <4 x float>, i8 } %four.read, 0
  %four.new = fadd fast <4 x float> %four.sum, %four.texel
  %four.next = add i32 %four.n, 1
  %four.done = icmp eq i32 %four.next, %count.read
  br i1 %four.done, label %four.end, label %four.body

four.end:                                         ; preds = %four.body, %four
  %four.all = phi <4 x float> [ %three.all, %four ], [ %four.new, %four.body ]
  br label %five

five:                                             ; preds = %four.end
  %five.none = icmp eq i32 %count.read, 0
  br i1 %five.none, label %five.end, label %five.body

five.body:                                        ; preds = %five.body, %five
  %five.n = phi i32 [ 0, %five ], [ %five.next, %five.body ]
  %five.sum = phi <4 x float> [ %four.all, %five ], [ %five.new, %five.body ]
  %five.at = zext i32 %five.n to i64
  %five.slot = getelementptr inbounds ptr addrspace(1), ptr %gated_read, i64 %five.at
  %five.texture = load ptr addrspace(1), ptr %five.slot, align 8
  %five.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %five.texture, <2 x i32> %at, i32 0, i32 1) #2
  %five.texel = extractvalue { <4 x float>, i8 } %five.read, 0
  %five.new = fadd fast <4 x float> %five.sum, %five.texel
  %five.next = add i32 %five.n, 1
  %five.done = icmp eq i32 %five.next, %count.read
  br i1 %five.done, label %five.end, label %five.body

five.end:                                         ; preds = %five.body, %five
  %five.all = phi <4 x float> [ %four.all, %five ], [ %five.new, %five.body ]
  br label %end

end:                                              ; preds = %five.end, %two.end
  %sum = phi <4 x float> [ %two.all, %two.end ], [ %five.all, %five.end ]
  %at.y = extractelement <2 x i32> %at, i64 1
  %at.x = extractelement <2 x i32> %at, i64 0
  %at.row = shl i32 %at.y, 2
  %at.one = add i32 %at.row, %at.x
  %at.wide = zext i32 %at.one to i64
  %to = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %at.wide
  store <4 x float> %sum, ptr addrspace(1) %to, align 16
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
define void @counted_writes(ptr addrspace(1) writeonly captures(none) "air-buffer-no-alias" %out, ptr readonly captures(none) %written, ptr readonly captures(none) %gated_written, ptr readonly captures(none) %gated_fixed, ptr readonly captures(none) %unused_written, ptr readonly captures(none) %unused_sampled, <2 x i32> %at) #0 {
  %count.held = load i32, ptr addrspace(2) @count, align 4
  %count.few = icmp ult i32 %count.held, 4
  %count.read = select i1 %count.few, i32 %count.held, i32 4
  %gate.held = load i8, ptr addrspace(2) @gate, align 1
  %gated = icmp ne i8 %gate.held, 0
  br label %one

one:                                              ; preds = %0
  %one.none = icmp eq i32 %count.read, 0
  br i1 %one.none, label %one.end, label %one.body

one.body:                                         ; preds = %one.body, %one
  %one.n = phi i32 [ 0, %one ], [ %one.next, %one.body ]
  %one.sum = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  %one.at = zext i32 %one.n to i64
  %one.slot = getelementptr inbounds ptr addrspace(1), ptr %written, i64 %one.at
  %one.texture = load ptr addrspace(1), ptr %one.slot, align 8
  %one.new = fadd fast <4 x float> %one.sum, <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) captures(none) %one.texture, <2 x i32> %at, <4 x float> %one.new, i32 0, i32 2) #3
  %one.next = add i32 %one.n, 1
  %one.done = icmp eq i32 %one.next, %count.read
  br i1 %one.done, label %one.end, label %one.body

one.end:                                          ; preds = %one.body, %one
  %one.all = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  br i1 %gated, label %two, label %end

two:                                              ; preds = %one.end
  %two.none = icmp eq i32 %count.read, 0
  br i1 %two.none, label %two.end, label %two.body

two.body:                                         ; preds = %two.body, %two
  %two.n = phi i32 [ 0, %two ], [ %two.next, %two.body ]
  %two.sum = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  %two.at = zext i32 %two.n to i64
  %two.slot = getelementptr inbounds ptr addrspace(1), ptr %gated_written, i64 %two.at
  %two.texture = load ptr addrspace(1), ptr %two.slot, align 8
  %two.new = fadd fast <4 x float> %two.sum, <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) captures(none) %two.texture, <2 x i32> %at, <4 x float> %two.new, i32 0, i32 2) #3
  %two.next = add i32 %two.n, 1
  %two.done = icmp eq i32 %two.next, %count.read
  br i1 %two.done, label %two.end, label %two.body

two.end:                                          ; preds = %two.body, %two
  %two.all = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  br label %three

three:                                            ; preds = %two.end
  %three.none = icmp eq i32 %count.read, 0
  br i1 %three.none, label %three.end, label %three.body

three.body:                                       ; preds = %three.body, %three
  %three.n = phi i32 [ 0, %three ], [ %three.next, %three.body ]
  %three.sum = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  %three.at = zext i32 %three.n to i64
  %three.slot = getelementptr inbounds ptr addrspace(1), ptr %gated_fixed, i64 %three.at
  %three.texture = load ptr addrspace(1), ptr %three.slot, align 8
  %three.new = fadd fast <4 x float> %three.sum, <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) captures(none) %three.texture, <2 x i32> %at, <4 x float> %three.new, i32 0, i32 2) #3
  %three.next = add i32 %three.n, 1
  %three.done = icmp eq i32 %three.next, %count.read
  br i1 %three.done, label %three.end, label %three.body

three.end:                                        ; preds = %three.body, %three
  %three.all = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  br label %end

end:                                              ; preds = %three.end, %one.end
  %sum = phi <4 x float> [ %one.all, %one.end ], [ %three.all, %three.end ]
  %at.y = extractelement <2 x i32> %at, i64 1
  %at.x = extractelement <2 x i32> %at, i64 0
  %at.row = shl i32 %at.y, 2
  %at.one = add i32 %at.row, %at.x
  %at.wide = zext i32 %at.one to i64
  %to = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %at.wide
  store <4 x float> %sum, ptr addrspace(1) %to, align 16
  ret void
}

; Function Attrs: nounwind willreturn memory(none)
declare i8 @air.normalize_function_constant_predicate.i8(i8) #1

; Function Attrs: nounwind willreturn memory(argmem: read)
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none), <2 x i32>, i32, i32) #2

; Function Attrs: nounwind willreturn memory(argmem: readwrite)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1) captures(none), <2 x i32>, <4 x float>, i32, i32) #3

attributes #0 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "unsafe-fp-math"="true" }
attributes #1 = { nounwind willreturn memory(none) }
attributes #2 = { nounwind willreturn memory(argmem: read) }
attributes #3 = { nounwind willreturn memory(argmem: readwrite) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6}
!air.kernel = !{!7, !17, !26}
!air.compile_options = !{!33, !34, !35}
!air.function_constants = !{!36, !37, !38}
!air.version = !{!39}
!air.language_version = !{!40}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"air.max_device_buffers", i32 31}
!2 = !{i32 7, !"air.max_constant_buffers", i32 31}
!3 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!4 = !{i32 7, !"air.max_textures", i32 128}
!5 = !{i32 7, !"air.max_read_write_textures", i32 8}
!6 = !{i32 7, !"air.max_samplers", i32 16}
!7 = !{ptr @counted_buffers, !8, !9}
!8 = !{}
!9 = !{!10, !11, !12, !14, !15, !16}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!11 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, ptr addrspace(2) @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"tables"}
!12 = !{i32 2, !"air.function_constant", !13, !"air.buffer", !"air.location_index", i32 8, ptr addrspace(2) @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"gated_tables"}
!13 = !{ptr addrspace(2) @gate.predicate, !"bool", !"gate"}
!14 = !{i32 3, !"air.buffer", !"air.location_index", i32 16, ptr addrspace(2) @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"unused", !"air.arg_unused"}
!15 = !{i32 4, !"air.function_constant", !13, !"air.buffer", !"air.location_index", i32 20, ptr addrspace(2) @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"gated_unused", !"air.arg_unused"}
!16 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}
!17 = !{ptr @counted_textures, !8, !18}
!18 = !{!19, !20, !21, !22, !23, !24, !25}
!19 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!20 = !{i32 1, !"air.texture", !"air.location_index", i32 0, ptr addrspace(2) @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"sampled"}
!21 = !{i32 2, !"air.texture", !"air.location_index", ptr addrspace(2) @first, ptr addrspace(2) @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"placed"}
!22 = !{i32 3, !"air.function_constant", !13, !"air.texture", !"air.location_index", i32 24, ptr addrspace(2) @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"gated_sampled"}
!23 = !{i32 4, !"air.function_constant", !13, !"air.texture", !"air.location_index", ptr addrspace(2) @after, ptr addrspace(2) @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"gated_placed"}
!24 = !{i32 5, !"air.function_constant", !13, !"air.texture", !"air.location_index", i32 32, ptr addrspace(2) @count, !"air.read", !"air.arg_type_name", !"array_ref<texture2d<float, read>>", !"air.arg_name", !"gated_read"}
!25 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"at"}
!26 = !{ptr @counted_writes, !8, !27}
!27 = !{!19, !28, !29, !30, !31, !32, !25}
!28 = !{i32 1, !"air.texture", !"air.location_index", ptr addrspace(2) @first, ptr addrspace(2) @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"written"}
!29 = !{i32 2, !"air.function_constant", !13, !"air.texture", !"air.location_index", ptr addrspace(2) @after, ptr addrspace(2) @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"gated_written"}
!30 = !{i32 3, !"air.function_constant", !13, !"air.texture", !"air.location_index", i32 24, ptr addrspace(2) @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"gated_fixed"}
!31 = !{i32 4, !"air.function_constant", !13, !"air.texture", !"air.location_index", ptr addrspace(2) @far, ptr addrspace(2) @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"unused_written", !"air.arg_unused"}
!32 = !{i32 5, !"air.function_constant", !13, !"air.texture", !"air.location_index", ptr addrspace(2) @farther, ptr addrspace(2) @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"unused_sampled", !"air.arg_unused"}
!33 = !{!"air.compile.denorms_disable"}
!34 = !{!"air.compile.fast_math_enable"}
!35 = !{!"air.compile.framebuffer_fetch_enable"}
!36 = !{ptr addrspace(2) @first.constant, !"uint", !"first", i32 0}
!37 = !{ptr addrspace(2) @count.constant, !"uint", !"count", i32 1}
!38 = !{ptr addrspace(2) @gate.constant, !"bool", !"gate", i32 2}
!39 = !{i32 2, i32 5, i32 0}
!40 = !{!"Metal", i32 3, i32 0, i32 0}
