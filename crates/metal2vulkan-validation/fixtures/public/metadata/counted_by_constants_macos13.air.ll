; Written by hand, not compiled: the tables of buffers and of textures whose length, and whose first
; place, is a function constant, as the metadata of Metal's own libraries states them. The compiler
; that ships names no such argument (`array_ref` with a size of its own). `xcrun metal-as` of this
; text, disassembled, is counted_by_constants_macos13.ll.
;
; Constants: 0 is the first place, 1 the count (4 at most is read), 2 the gate.
source_filename = "-"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v25-apple-macosx13.0.0"

%struct._texture_2d_t = type opaque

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
@llvm.global_ctors = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @initialize, i8* null }]

; `after`, `far` and `farther` are 8, 32 and 40 places behind `first`.
define internal void @initialize() #0 section "air.static_init" {
  %1 = load i32, i32 addrspace(2)* @first.constant, align 4
  store i32 %1, i32 addrspace(2)* @first, align 4
  %2 = add i32 %1, 8
  store i32 %2, i32 addrspace(2)* @after, align 4
  %3 = add i32 %1, 32
  store i32 %3, i32 addrspace(2)* @far, align 4
  %4 = add i32 %1, 40
  store i32 %4, i32 addrspace(2)* @farther, align 4
  %5 = load i32, i32 addrspace(2)* @count.constant, align 4
  store i32 %5, i32 addrspace(2)* @count, align 4
  %6 = load i8, i8 addrspace(2)* @gate.constant, align 1
  store i8 %6, i8 addrspace(2)* @gate, align 1
  %7 = tail call i8 @air.normalize_function_constant_predicate.i8(i8 %6) #1
  store i8 %7, i8 addrspace(2)* @gate.predicate, align 1
  ret void
}

; Adds up word `at` of each buffer of the tables, and leaves each sum on the way in word 4 + `at` of
; the buffer it reached.
define void @counted_buffers(i32 addrspace(1)* "air-buffer-no-alias" %out, i8 addrspace(1)** nocapture readonly %tables, i8 addrspace(1)** nocapture readonly %gated_tables, i8 addrspace(1)** nocapture readonly %unused, i8 addrspace(1)** nocapture readonly %gated_unused, i32 %at) #0 {
  %count.held = load i32, i32 addrspace(2)* @count, align 4
  %count.few = icmp ult i32 %count.held, 4
  %count.read = select i1 %count.few, i32 %count.held, i32 4
  %gate.held = load i8, i8 addrspace(2)* @gate, align 1
  %gated = icmp ne i8 %gate.held, 0
  %at.wide = zext i32 %at to i64
  %at.four = add i32 %at, 4
  %at.last = zext i32 %at.four to i64
  br label %one

one:
  %one.none = icmp eq i32 %count.read, 0
  br i1 %one.none, label %one.end, label %one.body

one.body:
  %one.n = phi i32 [ 0, %one ], [ %one.next, %one.body ]
  %one.sum = phi i32 [ 0, %one ], [ %one.new, %one.body ]
  %one.at = zext i32 %one.n to i64
  %one.slot = getelementptr inbounds i8 addrspace(1)*, i8 addrspace(1)** %tables, i64 %one.at
  %one.bytes = load i8 addrspace(1)*, i8 addrspace(1)** %one.slot, align 8
  %one.words = bitcast i8 addrspace(1)* %one.bytes to i32 addrspace(1)*
  %one.from = getelementptr inbounds i32, i32 addrspace(1)* %one.words, i64 %at.wide
  %one.word = load i32, i32 addrspace(1)* %one.from, align 4
  %one.new = add i32 %one.sum, %one.word
  %one.to = getelementptr inbounds i32, i32 addrspace(1)* %one.words, i64 %at.last
  store i32 %one.new, i32 addrspace(1)* %one.to, align 4
  %one.next = add i32 %one.n, 1
  %one.done = icmp eq i32 %one.next, %count.read
  br i1 %one.done, label %one.end, label %one.body

one.end:
  %one.all = phi i32 [ 0, %one ], [ %one.new, %one.body ]
  br i1 %gated, label %two, label %end

two:
  %two.none = icmp eq i32 %count.read, 0
  br i1 %two.none, label %two.end, label %two.body

two.body:
  %two.n = phi i32 [ 0, %two ], [ %two.next, %two.body ]
  %two.sum = phi i32 [ %one.all, %two ], [ %two.new, %two.body ]
  %two.at = zext i32 %two.n to i64
  %two.slot = getelementptr inbounds i8 addrspace(1)*, i8 addrspace(1)** %gated_tables, i64 %two.at
  %two.bytes = load i8 addrspace(1)*, i8 addrspace(1)** %two.slot, align 8
  %two.words = bitcast i8 addrspace(1)* %two.bytes to i32 addrspace(1)*
  %two.from = getelementptr inbounds i32, i32 addrspace(1)* %two.words, i64 %at.wide
  %two.word = load i32, i32 addrspace(1)* %two.from, align 4
  %two.new = add i32 %two.sum, %two.word
  %two.to = getelementptr inbounds i32, i32 addrspace(1)* %two.words, i64 %at.last
  store i32 %two.new, i32 addrspace(1)* %two.to, align 4
  %two.next = add i32 %two.n, 1
  %two.done = icmp eq i32 %two.next, %count.read
  br i1 %two.done, label %two.end, label %two.body

two.end:
  %two.all = phi i32 [ %one.all, %two ], [ %two.new, %two.body ]
  br label %end

end:
  %sum = phi i32 [ %one.all, %one.end ], [ %two.all, %two.end ]
  %to = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %at.wide
  store i32 %sum, i32 addrspace(1)* %to, align 4
  ret void
}

; Adds up the texel at `at` of each texture of the tables.
define void @counted_textures(<4 x float> addrspace(1)* nocapture writeonly "air-buffer-no-alias" %out, %struct._texture_2d_t addrspace(1)** nocapture readonly %sampled, %struct._texture_2d_t addrspace(1)** nocapture readonly %placed, %struct._texture_2d_t addrspace(1)** nocapture readonly %gated_sampled, %struct._texture_2d_t addrspace(1)** nocapture readonly %gated_placed, %struct._texture_2d_t addrspace(1)** nocapture readonly %gated_read, <2 x i32> %at) #0 {
  %count.held = load i32, i32 addrspace(2)* @count, align 4
  %count.few = icmp ult i32 %count.held, 4
  %count.read = select i1 %count.few, i32 %count.held, i32 4
  %gate.held = load i8, i8 addrspace(2)* @gate, align 1
  %gated = icmp ne i8 %gate.held, 0
  br label %one

one:
  %one.none = icmp eq i32 %count.read, 0
  br i1 %one.none, label %one.end, label %one.body

one.body:
  %one.n = phi i32 [ 0, %one ], [ %one.next, %one.body ]
  %one.sum = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  %one.at = zext i32 %one.n to i64
  %one.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %sampled, i64 %one.at
  %one.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %one.slot, align 8
  %one.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %one.texture, <2 x i32> %at, i32 0, i32 0) #3
  %one.texel = extractvalue { <4 x float>, i8 } %one.read, 0
  %one.new = fadd fast <4 x float> %one.sum, %one.texel
  %one.next = add i32 %one.n, 1
  %one.done = icmp eq i32 %one.next, %count.read
  br i1 %one.done, label %one.end, label %one.body

one.end:
  %one.all = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  br label %two

two:
  %two.none = icmp eq i32 %count.read, 0
  br i1 %two.none, label %two.end, label %two.body

two.body:
  %two.n = phi i32 [ 0, %two ], [ %two.next, %two.body ]
  %two.sum = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  %two.at = zext i32 %two.n to i64
  %two.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %placed, i64 %two.at
  %two.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %two.slot, align 8
  %two.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %two.texture, <2 x i32> %at, i32 0, i32 0) #3
  %two.texel = extractvalue { <4 x float>, i8 } %two.read, 0
  %two.new = fadd fast <4 x float> %two.sum, %two.texel
  %two.next = add i32 %two.n, 1
  %two.done = icmp eq i32 %two.next, %count.read
  br i1 %two.done, label %two.end, label %two.body

two.end:
  %two.all = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  br i1 %gated, label %three, label %end

three:
  %three.none = icmp eq i32 %count.read, 0
  br i1 %three.none, label %three.end, label %three.body

three.body:
  %three.n = phi i32 [ 0, %three ], [ %three.next, %three.body ]
  %three.sum = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  %three.at = zext i32 %three.n to i64
  %three.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %gated_sampled, i64 %three.at
  %three.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %three.slot, align 8
  %three.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %three.texture, <2 x i32> %at, i32 0, i32 0) #3
  %three.texel = extractvalue { <4 x float>, i8 } %three.read, 0
  %three.new = fadd fast <4 x float> %three.sum, %three.texel
  %three.next = add i32 %three.n, 1
  %three.done = icmp eq i32 %three.next, %count.read
  br i1 %three.done, label %three.end, label %three.body

three.end:
  %three.all = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  br label %four

four:
  %four.none = icmp eq i32 %count.read, 0
  br i1 %four.none, label %four.end, label %four.body

four.body:
  %four.n = phi i32 [ 0, %four ], [ %four.next, %four.body ]
  %four.sum = phi <4 x float> [ %three.all, %four ], [ %four.new, %four.body ]
  %four.at = zext i32 %four.n to i64
  %four.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %gated_placed, i64 %four.at
  %four.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %four.slot, align 8
  %four.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %four.texture, <2 x i32> %at, i32 0, i32 0) #3
  %four.texel = extractvalue { <4 x float>, i8 } %four.read, 0
  %four.new = fadd fast <4 x float> %four.sum, %four.texel
  %four.next = add i32 %four.n, 1
  %four.done = icmp eq i32 %four.next, %count.read
  br i1 %four.done, label %four.end, label %four.body

four.end:
  %four.all = phi <4 x float> [ %three.all, %four ], [ %four.new, %four.body ]
  br label %five

five:
  %five.none = icmp eq i32 %count.read, 0
  br i1 %five.none, label %five.end, label %five.body

five.body:
  %five.n = phi i32 [ 0, %five ], [ %five.next, %five.body ]
  %five.sum = phi <4 x float> [ %four.all, %five ], [ %five.new, %five.body ]
  %five.at = zext i32 %five.n to i64
  %five.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %gated_read, i64 %five.at
  %five.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %five.slot, align 8
  %five.read = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly %five.texture, <2 x i32> %at, i32 0, i32 1) #3
  %five.texel = extractvalue { <4 x float>, i8 } %five.read, 0
  %five.new = fadd fast <4 x float> %five.sum, %five.texel
  %five.next = add i32 %five.n, 1
  %five.done = icmp eq i32 %five.next, %count.read
  br i1 %five.done, label %five.end, label %five.body

five.end:
  %five.all = phi <4 x float> [ %four.all, %five ], [ %five.new, %five.body ]
  br label %end

end:
  %sum = phi <4 x float> [ %two.all, %two.end ], [ %five.all, %five.end ]
  %at.y = extractelement <2 x i32> %at, i64 1
  %at.x = extractelement <2 x i32> %at, i64 0
  %at.row = shl i32 %at.y, 2
  %at.one = add i32 %at.row, %at.x
  %at.wide = zext i32 %at.one to i64
  %to = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i64 %at.wide
  store <4 x float> %sum, <4 x float> addrspace(1)* %to, align 16
  ret void
}

; Writes a texel of its own into each texture of the tables, one after another.
define void @counted_writes(<4 x float> addrspace(1)* nocapture writeonly "air-buffer-no-alias" %out, %struct._texture_2d_t addrspace(1)** nocapture readonly %written, %struct._texture_2d_t addrspace(1)** nocapture readonly %gated_written, %struct._texture_2d_t addrspace(1)** nocapture readonly %gated_fixed, %struct._texture_2d_t addrspace(1)** nocapture readonly %unused_written, %struct._texture_2d_t addrspace(1)** nocapture readonly %unused_sampled, <2 x i32> %at) #0 {
  %count.held = load i32, i32 addrspace(2)* @count, align 4
  %count.few = icmp ult i32 %count.held, 4
  %count.read = select i1 %count.few, i32 %count.held, i32 4
  %gate.held = load i8, i8 addrspace(2)* @gate, align 1
  %gated = icmp ne i8 %gate.held, 0
  br label %one

one:
  %one.none = icmp eq i32 %count.read, 0
  br i1 %one.none, label %one.end, label %one.body

one.body:
  %one.n = phi i32 [ 0, %one ], [ %one.next, %one.body ]
  %one.sum = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  %one.at = zext i32 %one.n to i64
  %one.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %written, i64 %one.at
  %one.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %one.slot, align 8
  %one.new = fadd fast <4 x float> %one.sum, <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>
  tail call void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture %one.texture, <2 x i32> %at, <4 x float> %one.new, i32 0, i32 2) #4
  %one.next = add i32 %one.n, 1
  %one.done = icmp eq i32 %one.next, %count.read
  br i1 %one.done, label %one.end, label %one.body

one.end:
  %one.all = phi <4 x float> [ zeroinitializer, %one ], [ %one.new, %one.body ]
  br i1 %gated, label %two, label %end

two:
  %two.none = icmp eq i32 %count.read, 0
  br i1 %two.none, label %two.end, label %two.body

two.body:
  %two.n = phi i32 [ 0, %two ], [ %two.next, %two.body ]
  %two.sum = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  %two.at = zext i32 %two.n to i64
  %two.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %gated_written, i64 %two.at
  %two.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %two.slot, align 8
  %two.new = fadd fast <4 x float> %two.sum, <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>
  tail call void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture %two.texture, <2 x i32> %at, <4 x float> %two.new, i32 0, i32 2) #4
  %two.next = add i32 %two.n, 1
  %two.done = icmp eq i32 %two.next, %count.read
  br i1 %two.done, label %two.end, label %two.body

two.end:
  %two.all = phi <4 x float> [ %one.all, %two ], [ %two.new, %two.body ]
  br label %three

three:
  %three.none = icmp eq i32 %count.read, 0
  br i1 %three.none, label %three.end, label %three.body

three.body:
  %three.n = phi i32 [ 0, %three ], [ %three.next, %three.body ]
  %three.sum = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  %three.at = zext i32 %three.n to i64
  %three.slot = getelementptr inbounds %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %gated_fixed, i64 %three.at
  %three.texture = load %struct._texture_2d_t addrspace(1)*, %struct._texture_2d_t addrspace(1)** %three.slot, align 8
  %three.new = fadd fast <4 x float> %three.sum, <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>
  tail call void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture %three.texture, <2 x i32> %at, <4 x float> %three.new, i32 0, i32 2) #4
  %three.next = add i32 %three.n, 1
  %three.done = icmp eq i32 %three.next, %count.read
  br i1 %three.done, label %three.end, label %three.body

three.end:
  %three.all = phi <4 x float> [ %two.all, %three ], [ %three.new, %three.body ]
  br label %end

end:
  %sum = phi <4 x float> [ %one.all, %one.end ], [ %three.all, %three.end ]
  %at.y = extractelement <2 x i32> %at, i64 1
  %at.x = extractelement <2 x i32> %at, i64 0
  %at.row = shl i32 %at.y, 2
  %at.one = add i32 %at.row, %at.x
  %at.wide = zext i32 %at.one to i64
  %to = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i64 %at.wide
  store <4 x float> %sum, <4 x float> addrspace(1)* %to, align 16
  ret void
}

declare i8 @air.normalize_function_constant_predicate.i8(i8) #1
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly, <2 x i32>, i32, i32) #3
declare void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture, <2 x i32>, <4 x float>, i32, i32) #4

attributes #0 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "unsafe-fp-math"="true" }
attributes #1 = { nounwind readnone willreturn }
attributes #3 = { argmemonly nounwind readonly willreturn }
attributes #4 = { argmemonly nounwind willreturn }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6}
!air.kernel = !{!10, !20, !30}
!air.compile_options = !{!50, !51, !52}
!air.function_constants = !{!53, !54, !55}
!air.version = !{!56}
!air.language_version = !{!57}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"air.max_device_buffers", i32 31}
!2 = !{i32 7, !"air.max_constant_buffers", i32 31}
!3 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!4 = !{i32 7, !"air.max_textures", i32 128}
!5 = !{i32 7, !"air.max_read_write_textures", i32 8}
!6 = !{i32 7, !"air.max_samplers", i32 16}
!8 = !{}
!9 = !{i8 addrspace(2)* @gate.predicate, !"bool", !"gate"}
!10 = !{void (i32 addrspace(1)*, i8 addrspace(1)**, i8 addrspace(1)**, i8 addrspace(1)**, i8 addrspace(1)**, i32)* @counted_buffers, !8, !11}
!11 = !{!12, !13, !14, !15, !16, !17}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 addrspace(2)* @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"tables"}
!14 = !{i32 2, !"air.function_constant", !9, !"air.buffer", !"air.location_index", i32 8, i32 addrspace(2)* @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"gated_tables"}
!15 = !{i32 3, !"air.buffer", !"air.location_index", i32 16, i32 addrspace(2)* @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"unused", !"air.arg_unused"}
!16 = !{i32 4, !"air.function_constant", !9, !"air.buffer", !"air.location_index", i32 20, i32 addrspace(2)* @count, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"array_ref<void>", !"air.arg_name", !"gated_unused", !"air.arg_unused"}
!17 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}
!20 = !{void (<4 x float> addrspace(1)*, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, <2 x i32>)* @counted_textures, !8, !21}
!21 = !{!22, !23, !24, !25, !26, !27, !28}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!23 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 addrspace(2)* @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"sampled"}
!24 = !{i32 2, !"air.texture", !"air.location_index", i32 addrspace(2)* @first, i32 addrspace(2)* @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"placed"}
!25 = !{i32 3, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 24, i32 addrspace(2)* @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"gated_sampled"}
!26 = !{i32 4, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 addrspace(2)* @after, i32 addrspace(2)* @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"gated_placed"}
!27 = !{i32 5, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 32, i32 addrspace(2)* @count, !"air.read", !"air.arg_type_name", !"array_ref<texture2d<float, read>>", !"air.arg_name", !"gated_read"}
!28 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"at"}
!30 = !{void (<4 x float> addrspace(1)*, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, %struct._texture_2d_t addrspace(1)**, <2 x i32>)* @counted_writes, !8, !31}
!31 = !{!32, !33, !34, !35, !36, !37, !38}
!32 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!33 = !{i32 1, !"air.texture", !"air.location_index", i32 addrspace(2)* @first, i32 addrspace(2)* @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"written"}
!34 = !{i32 2, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 addrspace(2)* @after, i32 addrspace(2)* @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"gated_written"}
!35 = !{i32 3, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 24, i32 addrspace(2)* @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"gated_fixed"}
!36 = !{i32 4, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 addrspace(2)* @far, i32 addrspace(2)* @count, !"air.write", !"air.arg_type_name", !"array_ref<texture2d<float, write>>", !"air.arg_name", !"unused_written", !"air.arg_unused"}
!37 = !{i32 5, !"air.function_constant", !9, !"air.texture", !"air.location_index", i32 addrspace(2)* @farther, i32 addrspace(2)* @count, !"air.sample", !"air.arg_type_name", !"array_ref<texture2d<float, sample>>", !"air.arg_name", !"unused_sampled", !"air.arg_unused"}
!38 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"at"}
!50 = !{!"air.compile.denorms_disable"}
!51 = !{!"air.compile.fast_math_enable"}
!52 = !{!"air.compile.framebuffer_fetch_enable"}
!53 = !{i32 addrspace(2)* @first.constant, !"uint", !"first", i32 0}
!54 = !{i32 addrspace(2)* @count.constant, !"uint", !"count", i32 1}
!55 = !{i8 addrspace(2)* @gate.constant, !"bool", !"gate", i32 2}
!56 = !{i32 2, i32 5, i32 0}
!57 = !{!"Metal", i32 3, i32 0, i32 0}
