; Owned synthetic fixture: a fragment function that reads an interpolant at an offset and at a
; sample inside a branch and inside a loop with a per-invocation trip count, where the quad's
; other invocations may be elsewhere. Not derived from a third-party metallib.
source_filename = "fragment_interpolate_in_branch_and_loop.ll"
target triple = "air64-apple-macosx14.0.0"

define <4 x float> @interpolate_in_branch_and_loop(ptr addrspace(1) %color, ptr addrspace(2) %trips) {
entry:
  %n = load i32, ptr addrspace(2) %trips, align 4
  %odd = and i32 %n, 1
  %is_odd = icmp ne i32 %odd, 0
  br i1 %is_odd, label %branch, label %loop

branch:
  %b = call <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1) %color, <2 x float> <float 2.500000e-01, float -2.500000e-01>)
  br label %done

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %sum, %loop ]
  %s = call <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1) %color, i32 0)
  %sum = fadd <4 x float> %acc, %s
  %next = add i32 %i, 1
  %again = icmp ult i32 %next, %n
  br i1 %again, label %loop, label %done

done:
  %r = phi <4 x float> [ %b, %branch ], [ %sum, %loop ]
  ret <4 x float> %r
}

declare <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1), <2 x float>)
declare <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1), i32)

!air.fragment = !{!0}
!0 = !{ptr @interpolate_in_branch_and_loop, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!5 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"trips"}
