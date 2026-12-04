; Owned synthetic fixture: a vertex function that builds its return value in a stack slot, in the
; shape seen in modules Apple's Metal shader converter wrote: a store of zeroinitializer, element
; stores, one load of the whole struct. Written by hand; not derived from a third-party metallib.
source_filename = "vertex_stack_return_aggregate.ll"
target triple = "air64-apple-macosx14.0.0"

%struct.Out = type { <4 x float>, <2 x float> }

define %struct.Out @stack_return_vertex(<2 x float> %position, <2 x float> %uv) {
  %slot = alloca %struct.Out, align 16
  store %struct.Out zeroinitializer, ptr %slot, align 16
  %extended = shufflevector <2 x float> %position, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %clip = shufflevector <4 x float> %extended, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %p0 = getelementptr inbounds %struct.Out, ptr %slot, i32 0, i32 0
  store <4 x float> %clip, ptr %p0, align 16
  %p1 = getelementptr inbounds %struct.Out, ptr %slot, i32 0, i32 1
  store <2 x float> %uv, ptr %p1, align 8
  %whole = load %struct.Out, ptr %slot, align 16
  ret %struct.Out %whole
}

!air.vertex = !{!0}
!0 = !{ptr @stack_return_vertex, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"generated(2uvDv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"position"}
!6 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
