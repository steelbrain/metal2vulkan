; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "fragment_interpolate_in_branch_and_loop.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define <4 x float> @"interpolate_in_branch_and_loop"(i8 addrspace(1)* %"color", i32 addrspace(2)* %"trips") {

"entry":
  %0 = load i32, i32 addrspace(2)* %"trips", align 4
  %1 = and i32 %0, 1
  %2 = icmp ne i32 %1, 0
  br i1 %2, label %"branch", label %"loop"

"branch":
  %3 = call <4 x float> (i8 addrspace(1)*, <2 x float>) @"air.interpolate_offset_perspective.v4f32"(i8 addrspace(1)* %"color", <2 x float> <float 0x3FD0000000000000, float 0xBFD0000000000000>)
  br label %"done"

"loop":
  %4 = phi i32 [ 0, %"entry" ], [ %8, %"loop" ]
  %5 = phi <4 x float> [ zeroinitializer, %"entry" ], [ %7, %"loop" ]
  %6 = call <4 x float> (i8 addrspace(1)*, i32) @"air.interpolate_sample_perspective.v4f32"(i8 addrspace(1)* %"color", i32 0)
  %7 = fadd <4 x float> %5, %6
  %8 = add i32 %4, 1
  %9 = icmp ult i32 %8, %0
  br i1 %9, label %"loop", label %"done"

"done":
  %10 = phi <4 x float> [ %3, %"branch" ], [ %7, %"loop" ]
  ret <4 x float> %10
}

declare <4 x float> @"air.interpolate_offset_perspective.v4f32"(i8 addrspace(1)*, <2 x float>)

declare <4 x float> @"air.interpolate_sample_perspective.v4f32"(i8 addrspace(1)*, i32)

!air.fragment = !{!29}
!24 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!25 = !{!24}
!26 = !{i32 0, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!27 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"trips"}
!28 = !{!26, !27}
!29 = !{<4 x float> (i8 addrspace(1)*, i32 addrspace(2)*)* @"interpolate_in_branch_and_loop", !25, !28}
!air.version = !{!30}
!30 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!31}
!31 = !{!"Metal", i32 3, i32 1, i32 0}
