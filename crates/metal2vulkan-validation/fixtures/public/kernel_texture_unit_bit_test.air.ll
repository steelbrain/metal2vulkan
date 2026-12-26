; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_texture_unit_bit_test"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"kernel_texture_unit_bit_test"(i8 addrspace(1)* %"t5", i8 addrspace(1)* %"t7", i8 addrspace(1)* %"t8", i8 addrspace(2)* %"samp", i32 addrspace(1)* "air-buffer-no-alias" %"which", float addrspace(1)* "air-buffer-no-alias" %"out", i32 %"tid") convergent nounwind {

"entry":
  %0 = zext i32 %"tid" to i64
  %1 = getelementptr inbounds i32, i32 addrspace(1)* %"which", i64 %0
  %2 = load i32, i32 addrspace(1)* %1, align 4
  switch i32 %2, label %"pick" [ i32 5, label %"five" i32 29, label %"nine" ]

"five":
  br label %"pick"

"nine":
  br label %"pick"

"pick":
  %3 = phi i32 [ 5, %"entry" ], [ 7, %"five" ], [ 8, %"nine" ]
  %4 = phi i8 addrspace(1)* [ %"t5", %"entry" ], [ %"t7", %"five" ], [ %"t8", %"nine" ]
  %5 = zext i32 %3 to i64
  %6 = lshr i64 416, %5
  %7 = trunc i64 %6 to i1
  br i1 %7, label %"array", label %"cube"

"array":
  %8 = call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x float>, i32, i1, <2 x i32>, i1, float, float, i32) @"air.sample_texture_2d_array.v4f32"(i8 addrspace(1)* %4, i8 addrspace(2)* %"samp", <2 x float> <float 0x3FD0000000000000, float 0x3FE8000000000000>, i32 0, i1 true, <2 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  br label %"done"

"cube":
  %9 = call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <3 x float>, i1, float, float, i32) @"air.sample_texture_cube.v4f32"(i8 addrspace(1)* %4, i8 addrspace(2)* %"samp", <3 x float> <float 0x0000000000000000, float 0x0000000000000000, float 0x3FF0000000000000>, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  br label %"done"

"done":
  %10 = phi { <4 x float>, i8 } [ %8, %"array" ], [ %9, %"cube" ]
  %11 = extractvalue { <4 x float>, i8 } %10, 0
  %12 = extractelement <4 x float> %11, i64 0
  %13 = extractelement <4 x float> %11, i64 1
  %14 = fmul float %13, 0x4024000000000000
  %15 = fadd float %12, %14
  %16 = extractelement <4 x float> %11, i64 2
  %17 = fmul float %16, 0x4059000000000000
  %18 = fadd float %15, %17
  %19 = extractelement <4 x float> %11, i64 3
  %20 = fmul float %19, 0x408F400000000000
  %21 = fadd float %18, %20
  %22 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %0
  store float %21, float addrspace(1)* %22, align 4
  ret void
}

declare { <4 x float>, i8 } @"air.sample_texture_2d_array.v4f32"(i8 addrspace(1)*, i8 addrspace(2)*, <2 x float>, i32, i1, <2 x i32>, i1, float, float, i32) convergent argmemonly readonly nounwind willreturn

declare { <4 x float>, i8 } @"air.sample_texture_cube.v4f32"(i8 addrspace(1)*, i8 addrspace(2)*, <3 x float>, i1, float, float, i32) convergent argmemonly readonly nounwind willreturn

!air.kernel = !{!43}
!air.version = !{!44}
!air.language_version = !{!45}
!34 = !{}
!35 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d_array<float, sample>", !"air.arg_name", !"t5"}
!36 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d_array<float, sample>", !"air.arg_name", !"t7"}
!37 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d_array<float, sample>", !"air.arg_name", !"t8"}
!38 = !{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"samp"}
!39 = !{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"which"}
!40 = !{i32 5, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!41 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!42 = !{!35, !36, !37, !38, !39, !40, !41}
!43 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, i32 addrspace(1)*, float addrspace(1)*, i32)* @"kernel_texture_unit_bit_test", !34, !42}
!44 = !{i32 2, i32 6, i32 0}
!45 = !{!"Metal", i32 3, i32 0, i32 0}
