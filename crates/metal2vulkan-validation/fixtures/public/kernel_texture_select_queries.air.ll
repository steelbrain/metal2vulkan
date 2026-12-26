; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_texture_select_queries.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"__air_sampler_state" = internal addrspace(2) constant [2 x i64] [i64 34901797601017929, i64 0], align 8

define void @"texture_select_queries"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %2, i32 addrspace(2)* align 4 dereferenceable(4) readonly nocapture "air-buffer-no-alias" %3, i32 %4) local_unnamed_addr convergent nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = and i32 %4, 1
  %7 = load i32, i32 addrspace(2)* %3, align 4
  %8 = icmp eq i32 %6, %7
  %9 = select i1 %8, i8 addrspace(1)* %0, i8 addrspace(1)* %1
  %10 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_width_texture_2d"(i8 addrspace(1)* readonly nocapture %9, i32 0) argmemonly readonly nounwind willreturn
  %11 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %10) readnone nounwind willreturn
  %12 = shl i32 %4, 2
  %13 = zext i32 %12 to i64
  %14 = getelementptr inbounds float, float addrspace(1)* %2, i64 %13
  store float %11, float addrspace(1)* %14, align 4
  %15 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_height_texture_2d"(i8 addrspace(1)* readonly nocapture %9, i32 0) argmemonly readonly nounwind willreturn
  %16 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %15) readnone nounwind willreturn
  %17 = or i32 %12, 1
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds float, float addrspace(1)* %2, i64 %18
  store float %16, float addrspace(1)* %19, align 4
  %20 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %21 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %9, i8 addrspace(2)* %20, <2 x i32> <i32 1, i32 0>, <2 x i32> zeroinitializer, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %22 = extractvalue { <4 x float>, i8 } %21, 0
  %23 = extractelement <4 x float> %22, i64 0
  %24 = or i32 %12, 2
  %25 = zext i32 %24 to i64
  %26 = getelementptr inbounds float, float addrspace(1)* %2, i64 %25
  store float %23, float addrspace(1)* %26, align 4
  %27 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i1, <2 x i32>, i1, float, float, i32) @"air.sample_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %9, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> <float 0x3FE99999A0000000, float 0x3FD3333340000000>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %28 = extractvalue { <4 x float>, i8 } %27, 0
  %29 = extractelement <4 x float> %28, i64 0
  %30 = or i32 %12, 3
  %31 = zext i32 %30 to i64
  %32 = getelementptr inbounds float, float addrspace(1)* %2, i64 %31
  store float %29, float addrspace(1)* %32, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.get_width_texture_2d"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_height_texture_2d"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.sample_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!50, !51, !52, !53, !54, !55, !56, !57, !58}
!air.kernel = !{!66}
!air.compile_options = !{!67, !68, !69}
!air.sampler_states = !{!70}
!llvm.ident = !{!71}
!air.version = !{!72}
!air.language_version = !{!73}
!air.source_file_name = !{!74}
!50 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!51 = !{i32 1, !"wchar_size", i32 4}
!52 = !{i32 7, !"frame-pointer", i32 2}
!53 = !{i32 7, !"air.max_device_buffers", i32 31}
!54 = !{i32 7, !"air.max_constant_buffers", i32 31}
!55 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!56 = !{i32 7, !"air.max_textures", i32 128}
!57 = !{i32 7, !"air.max_read_write_textures", i32 8}
!58 = !{i32 7, !"air.max_samplers", i32 16}
!59 = !{}
!60 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"a"}
!61 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"b"}
!62 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!63 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"pick"}
!64 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!65 = !{!60, !61, !62, !63, !64}
!66 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32)* @"texture_select_queries", !59, !65}
!67 = !{!"air.compile.denorms_disable"}
!68 = !{!"air.compile.fast_math_enable"}
!69 = !{!"air.compile.framebuffer_fetch_enable"}
!70 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state"}
!71 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!72 = !{i32 2, i32 8, i32 0}
!73 = !{!"Metal", i32 3, i32 0, i32 0}
!74 = !{!"/private/tmp/texsel/kernel_texture_select_queries.metal"}
