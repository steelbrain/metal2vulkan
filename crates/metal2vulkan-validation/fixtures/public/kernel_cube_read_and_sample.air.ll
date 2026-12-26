; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_cube_read_and_sample.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"__air_sampler_state" = internal addrspace(2) constant [2 x i64] [i64 34901797601017929, i64 0], align 8

define void @"kernel_cube_read_and_sample"(i8 addrspace(1)* %0, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr convergent nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %4 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %3, <2 x i32> zeroinitializer, i32 0, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %5 = extractvalue { <4 x float>, i8 } %4, 0
  %6 = extractelement <4 x float> %5, i64 0
  store float %6, float addrspace(1)* %1, align 4
  %7 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %3, <2 x i32> <i32 1, i32 0>, i32 1, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %8 = extractvalue { <4 x float>, i8 } %7, 0
  %9 = extractelement <4 x float> %8, i64 0
  %10 = getelementptr inbounds float, float addrspace(1)* %1, i64 1
  store float %9, float addrspace(1)* %10, align 4
  %11 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %3, <2 x i32> <i32 0, i32 1>, i32 2, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %12 = extractvalue { <4 x float>, i8 } %11, 0
  %13 = extractelement <4 x float> %12, i64 0
  %14 = getelementptr inbounds float, float addrspace(1)* %1, i64 2
  store float %13, float addrspace(1)* %14, align 4
  %15 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %3, <2 x i32> <i32 1, i32 1>, i32 3, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %16 = extractvalue { <4 x float>, i8 } %15, 0
  %17 = extractelement <4 x float> %16, i64 0
  %18 = getelementptr inbounds float, float addrspace(1)* %1, i64 3
  store float %17, float addrspace(1)* %18, align 4
  %19 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %3, <2 x i32> zeroinitializer, i32 4, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %20 = extractvalue { <4 x float>, i8 } %19, 0
  %21 = extractelement <4 x float> %20, i64 0
  %22 = getelementptr inbounds float, float addrspace(1)* %1, i64 4
  store float %21, float addrspace(1)* %22, align 4
  %23 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %3, <2 x i32> <i32 1, i32 1>, i32 5, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %24 = extractvalue { <4 x float>, i8 } %23, 0
  %25 = extractelement <4 x float> %24, i64 0
  %26 = getelementptr inbounds float, float addrspace(1)* %1, i64 5
  store float %25, float addrspace(1)* %26, align 4
  %27 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <3 x float>, i1, float, float, i32) @"air.sample_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <3 x float> <float 0x0000000000000000, float 0x0000000000000000, float 0x3FF0000000000000>, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %28 = extractvalue { <4 x float>, i8 } %27, 0
  %29 = extractelement <4 x float> %28, i64 0
  %30 = getelementptr inbounds float, float addrspace(1)* %1, i64 6
  store float %29, float addrspace(1)* %30, align 4
  %31 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <3 x float>, i1, float, float, i32) @"air.sample_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <3 x float> <float 0x0000000000000000, float 0x0000000000000000, float 0xBFF0000000000000>, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %32 = extractvalue { <4 x float>, i8 } %31, 0
  %33 = extractelement <4 x float> %32, i64 0
  %34 = getelementptr inbounds float, float addrspace(1)* %1, i64 7
  store float %33, float addrspace(1)* %34, align 4
  ret void
}

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.sample_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <3 x float>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!42, !43, !44, !45, !46, !47, !48, !49, !50}
!air.kernel = !{!55}
!air.compile_options = !{!56, !57, !58}
!air.sampler_states = !{!59}
!llvm.ident = !{!60}
!air.version = !{!61}
!air.language_version = !{!62}
!air.source_file_name = !{!63}
!42 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!43 = !{i32 1, !"wchar_size", i32 4}
!44 = !{i32 7, !"frame-pointer", i32 2}
!45 = !{i32 7, !"air.max_device_buffers", i32 31}
!46 = !{i32 7, !"air.max_constant_buffers", i32 31}
!47 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!48 = !{i32 7, !"air.max_textures", i32 128}
!49 = !{i32 7, !"air.max_read_write_textures", i32 8}
!50 = !{i32 7, !"air.max_samplers", i32 16}
!51 = !{}
!52 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube<float, sample>", !"air.arg_name", !"tex"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!54 = !{!52, !53}
!55 = !{void (i8 addrspace(1)*, float addrspace(1)*)* @"kernel_cube_read_and_sample", !51, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 4, i32 0, i32 0}
!63 = !{!"/private/tmp/cb/k.metal"}
