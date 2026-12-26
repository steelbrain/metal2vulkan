; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "f.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::texture2d" = type { i8 addrspace(1)* }
%"struct.metal::array" = type { [3 x %"struct.metal::texture2d"] }

define void @"kernel_sampled_texture_array_select"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, i8 addrspace(2)* readonly nocapture %3, i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %4, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %5, i32 %6) local_unnamed_addr convergent nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %8 = alloca %"struct.metal::array", i32 1, align 8
  %9 = bitcast %"struct.metal::array"* %8 to i8*
  %10 = getelementptr inbounds %"struct.metal::array", %"struct.metal::array"* %8, i64 0, i32 0, i64 0, i32 0
  store i8 addrspace(1)* %0, i8 addrspace(1)** %10, align 8
  %11 = getelementptr inbounds %"struct.metal::array", %"struct.metal::array"* %8, i64 0, i32 0, i64 1, i32 0
  store i8 addrspace(1)* %1, i8 addrspace(1)** %11, align 8
  %12 = getelementptr inbounds %"struct.metal::array", %"struct.metal::array"* %8, i64 0, i32 0, i64 2, i32 0
  store i8 addrspace(1)* %2, i8 addrspace(1)** %12, align 8
  %13 = zext i32 %6 to i64
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %13
  %15 = load i32, i32 addrspace(1)* %14, align 4
  %16 = urem i32 %15, 3
  %17 = zext i32 %16 to i64
  %18 = getelementptr inbounds %"struct.metal::array", %"struct.metal::array"* %8, i64 0, i32 0, i64 %17, i32 0
  %19 = load i8 addrspace(1)*, i8 addrspace(1)** %18, align 8
  %20 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x float>, i1, <2 x i32>, i1, float, float, i32) @"air.sample_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %19, i8 addrspace(2)* readonly nocapture %3, <2 x float> <float 0x3FD0000000000000, float 0x3FE8000000000000>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %21 = extractvalue { <4 x float>, i8 } %20, 0
  %22 = extractelement <4 x float> %21, i64 0
  %23 = extractelement <4 x float> %21, i64 1
  %24 = fmul reassoc nnan ninf nsz arcp contract afn float %23, 0x4024000000000000
  %25 = fadd reassoc nnan ninf nsz arcp contract afn float %24, %22
  %26 = extractelement <4 x float> %21, i64 2
  %27 = fmul reassoc nnan ninf nsz arcp contract afn float %26, 0x4059000000000000
  %28 = fadd reassoc nnan ninf nsz arcp contract afn float %25, %27
  %29 = extractelement <4 x float> %21, i64 3
  %30 = fmul reassoc nnan ninf nsz arcp contract afn float %29, 0x408F400000000000
  %31 = fadd reassoc nnan ninf nsz arcp contract afn float %28, %30
  %32 = getelementptr inbounds float, float addrspace(1)* %5, i64 %13
  store float %31, float addrspace(1)* %32, align 4
  ret void
}

declare { <4 x float>, i8 } @"air.sample_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress



!llvm.module.flags = !{!53, !54, !55, !56, !57, !58, !59, !60, !61}
!air.kernel = !{!71}
!air.compile_options = !{!72, !73, !74}
!llvm.ident = !{!75}
!air.version = !{!76}
!air.language_version = !{!77}
!air.source_file_name = !{!78}
!53 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!54 = !{i32 1, !"wchar_size", i32 4}
!55 = !{i32 7, !"frame-pointer", i32 2}
!56 = !{i32 7, !"air.max_device_buffers", i32 31}
!57 = !{i32 7, !"air.max_constant_buffers", i32 31}
!58 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!59 = !{i32 7, !"air.max_textures", i32 128}
!60 = !{i32 7, !"air.max_read_write_textures", i32 8}
!61 = !{i32 7, !"air.max_samplers", i32 16}
!62 = !{}
!63 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t0"}
!64 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t1"}
!65 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t2"}
!66 = !{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"samp"}
!67 = !{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"which"}
!68 = !{i32 5, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!69 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!70 = !{!63, !64, !65, !66, !67, !68, !69}
!71 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, i32 addrspace(1)*, float addrspace(1)*, i32)* @"kernel_sampled_texture_array_select", !62, !70}
!72 = !{!"air.compile.denorms_disable"}
!73 = !{!"air.compile.fast_math_enable"}
!74 = !{!"air.compile.framebuffer_fetch_enable"}
!75 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!76 = !{i32 2, i32 8, i32 0}
!77 = !{!"Metal", i32 3, i32 0, i32 0}
!78 = !{!"/private/tmp/imgsel/f.metal"}
