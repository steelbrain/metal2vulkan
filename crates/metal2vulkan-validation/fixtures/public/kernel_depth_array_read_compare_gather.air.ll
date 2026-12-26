; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_depth_array_read_compare_gather.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"__air_sampler_state" = internal addrspace(2) constant [2 x i64] [i64 34901797600559177, i64 0], align 8
@"__air_sampler_state.1" = internal addrspace(2) constant [2 x i64] [i64 34901797601017929, i64 0], align 8

define void @"kernel_depth_array_read_compare_gather"(i8 addrspace(1)* %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = trunc i32 %2 to i16
  %5 = and i16 %4, 3
  %6 = lshr i32 %2, 2
  %7 = trunc i32 %6 to i16
  %8 = insertelement <2 x i16> undef, i16 %5, i64 0
  %9 = insertelement <2 x i16> %8, i16 %7, i64 1
  %10 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %11 = tail call { float, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, i32, <2 x i16>, i16, <2 x i16>, i16, i32) @"air.read_depth_2d_array.i16.f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %10, i32 1, <2 x i16> %9, i16 0, <2 x i16> zeroinitializer, i16 0, i32 0) argmemonly readonly nounwind willreturn
  %12 = extractvalue { float, i8 } %11, 0
  %13 = tail call { float, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, i32, <2 x i16>, i16, <2 x i16>, i16, i32) @"air.read_depth_2d_array.i16.f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %10, i32 1, <2 x i16> %9, i16 1, <2 x i16> zeroinitializer, i16 0, i32 0) argmemonly readonly nounwind willreturn
  %14 = extractvalue { float, i8 } %13, 0
  %15 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %5) readnone nounwind willreturn
  %16 = fadd reassoc nnan ninf nsz arcp contract afn float %15, 0x3FE0000000000000
  %17 = fmul reassoc nnan ninf nsz arcp contract afn float %16, 0x3FD0000000000000
  %18 = insertelement <2 x float> undef, float %17, i64 0
  %19 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %7) readnone nounwind willreturn
  %20 = fadd reassoc nnan ninf nsz arcp contract afn float %19, 0x3FE0000000000000
  %21 = fmul reassoc nnan ninf nsz arcp contract afn float %20, 0x3FE0000000000000
  %22 = insertelement <2 x float> %18, float %21, i64 1
  %23 = mul i32 %2, 3
  %24 = and i32 %23, 7
  %25 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %24) readnone nounwind willreturn
  %26 = fmul reassoc nnan ninf nsz arcp contract afn float %25, 0x3FB0000000000000
  %27 = fadd reassoc nnan ninf nsz arcp contract afn float %26, 0x3FA0000000000000
  %28 = tail call { float, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, i32, <2 x float>, i32, float, i1, <2 x i32>, i1, float, float, i32) @"air.sample_compare_depth_2d_array.f32"(i8 addrspace(1)* readonly nocapture %0, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", i32 1, <2 x float> %22, i32 0, float %27, i1 true, <2 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %29 = extractvalue { float, i8 } %28, 0
  %30 = fadd reassoc nnan ninf nsz arcp contract afn float %26, 0x3FE1000000000000
  %31 = tail call { float, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, i32, <2 x float>, i32, float, i1, <2 x i32>, i1, float, float, i32) @"air.sample_compare_depth_2d_array.f32"(i8 addrspace(1)* readonly nocapture %0, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", i32 1, <2 x float> %22, i32 1, float %30, i1 true, <2 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %32 = extractvalue { float, i8 } %31, 0
  %33 = urem i32 %2, 3
  %34 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %33) readnone nounwind willreturn
  %35 = fmul reassoc nnan ninf nsz arcp contract afn float %34, 0x3FD0000000000000
  %36 = fadd reassoc nnan ninf nsz arcp contract afn float %35, 0x3FD0000000000000
  %37 = insertelement <2 x float> <float poison, float 0x3FE0000000000000>, float %36, i64 0
  %38 = and i32 %2, 1
  %39 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, i32, <2 x float>, i32, i1, <2 x i32>, i32) @"air.gather_depth_2d_array.v4f32"(i8 addrspace(1)* readonly nocapture %0, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state.1", i32 1, <2 x float> %37, i32 %38, i1 true, <2 x i32> zeroinitializer, i32 0) argmemonly readonly nounwind willreturn
  %40 = extractvalue { <4 x float>, i8 } %39, 0
  %41 = mul i32 %2, 10
  %42 = zext i32 %41 to i64
  %43 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %42
  %44 = bitcast i32 addrspace(1)* %43 to float addrspace(1)*
  store float %12, float addrspace(1)* %44, align 4
  %45 = or i32 %41, 1
  %46 = zext i32 %45 to i64
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %46
  %48 = bitcast i32 addrspace(1)* %47 to float addrspace(1)*
  store float %14, float addrspace(1)* %48, align 4
  %49 = add i32 %41, 2
  %50 = zext i32 %49 to i64
  %51 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %50
  %52 = bitcast i32 addrspace(1)* %51 to float addrspace(1)*
  store float %29, float addrspace(1)* %52, align 4
  %53 = add i32 %41, 3
  %54 = zext i32 %53 to i64
  %55 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %54
  %56 = bitcast i32 addrspace(1)* %55 to float addrspace(1)*
  store float %32, float addrspace(1)* %56, align 4
  %57 = bitcast <4 x float> %40 to <4 x i32>
  %58 = extractelement <4 x i32> %57, i64 0
  %59 = add i32 %41, 4
  %60 = zext i32 %59 to i64
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %60
  store i32 %58, i32 addrspace(1)* %61, align 4
  %62 = extractelement <4 x i32> %57, i64 1
  %63 = add i32 %41, 5
  %64 = zext i32 %63 to i64
  %65 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %64
  store i32 %62, i32 addrspace(1)* %65, align 4
  %66 = extractelement <4 x i32> %57, i64 2
  %67 = add i32 %41, 6
  %68 = zext i32 %67 to i64
  %69 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %68
  store i32 %66, i32 addrspace(1)* %69, align 4
  %70 = extractelement <4 x i32> %57, i64 3
  %71 = add i32 %41, 7
  %72 = zext i32 %71 to i64
  %73 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %72
  store i32 %70, i32 addrspace(1)* %73, align 4
  %74 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_width_depth_2d_array"(i8 addrspace(1)* readonly nocapture %0, i32 0) argmemonly readonly nounwind willreturn
  %75 = add i32 %41, 8
  %76 = zext i32 %75 to i64
  %77 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %76
  store i32 %74, i32 addrspace(1)* %77, align 4
  %78 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_height_depth_2d_array"(i8 addrspace(1)* readonly nocapture %0, i32 0) argmemonly readonly nounwind willreturn
  %79 = add i32 %41, 9
  %80 = zext i32 %79 to i64
  %81 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %80
  store i32 %78, i32 addrspace(1)* %81, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { float, i8 } @"air.read_depth_2d_array.i16.f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, i32, <2 x i16>, i16, <2 x i16>, i16, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { float, i8 } @"air.sample_compare_depth_2d_array.f32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, i32, <2 x float>, i32, float, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.gather_depth_2d_array.v4f32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, i32, <2 x float>, i32, i1, <2 x i32>, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_width_depth_2d_array"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_height_depth_2d_array"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!45, !46, !47, !48, !49, !50, !51, !52, !53}
!air.kernel = !{!59}
!air.compile_options = !{!60, !61, !62}
!air.sampler_states = !{!63, !64}
!llvm.ident = !{!65}
!air.version = !{!66}
!air.language_version = !{!67}
!air.source_file_name = !{!68}
!45 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!46 = !{i32 1, !"wchar_size", i32 4}
!47 = !{i32 7, !"frame-pointer", i32 2}
!48 = !{i32 7, !"air.max_device_buffers", i32 31}
!49 = !{i32 7, !"air.max_constant_buffers", i32 31}
!50 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!51 = !{i32 7, !"air.max_textures", i32 128}
!52 = !{i32 7, !"air.max_read_write_textures", i32 8}
!53 = !{i32 7, !"air.max_samplers", i32 16}
!54 = !{}
!55 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d_array<float, sample>", !"air.arg_name", !"darr"}
!56 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!57 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!58 = !{!55, !56, !57}
!59 = !{void (i8 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_depth_array_read_compare_gather", !54, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state"}
!64 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state.1"}
!65 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!66 = !{i32 2, i32 8, i32 0}
!67 = !{!"Metal", i32 4, i32 0, i32 0}
!68 = !{!"kernel_depth_array_read_compare_gather.metal"}
