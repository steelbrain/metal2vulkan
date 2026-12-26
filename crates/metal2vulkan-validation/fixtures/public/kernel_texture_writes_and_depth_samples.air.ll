; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_texture_writes_and_depth_samples.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_texture_writes_and_depth_samples"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, i8 addrspace(1)* %3, i8 addrspace(1)* %4, i8 addrspace(1)* %5, i8 addrspace(2)* readonly nocapture %6, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %7, i32 noundef %8) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %10 = and i32 %8, 1
  %11 = trunc i32 %10 to i16
  %12 = lshr i32 %8, 1
  %13 = trunc i32 %12 to i16
  %14 = trunc i32 %8 to i16
  %15 = add i16 %14, 100
  %16 = insertelement <4 x i16> undef, i16 %15, i64 0
  %17 = add i16 %14, 200
  %18 = insertelement <4 x i16> %16, i16 %17, i64 1
  %19 = add i16 %14, 300
  %20 = insertelement <4 x i16> %18, i16 %19, i64 2
  %21 = add i16 %14, 400
  %22 = insertelement <4 x i16> %20, i16 %21, i64 3
  %23 = insertelement <3 x i16> undef, i16 %11, i64 0
  %24 = insertelement <3 x i16> %23, i16 %13, i64 1
  %25 = insertelement <3 x i16> %24, i16 %11, i64 2
  tail call void (i8 addrspace(1)*, <3 x i16>, <4 x i16>, i16, i32) @"air.write_texture_3d.i16.u.v4i16"(i8 addrspace(1)* nocapture %0, <3 x i16> %25, <4 x i16> %22, i16 0, i32 2) argmemonly nounwind willreturn
  %26 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %8) readnone nounwind willreturn
  %27 = fadd reassoc nnan ninf nsz arcp contract afn float %26, 0x3FE0000000000000
  %28 = insertelement <4 x float> undef, float %27, i64 0
  %29 = fadd reassoc nnan ninf nsz arcp contract afn float %26, 0x3FF8000000000000
  %30 = insertelement <4 x float> %28, float %29, i64 1
  %31 = fadd reassoc nnan ninf nsz arcp contract afn float %26, 0x4004000000000000
  %32 = insertelement <4 x float> %30, float %31, i64 2
  %33 = fadd reassoc nnan ninf nsz arcp contract afn float %26, 0x400C000000000000
  %34 = insertelement <4 x float> %32, float %33, i64 3
  tail call void (i8 addrspace(1)*, i16, <4 x float>, i16, i32) @"air.write_texture_1d.i16.v4f32"(i8 addrspace(1)* nocapture %1, i16 %14, <4 x float> %34, i16 0, i32 2) argmemonly nounwind willreturn
  %35 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.u.i32"(i32 %8) readnone nounwind willreturn
  %36 = fadd reassoc nnan ninf nsz arcp contract afn half %35, 0xH3800
  %37 = insertelement <4 x half> undef, half %36, i64 0
  %38 = fadd reassoc nnan ninf nsz arcp contract afn half %35, 0xH3E00
  %39 = insertelement <4 x half> %37, half %38, i64 1
  %40 = fadd reassoc nnan ninf nsz arcp contract afn half %35, 0xH4100
  %41 = insertelement <4 x half> %39, half %40, i64 2
  %42 = fadd reassoc nnan ninf nsz arcp contract afn half %35, 0xH4300
  %43 = insertelement <4 x half> %41, half %42, i64 3
  %44 = insertelement <3 x i16> undef, i16 %13, i64 0
  %45 = insertelement <3 x i16> %44, i16 %11, i64 1
  %46 = insertelement <3 x i16> %45, i16 %13, i64 2
  tail call void (i8 addrspace(1)*, <3 x i16>, <4 x half>, i16, i32) @"air.write_texture_3d.i16.v4f16"(i8 addrspace(1)* nocapture %2, <3 x i16> %46, <4 x half> %43, i16 0, i32 2) argmemonly nounwind willreturn
  %47 = fmul reassoc nnan ninf nsz arcp contract afn float %26, 0x3FD0000000000000
  %48 = fadd reassoc nnan ninf nsz arcp contract afn float %47, 0x3FC0000000000000
  %49 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, float, i32, i1, i32, i1, float, float, i32) @"air.sample_texture_1d_array.v4f32"(i8 addrspace(1)* readonly nocapture %3, i8 addrspace(2)* readonly nocapture %6, float %48, i32 %10, i1 false, i32 0, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  switch i32 %8, label %50 [ i32 0, label %54 i32 1, label %53 ]

50:
  %51 = icmp eq i32 %8, 2
  %52 = select reassoc nnan ninf nsz arcp contract afn i1 %51, <3 x float> <float 0x3FE0000000000000, float 0x3FF0000000000000, float 0x3FE0000000000000>, <3 x float> <float 0x3FE0000000000000, float 0xBFF0000000000000, float 0x3FE0000000000000>
  br label %54

53:
  br label %54

54:
  %55 = phi reassoc nnan ninf nsz arcp contract afn <3 x float> [ <float 0x3FF0000000000000, float 0x3FE0000000000000, float 0x3FE0000000000000>, %9 ], [ %52, %50 ], [ <float 0xBFF0000000000000, float 0x3FE0000000000000, float 0x3FE0000000000000>, %53 ]
  %56 = extractvalue { <4 x float>, i8 } %49, 0
  %57 = tail call { float, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, i32, <3 x float>, i1, float, float, i32) @"air.sample_depth_cube.f32"(i8 addrspace(1)* readonly nocapture %4, i8 addrspace(2)* readonly nocapture %6, i32 1, <3 x float> %55, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %58 = extractvalue { float, i8 } %57, 0
  %59 = shl i32 %8, 2
  %60 = bitcast <4 x float> %56 to <4 x i32>
  %61 = extractelement <4 x i32> %60, i64 0
  %62 = zext i32 %59 to i64
  %63 = getelementptr inbounds i32, i32 addrspace(1)* %7, i64 %62
  store i32 %61, i32 addrspace(1)* %63, align 4
  %64 = or i32 %59, 1
  %65 = zext i32 %64 to i64
  %66 = getelementptr inbounds i32, i32 addrspace(1)* %7, i64 %65
  %67 = bitcast i32 addrspace(1)* %66 to float addrspace(1)*
  store float %58, float addrspace(1)* %67, align 4
  %68 = tail call i32 (i8 addrspace(1)*) @"air.get_num_mip_levels_depth_cube"(i8 addrspace(1)* readonly nocapture %4) argmemonly readonly nounwind willreturn
  %69 = or i32 %59, 2
  %70 = zext i32 %69 to i64
  %71 = getelementptr inbounds i32, i32 addrspace(1)* %7, i64 %70
  store i32 %68, i32 addrspace(1)* %71, align 4
  %72 = tail call i32 (i8 addrspace(1)*) @"air.get_num_mip_levels_depth_2d"(i8 addrspace(1)* readonly nocapture %5) argmemonly readonly nounwind willreturn
  %73 = or i32 %59, 3
  %74 = zext i32 %73 to i64
  %75 = getelementptr inbounds i32, i32 addrspace(1)* %7, i64 %74
  store i32 %72, i32 addrspace(1)* %75, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.convert.f.f16.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare void @"air.write_texture_3d.i16.u.v4i16"(i8 addrspace(1)* nocapture, <3 x i16>, <4 x i16>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_1d.i16.v4f32"(i8 addrspace(1)* nocapture, i16, <4 x float>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_3d.i16.v4f16"(i8 addrspace(1)* nocapture, <3 x i16>, <4 x half>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare { <4 x float>, i8 } @"air.sample_texture_1d_array.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)* readonly nocapture, float, i32, i1, i32, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

declare { float, i8 } @"air.sample_depth_cube.f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)* readonly nocapture, i32, <3 x float>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_num_mip_levels_depth_cube"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_num_mip_levels_depth_2d"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!59, !60, !61, !62, !63, !64, !65, !66, !67}
!air.kernel = !{!79}
!air.compile_options = !{!80, !81, !82}
!llvm.ident = !{!83}
!air.version = !{!84}
!air.language_version = !{!85}
!air.source_file_name = !{!86}
!59 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!60 = !{i32 1, !"wchar_size", i32 4}
!61 = !{i32 7, !"frame-pointer", i32 2}
!62 = !{i32 7, !"air.max_device_buffers", i32 31}
!63 = !{i32 7, !"air.max_constant_buffers", i32 31}
!64 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!65 = !{i32 7, !"air.max_textures", i32 128}
!66 = !{i32 7, !"air.max_read_write_textures", i32 8}
!67 = !{i32 7, !"air.max_samplers", i32 16}
!68 = !{}
!69 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture3d<ushort, write>", !"air.arg_name", !"vol"}
!70 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture1d<float, write>", !"air.arg_name", !"line"}
!71 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.write", !"air.arg_type_name", !"texture3d<half, write>", !"air.arg_name", !"hvol"}
!72 = !{i32 3, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.sample", !"air.arg_type_name", !"texture1d_array<float, sample>", !"air.arg_name", !"larr"}
!73 = !{i32 4, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"depthcube<float, sample>", !"air.arg_name", !"dcube"}
!74 = !{i32 5, !"air.texture", !"air.location_index", i32 5, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d<float, sample>", !"air.arg_name", !"d2"}
!75 = !{i32 6, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"samp"}
!76 = !{i32 7, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!77 = !{i32 8, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!78 = !{!69, !70, !71, !72, !73, !74, !75, !76, !77}
!79 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, i32 addrspace(1)*, i32)* @"kernel_texture_writes_and_depth_samples", !68, !78}
!80 = !{!"air.compile.denorms_disable"}
!81 = !{!"air.compile.fast_math_enable"}
!82 = !{!"air.compile.framebuffer_fetch_enable"}
!83 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!84 = !{i32 2, i32 8, i32 0}
!85 = !{!"Metal", i32 4, i32 0, i32 0}
!86 = !{!"kernel_texture_writes_and_depth_samples.metal"}
