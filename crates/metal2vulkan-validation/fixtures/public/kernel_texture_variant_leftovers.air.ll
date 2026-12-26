; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_texture_variant_leftovers.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"__air_sampler_state" = internal addrspace(2) constant [2 x i64] [i64 34901797601017929, i64 0], align 8

define void @"kernel_texture_variant_leftovers"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, i8 addrspace(1)* %3, i8 addrspace(1)* %4, i8 addrspace(1)* %5, i8 addrspace(1)* %6, i8 addrspace(1)* %7, i8 addrspace(1)* %8, i8 addrspace(1)* %9, i8 addrspace(1)* %10, i8 addrspace(1)* %11, i8 addrspace(1)* %12, i8 addrspace(1)* %13, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %14) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %16 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %17 = tail call { <4 x half>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32) @"air.read_texture_2d_ms.v4f16"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %16, <2 x i32> <i32 1, i32 0>, i32 1, i32 1) argmemonly readonly nounwind willreturn
  %18 = extractvalue { <4 x half>, i8 } %17, 0
  %19 = bitcast <4 x half> %18 to <4 x i16>
  %20 = extractelement <4 x i16> %19, i64 0
  %21 = zext i16 %20 to i32
  store i32 %21, i32 addrspace(1)* %14, align 4
  %22 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_2d_ms_array.v4f32"(i8 addrspace(1)* readonly nocapture %1, i8 addrspace(2)* %16, <2 x i32> zeroinitializer, i32 1, i32 2, i32 1) argmemonly readonly nounwind willreturn
  %23 = extractvalue { <4 x float>, i8 } %22, 0
  %24 = bitcast <4 x float> %23 to <4 x i32>
  %25 = extractelement <4 x i32> %24, i64 1
  %26 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 1
  store i32 %25, i32 addrspace(1)* %26, align 4
  %27 = tail call { <4 x i16>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_2d_ms_array.u.v4i16"(i8 addrspace(1)* readonly nocapture %2, i8 addrspace(2)* %16, <2 x i32> zeroinitializer, i32 1, i32 3, i32 1) argmemonly readonly nounwind willreturn
  %28 = extractvalue { <4 x i16>, i8 } %27, 0
  %29 = extractelement <4 x i16> %28, i64 2
  %30 = zext i16 %29 to i32
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 2
  store i32 %30, i32 addrspace(1)* %31, align 4
  %32 = tail call { <4 x i16>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, <2 x i32>, i32, i32) @"air.read_texture_2d_array.u.v4i16"(i8 addrspace(1)* readonly nocapture %3, i8 addrspace(2)* %16, <2 x i32> <i32 1, i32 1>, i32 1, <2 x i32> zeroinitializer, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %33 = extractvalue { <4 x i16>, i8 } %32, 0
  %34 = extractelement <4 x i16> %33, i64 3
  %35 = zext i16 %34 to i32
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 3
  store i32 %35, i32 addrspace(1)* %36, align 4
  %37 = tail call { <4 x i32>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i1, <2 x i32>, i32, i32) @"air.gather_texture_2d.s.v4i32"(i8 addrspace(1)* readonly nocapture %4, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> <float 0x3FE2000000000000, float 0x3FE2000000000000>, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %38 = extractvalue { <4 x i32>, i8 } %37, 0
  %39 = extractelement <4 x i32> %38, i64 0
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 4
  store i32 %39, i32 addrspace(1)* %40, align 4
  %41 = tail call { <4 x i16>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i1, <2 x i32>, i32, i32) @"air.gather_texture_2d.s.v4i16"(i8 addrspace(1)* readonly nocapture %5, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> <float 0x3FE2000000000000, float 0x3FE2000000000000>, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %42 = extractvalue { <4 x i16>, i8 } %41, 0
  %43 = extractelement <4 x i16> %42, i64 1
  %44 = zext i16 %43 to i32
  %45 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 5
  store i32 %44, i32 addrspace(1)* %45, align 4
  %46 = tail call { <4 x i16>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i1, <2 x i32>, i32, i32) @"air.gather_texture_2d.u.v4i16"(i8 addrspace(1)* readonly nocapture %6, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> <float 0x3FE2000000000000, float 0x3FE2000000000000>, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %47 = extractvalue { <4 x i16>, i8 } %46, 0
  %48 = extractelement <4 x i16> %47, i64 2
  %49 = zext i16 %48 to i32
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 6
  store i32 %49, i32 addrspace(1)* %50, align 4
  %51 = tail call { <4 x i32>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i32, i1, <2 x i32>, i32, i32) @"air.gather_texture_2d_array.s.v4i32"(i8 addrspace(1)* readonly nocapture %7, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> <float 0x3FE2000000000000, float 0x3FE2000000000000>, i32 0, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0) argmemonly readonly nounwind willreturn
  %52 = extractvalue { <4 x i32>, i8 } %51, 0
  %53 = extractelement <4 x i32> %52, i64 3
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 7
  store i32 %53, i32 addrspace(1)* %54, align 4
  %55 = tail call { <4 x i32>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <3 x float>, i1, <3 x i32>, i1, float, float, i32) @"air.sample_texture_3d.u.v4i32"(i8 addrspace(1)* readonly nocapture %8, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <3 x float> <float 0x3FE8000000000000, float 0x3FD0000000000000, float 0x3FE8000000000000>, i1 true, <3 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %56 = extractvalue { <4 x i32>, i8 } %55, 0
  %57 = extractelement <4 x i32> %56, i64 0
  %58 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 8
  store i32 %57, i32 addrspace(1)* %58, align 4
  %59 = tail call { <4 x i32>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <3 x float>, i1, <3 x i32>, i1, float, float, i32) @"air.sample_texture_3d.s.v4i32"(i8 addrspace(1)* readonly nocapture %9, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <3 x float> <float 0x3FE8000000000000, float 0x3FD0000000000000, float 0x3FE8000000000000>, i1 true, <3 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %60 = extractvalue { <4 x i32>, i8 } %59, 0
  %61 = extractelement <4 x i32> %60, i64 1
  %62 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 9
  store i32 %61, i32 addrspace(1)* %62, align 4
  %63 = tail call { <4 x i16>, i8 } (i8 addrspace(1)*, [2 x i64] addrspace(2)*, <2 x float>, i1, <2 x i32>, i1, float, float, i32) @"air.sample_texture_2d.s.v4i16"(i8 addrspace(1)* readonly nocapture %5, [2 x i64] addrspace(2)* readonly nocapture @"__air_sampler_state", <2 x float> <float 0x3FE2000000000000, float 0x3FE2000000000000>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0x0000000000000000, float 0x0000000000000000, i32 0) convergent argmemonly readonly nounwind willreturn
  %64 = extractvalue { <4 x i16>, i8 } %63, 0
  %65 = extractelement <4 x i16> %64, i64 2
  %66 = zext i16 %65 to i32
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 10
  store i32 %66, i32 addrspace(1)* %67, align 4
  %68 = tail call { <4 x half>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, i32, i32) @"air.read_texture_buffer_1d.v4f16"(i8 addrspace(1)* readonly nocapture %10, i8 addrspace(2)* %16, i32 2, i32 1) argmemonly readonly nounwind willreturn
  %69 = extractvalue { <4 x half>, i8 } %68, 0
  %70 = bitcast <4 x half> %69 to <4 x i16>
  %71 = extractelement <4 x i16> %70, i64 0
  %72 = zext i16 %71 to i32
  %73 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 11
  store i32 %72, i32 addrspace(1)* %73, align 4
  tail call void (i8 addrspace(1)*, i32, <4 x half>, i32) @"air.write_texture_buffer_1d.v4f16"(i8 addrspace(1)* nocapture %11, i32 1, <4 x half> <half 0xH3800, half 0xHBE00, half 0xH4800, half 0xH3400>, i32 2) argmemonly nounwind willreturn
  tail call void (i8 addrspace(1)*, <2 x i16>, i16, <4 x i32>, i16, i32) @"air.write_texture_2d_array.i16.s.v4i32"(i8 addrspace(1)* nocapture %12, <2 x i16> <i16 1, i16 0>, i16 0, <4 x i32> <i32 -7, i32 11, i32 0, i32 2147483647>, i16 0, i32 2) argmemonly nounwind willreturn
  tail call void (i8 addrspace(1)*, <2 x i32>, <4 x float>, i32, i32) @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture %13, <2 x i32> zeroinitializer, <4 x float> <float 0x3FF8000000000000, float 0xC002000000000000, float 0x0000000000000000, float 0x4050000000000000>, i32 0, i32 3) argmemonly nounwind willreturn
  tail call void (i8 addrspace(1)*) @"air.fence_texture_2d"(i8 addrspace(1)* nocapture %13) nounwind willreturn
  %74 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %75 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %13, i8 addrspace(2)* %74, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 3) argmemonly readonly nounwind willreturn
  %76 = extractvalue { <4 x float>, i8 } %75, 0
  %77 = bitcast <4 x float> %76 to <4 x i32>
  %78 = extractelement <4 x i32> %77, i64 0
  %79 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 12
  store i32 %78, i32 addrspace(1)* %79, align 4
  %80 = extractelement <4 x i32> %77, i64 3
  %81 = getelementptr inbounds i32, i32 addrspace(1)* %14, i64 13
  store i32 %80, i32 addrspace(1)* %81, align 4
  ret void
}

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { <4 x half>, i8 } @"air.read_texture_2d_ms.v4f16"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.read_texture_2d_ms_array.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i16>, i8 } @"air.read_texture_2d_ms_array.u.v4i16"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i16>, i8 } @"air.read_texture_2d_array.u.v4i16"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, i32, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i32>, i8 } @"air.gather_texture_2d.s.v4i32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i16>, i8 } @"air.gather_texture_2d.s.v4i16"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i16>, i8 } @"air.gather_texture_2d.u.v4i16"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i32>, i8 } @"air.gather_texture_2d_array.s.v4i32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i32, i1, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i32>, i8 } @"air.sample_texture_3d.u.v4i32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <3 x float>, i1, <3 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i32>, i8 } @"air.sample_texture_3d.s.v4i32"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <3 x float>, i1, <3 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i16>, i8 } @"air.sample_texture_2d.s.v4i16"(i8 addrspace(1)* readonly nocapture, [2 x i64] addrspace(2)* readonly nocapture, <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr convergent argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x half>, i8 } @"air.read_texture_buffer_1d.v4f16"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare void @"air.write_texture_buffer_1d.v4f16"(i8 addrspace(1)* nocapture, i32, <4 x half>, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_2d_array.i16.s.v4i32"(i8 addrspace(1)* nocapture, <2 x i16>, i16, <4 x i32>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture, <2 x i32>, <4 x float>, i32, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.fence_texture_2d"(i8 addrspace(1)* nocapture) local_unnamed_addr nounwind willreturn mustprogress

declare { <4 x float>, i8 } @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!79, !80, !81, !82, !83, !84, !85, !86, !87}
!air.kernel = !{!105}
!air.compile_options = !{!106, !107, !108}
!air.sampler_states = !{!109}
!llvm.ident = !{!110}
!air.version = !{!111}
!air.language_version = !{!112}
!air.source_file_name = !{!113}
!79 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!80 = !{i32 1, !"wchar_size", i32 4}
!81 = !{i32 7, !"frame-pointer", i32 2}
!82 = !{i32 7, !"air.max_device_buffers", i32 31}
!83 = !{i32 7, !"air.max_constant_buffers", i32 31}
!84 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!85 = !{i32 7, !"air.max_textures", i32 128}
!86 = !{i32 7, !"air.max_read_write_textures", i32 8}
!87 = !{i32 7, !"air.max_samplers", i32 16}
!88 = !{}
!89 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_ms<half, read>", !"air.arg_name", !"msh"}
!90 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_ms_array<float, read>", !"air.arg_name", !"msaf"}
!91 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_ms_array<ushort, read>", !"air.arg_name", !"msau"}
!92 = !{i32 3, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d_array<ushort, sample>", !"air.arg_name", !"arru"}
!93 = !{i32 4, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<int, sample>", !"air.arg_name", !"ti"}
!94 = !{i32 5, !"air.texture", !"air.location_index", i32 5, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<short, sample>", !"air.arg_name", !"ts"}
!95 = !{i32 6, !"air.texture", !"air.location_index", i32 6, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<ushort, sample>", !"air.arg_name", !"tu"}
!96 = !{i32 7, !"air.texture", !"air.location_index", i32 7, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d_array<int, sample>", !"air.arg_name", !"tai"}
!97 = !{i32 8, !"air.texture", !"air.location_index", i32 8, i32 1, !"air.sample", !"air.arg_type_name", !"texture3d<uint, sample>", !"air.arg_name", !"t3u"}
!98 = !{i32 9, !"air.texture", !"air.location_index", i32 9, i32 1, !"air.sample", !"air.arg_type_name", !"texture3d<int, sample>", !"air.arg_name", !"t3i"}
!99 = !{i32 10, !"air.texture", !"air.location_index", i32 10, i32 1, !"air.read", !"air.arg_type_name", !"texture_buffer<half, read>", !"air.arg_name", !"tbr"}
!100 = !{i32 11, !"air.texture", !"air.location_index", i32 11, i32 1, !"air.write", !"air.arg_type_name", !"texture_buffer<half, write>", !"air.arg_name", !"tbw"}
!101 = !{i32 12, !"air.texture", !"air.location_index", i32 12, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<int, write>", !"air.arg_name", !"taw"}
!102 = !{i32 13, !"air.texture", !"air.location_index", i32 13, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"trw"}
!103 = !{i32 14, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!104 = !{!89, !90, !91, !92, !93, !94, !95, !96, !97, !98, !99, !100, !101, !102, !103}
!105 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*)* @"kernel_texture_variant_leftovers", !88, !104}
!106 = !{!"air.compile.denorms_disable"}
!107 = !{!"air.compile.fast_math_enable"}
!108 = !{!"air.compile.framebuffer_fetch_enable"}
!109 = !{!"air.sampler_state", [2 x i64] addrspace(2)* @"__air_sampler_state"}
!110 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!111 = !{i32 2, i32 8, i32 0}
!112 = !{!"Metal", i32 4, i32 0, i32 0}
!113 = !{!"/private/tmp/tex/k.metal"}
