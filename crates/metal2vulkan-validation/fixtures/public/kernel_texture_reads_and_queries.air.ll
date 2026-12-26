; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_texture_reads_and_queries.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_texture_reads_and_queries"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, i8 addrspace(1)* %3, i8 addrspace(1)* readonly nocapture %4, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %5, i32 noundef %6) local_unnamed_addr nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %8 = and i32 %6, 1
  %9 = lshr i32 %6, 1
  %10 = insertelement <2 x i32> undef, i32 %8, i64 0
  %11 = insertelement <2 x i32> %10, i32 %9, i64 1
  %12 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %13 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %12, <2 x i32> %11, i32 %6, i32 0, i32 1) argmemonly readonly nounwind willreturn
  %14 = extractvalue { <4 x float>, i8 } %13, 0
  %15 = tail call { float, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, i32, <2 x i32>, i32, <2 x i32>, i32, i32) @"air.read_depth_2d_array.f32"(i8 addrspace(1)* readonly nocapture %1, i8 addrspace(2)* %12, i32 1, <2 x i32> %11, i32 %8, <2 x i32> zeroinitializer, i32 0, i32 1) argmemonly readonly nounwind willreturn
  %16 = extractvalue { float, i8 } %15, 0
  %17 = trunc i32 %8 to i16
  %18 = insertelement <2 x i16> undef, i16 %17, i64 0
  %19 = trunc i32 %9 to i16
  %20 = insertelement <2 x i16> %18, i16 %19, i64 1
  %21 = tail call { <4 x i16>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i16>, i16, <2 x i16>, i16, i32) @"air.read_texture_2d_array.i16.u.v4i16"(i8 addrspace(1)* readonly nocapture %2, i8 addrspace(2)* %12, <2 x i16> %20, i16 %19, <2 x i16> zeroinitializer, i16 0, i32 1) argmemonly readonly nounwind willreturn
  %22 = extractvalue { <4 x i16>, i8 } %21, 0
  %23 = tail call i32 (i8 addrspace(1)*, i32) @"air.get_width_texture_1d"(i8 addrspace(1)* readonly nocapture %3, i32 0) argmemonly readonly nounwind willreturn
  %24 = tail call i1 (i8 addrspace(1)*) @"air.is_null_texture_1d"(i8 addrspace(1)* readonly nocapture %3) argmemonly readonly nounwind willreturn
  %25 = tail call i1 (i8 addrspace(1)*) @"air.is_null_texture_3d"(i8 addrspace(1)* readonly nocapture %4) argmemonly readonly nounwind willreturn
  %26 = mul i32 %6, 7
  %27 = bitcast <4 x float> %14 to <4 x i32>
  %28 = extractelement <4 x i32> %27, i64 0
  %29 = zext i32 %26 to i64
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %29
  store i32 %28, i32 addrspace(1)* %30, align 4
  %31 = extractelement <4 x i32> %27, i64 3
  %32 = add i32 %26, 1
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %33
  store i32 %31, i32 addrspace(1)* %34, align 4
  %35 = add i32 %26, 2
  %36 = zext i32 %35 to i64
  %37 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %36
  %38 = bitcast i32 addrspace(1)* %37 to float addrspace(1)*
  store float %16, float addrspace(1)* %38, align 4
  %39 = extractelement <4 x i16> %22, i64 0
  %40 = zext i16 %39 to i32
  %41 = add i32 %26, 3
  %42 = zext i32 %41 to i64
  %43 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %42
  store i32 %40, i32 addrspace(1)* %43, align 4
  %44 = extractelement <4 x i16> %22, i64 3
  %45 = zext i16 %44 to i32
  %46 = add i32 %26, 4
  %47 = zext i32 %46 to i64
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %47
  store i32 %45, i32 addrspace(1)* %48, align 4
  %49 = add i32 %26, 5
  %50 = zext i32 %49 to i64
  %51 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %50
  store i32 %23, i32 addrspace(1)* %51, align 4
  %52 = select i1 %24, i32 2, i32 0
  %53 = zext i1 %25 to i32
  %54 = or i32 %52, %53
  %55 = add i32 %26, 6
  %56 = zext i32 %55 to i64
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %56
  store i32 %54, i32 addrspace(1)* %57, align 4
  ret void
}

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.read_texture_cube.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, i32, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { float, i8 } @"air.read_depth_2d_array.f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, i32, <2 x i32>, i32, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare { <4 x i16>, i8 } @"air.read_texture_2d_array.i16.u.v4i16"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i16>, i16, <2 x i16>, i16, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_width_texture_1d"(i8 addrspace(1)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i1 @"air.is_null_texture_1d"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i1 @"air.is_null_texture_3d"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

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
!63 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"cube"}
!64 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"depth2d_array<float, read>", !"air.arg_name", !"darr"}
!65 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_array<ushort, read>", !"air.arg_name", !"uarr"}
!66 = !{i32 3, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.read", !"air.arg_type_name", !"texture1d<float, read>", !"air.arg_name", !"line"}
!67 = !{i32 4, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.read", !"air.arg_type_name", !"texture3d<float, read>", !"air.arg_name", !"vol"}
!68 = !{i32 5, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!69 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!70 = !{!63, !64, !65, !66, !67, !68, !69}
!71 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_texture_reads_and_queries", !62, !70}
!72 = !{!"air.compile.denorms_disable"}
!73 = !{!"air.compile.fast_math_enable"}
!74 = !{!"air.compile.framebuffer_fetch_enable"}
!75 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!76 = !{i32 2, i32 8, i32 0}
!77 = !{!"Metal", i32 4, i32 0, i32 0}
!78 = !{!"kernel_texture_reads_and_queries.metal"}
