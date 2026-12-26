; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_write_short_coordinate_textures.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_write_short_coordinate_textures"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, <2 x i16> noundef %3) local_unnamed_addr nounwind mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = extractelement <2 x i16> %3, i64 1
  %6 = shl i16 %5, 2
  %7 = extractelement <2 x i16> %3, i64 0
  %8 = zext i16 %7 to i32
  %9 = shl nuw i32 %8, 16
  %10 = add i32 %9, 65536
  %11 = add i16 %7, 256
  %12 = add i16 %5, 300
  %13 = add i16 %6, %7
  br label %25

14:
  %15 = shl i16 %5, 2
  %16 = add i16 %15, %7
  %17 = xor i16 %16, -32768
  %18 = insertelement <4 x i16> undef, i16 %17, i64 0
  %19 = sub i16 -129, %7
  %20 = insertelement <4 x i16> %18, i16 %19, i64 1
  %21 = add i16 %5, 128
  %22 = insertelement <4 x i16> %20, i16 %21, i64 2
  %23 = sub i16 32767, %16
  %24 = insertelement <4 x i16> %22, i16 %23, i64 3
  tail call void (i8 addrspace(1)*, <2 x i16>, <4 x i16>, i16, i32) @"air.write_texture_2d.i16.s.v4i16"(i8 addrspace(1)* nocapture %2, <2 x i16> %3, <4 x i16> %24, i16 0, i32 2) argmemonly nounwind willreturn
  ret void

25:
  %26 = phi i32 [ 0, %4 ], [ %45, %25 ]
  %27 = trunc i32 %26 to i16
  %28 = shl i16 %27, 4
  %29 = add i16 %13, %28
  %30 = zext i16 %29 to i32
  %31 = xor i32 %30, -559038737
  %32 = insertelement <4 x i32> undef, i32 %31, i64 0
  %33 = or i32 %30, -2147483648
  %34 = insertelement <4 x i32> %32, i32 %33, i64 1
  %35 = insertelement <4 x i32> %34, i32 %10, i64 2
  %36 = xor i32 %30, 2147483647
  %37 = insertelement <4 x i32> %35, i32 %36, i64 3
  %38 = trunc i32 %26 to i16
  tail call void (i8 addrspace(1)*, <2 x i16>, i16, <4 x i32>, i16, i32) @"air.write_texture_2d_array.i16.u.v4i32"(i8 addrspace(1)* nocapture %0, <2 x i16> %3, i16 %38, <4 x i32> %37, i16 0, i32 2) argmemonly nounwind willreturn
  %39 = xor i16 %29, -1
  %40 = insertelement <4 x i16> undef, i16 %39, i64 0
  %41 = xor i16 %29, -32768
  %42 = insertelement <4 x i16> %40, i16 %41, i64 1
  %43 = insertelement <4 x i16> %42, i16 %11, i64 2
  %44 = insertelement <4 x i16> %43, i16 %12, i64 3
  tail call void (i8 addrspace(1)*, <2 x i16>, i16, <4 x i16>, i16, i32) @"air.write_texture_2d_array.i16.u.v4i16"(i8 addrspace(1)* nocapture %1, <2 x i16> %3, i16 %38, <4 x i16> %44, i16 0, i32 2) argmemonly nounwind willreturn
  %45 = add nuw nsw i32 %26, 1
  %46 = icmp eq i32 %45, 3
  br i1 %46, label %14, label %25, !llvm.loop !64
}

declare void @"air.write_texture_2d_array.i16.u.v4i32"(i8 addrspace(1)* nocapture, <2 x i16>, i16, <4 x i32>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_2d_array.i16.u.v4i16"(i8 addrspace(1)* nocapture, <2 x i16>, i16, <4 x i16>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_2d.i16.s.v4i16"(i8 addrspace(1)* nocapture, <2 x i16>, <4 x i16>, i16, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

!llvm.module.flags = !{!41, !42, !43, !44, !45, !46, !47, !48, !49}
!air.kernel = !{!56}
!air.compile_options = !{!57, !58, !59}
!llvm.ident = !{!60}
!air.version = !{!61}
!air.language_version = !{!62}
!air.source_file_name = !{!63}
!41 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!42 = !{i32 1, !"wchar_size", i32 4}
!43 = !{i32 7, !"frame-pointer", i32 2}
!44 = !{i32 7, !"air.max_device_buffers", i32 31}
!45 = !{i32 7, !"air.max_constant_buffers", i32 31}
!46 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!47 = !{i32 7, !"air.max_textures", i32 128}
!48 = !{i32 7, !"air.max_read_write_textures", i32 8}
!49 = !{i32 7, !"air.max_samplers", i32 16}
!50 = !{}
!51 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<uint, write>", !"air.arg_name", !"wide"}
!52 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<ushort, write>", !"air.arg_name", !"narrow"}
!53 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<short, write>", !"air.arg_name", !"signed_plane"}
!54 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"gid"}
!55 = !{!51, !52, !53, !54}
!56 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, <2 x i16>)* @"kernel_write_short_coordinate_textures", !50, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 4, i32 0, i32 0}
!63 = !{!"kernel_write_short_coordinate_textures.metal"}
!65 = !{!"llvm.loop.mustprogress"}
!64 = distinct !{!64, !65}
