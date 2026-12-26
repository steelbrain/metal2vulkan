; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_write_one_dimensional_textures.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_write_one_dimensional_textures"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i32 noundef %2) local_unnamed_addr nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = mul i32 %2, 3
  %5 = add i32 %4, 16
  %6 = insertelement <4 x i32> undef, i32 %5, i64 0
  %7 = mul i32 %2, 5
  %8 = sub i32 240, %7
  %9 = insertelement <4 x i32> %6, i32 %8, i64 1
  %10 = mul i32 %2, 7
  %11 = add i32 %10, 65
  %12 = insertelement <4 x i32> %9, i32 %11, i64 2
  %13 = xor i32 %2, 144
  %14 = insertelement <4 x i32> %12, i32 %13, i64 3
  tail call void (i8 addrspace(1)*, i32, <4 x i32>, i32, i32) @"air.write_texture_1d.u.v4i32"(i8 addrspace(1)* nocapture %0, i32 %2, <4 x i32> %14, i32 0, i32 2) argmemonly nounwind willreturn
  %15 = add i32 %7, 32
  %16 = insertelement <4 x i32> undef, i32 %15, i64 0
  %17 = sub i32 225, %4
  %18 = insertelement <4 x i32> %16, i32 %17, i64 1
  %19 = mul i32 %2, 11
  %20 = add i32 %19, 82
  %21 = insertelement <4 x i32> %18, i32 %20, i64 2
  %22 = shl i32 %2, 1
  %23 = xor i32 %22, 112
  %24 = insertelement <4 x i32> %21, i32 %23, i64 3
  tail call void (i8 addrspace(1)*, i32, <4 x i32>, i32) @"air.write_texture_buffer_1d.u.v4i32"(i8 addrspace(1)* nocapture %1, i32 %2, <4 x i32> %24, i32 2) argmemonly nounwind willreturn
  ret void
}

declare void @"air.write_texture_1d.u.v4i32"(i8 addrspace(1)* nocapture, i32, <4 x i32>, i32, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_texture_buffer_1d.u.v4i32"(i8 addrspace(1)* nocapture, i32, <4 x i32>, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

!llvm.module.flags = !{!38, !39, !40, !41, !42, !43, !44, !45, !46}
!air.kernel = !{!52}
!air.compile_options = !{!53, !54, !55}
!llvm.ident = !{!56}
!air.version = !{!57}
!air.language_version = !{!58}
!air.source_file_name = !{!59}
!38 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!39 = !{i32 1, !"wchar_size", i32 4}
!40 = !{i32 7, !"frame-pointer", i32 2}
!41 = !{i32 7, !"air.max_device_buffers", i32 31}
!42 = !{i32 7, !"air.max_constant_buffers", i32 31}
!43 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!44 = !{i32 7, !"air.max_textures", i32 128}
!45 = !{i32 7, !"air.max_read_write_textures", i32 8}
!46 = !{i32 7, !"air.max_samplers", i32 16}
!47 = !{}
!48 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture1d<uint, write>", !"air.arg_name", !"line"}
!49 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture_buffer<uint, write>", !"air.arg_name", !"texels"}
!50 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!51 = !{!48, !49, !50}
!52 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i32)* @"kernel_write_one_dimensional_textures", !47, !51}
!53 = !{!"air.compile.denorms_disable"}
!54 = !{!"air.compile.fast_math_enable"}
!55 = !{!"air.compile.framebuffer_fetch_enable"}
!56 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!57 = !{i32 2, i32 8, i32 0}
!58 = !{!"Metal", i32 4, i32 0, i32 0}
!59 = !{!"kernel_write_one_dimensional_textures.metal"}
