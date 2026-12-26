; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "-"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZL7kScreen" = internal unnamed_addr addrspace(2) constant [8 x <2 x float>] [<2 x float> zeroinitializer, <2 x float> <float 0x3FF8000000000000, float 0x4004000000000000>, <2 x float> <float 0x4024800000000000, float 0x401F000000000000>, <2 x float> <float 0x4031800000000000, float 0x4027000000000000>, <2 x float> <float 0x4034200000000000, float 0x400F000000000000>, <2 x float> <float 0x403F400000000000, float 0x4034C00000000000>, <2 x float> <float 0x4041C00000000000, float 0x4035800000000000>, <2 x float> <float 0x4014000000000000, float 0x4032000000000000>], align 8

define void @"kernel_rate_map_pointer_array"(i8 addrspace(2)* align 1 noundef "air-buffer-no-alias" %0, i8 addrspace(2)* align 1 noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, <2 x i32> noundef %3) local_unnamed_addr argmemonly writeonly nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = alloca [2 x i8 addrspace(2)*], i32 1, align 8
  %6 = bitcast [2 x i8 addrspace(2)*]* %5 to i8*
  %7 = getelementptr inbounds [2 x i8 addrspace(2)*], [2 x i8 addrspace(2)*]* %5, i64 0, i64 0
  store i8 addrspace(2)* %0, i8 addrspace(2)** %7, align 8
  %8 = getelementptr inbounds [2 x i8 addrspace(2)*], [2 x i8 addrspace(2)*]* %5, i64 0, i64 1
  store i8 addrspace(2)* %1, i8 addrspace(2)** %8, align 8
  %9 = extractelement <2 x i32> %3, i64 1
  %10 = zext i32 %9 to i64
  %11 = getelementptr inbounds [2 x i8 addrspace(2)*], [2 x i8 addrspace(2)*]* %5, i64 0, i64 %10
  %12 = bitcast i8 addrspace(2)** %11 to i8 addrspace(2)**
  %13 = load i8 addrspace(2)*, i8 addrspace(2)** %12, align 8
  %14 = extractelement <2 x i32> %3, i64 0
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds [8 x <2 x float>], [8 x <2 x float>] addrspace(2)* @"_ZL7kScreen", i64 0, i64 %15
  %17 = load <2 x float>, <2 x float> addrspace(2)* %16, align 8
  %18 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i8 addrspace(2)*, i32) @"air.map_screen_to_physical_coordinates.v2f32.p2i8.i32"(<2 x float> %17, i8 addrspace(2)* readonly nocapture %13, i32 0) argmemonly readonly nounwind willreturn
  %19 = shl i32 %9, 3
  %20 = add i32 %19, %14
  %21 = bitcast <2 x float> %18 to <2 x i32>
  %22 = extractelement <2 x i32> %21, i64 0
  %23 = shl i32 %20, 1
  %24 = zext i32 %23 to i64
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %24
  store i32 %22, i32 addrspace(1)* %25, align 4
  %26 = extractelement <2 x i32> %21, i64 1
  %27 = or i32 %23, 1
  %28 = zext i32 %27 to i64
  %29 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %28
  store i32 %26, i32 addrspace(1)* %29, align 4
  ret void
}

declare <2 x float> @"air.map_screen_to_physical_coordinates.v2f32.p2i8.i32"(<2 x float>, i8 addrspace(2)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress



!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50, !51}
!air.kernel = !{!58}
!air.compile_options = !{!59, !60, !61}
!llvm.ident = !{!62}
!air.version = !{!63}
!air.language_version = !{!64}
!43 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!44 = !{i32 1, !"wchar_size", i32 4}
!45 = !{i32 7, !"frame-pointer", i32 2}
!46 = !{i32 7, !"air.max_device_buffers", i32 31}
!47 = !{i32 7, !"air.max_constant_buffers", i32 31}
!48 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!49 = !{i32 7, !"air.max_textures", i32 128}
!50 = !{i32 7, !"air.max_read_write_textures", i32 8}
!51 = !{i32 7, !"air.max_samplers", i32 16}
!52 = !{}
!53 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"metal::rasterization_rate_map_data", !"air.arg_name", !"left"}
!54 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"metal::rasterization_rate_map_data", !"air.arg_name", !"right"}
!55 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!56 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tid"}
!57 = !{!53, !54, !55, !56}
!58 = !{void (i8 addrspace(2)*, i8 addrspace(2)*, i32 addrspace(1)*, <2 x i32>)* @"kernel_rate_map_pointer_array", !52, !57}
!59 = !{!"air.compile.denorms_disable"}
!60 = !{!"air.compile.fast_math_enable"}
!61 = !{!"air.compile.framebuffer_fetch_enable"}
!62 = !{!"Apple metal version 32023.921 (metalfe-32023.921.6)"}
!63 = !{i32 2, i32 8, i32 0}
!64 = !{!"Metal", i32 4, i32 0, i32 0}
