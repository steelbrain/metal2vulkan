; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "-"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.MapArguments" = type { <2 x float> addrspace(2)*, i8 addrspace(2)*, i8 addrspace(2)* }

define void @"kernel_rate_map_argument_buffer"(%"struct.MapArguments" addrspace(2)* align 8 dereferenceable(24) readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, <2 x i32> noundef %2) local_unnamed_addr argmemonly writeonly nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = extractelement <2 x i32> %2, i64 1
  %5 = icmp eq i32 %4, 0
  %6 = getelementptr inbounds %"struct.MapArguments", %"struct.MapArguments" addrspace(2)* %0, i64 0, i32 1
  %7 = getelementptr inbounds %"struct.MapArguments", %"struct.MapArguments" addrspace(2)* %0, i64 0, i32 2
  %8 = select i1 %5, i8 addrspace(2)* addrspace(2)* %6, i8 addrspace(2)* addrspace(2)* %7
  %9 = bitcast i8 addrspace(2)* addrspace(2)* %8 to i8 addrspace(2)* addrspace(2)*
  %10 = load i8 addrspace(2)*, i8 addrspace(2)* addrspace(2)* %9, align 8
  %11 = getelementptr inbounds %"struct.MapArguments", %"struct.MapArguments" addrspace(2)* %0, i64 0, i32 0
  %12 = load <2 x float> addrspace(2)*, <2 x float> addrspace(2)* addrspace(2)* %11, align 8
  %13 = extractelement <2 x i32> %2, i64 0
  %14 = zext i32 %13 to i64
  %15 = getelementptr inbounds <2 x float>, <2 x float> addrspace(2)* %12, i64 %14
  %16 = load <2 x float>, <2 x float> addrspace(2)* %15, align 8
  %17 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i8 addrspace(2)*, i32) @"air.map_physical_to_screen_coordinates.v2f32.p2i8.i32"(<2 x float> %16, i8 addrspace(2)* readonly nocapture %10, i32 0) argmemonly readonly nounwind willreturn
  %18 = shl i32 %4, 3
  %19 = add i32 %18, %13
  %20 = bitcast <2 x float> %17 to <2 x i32>
  %21 = extractelement <2 x i32> %20, i64 0
  %22 = shl i32 %19, 1
  %23 = zext i32 %22 to i64
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %23
  store i32 %21, i32 addrspace(1)* %24, align 4
  %25 = extractelement <2 x i32> %20, i64 1
  %26 = or i32 %22, 1
  %27 = zext i32 %26 to i64
  %28 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %27
  store i32 %25, i32 addrspace(1)* %28, align 4
  ret void
}

declare <2 x float> @"air.map_physical_to_screen_coordinates.v2f32.p2i8.i32"(<2 x float>, i8 addrspace(2)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!51, !52, !53, !54, !55, !56, !57, !58, !59}
!air.kernel = !{!69}
!air.compile_options = !{!70, !71, !72}
!llvm.ident = !{!73}
!air.version = !{!74}
!air.language_version = !{!75}
!51 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!52 = !{i32 1, !"wchar_size", i32 4}
!53 = !{i32 7, !"frame-pointer", i32 2}
!54 = !{i32 7, !"air.max_device_buffers", i32 31}
!55 = !{i32 7, !"air.max_constant_buffers", i32 31}
!56 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!57 = !{i32 7, !"air.max_textures", i32 128}
!58 = !{i32 7, !"air.max_read_write_textures", i32 8}
!59 = !{i32 7, !"air.max_samplers", i32 16}
!60 = !{}
!61 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"coordinates"}
!62 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"metal::rasterization_rate_map_data", !"air.arg_name", !"left"}
!63 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"metal::rasterization_rate_map_data", !"air.arg_name", !"right"}
!64 = !{i32 0, i32 8, i32 0, !"float2", !"coordinates", !"air.indirect_argument", !61, i32 8, i32 8, i32 0, !"metal::rasterization_rate_map_data", !"left", !"air.indirect_argument", !62, i32 16, i32 8, i32 0, !"metal::rasterization_rate_map_data", !"right", !"air.indirect_argument", !63}
!65 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 24, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !64, !"air.arg_type_size", i32 24, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"MapArguments", !"air.arg_name", !"arguments"}
!66 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!67 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tid"}
!68 = !{!65, !66, !67}
!69 = !{void (%"struct.MapArguments" addrspace(2)*, i32 addrspace(1)*, <2 x i32>)* @"kernel_rate_map_argument_buffer", !60, !68}
!70 = !{!"air.compile.denorms_disable"}
!71 = !{!"air.compile.fast_math_enable"}
!72 = !{!"air.compile.framebuffer_fetch_enable"}
!73 = !{!"Apple metal version 32023.921 (metalfe-32023.921.6)"}
!74 = !{i32 2, i32 8, i32 0}
!75 = !{!"Metal", i32 4, i32 0, i32 0}
