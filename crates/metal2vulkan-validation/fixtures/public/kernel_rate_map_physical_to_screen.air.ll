; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_rate_map_physical_to_screen.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZL9kPhysical" = internal unnamed_addr addrspace(2) constant [8 x <2 x float>] [<2 x float> zeroinitializer, <2 x float> <float 0x3FF8000000000000, float 0x4004000000000000>, <2 x float> <float 0x403F400000000000, float 0x4047E00000000000>, <2 x float> <float 0x404FC00000000000, float 0x404FC00000000000>, <2 x float> <float 0x4050000000000000, float 0x4050000000000000>, <2 x float> <float 0x4054000000000000, float 0x401D000000000000>, <2 x float> <float 0xC00C000000000000, float 0x4000000000000000>, <2 x float> <float 0x4020400000000000, float 0x404BF00000000000>], align 8

define void @"kernel_rate_map_physical_to_screen"(i8 addrspace(2)* align 1 readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly writeonly nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = zext i32 %2 to i64
  %5 = getelementptr inbounds [8 x <2 x float>], [8 x <2 x float>] addrspace(2)* @"_ZL9kPhysical", i64 0, i64 %4
  %6 = load <2 x float>, <2 x float> addrspace(2)* %5, align 8
  %7 = bitcast i8 addrspace(2)* %0 to i8 addrspace(2)*
  %8 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i8 addrspace(2)*, i32) @"air.map_physical_to_screen_coordinates.v2f32.p2i8.i32"(<2 x float> %6, i8 addrspace(2)* readonly nocapture %7, i32 0) argmemonly readonly nounwind willreturn
  %9 = bitcast <2 x float> %8 to <2 x i32>
  %10 = extractelement <2 x i32> %9, i64 0
  %11 = shl i32 %2, 1
  %12 = zext i32 %11 to i64
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %12
  store i32 %10, i32 addrspace(1)* %13, align 4
  %14 = extractelement <2 x i32> %9, i64 1
  %15 = or i32 %11, 1
  %16 = zext i32 %15 to i64
  %17 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %16
  store i32 %14, i32 addrspace(1)* %17, align 4
  ret void
}

declare <2 x float> @"air.map_physical_to_screen_coordinates.v2f32.p2i8.i32"(<2 x float>, i8 addrspace(2)* readonly nocapture, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!41, !42, !43, !44, !45, !46, !47, !48, !49}
!air.kernel = !{!55}
!air.compile_options = !{!56, !57, !58}
!llvm.ident = !{!59}
!air.version = !{!60}
!air.language_version = !{!61}
!air.source_file_name = !{!62}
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
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"metal::rasterization_rate_map_data", !"air.arg_name", !"map"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!53 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!54 = !{!51, !52, !53}
!55 = !{void (i8 addrspace(2)*, i32 addrspace(1)*, i32)* @"kernel_rate_map_physical_to_screen", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 4, i32 0, i32 0}
!62 = !{!"kernel_rate_map_physical_to_screen.metal"}
