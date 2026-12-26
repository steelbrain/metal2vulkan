; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_unpack_packed_pixels.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_pixel_type" = type { i32 }
%"struct.metal::_pixel_type.0" = type { i32 }

define void @"kernel_unpack_packed_pixels"(float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, %"struct.metal::_pixel_type" addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, %"struct.metal::_pixel_type.0" addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3, i32 noundef %4) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = load i32, i32 addrspace(1)* %1, align 4
  %7 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (i32) @"air.unpack.unorm.rgb10a2.v4f32"(i32 %6) readnone nounwind willreturn
  %8 = getelementptr inbounds %"struct.metal::_pixel_type", %"struct.metal::_pixel_type" addrspace(1)* %2, i64 0, i32 0
  %9 = load i32, i32 addrspace(1)* %8, align 4
  %10 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (i32) @"air.unpack.unorm.rg11b10f.v3f32"(i32 %9) readnone nounwind willreturn
  %11 = getelementptr inbounds %"struct.metal::_pixel_type.0", %"struct.metal::_pixel_type.0" addrspace(1)* %3, i64 0, i32 0
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (i32) @"air.unpack.unorm.rgb9e5.v3f32"(i32 %12) readnone nounwind willreturn
  %14 = extractelement <4 x float> %7, i64 0
  store float %14, float addrspace(1)* %0, align 4
  %15 = extractelement <4 x float> %7, i64 1
  %16 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  store float %15, float addrspace(1)* %16, align 4
  %17 = extractelement <4 x float> %7, i64 2
  %18 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  store float %17, float addrspace(1)* %18, align 4
  %19 = extractelement <4 x float> %7, i64 3
  %20 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  store float %19, float addrspace(1)* %20, align 4
  %21 = extractelement <3 x float> %10, i64 0
  %22 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  store float %21, float addrspace(1)* %22, align 4
  %23 = extractelement <3 x float> %10, i64 1
  %24 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  store float %23, float addrspace(1)* %24, align 4
  %25 = extractelement <3 x float> %10, i64 2
  %26 = getelementptr inbounds float, float addrspace(1)* %0, i64 6
  store float %25, float addrspace(1)* %26, align 4
  %27 = extractelement <3 x float> %13, i64 0
  %28 = getelementptr inbounds float, float addrspace(1)* %0, i64 7
  store float %27, float addrspace(1)* %28, align 4
  %29 = extractelement <3 x float> %13, i64 1
  %30 = getelementptr inbounds float, float addrspace(1)* %0, i64 8
  store float %29, float addrspace(1)* %30, align 4
  %31 = extractelement <3 x float> %13, i64 2
  %32 = getelementptr inbounds float, float addrspace(1)* %0, i64 9
  store float %31, float addrspace(1)* %32, align 4
  ret void
}

declare <4 x float> @"air.unpack.unorm.rgb10a2.v4f32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.unpack.unorm.rg11b10f.v3f32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.unpack.unorm.rgb9e5.v3f32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!47, !48, !49, !50, !51, !52, !53, !54, !55}
!air.kernel = !{!63}
!air.compile_options = !{!64, !65, !66}
!llvm.ident = !{!67}
!air.version = !{!68}
!air.language_version = !{!69}
!air.source_file_name = !{!70}
!47 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!48 = !{i32 1, !"wchar_size", i32 4}
!49 = !{i32 7, !"frame-pointer", i32 2}
!50 = !{i32 7, !"air.max_device_buffers", i32 31}
!51 = !{i32 7, !"air.max_constant_buffers", i32 31}
!52 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!53 = !{i32 7, !"air.max_textures", i32 128}
!54 = !{i32 7, !"air.max_read_write_textures", i32 8}
!55 = !{i32 7, !"air.max_samplers", i32 16}
!56 = !{}
!57 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!58 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!59 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"rg11b10f<float3>", !"air.arg_name", !"fpix"}
!60 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"rgb9e5<float3>", !"air.arg_name", !"epix"}
!61 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid", !"air.arg_unused"}
!62 = !{!57, !58, !59, !60, !61}
!63 = !{void (float addrspace(1)*, i32 addrspace(1)*, %"struct.metal::_pixel_type" addrspace(1)*, %"struct.metal::_pixel_type.0" addrspace(1)*, i32)* @"kernel_unpack_packed_pixels", !56, !62}
!64 = !{!"air.compile.denorms_disable"}
!65 = !{!"air.compile.fast_math_enable"}
!66 = !{!"air.compile.framebuffer_fetch_enable"}
!67 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!68 = !{i32 2, i32 8, i32 0}
!69 = !{!"Metal", i32 4, i32 0, i32 0}
!70 = !{!"kernel_unpack_packed_pixels.metal"}
