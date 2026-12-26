; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_imageblock_extent.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_imageblock_extent"(%"struct.metal::_imageblock_base" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, <2 x i16> noundef %2) local_unnamed_addr nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = extractelement <2 x i16> %2, i64 1
  %5 = zext i16 %4 to i32
  %6 = shl nuw nsw i32 %5, 4
  %7 = extractelement <2 x i16> %2, i64 0
  %8 = zext i16 %7 to i32
  %9 = add nuw nsw i32 %6, %8
  %10 = shl nuw nsw i32 %9, 2
  %11 = tail call i16 () @"air.get_imageblock_width"() readnone nounwind willreturn
  %12 = zext i16 %11 to i32
  %13 = zext i32 %10 to i64
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %13
  store i32 %12, i32 addrspace(1)* %14, align 4
  %15 = tail call i16 () @"air.get_imageblock_height"() readnone nounwind willreturn
  %16 = zext i16 %15 to i32
  %17 = or i32 %10, 1
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %18
  store i32 %16, i32 addrspace(1)* %19, align 4
  %20 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.v4f16"(i32 0, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %21 = bitcast <4 x half> %20 to <4 x i16>
  %22 = extractelement <4 x i16> %21, i64 0
  %23 = zext i16 %22 to i32
  %24 = or i32 %10, 2
  %25 = zext i32 %24 to i64
  %26 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %25
  store i32 %23, i32 addrspace(1)* %26, align 4
  %27 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.v4f16"(i32 0, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %28 = bitcast <4 x half> %27 to <4 x i16>
  %29 = extractelement <4 x i16> %28, i64 2
  %30 = zext i16 %29 to i32
  %31 = or i32 %10, 3
  %32 = zext i32 %31 to i64
  %33 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %32
  store i32 %30, i32 addrspace(1)* %33, align 4
  ret void
}

declare i16 @"air.get_imageblock_width"() local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.get_imageblock_height"() local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.load.implicit_imageblock.v4f16"(i32, <2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!47, !48, !49, !50, !51, !52, !53, !54, !55}
!air.kernel = !{!62}
!air.compile_options = !{!63, !64, !65}
!llvm.ident = !{!66}
!air.version = !{!67}
!air.language_version = !{!68}
!air.source_file_name = !{!69}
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
!57 = !{i32 0, i32 8, i32 0, !"half4", !"value", !"air.render_target", i32 0}
!58 = !{i32 0, !"air.imageblock", !"implicit", !"air.struct_type_info", !57, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"imageblock<IBColor, layout_implicit>", !"air.arg_name", !"block"}
!59 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!60 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"pos"}
!61 = !{!58, !59, !60}
!62 = !{void (%"struct.metal::_imageblock_base", i32 addrspace(1)*, <2 x i16>)* @"kernel_imageblock_extent", !56, !61}
!63 = !{!"air.compile.denorms_disable"}
!64 = !{!"air.compile.fast_math_enable"}
!65 = !{!"air.compile.framebuffer_fetch_enable"}
!66 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!67 = !{i32 2, i32 8, i32 0}
!68 = !{!"Metal", i32 4, i32 0, i32 0}
!69 = !{!"kernel_imageblock_extent.metal"}
