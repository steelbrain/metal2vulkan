; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_implicit_imageblock_half4.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_implicit_imageblock_half4"(%"struct.metal::_imageblock_base" %0, <4 x half> addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, <2 x i16> noundef %2) local_unnamed_addr nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.v4f16"(i32 0, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %5 = fadd reassoc nnan ninf nsz arcp contract afn <4 x half> %4, <half 0xH3C00, half 0xH3C00, half 0xH3C00, half 0xH3C00>
  tail call void (<4 x half>, i32, <2 x i16>, i32, i16) @"air.store.implicit_imageblock.v4f16"(<4 x half> %5, i32 0, <2 x i16> %2, i32 0, i16 0) writeonly nounwind willreturn
  %6 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.v4f16"(i32 0, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %7 = extractelement <2 x i16> %2, i64 1
  %8 = zext i16 %7 to i32
  %9 = shl nuw nsw i32 %8, 4
  %10 = extractelement <2 x i16> %2, i64 0
  %11 = zext i16 %10 to i32
  %12 = add nuw nsw i32 %9, %11
  %13 = zext i32 %12 to i64
  %14 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %1, i64 %13
  store <4 x half> %6, <4 x half> addrspace(1)* %14, align 8
  ret void
}

declare <4 x half> @"air.load.implicit_imageblock.v4f16"(i32, <2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare void @"air.store.implicit_imageblock.v4f16"(<4 x half>, i32, <2 x i16>, i32, i16) local_unnamed_addr writeonly nounwind willreturn mustprogress

!llvm.module.flags = !{!46, !47, !48, !49, !50, !51, !52, !53, !54}
!air.kernel = !{!61}
!air.compile_options = !{!62, !63, !64}
!llvm.ident = !{!65}
!air.version = !{!66}
!air.language_version = !{!67}
!air.source_file_name = !{!68}
!46 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!47 = !{i32 1, !"wchar_size", i32 4}
!48 = !{i32 7, !"frame-pointer", i32 2}
!49 = !{i32 7, !"air.max_device_buffers", i32 31}
!50 = !{i32 7, !"air.max_constant_buffers", i32 31}
!51 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!52 = !{i32 7, !"air.max_textures", i32 128}
!53 = !{i32 7, !"air.max_read_write_textures", i32 8}
!54 = !{i32 7, !"air.max_samplers", i32 16}
!55 = !{}
!56 = !{i32 0, i32 8, i32 0, !"half4", !"value", !"air.render_target", i32 0}
!57 = !{i32 0, !"air.imageblock", !"implicit", !"air.struct_type_info", !56, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"imageblock<ImplicitColor, layout_implicit>", !"air.arg_name", !"block"}
!58 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"observed"}
!59 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"position"}
!60 = !{!57, !58, !59}
!61 = !{void (%"struct.metal::_imageblock_base", <4 x half> addrspace(1)*, <2 x i16>)* @"kernel_implicit_imageblock_half4", !55, !60}
!62 = !{!"air.compile.denorms_disable"}
!63 = !{!"air.compile.fast_math_enable"}
!64 = !{!"air.compile.framebuffer_fetch_enable"}
!65 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!66 = !{i32 2, i32 8, i32 0}
!67 = !{!"Metal", i32 4, i32 0, i32 0}
!68 = !{!"kernel_implicit_imageblock_half4.metal"}
