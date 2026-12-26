; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_imageblock_tile_to_texture_array.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_imageblock_tile_to_texture_array"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, %"struct.metal::_imageblock_base" %2, <2 x i16> noundef %3, <2 x i16> noundef %4) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="32" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %3, i32 0, i16 0) readonly nounwind willreturn
  %7 = extractelement <2 x i16> %3, i64 0
  %8 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.u.i16"(i16 %7) readnone nounwind willreturn
  %9 = insertelement <4 x half> undef, half %8, i64 0
  %10 = extractelement <2 x i16> %3, i64 1
  %11 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.u.i16"(i16 %10) readnone nounwind willreturn
  %12 = insertelement <4 x half> %9, half %11, i64 1
  %13 = fmul reassoc nnan ninf nsz arcp contract afn half %8, 0xH3800
  %14 = insertelement <4 x half> %12, half %13, i64 2
  %15 = fmul reassoc nnan ninf nsz arcp contract afn half %11, 0xH3400
  %16 = insertelement <4 x half> %14, half %15, i64 3
  %17 = bitcast i8 addrspace(4)* %6 to <4 x half> addrspace(4)*
  store <4 x half> %16, <4 x half> addrspace(4)* %17, align 8
  %18 = fmul reassoc nnan ninf nsz arcp contract afn half %11, 0xH5000
  %19 = fadd reassoc nnan ninf nsz arcp contract afn half %18, %8
  %20 = getelementptr inbounds i8, i8 addrspace(4)* %6, i64 8
  %21 = bitcast i8 addrspace(4)* %20 to half addrspace(4)*
  store half %19, half addrspace(4)* %21, align 8
  tail call void (i32, i32) @"air.wg.barrier"(i32 8, i32 1) convergent nounwind willreturn
  %22 = icmp eq <2 x i16> %3, zeroinitializer
  %23 = tail call i1 (<2 x i1>) @"air.all.v2i1"(<2 x i1> %22) readnone nounwind willreturn
  br i1 %23, label %24, label %25

24:
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d_array.i16.v4f16"(i8 addrspace(1)* nocapture %0, i8 addrspace(4)* nocapture %6, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %4, i16 2, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d_array.i16.f16"(i8 addrspace(1)* nocapture %1, i8 addrspace(4)* nocapture %20, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %4, i16 1, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  br label %25

25:
  ret void
}

declare half @"air.convert.f.f16.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.all.v2i1"(<2 x i1>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 addrspace(4)* @"air.imageblock_data"(<2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d_array.i16.v4f16"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d_array.i16.f16"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

!llvm.module.flags = !{!51, !52, !53, !54, !55, !56, !57, !58, !59}
!air.kernel = !{!68}
!air.compile_options = !{!69, !70, !71}
!llvm.ident = !{!72}
!air.version = !{!73}
!air.language_version = !{!74}
!air.source_file_name = !{!75}
!51 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!52 = !{i32 1, !"wchar_size", i32 4}
!53 = !{i32 7, !"frame-pointer", i32 2}
!54 = !{i32 7, !"air.max_device_buffers", i32 31}
!55 = !{i32 7, !"air.max_constant_buffers", i32 31}
!56 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!57 = !{i32 7, !"air.max_textures", i32 128}
!58 = !{i32 7, !"air.max_read_write_textures", i32 8}
!59 = !{i32 7, !"air.max_samplers", i32 16}
!60 = !{}
!61 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<half, write>", !"air.arg_name", !"colourOut"}
!62 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<half, write>", !"air.arg_name", !"weightOut"}
!63 = !{i32 0, i32 8, i32 0, !"half4", !"colour", i32 8, i32 2, i32 0, !"half", !"weight"}
!64 = !{i32 2, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 16, !"air.struct_type_info", !63, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"imageblock<ArrCell, layout_explicit>", !"air.arg_name", !"img"}
!65 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}
!66 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"gid"}
!67 = !{!61, !62, !64, !65, !66}
!68 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, %"struct.metal::_imageblock_base", <2 x i16>, <2 x i16>)* @"kernel_imageblock_tile_to_texture_array", !60, !67}
!69 = !{!"air.compile.denorms_disable"}
!70 = !{!"air.compile.fast_math_enable"}
!71 = !{!"air.compile.framebuffer_fetch_enable"}
!72 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!73 = !{i32 2, i32 8, i32 0}
!74 = !{!"Metal", i32 3, i32 2, i32 0}
!75 = !{!"kernel_imageblock_tile_to_texture_array.metal"}
