; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_imageblock_float_tile_to_array.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_imageblock_float_tile_to_array"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, %"struct.metal::_imageblock_base" %2, <2 x i16> noundef %3, <2 x i16> noundef %4) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="32" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %3, i32 0, i16 0) readonly nounwind willreturn
  %7 = extractelement <2 x i16> %3, i64 0
  %8 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %7) readnone nounwind willreturn
  %9 = fmul reassoc nnan ninf nsz arcp contract afn float %8, 0x3F50000000000000
  %10 = extractelement <2 x i16> %3, i64 1
  %11 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %10) readnone nounwind willreturn
  %12 = fmul reassoc nnan ninf nsz arcp contract afn float %11, 0x3F50000000000000
  %13 = zext i16 %7 to i32
  %14 = zext i16 %10 to i32
  %15 = shl nuw nsw i32 %14, 4
  %16 = add nuw nsw i32 %15, %13
  %17 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.s.i32"(i32 %16) readnone nounwind willreturn
  %18 = fmul reassoc nnan ninf nsz arcp contract afn float %17, 0x3F50000000000000
  %19 = fadd reassoc nnan ninf nsz arcp contract afn float %9, 0x3FF0000000000000
  %20 = insertelement <4 x float> undef, float %19, i64 0
  %21 = fadd reassoc nnan ninf nsz arcp contract afn float %12, 0x3FF0000000000000
  %22 = insertelement <4 x float> %20, float %21, i64 1
  %23 = fsub reassoc nnan ninf nsz arcp contract afn float 0x3FF0000000000000, %9
  %24 = insertelement <4 x float> %22, float %23, i64 2
  %25 = fsub reassoc nnan ninf nsz arcp contract afn float 0x3FF0000000000000, %12
  %26 = insertelement <4 x float> %24, float %25, i64 3
  %27 = bitcast i8 addrspace(4)* %6 to <4 x float> addrspace(4)*
  store <4 x float> %26, <4 x float> addrspace(4)* %27, align 16
  %28 = fadd reassoc nnan ninf nsz arcp contract afn float %18, 0x4000000000000000
  %29 = insertelement <4 x float> undef, float %28, i64 0
  %30 = fadd reassoc nnan ninf nsz arcp contract afn float %18, 0x4008000000000000
  %31 = insertelement <4 x float> %29, float %30, i64 1
  %32 = fadd reassoc nnan ninf nsz arcp contract afn float %18, 0x4010000000000000
  %33 = insertelement <4 x float> %31, float %32, i64 2
  %34 = fadd reassoc nnan ninf nsz arcp contract afn float %18, 0x4014000000000000
  %35 = insertelement <4 x float> %33, float %34, i64 3
  %36 = getelementptr inbounds i8, i8 addrspace(4)* %6, i64 16
  %37 = bitcast i8 addrspace(4)* %36 to <4 x float> addrspace(4)*
  store <4 x float> %35, <4 x float> addrspace(4)* %37, align 16
  tail call void (i32, i32) @"air.wg.barrier"(i32 8, i32 1) convergent nounwind willreturn
  %38 = icmp eq <2 x i16> %3, zeroinitializer
  %39 = tail call i1 (<2 x i1>) @"air.all.v2i1"(<2 x i1> %38) readnone nounwind willreturn
  br i1 %39, label %40, label %41

40:
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d_array.i16.v4f32"(i8 addrspace(1)* nocapture %0, i8 addrspace(4)* nocapture %6, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %4, i16 2, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d_array.i16.v4f32"(i8 addrspace(1)* nocapture %1, i8 addrspace(4)* nocapture %36, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %4, i16 0, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  br label %41

41:
  ret void
}

declare float @"air.convert.f.f32.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.convert.f.f32.s.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.all.v2i1"(<2 x i1>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 addrspace(4)* @"air.imageblock_data"(<2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d_array.i16.v4f32"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i16, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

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
!61 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<float, write>", !"air.arg_name", !"colourOut"}
!62 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<float, write>", !"air.arg_name", !"auxOut"}
!63 = !{i32 0, i32 16, i32 0, !"float4", !"colour", i32 16, i32 16, i32 0, !"float4", !"aux"}
!64 = !{i32 2, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 32, !"air.struct_type_info", !63, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"imageblock<FCell, layout_explicit>", !"air.arg_name", !"img"}
!65 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}
!66 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"gid"}
!67 = !{!61, !62, !64, !65, !66}
!68 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, %"struct.metal::_imageblock_base", <2 x i16>, <2 x i16>)* @"kernel_imageblock_float_tile_to_array", !60, !67}
!69 = !{!"air.compile.denorms_disable"}
!70 = !{!"air.compile.fast_math_enable"}
!71 = !{!"air.compile.framebuffer_fetch_enable"}
!72 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!73 = !{i32 2, i32 8, i32 0}
!74 = !{!"Metal", i32 4, i32 0, i32 0}
!75 = !{!"kernel_imageblock_float_tile_to_array.metal"}
