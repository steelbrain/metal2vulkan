; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_imageblock_scaled_tile.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_imageblock_scaled_tile"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, %"struct.metal::_imageblock_base" %2, <2 x i16> noundef %3, <2 x i16> noundef %4) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="32" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = shl <2 x i16> %3, <i16 1, i16 1>
  %7 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %6, i32 0, i16 0) readonly nounwind willreturn
  %8 = extractelement <2 x i16> %6, i64 0
  %9 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %8) readnone nounwind willreturn
  %10 = insertelement <4 x float> undef, float %9, i64 0
  %11 = extractelement <2 x i16> %6, i64 1
  %12 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %11) readnone nounwind willreturn
  %13 = insertelement <4 x float> %10, float %12, i64 1
  %14 = fmul reassoc nnan ninf nsz arcp contract afn float %9, 0x3FE0000000000000
  %15 = insertelement <4 x float> %13, float %14, i64 2
  %16 = fmul reassoc nnan ninf nsz arcp contract afn float %12, 0x3FD0000000000000
  %17 = insertelement <4 x float> %15, float %16, i64 3
  %18 = bitcast i8 addrspace(4)* %7 to <4 x float> addrspace(4)*
  store <4 x float> %17, <4 x float> addrspace(4)* %18, align 16
  %19 = fmul reassoc nnan ninf nsz arcp contract afn float %12, 0x4030000000000000
  %20 = fadd reassoc nnan ninf nsz arcp contract afn float %19, %9
  %21 = getelementptr inbounds i8, i8 addrspace(4)* %7, i64 16
  %22 = bitcast i8 addrspace(4)* %21 to float addrspace(4)*
  store float %20, float addrspace(4)* %22, align 16
  %23 = or <2 x i16> %6, <i16 1, i16 0>
  %24 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %23, i32 0, i16 0) readonly nounwind willreturn
  %25 = extractelement <2 x i16> %23, i64 0
  %26 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %25) readnone nounwind willreturn
  %27 = insertelement <4 x float> undef, float %26, i64 0
  %28 = extractelement <2 x i16> %23, i64 1
  %29 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %28) readnone nounwind willreturn
  %30 = insertelement <4 x float> %27, float %29, i64 1
  %31 = fmul reassoc nnan ninf nsz arcp contract afn float %26, 0x3FE0000000000000
  %32 = insertelement <4 x float> %30, float %31, i64 2
  %33 = fmul reassoc nnan ninf nsz arcp contract afn float %29, 0x3FD0000000000000
  %34 = insertelement <4 x float> %32, float %33, i64 3
  %35 = bitcast i8 addrspace(4)* %24 to <4 x float> addrspace(4)*
  store <4 x float> %34, <4 x float> addrspace(4)* %35, align 16
  %36 = fmul reassoc nnan ninf nsz arcp contract afn float %29, 0x4030000000000000
  %37 = fadd reassoc nnan ninf nsz arcp contract afn float %36, %26
  %38 = getelementptr inbounds i8, i8 addrspace(4)* %24, i64 16
  %39 = bitcast i8 addrspace(4)* %38 to float addrspace(4)*
  store float %37, float addrspace(4)* %39, align 16
  %40 = or <2 x i16> %6, <i16 0, i16 1>
  %41 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %40, i32 0, i16 0) readonly nounwind willreturn
  %42 = extractelement <2 x i16> %40, i64 0
  %43 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %42) readnone nounwind willreturn
  %44 = insertelement <4 x float> undef, float %43, i64 0
  %45 = extractelement <2 x i16> %40, i64 1
  %46 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %45) readnone nounwind willreturn
  %47 = insertelement <4 x float> %44, float %46, i64 1
  %48 = fmul reassoc nnan ninf nsz arcp contract afn float %43, 0x3FE0000000000000
  %49 = insertelement <4 x float> %47, float %48, i64 2
  %50 = fmul reassoc nnan ninf nsz arcp contract afn float %46, 0x3FD0000000000000
  %51 = insertelement <4 x float> %49, float %50, i64 3
  %52 = bitcast i8 addrspace(4)* %41 to <4 x float> addrspace(4)*
  store <4 x float> %51, <4 x float> addrspace(4)* %52, align 16
  %53 = fmul reassoc nnan ninf nsz arcp contract afn float %46, 0x4030000000000000
  %54 = fadd reassoc nnan ninf nsz arcp contract afn float %53, %43
  %55 = getelementptr inbounds i8, i8 addrspace(4)* %41, i64 16
  %56 = bitcast i8 addrspace(4)* %55 to float addrspace(4)*
  store float %54, float addrspace(4)* %56, align 16
  %57 = or <2 x i16> %6, <i16 1, i16 1>
  %58 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %57, i32 0, i16 0) readonly nounwind willreturn
  %59 = extractelement <2 x i16> %57, i64 0
  %60 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %59) readnone nounwind willreturn
  %61 = insertelement <4 x float> undef, float %60, i64 0
  %62 = extractelement <2 x i16> %57, i64 1
  %63 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %62) readnone nounwind willreturn
  %64 = insertelement <4 x float> %61, float %63, i64 1
  %65 = fmul reassoc nnan ninf nsz arcp contract afn float %60, 0x3FE0000000000000
  %66 = insertelement <4 x float> %64, float %65, i64 2
  %67 = fmul reassoc nnan ninf nsz arcp contract afn float %63, 0x3FD0000000000000
  %68 = insertelement <4 x float> %66, float %67, i64 3
  %69 = bitcast i8 addrspace(4)* %58 to <4 x float> addrspace(4)*
  store <4 x float> %68, <4 x float> addrspace(4)* %69, align 16
  %70 = fmul reassoc nnan ninf nsz arcp contract afn float %63, 0x4030000000000000
  %71 = fadd reassoc nnan ninf nsz arcp contract afn float %70, %60
  %72 = getelementptr inbounds i8, i8 addrspace(4)* %58, i64 16
  %73 = bitcast i8 addrspace(4)* %72 to float addrspace(4)*
  store float %71, float addrspace(4)* %73, align 16
  tail call void (i32, i32) @"air.wg.barrier"(i32 8, i32 1) convergent nounwind willreturn
  %74 = icmp eq <2 x i16> %3, zeroinitializer
  %75 = tail call i1 (<2 x i1>) @"air.all.v2i1"(<2 x i1> %74) readnone nounwind willreturn
  br i1 %75, label %76, label %79

76:
  %77 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> zeroinitializer, i32 0, i16 0) readonly nounwind willreturn
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d.i16.v4f32"(i8 addrspace(1)* nocapture %0, i8 addrspace(4)* nocapture %77, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %4, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  %78 = getelementptr inbounds i8, i8 addrspace(4)* %77, i64 16
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d.i16.f32"(i8 addrspace(1)* nocapture %1, i8 addrspace(4)* nocapture %78, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %4, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  br label %79

79:
  ret void
}

declare float @"air.convert.f.f32.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.all.v2i1"(<2 x i1>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 addrspace(4)* @"air.imageblock_data"(<2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d.i16.v4f32"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d.i16.f32"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

!llvm.module.flags = !{!52, !53, !54, !55, !56, !57, !58, !59, !60}
!air.kernel = !{!69}
!air.compile_options = !{!70, !71, !72}
!llvm.ident = !{!73}
!air.version = !{!74}
!air.language_version = !{!75}
!air.source_file_name = !{!76}
!52 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!53 = !{i32 1, !"wchar_size", i32 4}
!54 = !{i32 7, !"frame-pointer", i32 2}
!55 = !{i32 7, !"air.max_device_buffers", i32 31}
!56 = !{i32 7, !"air.max_constant_buffers", i32 31}
!57 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!58 = !{i32 7, !"air.max_textures", i32 128}
!59 = !{i32 7, !"air.max_read_write_textures", i32 8}
!60 = !{i32 7, !"air.max_samplers", i32 16}
!61 = !{}
!62 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"colourOut"}
!63 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"weightOut"}
!64 = !{i32 0, i32 16, i32 0, !"float4", !"colour", i32 16, i32 4, i32 0, !"float", !"weight"}
!65 = !{i32 2, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 32, !"air.struct_type_info", !64, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"imageblock<TileCell, layout_explicit>", !"air.arg_name", !"img"}
!66 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}
!67 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"gid"}
!68 = !{!62, !63, !65, !66, !67}
!69 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, %"struct.metal::_imageblock_base", <2 x i16>, <2 x i16>)* @"kernel_imageblock_scaled_tile", !61, !68}
!70 = !{!"air.compile.denorms_disable"}
!71 = !{!"air.compile.fast_math_enable"}
!72 = !{!"air.compile.framebuffer_fetch_enable"}
!73 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!74 = !{i32 2, i32 8, i32 0}
!75 = !{!"Metal", i32 4, i32 0, i32 0}
!76 = !{!"kernel_imageblock_scaled_tile.metal"}
