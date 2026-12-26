; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_imageblock_runtime_slice_region.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_imageblock_runtime_slice_region"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, %"struct.metal::_imageblock_base" %3, <2 x i16> noundef %4, <2 x i16> noundef %5) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %7 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %4, i32 0, i16 0) readonly nounwind willreturn
  %8 = extractelement <2 x i16> %4, i64 0
  %9 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %8) readnone nounwind willreturn
  %10 = extractelement <2 x i16> %4, i64 1
  %11 = tail call reassoc nnan ninf nsz arcp contract afn float (i16) @"air.convert.f.f32.u.i16"(i16 %10) readnone nounwind willreturn
  %12 = insertelement <4 x float> undef, float %9, i64 0
  %13 = insertelement <4 x float> %12, float %11, i64 1
  %14 = fmul reassoc nnan ninf nsz arcp contract afn float %9, 0x3FE0000000000000
  %15 = fadd reassoc nnan ninf nsz arcp contract afn float %14, 0x3FD0000000000000
  %16 = insertelement <4 x float> %13, float %15, i64 2
  %17 = fmul reassoc nnan ninf nsz arcp contract afn float %11, 0x3FD0000000000000
  %18 = fadd reassoc nnan ninf nsz arcp contract afn float %17, 0x3FE0000000000000
  %19 = insertelement <4 x float> %16, float %18, i64 3
  %20 = bitcast i8 addrspace(4)* %7 to <4 x float> addrspace(4)*
  store <4 x float> %19, <4 x float> addrspace(4)* %20, align 16
  %21 = mul i16 %8, 7
  %22 = add i16 %21, -3
  %23 = insertelement <4 x i16> undef, i16 %22, i64 0
  %24 = mul i16 %10, 11
  %25 = add i16 %24, -5
  %26 = insertelement <4 x i16> %23, i16 %25, i64 1
  %27 = mul i16 %8, 100
  %28 = add i16 %27, %10
  %29 = insertelement <4 x i16> %26, i16 %28, i64 2
  %30 = mul i16 %10, -16
  %31 = sub i16 %30, %8
  %32 = insertelement <4 x i16> %29, i16 %31, i64 3
  %33 = getelementptr inbounds i8, i8 addrspace(4)* %7, i64 16
  %34 = bitcast i8 addrspace(4)* %33 to <4 x i16> addrspace(4)*
  store <4 x i16> %32, <4 x i16> addrspace(4)* %34, align 16
  %35 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.u.i16"(i16 %8) readnone nounwind willreturn
  %36 = tail call reassoc nnan ninf nsz arcp contract afn half (i16) @"air.convert.f.f16.u.i16"(i16 %10) readnone nounwind willreturn
  %37 = fmul reassoc nnan ninf nsz arcp contract afn half %36, 0xH4800
  %38 = fadd reassoc nnan ninf nsz arcp contract afn half %37, %35
  %39 = getelementptr inbounds i8, i8 addrspace(4)* %7, i64 24
  %40 = bitcast i8 addrspace(4)* %39 to half addrspace(4)*
  store half %38, half addrspace(4)* %40, align 8
  tail call void (i32, i32) @"air.wg.barrier"(i32 8, i32 1) convergent nounwind willreturn
  %41 = icmp eq <2 x i16> %4, zeroinitializer
  %42 = tail call i1 (<2 x i1>) @"air.all.v2i1"(<2 x i1> %41) readnone nounwind willreturn
  br i1 %42, label %43, label %54

43:
  %44 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> zeroinitializer, i32 0, i16 0) readonly nounwind willreturn
  %45 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> <i16 4, i16 4>, i32 0, i16 0) readonly nounwind willreturn
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32) @"air.write_imageblock_slice_to_texture_2d.v4f32"(i8 addrspace(1)* nocapture %0, i8 addrspace(4)* nocapture %44, i1 true, <2 x i16> zeroinitializer, <2 x i16> %5, <2 x i32> zeroinitializer, i32 0, i1 false, i32 2) argmemonly nounwind willreturn
  %46 = getelementptr inbounds i8, i8 addrspace(4)* %44, i64 16
  %47 = lshr <2 x i16> %5, <i16 1, i16 1>
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32) @"air.write_imageblock_slice_to_texture_2d.i16.v4i16"(i8 addrspace(1)* nocapture %1, i8 addrspace(4)* nocapture %46, i1 true, <2 x i16> zeroinitializer, <2 x i16> %47, <2 x i16> <i16 8, i16 0>, i16 0, i1 false, i32 2) argmemonly nounwind willreturn
  %48 = tail call i8 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> <i16 5, i16 3>, i32 0, i16 0) readonly nounwind willreturn
  %49 = getelementptr inbounds i8, i8 addrspace(4)* %45, i64 24
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32) @"air.write_imageblock_slice_to_texture_2d.f16"(i8 addrspace(1)* nocapture %2, i8 addrspace(4)* nocapture %49, i1 true, <2 x i16> zeroinitializer, <2 x i16> %47, <2 x i32> <i32 0, i32 8>, i32 0, i1 false, i32 2) argmemonly nounwind willreturn
  %50 = getelementptr inbounds i8, i8 addrspace(4)* %44, i64 24
  %51 = lshr <2 x i16> %5, <i16 2, i16 2>
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32) @"air.write_imageblock_slice_to_texture_2d.f16"(i8 addrspace(1)* nocapture %2, i8 addrspace(4)* nocapture %50, i1 true, <2 x i16> zeroinitializer, <2 x i16> %51, <2 x i32> <i32 8, i32 8>, i32 0, i1 false, i32 2) argmemonly nounwind willreturn
  %52 = getelementptr inbounds i8, i8 addrspace(4)* %48, i64 24
  %53 = lshr <2 x i16> %5, <i16 3, i16 3>
  tail call void (i8 addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32) @"air.write_imageblock_slice_to_texture_2d.f16"(i8 addrspace(1)* nocapture %2, i8 addrspace(4)* nocapture %52, i1 true, <2 x i16> zeroinitializer, <2 x i16> %53, <2 x i32> <i32 12, i32 12>, i32 0, i1 false, i32 2) argmemonly nounwind willreturn
  br label %54

54:
  ret void
}

declare float @"air.convert.f.f32.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.convert.f.f16.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.all.v2i1"(<2 x i1>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 addrspace(4)* @"air.imageblock_data"(<2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d.v4f32"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d.i16.v4i16"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare void @"air.write_imageblock_slice_to_texture_2d.f16"(i8 addrspace(1)* nocapture, i8 addrspace(4)* nocapture, i1, <2 x i16>, <2 x i16>, <2 x i32>, i32, i1, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

!llvm.module.flags = !{!59, !60, !61, !62, !63, !64, !65, !66, !67}
!air.kernel = !{!77}
!air.compile_options = !{!78, !79, !80}
!llvm.ident = !{!81}
!air.version = !{!82}
!air.language_version = !{!83}
!air.source_file_name = !{!84}
!59 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!60 = !{i32 1, !"wchar_size", i32 4}
!61 = !{i32 7, !"frame-pointer", i32 2}
!62 = !{i32 7, !"air.max_device_buffers", i32 31}
!63 = !{i32 7, !"air.max_constant_buffers", i32 31}
!64 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!65 = !{i32 7, !"air.max_textures", i32 128}
!66 = !{i32 7, !"air.max_read_write_textures", i32 8}
!67 = !{i32 7, !"air.max_samplers", i32 16}
!68 = !{}
!69 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"colourOut"}
!70 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<short, write>", !"air.arg_name", !"codeOut"}
!71 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<half, write>", !"air.arg_name", !"weightOut"}
!72 = !{i32 0, i32 16, i32 0, !"float4", !"colour", i32 16, i32 8, i32 0, !"short4", !"code", i32 24, i32 2, i32 0, !"half", !"weight"}
!73 = !{i32 3, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 32, !"air.struct_type_info", !72, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"imageblock<TileCell, layout_explicit>", !"air.arg_name", !"img"}
!74 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}
!75 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"tgSize"}
!76 = !{!69, !70, !71, !73, !74, !75}
!77 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, %"struct.metal::_imageblock_base", <2 x i16>, <2 x i16>)* @"kernel_imageblock_runtime_slice_region", !68, !76}
!78 = !{!"air.compile.denorms_disable"}
!79 = !{!"air.compile.fast_math_enable"}
!80 = !{!"air.compile.framebuffer_fetch_enable"}
!81 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!82 = !{i32 2, i32 8, i32 0}
!83 = !{!"Metal", i32 4, i32 0, i32 0}
!84 = !{!"kernel_imageblock_runtime_slice_region.metal"}
