; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_implicit_imageblock_three_widths.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"kernel_implicit_imageblock_three_widths"(%"struct.metal::_imageblock_base" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, <2 x i16> noundef %2) local_unnamed_addr nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="32" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = tail call reassoc nnan ninf nsz arcp contract afn float (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.f32"(i32 0, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %5 = tail call reassoc nnan ninf nsz arcp contract afn half (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.f16"(i32 1, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %6 = tail call i32 (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.i32"(i32 2, <2 x i16> %2, i32 0, i16 0) readonly nounwind willreturn
  %7 = extractelement <2 x i16> %2, i64 1
  %8 = zext i16 %7 to i32
  %9 = shl nuw nsw i32 %8, 4
  %10 = extractelement <2 x i16> %2, i64 0
  %11 = zext i16 %10 to i32
  %12 = add nuw nsw i32 %9, %11
  %13 = mul nuw nsw i32 %12, 3
  %14 = zext i32 %13 to i64
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %14
  %16 = bitcast i32 addrspace(1)* %15 to float addrspace(1)*
  store float %4, float addrspace(1)* %16, align 4
  %17 = bitcast half %5 to i16
  %18 = zext i16 %17 to i32
  %19 = add nuw nsw i32 %13, 1
  %20 = zext i32 %19 to i64
  %21 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %20
  store i32 %18, i32 addrspace(1)* %21, align 4
  %22 = add nuw nsw i32 %13, 2
  %23 = zext i32 %22 to i64
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %23
  store i32 %6, i32 addrspace(1)* %24, align 4
  %25 = fadd reassoc nnan ninf nsz arcp contract afn float %4, 0x3FF0000000000000
  %26 = fmul reassoc nnan ninf nsz arcp contract afn half %5, 0xH4000
  %27 = add i32 %6, 100
  tail call void (float, i32, <2 x i16>, i32, i16) @"air.store.implicit_imageblock.f32"(float %25, i32 0, <2 x i16> %2, i32 0, i16 0) writeonly nounwind willreturn
  tail call void (half, i32, <2 x i16>, i32, i16) @"air.store.implicit_imageblock.f16"(half %26, i32 1, <2 x i16> %2, i32 0, i16 0) writeonly nounwind willreturn
  tail call void (i32, i32, <2 x i16>, i32, i16) @"air.store.implicit_imageblock.i32"(i32 %27, i32 2, <2 x i16> %2, i32 0, i16 0) writeonly nounwind willreturn
  ret void
}

declare float @"air.load.implicit_imageblock.f32"(i32, <2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare half @"air.load.implicit_imageblock.f16"(i32, <2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare i32 @"air.load.implicit_imageblock.i32"(i32, <2 x i16>, i32, i16) local_unnamed_addr readonly nounwind willreturn nofree mustprogress

declare void @"air.store.implicit_imageblock.f32"(float, i32, <2 x i16>, i32, i16) local_unnamed_addr writeonly nounwind willreturn mustprogress

declare void @"air.store.implicit_imageblock.f16"(half, i32, <2 x i16>, i32, i16) local_unnamed_addr writeonly nounwind willreturn mustprogress

declare void @"air.store.implicit_imageblock.i32"(i32, i32, <2 x i16>, i32, i16) local_unnamed_addr writeonly nounwind willreturn mustprogress

!llvm.module.flags = !{!50, !51, !52, !53, !54, !55, !56, !57, !58}
!air.kernel = !{!65}
!air.compile_options = !{!66, !67, !68}
!llvm.ident = !{!69}
!air.version = !{!70}
!air.language_version = !{!71}
!air.source_file_name = !{!72}
!50 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!51 = !{i32 1, !"wchar_size", i32 4}
!52 = !{i32 7, !"frame-pointer", i32 2}
!53 = !{i32 7, !"air.max_device_buffers", i32 31}
!54 = !{i32 7, !"air.max_constant_buffers", i32 31}
!55 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!56 = !{i32 7, !"air.max_textures", i32 128}
!57 = !{i32 7, !"air.max_read_write_textures", i32 8}
!58 = !{i32 7, !"air.max_samplers", i32 16}
!59 = !{}
!60 = !{i32 0, i32 4, i32 0, !"float", !"scale", !"air.render_target", i32 0, i32 4, i32 2, i32 0, !"half", !"weight", !"air.render_target", i32 1, i32 8, i32 4, i32 0, !"uint", !"tag", !"air.render_target", i32 2}
!61 = !{i32 0, !"air.imageblock", !"implicit", !"air.struct_type_info", !60, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"imageblock<Block, layout_implicit>", !"air.arg_name", !"blk"}
!62 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!63 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"pos"}
!64 = !{!61, !62, !63}
!65 = !{void (%"struct.metal::_imageblock_base", i32 addrspace(1)*, <2 x i16>)* @"kernel_implicit_imageblock_three_widths", !59, !64}
!66 = !{!"air.compile.denorms_disable"}
!67 = !{!"air.compile.fast_math_enable"}
!68 = !{!"air.compile.framebuffer_fetch_enable"}
!69 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!70 = !{i32 2, i32 8, i32 0}
!71 = !{!"Metal", i32 4, i32 0, i32 0}
!72 = !{!"/private/tmp/ib/k.metal"}
