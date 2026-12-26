; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_srgb_pack_roundtrip.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_srgb_pack_roundtrip"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load half, half addrspace(1)* %1, align 2
  %5 = insertelement <4 x half> undef, half %4, i64 0
  %6 = getelementptr inbounds half, half addrspace(1)* %1, i64 1
  %7 = load half, half addrspace(1)* %6, align 2
  %8 = insertelement <4 x half> %5, half %7, i64 1
  %9 = getelementptr inbounds half, half addrspace(1)* %1, i64 2
  %10 = load half, half addrspace(1)* %9, align 2
  %11 = insertelement <4 x half> %8, half %10, i64 2
  %12 = getelementptr inbounds half, half addrspace(1)* %1, i64 3
  %13 = load half, half addrspace(1)* %12, align 2
  %14 = insertelement <4 x half> %11, half %13, i64 3
  %15 = tail call i32 (<4 x half>) @"air.pack.unorm4x8.srgb.v4f16"(<4 x half> %14) readnone nounwind willreturn
  %16 = load i32, i32 addrspace(1)* %2, align 4
  %17 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (i32) @"air.unpack.unorm4x8.srgb.v4f16"(i32 %16) readnone nounwind willreturn
  %18 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 1
  %19 = load i32, i32 addrspace(1)* %18, align 4
  %20 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (i32) @"air.unpack.unorm4x8.srgb.v4f32"(i32 %19) readnone nounwind willreturn
  store i32 %15, i32 addrspace(1)* %0, align 4
  %21 = bitcast <4 x half> %17 to <4 x i16>
  %22 = extractelement <4 x i16> %21, i64 0
  %23 = zext i16 %22 to i32
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  store i32 %23, i32 addrspace(1)* %24, align 4
  %25 = extractelement <4 x i16> %21, i64 1
  %26 = zext i16 %25 to i32
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %26, i32 addrspace(1)* %27, align 4
  %28 = extractelement <4 x i16> %21, i64 2
  %29 = zext i16 %28 to i32
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %29, i32 addrspace(1)* %30, align 4
  %31 = extractelement <4 x i16> %21, i64 3
  %32 = zext i16 %31 to i32
  %33 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %32, i32 addrspace(1)* %33, align 4
  %34 = bitcast <4 x float> %20 to <4 x i32>
  %35 = extractelement <4 x i32> %34, i64 0
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %35, i32 addrspace(1)* %36, align 4
  %37 = extractelement <4 x i32> %34, i64 1
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  store i32 %37, i32 addrspace(1)* %38, align 4
  %39 = extractelement <4 x i32> %34, i64 2
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  store i32 %39, i32 addrspace(1)* %40, align 4
  %41 = extractelement <4 x i32> %34, i64 3
  %42 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  store i32 %41, i32 addrspace(1)* %42, align 4
  ret void
}

declare i32 @"air.pack.unorm4x8.srgb.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.unpack.unorm4x8.srgb.v4f16"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x float> @"air.unpack.unorm4x8.srgb.v4f32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!40, !41, !42, !43, !44, !45, !46, !47, !48}
!air.kernel = !{!54}
!air.compile_options = !{!55, !56, !57}
!llvm.ident = !{!58}
!air.version = !{!59}
!air.language_version = !{!60}
!air.source_file_name = !{!61}
!40 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!41 = !{i32 1, !"wchar_size", i32 4}
!42 = !{i32 7, !"frame-pointer", i32 2}
!43 = !{i32 7, !"air.max_device_buffers", i32 31}
!44 = !{i32 7, !"air.max_constant_buffers", i32 31}
!45 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!46 = !{i32 7, !"air.max_textures", i32 128}
!47 = !{i32 7, !"air.max_read_write_textures", i32 8}
!48 = !{i32 7, !"air.max_samplers", i32 16}
!49 = !{}
!50 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!51 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"hin"}
!52 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"uin"}
!53 = !{!50, !51, !52}
!54 = !{void (i32 addrspace(1)*, half addrspace(1)*, i32 addrspace(1)*)* @"kernel_srgb_pack_roundtrip", !49, !53}
!55 = !{!"air.compile.denorms_disable"}
!56 = !{!"air.compile.fast_math_enable"}
!57 = !{!"air.compile.framebuffer_fetch_enable"}
!58 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!59 = !{i32 2, i32 8, i32 0}
!60 = !{!"Metal", i32 4, i32 0, i32 0}
!61 = !{!"kernel_srgb_pack_roundtrip.metal"}
