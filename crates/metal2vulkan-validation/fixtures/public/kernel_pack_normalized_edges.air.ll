; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_pack_normalized_edges.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_pack_normalized_edges"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = shl i32 %2, 2
  %5 = zext i32 %4 to i64
  %6 = getelementptr inbounds float, float addrspace(1)* %0, i64 %5
  %7 = load float, float addrspace(1)* %6, align 4
  %8 = insertelement <4 x float> undef, float %7, i64 0
  %9 = or i32 %4, 1
  %10 = zext i32 %9 to i64
  %11 = getelementptr inbounds float, float addrspace(1)* %0, i64 %10
  %12 = load float, float addrspace(1)* %11, align 4
  %13 = insertelement <4 x float> %8, float %12, i64 1
  %14 = or i32 %4, 2
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds float, float addrspace(1)* %0, i64 %15
  %17 = load float, float addrspace(1)* %16, align 4
  %18 = insertelement <4 x float> %13, float %17, i64 2
  %19 = or i32 %4, 3
  %20 = zext i32 %19 to i64
  %21 = getelementptr inbounds float, float addrspace(1)* %0, i64 %20
  %22 = load float, float addrspace(1)* %21, align 4
  %23 = insertelement <4 x float> %18, float %22, i64 3
  %24 = mul i32 %2, 7
  %25 = tail call i32 (<4 x float>) @"air.pack.unorm4x8.v4f32"(<4 x float> %23) readnone nounwind willreturn
  %26 = zext i32 %24 to i64
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %26
  store i32 %25, i32 addrspace(1)* %27, align 4
  %28 = tail call i32 (<4 x float>) @"air.pack.snorm4x8.v4f32"(<4 x float> %23) readnone nounwind willreturn
  %29 = add i32 %24, 1
  %30 = zext i32 %29 to i64
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %30
  store i32 %28, i32 addrspace(1)* %31, align 4
  %32 = shufflevector <4 x float> %13, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %33 = tail call i32 (<2 x float>) @"air.pack.unorm2x16.v2f32"(<2 x float> %32) readnone nounwind willreturn
  %34 = add i32 %24, 2
  %35 = zext i32 %34 to i64
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %35
  store i32 %33, i32 addrspace(1)* %36, align 4
  %37 = tail call i32 (<2 x float>) @"air.pack.snorm2x16.v2f32"(<2 x float> %32) readnone nounwind willreturn
  %38 = add i32 %24, 3
  %39 = zext i32 %38 to i64
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %39
  store i32 %37, i32 addrspace(1)* %40, align 4
  %41 = tail call i32 (<4 x float>) @"air.pack.unorm.rgb10a2.v4f32"(<4 x float> %23) readnone nounwind willreturn
  %42 = add i32 %24, 4
  %43 = zext i32 %42 to i64
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %43
  store i32 %41, i32 addrspace(1)* %44, align 4
  %45 = shufflevector <4 x float> %18, <4 x float> poison, <3 x i32> <i32 0, i32 1, i32 2>
  %46 = tail call i16 (<3 x float>) @"air.pack.unorm.rgb565.v3f32"(<3 x float> %45) readnone nounwind willreturn
  %47 = zext i16 %46 to i32
  %48 = add i32 %24, 5
  %49 = zext i32 %48 to i64
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %49
  store i32 %47, i32 addrspace(1)* %50, align 4
  %51 = tail call i32 (<4 x float>) @"air.pack.unorm4x8.srgb.v4f32"(<4 x float> %23) readnone nounwind willreturn
  %52 = add i32 %24, 6
  %53 = zext i32 %52 to i64
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %53
  store i32 %51, i32 addrspace(1)* %54, align 4
  ret void
}

declare i32 @"air.pack.unorm4x8.v4f32"(<4 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.pack.snorm4x8.v4f32"(<4 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.pack.unorm2x16.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.pack.snorm2x16.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.pack.unorm.rgb10a2.v4f32"(<4 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.pack.unorm.rgb565.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.pack.unorm4x8.srgb.v4f32"(<4 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!53 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!54 = !{!51, !52, !53}
!55 = !{void (float addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_pack_normalized_edges", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 4, i32 0, i32 0}
!62 = !{!"kernel_pack_normalized_edges.metal"}
