; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_pack_unorm565_ties.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_pack_unorm565_ties"(<4 x float> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, <4 x i16> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = zext i32 %3 to i64
  %6 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %0, i64 %5
  %7 = load <4 x float>, <4 x float> addrspace(1)* %6, align 16
  %8 = getelementptr inbounds <4 x i16>, <4 x i16> addrspace(1)* %1, i64 %5
  %9 = bitcast <4 x i16> addrspace(1)* %8 to <4 x half> addrspace(1)*
  %10 = load <4 x half>, <4 x half> addrspace(1)* %9, align 8
  %11 = shl i32 %3, 1
  %12 = shufflevector <4 x float> %7, <4 x float> poison, <3 x i32> <i32 0, i32 1, i32 2>
  %13 = tail call i16 (<3 x float>) @"air.pack.unorm.rgb565.v3f32"(<3 x float> %12) readnone nounwind willreturn
  %14 = zext i16 %13 to i32
  %15 = zext i32 %11 to i64
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %15
  store i32 %14, i32 addrspace(1)* %16, align 4
  %17 = shufflevector <4 x half> %10, <4 x half> poison, <3 x i32> <i32 0, i32 1, i32 2>
  %18 = tail call i16 (<3 x half>) @"air.pack.unorm.rgb565.v3f16"(<3 x half> %17) readnone nounwind willreturn
  %19 = zext i16 %18 to i32
  %20 = or i32 %11, 1
  %21 = zext i32 %20 to i64
  %22 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %21
  store i32 %19, i32 addrspace(1)* %22, align 4
  ret void
}

declare i16 @"air.pack.unorm.rgb565.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.pack.unorm.rgb565.v3f16"(<3 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!44, !45, !46, !47, !48, !49, !50, !51, !52}
!air.kernel = !{!59}
!air.compile_options = !{!60, !61, !62}
!llvm.ident = !{!63}
!air.version = !{!64}
!air.language_version = !{!65}
!air.source_file_name = !{!66}
!44 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!45 = !{i32 1, !"wchar_size", i32 4}
!46 = !{i32 7, !"frame-pointer", i32 2}
!47 = !{i32 7, !"air.max_device_buffers", i32 31}
!48 = !{i32 7, !"air.max_constant_buffers", i32 31}
!49 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!50 = !{i32 7, !"air.max_textures", i32 128}
!51 = !{i32 7, !"air.max_read_write_textures", i32 8}
!52 = !{i32 7, !"air.max_samplers", i32 16}
!53 = !{}
!54 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"fin"}
!55 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ushort4", !"air.arg_name", !"hin"}
!56 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!57 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!58 = !{!54, !55, !56, !57}
!59 = !{void (<4 x float> addrspace(1)*, <4 x i16> addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_pack_unorm565_ties", !53, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!64 = !{i32 2, i32 8, i32 0}
!65 = !{!"Metal", i32 4, i32 0, i32 0}
!66 = !{!"kernel_pack_unorm565_ties.metal"}
