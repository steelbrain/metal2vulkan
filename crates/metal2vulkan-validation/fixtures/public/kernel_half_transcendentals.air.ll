; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_half_transcendentals.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_half_transcendentals"(half addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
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
  %15 = getelementptr inbounds half, half addrspace(1)* %1, i64 4
  %16 = load half, half addrspace(1)* %15, align 2
  %17 = insertelement <4 x half> undef, half %16, i64 0
  %18 = getelementptr inbounds half, half addrspace(1)* %1, i64 5
  %19 = load half, half addrspace(1)* %18, align 2
  %20 = insertelement <4 x half> %17, half %19, i64 1
  %21 = getelementptr inbounds half, half addrspace(1)* %1, i64 6
  %22 = load half, half addrspace(1)* %21, align 2
  %23 = insertelement <4 x half> %20, half %22, i64 2
  %24 = getelementptr inbounds half, half addrspace(1)* %1, i64 7
  %25 = load half, half addrspace(1)* %24, align 2
  %26 = insertelement <4 x half> %23, half %25, i64 3
  %27 = getelementptr inbounds half, half addrspace(1)* %1, i64 8
  %28 = load half, half addrspace(1)* %27, align 2
  %29 = insertelement <4 x half> undef, half %28, i64 0
  %30 = getelementptr inbounds half, half addrspace(1)* %1, i64 9
  %31 = load half, half addrspace(1)* %30, align 2
  %32 = insertelement <4 x half> %29, half %31, i64 1
  %33 = getelementptr inbounds half, half addrspace(1)* %1, i64 10
  %34 = load half, half addrspace(1)* %33, align 2
  %35 = insertelement <4 x half> %32, half %34, i64 2
  %36 = getelementptr inbounds half, half addrspace(1)* %1, i64 11
  %37 = load half, half addrspace(1)* %36, align 2
  %38 = insertelement <4 x half> %35, half %37, i64 3
  %39 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.log2.v4f16"(<4 x half> %14) readnone nounwind willreturn
  %40 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.log.v4f16"(<4 x half> %26) readnone nounwind willreturn
  %41 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.exp.v4f16"(<4 x half> %38) readnone nounwind willreturn
  %42 = extractelement <4 x half> %39, i64 0
  store half %42, half addrspace(1)* %0, align 2
  %43 = extractelement <4 x half> %39, i64 1
  %44 = getelementptr inbounds half, half addrspace(1)* %0, i64 1
  store half %43, half addrspace(1)* %44, align 2
  %45 = extractelement <4 x half> %39, i64 2
  %46 = getelementptr inbounds half, half addrspace(1)* %0, i64 2
  store half %45, half addrspace(1)* %46, align 2
  %47 = extractelement <4 x half> %39, i64 3
  %48 = getelementptr inbounds half, half addrspace(1)* %0, i64 3
  store half %47, half addrspace(1)* %48, align 2
  %49 = extractelement <4 x half> %40, i64 0
  %50 = getelementptr inbounds half, half addrspace(1)* %0, i64 4
  store half %49, half addrspace(1)* %50, align 2
  %51 = extractelement <4 x half> %40, i64 1
  %52 = getelementptr inbounds half, half addrspace(1)* %0, i64 5
  store half %51, half addrspace(1)* %52, align 2
  %53 = extractelement <4 x half> %40, i64 2
  %54 = getelementptr inbounds half, half addrspace(1)* %0, i64 6
  store half %53, half addrspace(1)* %54, align 2
  %55 = extractelement <4 x half> %40, i64 3
  %56 = getelementptr inbounds half, half addrspace(1)* %0, i64 7
  store half %55, half addrspace(1)* %56, align 2
  %57 = extractelement <4 x half> %41, i64 0
  %58 = getelementptr inbounds half, half addrspace(1)* %0, i64 8
  store half %57, half addrspace(1)* %58, align 2
  %59 = extractelement <4 x half> %41, i64 1
  %60 = getelementptr inbounds half, half addrspace(1)* %0, i64 9
  store half %59, half addrspace(1)* %60, align 2
  %61 = extractelement <4 x half> %41, i64 2
  %62 = getelementptr inbounds half, half addrspace(1)* %0, i64 10
  store half %61, half addrspace(1)* %62, align 2
  %63 = extractelement <4 x half> %41, i64 3
  %64 = getelementptr inbounds half, half addrspace(1)* %0, i64 11
  store half %63, half addrspace(1)* %64, align 2
  ret void
}

declare <4 x half> @"air.log2.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.log.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.exp.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!42, !43, !44, !45, !46, !47, !48, !49, !50}
!air.kernel = !{!56}
!air.compile_options = !{!57, !58, !59}
!llvm.ident = !{!60}
!air.version = !{!61}
!air.language_version = !{!62}
!air.source_file_name = !{!63}
!42 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!43 = !{i32 1, !"wchar_size", i32 4}
!44 = !{i32 7, !"frame-pointer", i32 2}
!45 = !{i32 7, !"air.max_device_buffers", i32 31}
!46 = !{i32 7, !"air.max_constant_buffers", i32 31}
!47 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!48 = !{i32 7, !"air.max_textures", i32 128}
!49 = !{i32 7, !"air.max_read_write_textures", i32 8}
!50 = !{i32 7, !"air.max_samplers", i32 16}
!51 = !{}
!52 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"out"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"in"}
!54 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid", !"air.arg_unused"}
!55 = !{!52, !53, !54}
!56 = !{void (half addrspace(1)*, half addrspace(1)*, i32)* @"kernel_half_transcendentals", !51, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 4, i32 0, i32 0}
!63 = !{!"/privatevalidation/fixtures/public/kernel_half_transcendentals.metal"}
