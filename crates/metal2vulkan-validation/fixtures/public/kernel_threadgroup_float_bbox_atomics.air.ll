; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "m.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Box" = type { [3 x float], [3 x float] }
@"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg" = internal addrspace(3) global %"struct.Box" zeroinitializer, align 4

define void @"kernel_threadgroup_float_bbox_atomics"(float addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 %2) local_unnamed_addr convergent nounwind mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = icmp eq i32 %2, 0
  br i1 %4, label %5, label %12

5:
  %6 = phi i32 [ %10, %5 ], [ 0, %3 ]
  %7 = zext i32 %6 to i64
  %8 = getelementptr inbounds %"struct.Box", %"struct.Box" addrspace(3)* @"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg", i64 0, i32 0, i64 %7
  store float 0x47EFFFFFE0000000, float addrspace(3)* %8, align 4
  %9 = getelementptr inbounds %"struct.Box", %"struct.Box" addrspace(3)* @"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg", i64 0, i32 1, i64 %7
  store float 0x8000000000000000, float addrspace(3)* %9, align 4
  %10 = add nuw nsw i32 %6, 1
  %11 = icmp eq i32 %10, 3
  br i1 %11, label %12, label %5, !llvm.loop !64

12:
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  %13 = mul i32 %2, 3
  %14 = zext i32 %13 to i64
  %15 = getelementptr inbounds float, float addrspace(1)* %0, i64 %14
  %16 = load float, float addrspace(1)* %15, align 4
  %17 = insertelement <3 x float> undef, float %16, i64 0
  %18 = add i32 %13, 1
  %19 = zext i32 %18 to i64
  %20 = getelementptr inbounds float, float addrspace(1)* %0, i64 %19
  %21 = load float, float addrspace(1)* %20, align 4
  %22 = insertelement <3 x float> %17, float %21, i64 1
  %23 = add i32 %13, 2
  %24 = zext i32 %23 to i64
  %25 = getelementptr inbounds float, float addrspace(1)* %0, i64 %24
  %26 = load float, float addrspace(1)* %25, align 4
  %27 = insertelement <3 x float> %22, float %26, i64 2
  %28 = bitcast <3 x float> %27 to <3 x i32>
  br label %30

29:
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  br i1 %4, label %45, label %68

30:
  %31 = phi i32 [ 0, %12 ], [ %43, %30 ]
  %32 = extractelement <3 x i32> %28, i32 %31
  %33 = icmp slt i32 %32, 0
  %34 = xor i32 %32, 2147483647
  %35 = select i1 %33, i32 %34, i32 %32
  %36 = zext i32 %31 to i64
  %37 = getelementptr inbounds %"struct.Box", %"struct.Box" addrspace(3)* @"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg", i64 0, i32 0, i64 %36
  %38 = bitcast float addrspace(3)* %37 to i8 addrspace(3)*
  %39 = tail call i32 (i8 addrspace(3)*, i32, i32, i32, i1) @"air.atomic.local.min.s.i32"(i8 addrspace(3)* nocapture %38, i32 %35, i32 0, i32 1, i1 true) nounwind willreturn
  %40 = getelementptr inbounds %"struct.Box", %"struct.Box" addrspace(3)* @"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg", i64 0, i32 1, i64 %36
  %41 = bitcast float addrspace(3)* %40 to i8 addrspace(3)*
  %42 = tail call i32 (i8 addrspace(3)*, i32, i32, i32, i1) @"air.atomic.local.max.s.i32"(i8 addrspace(3)* nocapture %41, i32 %35, i32 0, i32 1, i1 true) nounwind willreturn
  %43 = add nuw nsw i32 %31, 1
  %44 = icmp eq i32 %43, 3
  br i1 %44, label %29, label %30, !llvm.loop !66

45:
  %46 = phi i32 [ %66, %45 ], [ 0, %29 ]
  %47 = zext i32 %46 to i64
  %48 = getelementptr inbounds %"struct.Box", %"struct.Box" addrspace(3)* @"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg", i64 0, i32 0, i64 %47
  %49 = bitcast float addrspace(3)* %48 to i32 addrspace(3)*
  %50 = load i32, i32 addrspace(3)* %49, align 4
  %51 = icmp slt i32 %50, 0
  %52 = xor i32 %50, 2147483647
  %53 = select i1 %51, i32 %52, i32 %50
  %54 = getelementptr inbounds float, float addrspace(1)* %1, i64 %47
  %55 = bitcast float addrspace(1)* %54 to i32 addrspace(1)*
  store i32 %53, i32 addrspace(1)* %55, align 4
  %56 = getelementptr inbounds %"struct.Box", %"struct.Box" addrspace(3)* @"_ZZ37kernel_threadgroup_float_bbox_atomicsPU9MTLdeviceKfPU9MTLdevicefjE2tg", i64 0, i32 1, i64 %47
  %57 = bitcast float addrspace(3)* %56 to i32 addrspace(3)*
  %58 = load i32, i32 addrspace(3)* %57, align 4
  %59 = icmp slt i32 %58, 0
  %60 = xor i32 %58, 2147483647
  %61 = select i1 %59, i32 %60, i32 %58
  %62 = add nuw nsw i32 %46, 3
  %63 = zext i32 %62 to i64
  %64 = getelementptr inbounds float, float addrspace(1)* %1, i64 %63
  %65 = bitcast float addrspace(1)* %64 to i32 addrspace(1)*
  store i32 %61, i32 addrspace(1)* %65, align 4
  %66 = add nuw nsw i32 %46, 1
  %67 = icmp eq i32 %66, 3
  br i1 %67, label %68, label %45, !llvm.loop !69

68:
  ret void
}

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.atomic.local.min.s.i32"(i8 addrspace(3)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare i32 @"air.atomic.local.max.s.i32"(i8 addrspace(3)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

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
!52 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"points"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!54 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!55 = !{!52, !53, !54}
!56 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @"kernel_threadgroup_float_bbox_atomics", !51, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 3, i32 0, i32 0}
!63 = !{!"/private/tmp/wgatom/m.metal"}
!65 = !{!"llvm.loop.mustprogress"}
!64 = distinct !{!64, !65}
!67 = !{!"llvm.loop.mustprogress"}
!68 = !{!"llvm.loop.unroll.disable"}
!66 = distinct !{!66, !67, !68}
!70 = !{!"llvm.loop.mustprogress"}
!69 = distinct !{!69, !70}
