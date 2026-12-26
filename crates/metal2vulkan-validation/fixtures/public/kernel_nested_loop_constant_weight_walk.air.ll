; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_nested_loop_constant_weight_walk.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"nested_loop_constant_weight_walk"(<4 x float> addrspace(2)* readonly nocapture "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 %2) local_unnamed_addr nounwind norecurse nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = uitofp i32 %2 to float
  br label %5

5:
  %6 = phi i32 [ 0, %3 ], [ %20, %19 ]
  %7 = phi <4 x float> addrspace(2)* [ %0, %3 ], [ %16, %19 ]
  %8 = phi float [ %4, %3 ], [ %15, %19 ]
  br label %9

9:
  %10 = phi i32 [ 0, %5 ], [ %17, %9 ]
  %11 = phi <4 x float> addrspace(2)* [ %7, %5 ], [ %16, %9 ]
  %12 = phi float [ %8, %5 ], [ %15, %9 ]
  %13 = load <4 x float>, <4 x float> addrspace(2)* %11, align 16
  %14 = extractelement <4 x float> %13, i64 0
  %15 = fadd reassoc nnan ninf nsz arcp contract afn float %12, %14
  %16 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %11, i64 1
  %17 = add nuw nsw i32 %10, 1
  %18 = icmp eq i32 %17, 3
  br i1 %18, label %19, label %9, !llvm.loop !64

19:
  %20 = add nuw nsw i32 %6, 1
  %21 = icmp eq i32 %20, 4
  br i1 %21, label %22, label %5, !llvm.loop !66

22:
  %23 = zext i32 %2 to i64
  %24 = getelementptr inbounds float, float addrspace(1)* %1, i64 %23
  store float %15, float addrspace(1)* %24, align 4
  ret void
}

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
!52 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"weights"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!54 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!55 = !{!52, !53, !54}
!56 = !{void (<4 x float> addrspace(2)*, float addrspace(1)*, i32)* @"nested_loop_constant_weight_walk", !51, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 4, i32 0, i32 0}
!63 = !{!"kernel_nested_loop_constant_weight_walk.metal"}
!65 = !{!"llvm.loop.mustprogress"}
!64 = distinct !{!64, !65}
!67 = !{!"llvm.loop.mustprogress"}
!66 = distinct !{!66, !67}
