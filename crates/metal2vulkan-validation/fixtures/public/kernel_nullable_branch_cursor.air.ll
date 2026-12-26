; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_nullable_branch_cursor.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"nullable_branch_cursor"(<4 x float> addrspace(1)* readonly noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = bitcast <4 x float> addrspace(1)* %0 to i8 addrspace(1)*
  %6 = getelementptr inbounds i8, i8 addrspace(1)* %5, i64 3
  %7 = load i8, i8 addrspace(1)* %6, align 1
  %8 = load i32, i32 addrspace(1)* %1, align 4
  %9 = icmp eq i32 %8, 0
  br i1 %9, label %15, label %10

10:
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = zext i32 %12 to i64
  %14 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %0, i64 %13
  br label %15

15:
  %16 = phi <4 x float> addrspace(1)* [ %14, %10 ], [ null, %4 ]
  %17 = icmp eq <4 x float> addrspace(1)* %16, null
  br i1 %17, label %21, label %18

18:
  %19 = load <4 x float>, <4 x float> addrspace(1)* %16, align 16
  %20 = extractelement <4 x float> %19, i64 0
  br label %21

21:
  %22 = phi float [ %20, %18 ], [ 0x0000000000000000, %15 ]
  %23 = tail call reassoc nnan ninf nsz arcp contract afn float (i8) @"air.convert.f.f32.u.i8"(i8 %7) readnone nounwind willreturn
  %24 = fadd reassoc nnan ninf nsz arcp contract afn float %23, %22
  %25 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %3) readnone nounwind willreturn
  %26 = fadd reassoc nnan ninf nsz arcp contract afn float %24, %25
  %27 = zext i32 %3 to i64
  %28 = getelementptr inbounds float, float addrspace(1)* %2, i64 %27
  store float %26, float addrspace(1)* %28, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i8"(i8) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!54 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"src"}
!55 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"ctl"}
!56 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!57 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!58 = !{!54, !55, !56, !57}
!59 = !{void (<4 x float> addrspace(1)*, i32 addrspace(1)*, float addrspace(1)*, i32)* @"nullable_branch_cursor", !53, !58}
!60 = !{!"air.compile.denorms_disable"}
!61 = !{!"air.compile.fast_math_enable"}
!62 = !{!"air.compile.framebuffer_fetch_enable"}
!63 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!64 = !{i32 2, i32 8, i32 0}
!65 = !{!"Metal", i32 4, i32 0, i32 0}
!66 = !{!"kernel_nullable_branch_cursor.metal"}
