; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "f.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_dynamic_cursor_across_a_call"(<4 x float> addrspace(1)* nocapture "air-buffer-no-alias" %0, i32 %1) local_unnamed_addr convergent argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = bitcast <4 x float> addrspace(1)* %0 to i8 addrspace(1)*
  %4 = load i8, i8 addrspace(1)* %3, align 1
  %5 = zext i8 %4 to i32
  %6 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %0, i64 0, i64 1
  %7 = bitcast float addrspace(1)* %6 to i8 addrspace(1)*
  %8 = load i8, i8 addrspace(1)* %7, align 1
  %9 = zext i8 %8 to i32
  %10 = zext i8 %4 to i64
  %11 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %0, i64 %10
  %12 = add i32 %9, %1
  tail call fastcc void (<4 x float> addrspace(1)*, i32) @"_ZL8store_atPU9MTLdeviceDv4_fj"(<4 x float> addrspace(1)* %11, i32 %12) nobuiltin "no-builtins"
  %13 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %9) readnone nounwind willreturn
  %14 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %5) readnone nounwind willreturn
  %15 = insertelement <4 x float> <float poison, float poison, float 0x0000000000000000, float 0x0000000000000000>, float %13, i64 0
  %16 = insertelement <4 x float> %15, float %14, i64 1
  store <4 x float> %16, <4 x float> addrspace(1)* %0, align 16
  ret void
}

define internal fastcc void @"_ZL8store_atPU9MTLdeviceDv4_fj"(<4 x float> addrspace(1)* writeonly nocapture %0, i32 %1) unnamed_addr argmemonly writeonly noinline nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = icmp eq i32 %1, 0
  br i1 %3, label %13, label %4

4:
  %5 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %1) readnone nounwind willreturn
  %6 = insertelement <4 x float> undef, float %5, i64 0
  %7 = fadd reassoc nnan ninf nsz arcp contract afn float %5, 0x3FF0000000000000
  %8 = insertelement <4 x float> %6, float %7, i64 1
  %9 = fadd reassoc nnan ninf nsz arcp contract afn float %5, 0x4000000000000000
  %10 = insertelement <4 x float> %8, float %9, i64 2
  %11 = fadd reassoc nnan ninf nsz arcp contract afn float %5, 0x4008000000000000
  %12 = insertelement <4 x float> %10, float %11, i64 3
  store <4 x float> %12, <4 x float> addrspace(1)* %0, align 16
  br label %13

13:
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50, !51}
!air.kernel = !{!56}
!air.compile_options = !{!57, !58, !59}
!llvm.ident = !{!60}
!air.version = !{!61}
!air.language_version = !{!62}
!air.source_file_name = !{!63}
!43 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!44 = !{i32 1, !"wchar_size", i32 4}
!45 = !{i32 7, !"frame-pointer", i32 2}
!46 = !{i32 7, !"air.max_device_buffers", i32 31}
!47 = !{i32 7, !"air.max_constant_buffers", i32 31}
!48 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!49 = !{i32 7, !"air.max_textures", i32 128}
!50 = !{i32 7, !"air.max_read_write_textures", i32 8}
!51 = !{i32 7, !"air.max_samplers", i32 16}
!52 = !{}
!53 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!54 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!55 = !{!53, !54}
!56 = !{void (<4 x float> addrspace(1)*, i32)* @"kernel_dynamic_cursor_across_a_call", !52, !55}
!57 = !{!"air.compile.denorms_disable"}
!58 = !{!"air.compile.fast_math_enable"}
!59 = !{!"air.compile.framebuffer_fetch_enable"}
!60 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!61 = !{i32 2, i32 8, i32 0}
!62 = !{!"Metal", i32 3, i32 0, i32 0}
!63 = !{!"/private/tmp/dyncurs/f.metal"}
