; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_quad_ops_linear.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_quad_ops_linear"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %1) readnone nounwind willreturn
  %4 = insertelement <4 x float> undef, float %3, i64 0
  %5 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4000000000000000
  %6 = insertelement <4 x float> %4, float %5, i64 1
  %7 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4010000000000000
  %8 = insertelement <4 x float> %6, float %7, i64 2
  %9 = fmul reassoc nnan ninf nsz arcp contract afn float %3, 0x4020000000000000
  %10 = insertelement <4 x float> %8, float %9, i64 3
  %11 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (<4 x float>) @"air.quad_sum.v4f32"(<4 x float> %10) convergent nounwind willreturn
  %12 = mul nsw i32 %1, 3
  %13 = add nsw i32 %12, -40
  %14 = tail call i32 (i32) @"air.quad_max.s.i32"(i32 %13) convergent nounwind willreturn
  %15 = tail call i32 (i32) @"air.quad_min.s.i32"(i32 %13) convergent nounwind willreturn
  %16 = freeze float %3
  %17 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i16) @"air.quad_broadcast.f32"(float %16, i16 2) convergent nounwind willreturn
  %18 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i16) @"air.quad_shuffle_xor.f32"(float %16, i16 3) convergent nounwind willreturn
  %19 = shl i32 %1, 3
  %20 = bitcast <4 x float> %11 to <4 x i32>
  %21 = extractelement <4 x i32> %20, i64 0
  %22 = zext i32 %19 to i64
  %23 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %22
  store i32 %21, i32 addrspace(1)* %23, align 4
  %24 = extractelement <4 x i32> %20, i64 1
  %25 = or i32 %19, 1
  %26 = zext i32 %25 to i64
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %26
  store i32 %24, i32 addrspace(1)* %27, align 4
  %28 = extractelement <4 x i32> %20, i64 2
  %29 = or i32 %19, 2
  %30 = zext i32 %29 to i64
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %30
  store i32 %28, i32 addrspace(1)* %31, align 4
  %32 = extractelement <4 x i32> %20, i64 3
  %33 = or i32 %19, 3
  %34 = zext i32 %33 to i64
  %35 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %34
  store i32 %32, i32 addrspace(1)* %35, align 4
  %36 = or i32 %19, 4
  %37 = zext i32 %36 to i64
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %37
  store i32 %14, i32 addrspace(1)* %38, align 4
  %39 = or i32 %19, 5
  %40 = zext i32 %39 to i64
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %40
  store i32 %15, i32 addrspace(1)* %41, align 4
  %42 = or i32 %19, 6
  %43 = zext i32 %42 to i64
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %43
  %45 = bitcast i32 addrspace(1)* %44 to float addrspace(1)*
  store float %17, float addrspace(1)* %45, align 4
  %46 = or i32 %19, 7
  %47 = zext i32 %46 to i64
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %47
  %49 = bitcast i32 addrspace(1)* %48 to float addrspace(1)*
  store float %18, float addrspace(1)* %49, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x float> @"air.quad_sum.v4f32"(<4 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.quad_max.s.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.quad_min.s.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare float @"air.quad_broadcast.f32"(float, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare float @"air.quad_shuffle_xor.f32"(float, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

!llvm.module.flags = !{!38, !39, !40, !41, !42, !43, !44, !45, !46}
!air.kernel = !{!51}
!air.compile_options = !{!52, !53, !54}
!llvm.ident = !{!55}
!air.version = !{!56}
!air.language_version = !{!57}
!air.source_file_name = !{!58}
!38 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!39 = !{i32 1, !"wchar_size", i32 4}
!40 = !{i32 7, !"frame-pointer", i32 2}
!41 = !{i32 7, !"air.max_device_buffers", i32 31}
!42 = !{i32 7, !"air.max_constant_buffers", i32 31}
!43 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!44 = !{i32 7, !"air.max_textures", i32 128}
!45 = !{i32 7, !"air.max_read_write_textures", i32 8}
!46 = !{i32 7, !"air.max_samplers", i32 16}
!47 = !{}
!48 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!49 = !{i32 1, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!50 = !{!48, !49}
!51 = !{void (i32 addrspace(1)*, i32)* @"kernel_quad_ops_linear", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_quad_ops_linear.metal"}
