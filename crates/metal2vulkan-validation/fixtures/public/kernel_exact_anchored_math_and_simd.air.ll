; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_exact_anchored_math_and_simd.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_exact_anchored_math_and_simd"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = urem i32 %1, 6
  %4 = shl nuw nsw i32 %3, 1
  %5 = and i32 %4, 14
  %6 = shl nuw nsw i32 1, %5
  %7 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %6) readnone nounwind willreturn
  %8 = fmul reassoc nnan ninf nsz arcp contract afn float %7, 0x4010000000000000
  %9 = insertelement <3 x float> undef, float %8, i64 0
  %10 = fmul reassoc nnan ninf nsz arcp contract afn float %7, 0x4030000000000000
  %11 = insertelement <3 x float> %9, float %10, i64 1
  %12 = fmul reassoc nnan ninf nsz arcp contract afn float %7, 0x3FD0000000000000
  %13 = insertelement <3 x float> %11, float %12, i64 2
  %14 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.rsqrt.v3f32"(<3 x float> %13) readnone nounwind willreturn
  %15 = urem i32 %1, 11
  %16 = shl nuw nsw i32 1, %15
  %17 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.u.i32"(i32 %16) readnone nounwind willreturn
  %18 = insertelement <3 x half> <half poison, half 0xH3800, half 0xH6400>, half %17, i64 0
  %19 = tail call reassoc nnan ninf nsz arcp contract afn <3 x half> (<3 x half>) @"air.log2.v3f16"(<3 x half> %18) readnone nounwind willreturn
  %20 = and i32 %1, 7
  %21 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.u.i32"(i32 %20) readnone nounwind willreturn
  %22 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.cospi.f16"(half %21) readnone nounwind willreturn
  %23 = add i32 %1, 1
  %24 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %23) readnone nounwind willreturn
  %25 = and i32 %1, 3
  %26 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %25) readnone nounwind willreturn
  %27 = insertelement <4 x float> <float poison, float 0x3FF0000000000000, float poison, float 0x4008000000000000>, float %24, i64 0
  %28 = insertelement <4 x float> %27, float %26, i64 2
  %29 = tail call reassoc nnan ninf nsz arcp contract afn <4 x float> (<4 x float>) @"air.simd_sum.v4f32"(<4 x float> %28) convergent nounwind willreturn
  %30 = trunc i32 %1 to i16
  %31 = mul i16 %30, 300
  %32 = add i16 %31, -4000
  %33 = tail call i16 (i16, i16) @"air.simd_shuffle_up.s.i16"(i16 %32, i16 3) convergent nounwind willreturn
  %34 = mul i32 %1, 9
  %35 = bitcast <3 x float> %14 to <3 x i32>
  %36 = extractelement <3 x i32> %35, i64 0
  %37 = zext i32 %34 to i64
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %37
  store i32 %36, i32 addrspace(1)* %38, align 4
  %39 = extractelement <3 x i32> %35, i64 1
  %40 = add i32 %34, 1
  %41 = zext i32 %40 to i64
  %42 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %41
  store i32 %39, i32 addrspace(1)* %42, align 4
  %43 = extractelement <3 x i32> %35, i64 2
  %44 = add i32 %34, 2
  %45 = zext i32 %44 to i64
  %46 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %45
  store i32 %43, i32 addrspace(1)* %46, align 4
  %47 = bitcast <3 x half> %19 to <3 x i16>
  %48 = extractelement <3 x i16> %47, i64 0
  %49 = zext i16 %48 to i32
  %50 = add i32 %34, 3
  %51 = zext i32 %50 to i64
  %52 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %51
  store i32 %49, i32 addrspace(1)* %52, align 4
  %53 = extractelement <3 x i16> %47, i64 1
  %54 = zext i16 %53 to i32
  %55 = add i32 %34, 4
  %56 = zext i32 %55 to i64
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %56
  store i32 %54, i32 addrspace(1)* %57, align 4
  %58 = bitcast half %22 to i16
  %59 = zext i16 %58 to i32
  %60 = add i32 %34, 5
  %61 = zext i32 %60 to i64
  %62 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %61
  store i32 %59, i32 addrspace(1)* %62, align 4
  %63 = bitcast <4 x float> %29 to <4 x i32>
  %64 = extractelement <4 x i32> %63, i64 0
  %65 = add i32 %34, 6
  %66 = zext i32 %65 to i64
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %66
  store i32 %64, i32 addrspace(1)* %67, align 4
  %68 = extractelement <4 x i32> %63, i64 2
  %69 = add i32 %34, 7
  %70 = zext i32 %69 to i64
  %71 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %70
  store i32 %68, i32 addrspace(1)* %71, align 4
  %72 = sext i16 %33 to i32
  %73 = icmp ult i32 %1, 3
  %74 = select i1 %73, i32 0, i32 %72
  %75 = add i32 %34, 8
  %76 = zext i32 %75 to i64
  %77 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %76
  store i32 %74, i32 addrspace(1)* %77, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.convert.f.f16.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.rsqrt.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x half> @"air.log2.v3f16"(<3 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.cospi.f16"(half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x float> @"air.simd_sum.v4f32"(<4 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i16 @"air.simd_shuffle_up.s.i16"(i16, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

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
!51 = !{void (i32 addrspace(1)*, i32)* @"kernel_exact_anchored_math_and_simd", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_exact_anchored_math_and_simd.metal"}
