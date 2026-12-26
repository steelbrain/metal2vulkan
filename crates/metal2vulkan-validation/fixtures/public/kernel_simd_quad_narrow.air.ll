; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simd_quad_narrow.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_simd_quad_narrow"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = add i32 %1, 1
  %4 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.u.i32"(i32 %3) readnone nounwind willreturn
  %5 = insertelement <4 x half> undef, half %4, i64 0
  %6 = fadd reassoc nnan ninf nsz arcp contract afn half %4, 0xH3C00
  %7 = insertelement <4 x half> %5, half %6, i64 1
  %8 = fadd reassoc nnan ninf nsz arcp contract afn half %4, 0xH4000
  %9 = insertelement <4 x half> %7, half %8, i64 2
  %10 = fadd reassoc nnan ninf nsz arcp contract afn half %4, 0xH4200
  %11 = insertelement <4 x half> %9, half %10, i64 3
  %12 = freeze <4 x half> %11
  %13 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>, i16) @"air.simd_shuffle_down.v4f16"(<4 x half> %12, i16 5) convergent nounwind willreturn
  %14 = trunc i32 %3 to i8
  %15 = mul i8 %14, 3
  %16 = add i8 %15, -40
  %17 = trunc i32 %3 to i16
  %18 = mul i16 %17, 300
  %19 = add i16 %18, -5000
  %20 = tail call i8 (i8, i16) @"air.simd_shuffle_down.u.i8"(i8 %15, i16 3) convergent nounwind willreturn
  %21 = tail call i8 (i8, i16) @"air.simd_shuffle_down.s.i8"(i8 %16, i16 3) convergent nounwind willreturn
  %22 = tail call i16 (i16, i16) @"air.simd_shuffle_down.s.i16"(i16 %19, i16 6) convergent nounwind willreturn
  %23 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %3) readnone nounwind willreturn
  %24 = insertelement <3 x float> undef, float %23, i64 0
  %25 = fmul reassoc nnan ninf nsz arcp contract afn float %23, 0x4000000000000000
  %26 = insertelement <3 x float> %24, float %25, i64 1
  %27 = fmul reassoc nnan ninf nsz arcp contract afn float %23, 0x4010000000000000
  %28 = insertelement <3 x float> %26, float %27, i64 2
  %29 = insertelement <2 x float> undef, float %23, i64 0
  %30 = fmul reassoc nnan ninf nsz arcp contract afn float %23, 0x4020000000000000
  %31 = insertelement <2 x float> %29, float %30, i64 1
  %32 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.quad_sum.v3f32"(<3 x float> %28) convergent nounwind willreturn
  %33 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>) @"air.quad_sum.v2f32"(<2 x float> %31) convergent nounwind willreturn
  %34 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>, i16) @"air.quad_shuffle_down.v3f32"(<3 x float> %28, i16 1) convergent nounwind willreturn
  %35 = freeze <2 x float> %31
  %36 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i16) @"air.quad_shuffle_down.v2f32"(<2 x float> %35, i16 2) convergent nounwind willreturn
  %37 = mul i32 %1, 17
  %38 = bitcast <4 x half> %13 to <4 x i16>
  %39 = extractelement <4 x i16> %38, i64 0
  %40 = zext i16 %39 to i32
  %41 = zext i32 %37 to i64
  %42 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %41
  store i32 %40, i32 addrspace(1)* %42, align 4
  %43 = extractelement <4 x i16> %38, i64 1
  %44 = zext i16 %43 to i32
  %45 = add i32 %37, 1
  %46 = zext i32 %45 to i64
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %46
  store i32 %44, i32 addrspace(1)* %47, align 4
  %48 = extractelement <4 x i16> %38, i64 2
  %49 = zext i16 %48 to i32
  %50 = add i32 %37, 2
  %51 = zext i32 %50 to i64
  %52 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %51
  store i32 %49, i32 addrspace(1)* %52, align 4
  %53 = extractelement <4 x i16> %38, i64 3
  %54 = zext i16 %53 to i32
  %55 = add i32 %37, 3
  %56 = zext i32 %55 to i64
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %56
  store i32 %54, i32 addrspace(1)* %57, align 4
  %58 = zext i8 %20 to i32
  %59 = add i32 %37, 4
  %60 = zext i32 %59 to i64
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %60
  store i32 %58, i32 addrspace(1)* %61, align 4
  %62 = sext i8 %21 to i32
  %63 = add i32 %37, 5
  %64 = zext i32 %63 to i64
  %65 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %64
  store i32 %62, i32 addrspace(1)* %65, align 4
  %66 = sext i16 %22 to i32
  %67 = add i32 %37, 6
  %68 = zext i32 %67 to i64
  %69 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %68
  store i32 %66, i32 addrspace(1)* %69, align 4
  %70 = bitcast <3 x float> %32 to <3 x i32>
  %71 = extractelement <3 x i32> %70, i64 0
  %72 = add i32 %37, 7
  %73 = zext i32 %72 to i64
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %73
  store i32 %71, i32 addrspace(1)* %74, align 4
  %75 = extractelement <3 x i32> %70, i64 1
  %76 = add i32 %37, 8
  %77 = zext i32 %76 to i64
  %78 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %77
  store i32 %75, i32 addrspace(1)* %78, align 4
  %79 = extractelement <3 x i32> %70, i64 2
  %80 = add i32 %37, 9
  %81 = zext i32 %80 to i64
  %82 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %81
  store i32 %79, i32 addrspace(1)* %82, align 4
  %83 = bitcast <2 x float> %33 to <2 x i32>
  %84 = extractelement <2 x i32> %83, i64 0
  %85 = add i32 %37, 10
  %86 = zext i32 %85 to i64
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %86
  store i32 %84, i32 addrspace(1)* %87, align 4
  %88 = extractelement <2 x i32> %83, i64 1
  %89 = add i32 %37, 11
  %90 = zext i32 %89 to i64
  %91 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %90
  store i32 %88, i32 addrspace(1)* %91, align 4
  %92 = bitcast <3 x float> %34 to <3 x i32>
  %93 = extractelement <3 x i32> %92, i64 0
  %94 = add i32 %37, 12
  %95 = zext i32 %94 to i64
  %96 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %95
  store i32 %93, i32 addrspace(1)* %96, align 4
  %97 = extractelement <3 x i32> %92, i64 1
  %98 = add i32 %37, 13
  %99 = zext i32 %98 to i64
  %100 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %99
  store i32 %97, i32 addrspace(1)* %100, align 4
  %101 = extractelement <3 x i32> %92, i64 2
  %102 = add i32 %37, 14
  %103 = zext i32 %102 to i64
  %104 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %103
  store i32 %101, i32 addrspace(1)* %104, align 4
  %105 = bitcast <2 x float> %36 to <2 x i32>
  %106 = extractelement <2 x i32> %105, i64 0
  %107 = add i32 %37, 15
  %108 = zext i32 %107 to i64
  %109 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %108
  store i32 %106, i32 addrspace(1)* %109, align 4
  %110 = extractelement <2 x i32> %105, i64 1
  %111 = add i32 %37, 16
  %112 = zext i32 %111 to i64
  %113 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %112
  store i32 %110, i32 addrspace(1)* %113, align 4
  %114 = icmp ugt i32 %1, 26
  br i1 %114, label %115, label %116

115:
  store i32 0, i32 addrspace(1)* %42, align 4
  store i32 0, i32 addrspace(1)* %47, align 4
  store i32 0, i32 addrspace(1)* %52, align 4
  store i32 0, i32 addrspace(1)* %57, align 4
  br label %116

116:
  %117 = icmp ugt i32 %1, 28
  br i1 %117, label %118, label %119

118:
  store i32 0, i32 addrspace(1)* %61, align 4
  store i32 0, i32 addrspace(1)* %65, align 4
  br label %119

119:
  %120 = icmp ugt i32 %1, 25
  br i1 %120, label %121, label %122

121:
  store i32 0, i32 addrspace(1)* %69, align 4
  br label %122

122:
  %123 = and i32 %1, 3
  %124 = icmp eq i32 %123, 3
  br i1 %124, label %125, label %126

125:
  store i32 0, i32 addrspace(1)* %96, align 4
  store i32 0, i32 addrspace(1)* %100, align 4
  store i32 0, i32 addrspace(1)* %104, align 4
  br label %126

126:
  %127 = icmp ugt i32 %123, 1
  br i1 %127, label %128, label %129

128:
  store i32 0, i32 addrspace(1)* %109, align 4
  store i32 0, i32 addrspace(1)* %113, align 4
  br label %129

129:
  ret void
}

declare half @"air.convert.f.f16.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.simd_shuffle_down.v4f16"(<4 x half>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i8 @"air.simd_shuffle_down.u.i8"(i8, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i8 @"air.simd_shuffle_down.s.i8"(i8, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i16 @"air.simd_shuffle_down.s.i16"(i16, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <3 x float> @"air.quad_sum.v3f32"(<3 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x float> @"air.quad_sum.v2f32"(<2 x float>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <3 x float> @"air.quad_shuffle_down.v3f32"(<3 x float>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x float> @"air.quad_shuffle_down.v2f32"(<2 x float>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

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
!51 = !{void (i32 addrspace(1)*, i32)* @"kernel_simd_quad_narrow", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_simd_quad_narrow.metal"}
