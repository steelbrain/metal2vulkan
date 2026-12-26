; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_precise_clamp_min_fmod_and_fast_roots.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_precise_clamp_min_fmod_and_fast_roots"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = bitcast i32 addrspace(1)* %1 to float addrspace(1)*
  %4 = load float, float addrspace(1)* %3, align 4
  %5 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  %6 = bitcast i32 addrspace(1)* %5 to float addrspace(1)*
  %7 = load float, float addrspace(1)* %6, align 4
  %8 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 2
  %9 = load i32, i32 addrspace(1)* %8, align 4
  %10 = insertelement <4 x i32> undef, i32 %9, i64 0
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 3
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = insertelement <4 x i32> %10, i32 %12, i64 1
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 4
  %15 = load i32, i32 addrspace(1)* %14, align 4
  %16 = insertelement <4 x i32> %13, i32 %15, i64 2
  %17 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 5
  %18 = load i32, i32 addrspace(1)* %17, align 4
  %19 = insertelement <4 x i32> %16, i32 %18, i64 3
  %20 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 6
  %21 = load i32, i32 addrspace(1)* %20, align 4
  %22 = trunc i32 %21 to i16
  %23 = insertelement <3 x i16> undef, i16 %22, i64 0
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 7
  %25 = load i32, i32 addrspace(1)* %24, align 4
  %26 = trunc i32 %25 to i16
  %27 = insertelement <3 x i16> %23, i16 %26, i64 1
  %28 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 8
  %29 = load i32, i32 addrspace(1)* %28, align 4
  %30 = trunc i32 %29 to i16
  %31 = insertelement <3 x i16> %27, i16 %30, i64 2
  %32 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 9
  %33 = load i32, i32 addrspace(1)* %32, align 4
  %34 = trunc i32 %33 to i16
  %35 = insertelement <3 x i16> undef, i16 %34, i64 0
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 10
  %37 = load i32, i32 addrspace(1)* %36, align 4
  %38 = trunc i32 %37 to i16
  %39 = insertelement <3 x i16> %35, i16 %38, i64 1
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 11
  %41 = load i32, i32 addrspace(1)* %40, align 4
  %42 = trunc i32 %41 to i16
  %43 = insertelement <3 x i16> %39, i16 %42, i64 2
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 12
  %45 = load i32, i32 addrspace(1)* %44, align 4
  %46 = trunc i32 %45 to i16
  %47 = insertelement <2 x i16> undef, i16 %46, i64 0
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 13
  %49 = load i32, i32 addrspace(1)* %48, align 4
  %50 = trunc i32 %49 to i16
  %51 = insertelement <2 x i16> %47, i16 %50, i64 1
  %52 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 14
  %53 = load i32, i32 addrspace(1)* %52, align 4
  %54 = insertelement <3 x i32> undef, i32 %53, i64 0
  %55 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 15
  %56 = load i32, i32 addrspace(1)* %55, align 4
  %57 = insertelement <3 x i32> %54, i32 %56, i64 1
  %58 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 16
  %59 = load i32, i32 addrspace(1)* %58, align 4
  %60 = insertelement <3 x i32> %57, i32 %59, i64 2
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 17
  %62 = load i32, i32 addrspace(1)* %61, align 4
  %63 = insertelement <3 x i32> undef, i32 %62, i64 0
  %64 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 18
  %65 = load i32, i32 addrspace(1)* %64, align 4
  %66 = insertelement <3 x i32> %63, i32 %65, i64 1
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 19
  %68 = load i32, i32 addrspace(1)* %67, align 4
  %69 = insertelement <3 x i32> %66, i32 %68, i64 2
  %70 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 20
  %71 = bitcast i32 addrspace(1)* %70 to float addrspace(1)*
  %72 = load float, float addrspace(1)* %71, align 4
  %73 = fptrunc float %72 to half
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 21
  %75 = bitcast i32 addrspace(1)* %74 to float addrspace(1)*
  %76 = load float, float addrspace(1)* %75, align 4
  %77 = fptrunc float %76 to half
  %78 = insertelement <3 x half> undef, half %77, i64 0
  %79 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 22
  %80 = bitcast i32 addrspace(1)* %79 to float addrspace(1)*
  %81 = load float, float addrspace(1)* %80, align 4
  %82 = fptrunc float %81 to half
  %83 = insertelement <3 x half> %78, half %82, i64 1
  %84 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 23
  %85 = bitcast i32 addrspace(1)* %84 to float addrspace(1)*
  %86 = load float, float addrspace(1)* %85, align 4
  %87 = fptrunc float %86 to half
  %88 = insertelement <3 x half> %83, half %87, i64 2
  %89 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 24
  %90 = bitcast i32 addrspace(1)* %89 to float addrspace(1)*
  %91 = load float, float addrspace(1)* %90, align 4
  %92 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 25
  %93 = bitcast i32 addrspace(1)* %92 to float addrspace(1)*
  %94 = load float, float addrspace(1)* %93, align 4
  %95 = insertelement <2 x float> undef, float %94, i64 0
  %96 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 26
  %97 = bitcast i32 addrspace(1)* %96 to float addrspace(1)*
  %98 = load float, float addrspace(1)* %97, align 4
  %99 = insertelement <2 x float> %95, float %98, i64 1
  %100 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 27
  %101 = bitcast i32 addrspace(1)* %100 to float addrspace(1)*
  %102 = load float, float addrspace(1)* %101, align 4
  %103 = insertelement <2 x float> undef, float %102, i64 0
  %104 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 28
  %105 = bitcast i32 addrspace(1)* %104 to float addrspace(1)*
  %106 = load float, float addrspace(1)* %105, align 4
  %107 = insertelement <2 x float> %103, float %106, i64 1
  %108 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 29
  %109 = bitcast i32 addrspace(1)* %108 to float addrspace(1)*
  %110 = load float, float addrspace(1)* %109, align 4
  %111 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fabs.f32"(float %4) readnone nounwind willreturn
  %112 = bitcast i32 addrspace(1)* %0 to float addrspace(1)*
  store float %111, float addrspace(1)* %112, align 4
  %113 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float, float) @"air.clamp.f32"(float %7, float 0x3FF0000000000000, float 0x4000000000000000) readnone nounwind willreturn
  %114 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  %115 = bitcast i32 addrspace(1)* %114 to float addrspace(1)*
  store float %113, float addrspace(1)* %115, align 4
  %116 = tail call <4 x i32> (<4 x i32>, <4 x i32>, <4 x i32>) @"air.clamp.u.v4i32"(<4 x i32> %19, <4 x i32> <i32 2, i32 2, i32 2, i32 2>, <4 x i32> <i32 5, i32 5, i32 5, i32 5>) readnone nounwind willreturn
  %117 = extractelement <4 x i32> %116, i64 0
  %118 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %117, i32 addrspace(1)* %118, align 4
  %119 = extractelement <4 x i32> %116, i64 1
  %120 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %119, i32 addrspace(1)* %120, align 4
  %121 = extractelement <4 x i32> %116, i64 2
  %122 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %121, i32 addrspace(1)* %122, align 4
  %123 = extractelement <4 x i32> %116, i64 3
  %124 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %123, i32 addrspace(1)* %124, align 4
  %125 = tail call <3 x i16> (<3 x i16>, <3 x i16>, <3 x i16>) @"air.clamp.s.v3i16"(<3 x i16> %31, <3 x i16> <i16 -3, i16 -3, i16 -3>, <3 x i16> <i16 3, i16 3, i16 3>) readnone nounwind willreturn
  %126 = extractelement <3 x i16> %125, i64 0
  %127 = sext i16 %126 to i32
  %128 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  store i32 %127, i32 addrspace(1)* %128, align 4
  %129 = extractelement <3 x i16> %125, i64 1
  %130 = sext i16 %129 to i32
  %131 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  store i32 %130, i32 addrspace(1)* %131, align 4
  %132 = extractelement <3 x i16> %125, i64 2
  %133 = sext i16 %132 to i32
  %134 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  store i32 %133, i32 addrspace(1)* %134, align 4
  %135 = tail call <3 x i16> (<3 x i16>, <3 x i16>) @"air.min.u.v3i16"(<3 x i16> %43, <3 x i16> <i16 4, i16 4, i16 4>) readnone nounwind willreturn
  %136 = extractelement <3 x i16> %135, i64 0
  %137 = zext i16 %136 to i32
  %138 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 9
  store i32 %137, i32 addrspace(1)* %138, align 4
  %139 = extractelement <3 x i16> %135, i64 1
  %140 = zext i16 %139 to i32
  %141 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 10
  store i32 %140, i32 addrspace(1)* %141, align 4
  %142 = extractelement <3 x i16> %135, i64 2
  %143 = zext i16 %142 to i32
  %144 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 11
  store i32 %143, i32 addrspace(1)* %144, align 4
  %145 = tail call <2 x i16> (<2 x i16>, <2 x i16>) @"air.min.s.v2i16"(<2 x i16> %51, <2 x i16> <i16 1, i16 1>) readnone nounwind willreturn
  %146 = extractelement <2 x i16> %145, i64 0
  %147 = sext i16 %146 to i32
  %148 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 12
  store i32 %147, i32 addrspace(1)* %148, align 4
  %149 = extractelement <2 x i16> %145, i64 1
  %150 = sext i16 %149 to i32
  %151 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 13
  store i32 %150, i32 addrspace(1)* %151, align 4
  %152 = tail call <3 x i32> (<3 x i32>, <3 x i32>) @"air.min.s.v3i32"(<3 x i32> %60, <3 x i32> <i32 7, i32 7, i32 7>) readnone nounwind willreturn
  %153 = extractelement <3 x i32> %152, i64 0
  %154 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 14
  store i32 %153, i32 addrspace(1)* %154, align 4
  %155 = extractelement <3 x i32> %152, i64 1
  %156 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 15
  store i32 %155, i32 addrspace(1)* %156, align 4
  %157 = extractelement <3 x i32> %152, i64 2
  %158 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 16
  store i32 %157, i32 addrspace(1)* %158, align 4
  %159 = tail call <3 x i32> (<3 x i32>, <3 x i32>) @"air.min.u.v3i32"(<3 x i32> %69, <3 x i32> <i32 6, i32 6, i32 6>) readnone nounwind willreturn
  %160 = extractelement <3 x i32> %159, i64 0
  %161 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 17
  store i32 %160, i32 addrspace(1)* %161, align 4
  %162 = extractelement <3 x i32> %159, i64 1
  %163 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 18
  store i32 %162, i32 addrspace(1)* %163, align 4
  %164 = extractelement <3 x i32> %159, i64 2
  %165 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 19
  store i32 %164, i32 addrspace(1)* %165, align 4
  %166 = tail call reassoc nnan ninf nsz arcp contract afn half (half, half) @"air.fmod.f16"(half %73, half 0xH4000) readnone nounwind willreturn
  %167 = bitcast half %166 to i16
  %168 = zext i16 %167 to i32
  %169 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 20
  store i32 %168, i32 addrspace(1)* %169, align 4
  %170 = tail call reassoc nnan ninf nsz arcp contract afn <3 x half> (<3 x half>, <3 x half>) @"air.fmod.v3f16"(<3 x half> %88, <3 x half> <half 0xH4400, half 0xH4400, half 0xH4400>) readnone nounwind willreturn
  %171 = bitcast <3 x half> %170 to <3 x i16>
  %172 = extractelement <3 x i16> %171, i64 0
  %173 = zext i16 %172 to i32
  %174 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 21
  store i32 %173, i32 addrspace(1)* %174, align 4
  %175 = extractelement <3 x i16> %171, i64 1
  %176 = zext i16 %175 to i32
  %177 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 22
  store i32 %176, i32 addrspace(1)* %177, align 4
  %178 = extractelement <3 x i16> %171, i64 2
  %179 = zext i16 %178 to i32
  %180 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 23
  store i32 %179, i32 addrspace(1)* %180, align 4
  %181 = tail call reassoc nnan ninf nsz arcp contract afn float (float, float) @"air.fmod.f32"(float %91, float 0x4010000000000000) readnone nounwind willreturn
  %182 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 24
  %183 = bitcast i32 addrspace(1)* %182 to float addrspace(1)*
  store float %181, float addrspace(1)* %183, align 4
  %184 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>) @"air.fast_rsqrt.v2f32"(<2 x float> %99) readnone nounwind willreturn
  %185 = bitcast <2 x float> %184 to <2 x i32>
  %186 = extractelement <2 x i32> %185, i64 0
  %187 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 25
  store i32 %186, i32 addrspace(1)* %187, align 4
  %188 = extractelement <2 x i32> %185, i64 1
  %189 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 26
  store i32 %188, i32 addrspace(1)* %189, align 4
  %190 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>) @"air.fast_log.v2f32"(<2 x float> %107) readnone nounwind willreturn
  %191 = bitcast <2 x float> %190 to <2 x i32>
  %192 = extractelement <2 x i32> %191, i64 0
  %193 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 27
  store i32 %192, i32 addrspace(1)* %193, align 4
  %194 = extractelement <2 x i32> %191, i64 1
  %195 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 28
  store i32 %194, i32 addrspace(1)* %195, align 4
  %196 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_sinpi.f32"(float %110) readnone nounwind willreturn
  %197 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 29
  %198 = bitcast i32 addrspace(1)* %197 to float addrspace(1)*
  store float %196, float addrspace(1)* %198, align 4
  ret void
}

declare float @"air.fabs.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.clamp.f32"(float, float, float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x i32> @"air.clamp.u.v4i32"(<4 x i32>, <4 x i32>, <4 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i16> @"air.clamp.s.v3i16"(<3 x i16>, <3 x i16>, <3 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i16> @"air.min.u.v3i16"(<3 x i16>, <3 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i16> @"air.min.s.v2i16"(<2 x i16>, <2 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i32> @"air.min.s.v3i32"(<3 x i32>, <3 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i32> @"air.min.u.v3i32"(<3 x i32>, <3 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.fmod.f16"(half, half) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x half> @"air.fmod.v3f16"(<3 x half>, <3 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fmod.f32"(float, float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.fast_rsqrt.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.fast_log.v2f32"(<2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_sinpi.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!39, !40, !41, !42, !43, !44, !45, !46, !47}
!air.kernel = !{!52}
!air.compile_options = !{!53, !54, !55}
!llvm.ident = !{!56}
!air.version = !{!57}
!air.language_version = !{!58}
!air.source_file_name = !{!59}
!39 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!40 = !{i32 1, !"wchar_size", i32 4}
!41 = !{i32 7, !"frame-pointer", i32 2}
!42 = !{i32 7, !"air.max_device_buffers", i32 31}
!43 = !{i32 7, !"air.max_constant_buffers", i32 31}
!44 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!45 = !{i32 7, !"air.max_textures", i32 128}
!46 = !{i32 7, !"air.max_read_write_textures", i32 8}
!47 = !{i32 7, !"air.max_samplers", i32 16}
!48 = !{}
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!51 = !{!49, !50}
!52 = !{void (i32 addrspace(1)*, i32 addrspace(1)*)* @"kernel_precise_clamp_min_fmod_and_fast_roots", !48, !51}
!53 = !{!"air.compile.denorms_disable"}
!54 = !{!"air.compile.fast_math_enable"}
!55 = !{!"air.compile.framebuffer_fetch_enable"}
!56 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!57 = !{i32 2, i32 8, i32 0}
!58 = !{!"Metal", i32 3, i32 2, i32 0}
!59 = !{!"kernel_precise_clamp_min_fmod_and_fast_roots.metal"}
