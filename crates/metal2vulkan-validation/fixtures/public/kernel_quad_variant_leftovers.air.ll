; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_quad_variant_leftovers.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_quad_variant_leftovers"(<4 x float> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, <4 x half> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, <4 x i32> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %4, i32 noundef %5) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %7 = zext i32 %5 to i64
  %8 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %0, i64 %7
  %9 = load <4 x float>, <4 x float> addrspace(1)* %8, align 16
  %10 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %1, i64 %7
  %11 = load <4 x half>, <4 x half> addrspace(1)* %10, align 8
  %12 = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %2, i64 %7
  %13 = load <4 x i32>, <4 x i32> addrspace(1)* %12, align 16
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %7
  %15 = load i32, i32 addrspace(1)* %14, align 4
  %16 = mul i32 %5, 23
  %17 = zext i32 %16 to i64
  %18 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %17
  %19 = tail call i32 (i32) @"air.quad_sum.s.i32"(i32 %15) convergent nounwind willreturn
  store i32 %19, i32 addrspace(1)* %18, align 4
  %20 = shufflevector <4 x float> %9, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %21 = freeze <2 x float> %20
  %22 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i16) @"air.quad_shuffle_xor.v2f32"(<2 x float> %21, i16 1) convergent nounwind willreturn
  %23 = bitcast <2 x float> %22 to <2 x i32>
  %24 = extractelement <2 x i32> %23, i64 0
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 1
  store i32 %24, i32 addrspace(1)* %25, align 4
  %26 = extractelement <2 x i32> %23, i64 1
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 2
  store i32 %26, i32 addrspace(1)* %27, align 4
  %28 = freeze <4 x float> %9
  %29 = extractelement <4 x float> %28, i64 0
  %30 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i16) @"air.quad_shuffle_up.f32"(float %29, i16 1) convergent nounwind willreturn
  %31 = icmp eq i32 %5, 0
  %32 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 3
  br i1 %31, label %35, label %33

33:
  %34 = bitcast i32 addrspace(1)* %32 to float addrspace(1)*
  store float %30, float addrspace(1)* %34, align 4
  br label %36

35:
  store i32 -1412584499, i32 addrspace(1)* %32, align 4
  br label %36

36:
  %37 = trunc i32 %5 to i16
  %38 = sub i16 3, %37
  %39 = tail call reassoc nnan ninf nsz arcp contract afn float (float, i16) @"air.quad_shuffle_rotate_down.f32"(float %29, i16 1) convergent nounwind willreturn
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 4
  %41 = bitcast i32 addrspace(1)* %40 to float addrspace(1)*
  store float %39, float addrspace(1)* %41, align 4
  %42 = freeze <4 x half> %11
  %43 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>, i16) @"air.quad_shuffle.v4f16"(<4 x half> %42, i16 %38) convergent nounwind willreturn
  %44 = bitcast <4 x half> %43 to <4 x i16>
  %45 = extractelement <4 x i16> %44, i64 0
  %46 = zext i16 %45 to i32
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 5
  store i32 %46, i32 addrspace(1)* %47, align 4
  %48 = extractelement <4 x i16> %44, i64 1
  %49 = zext i16 %48 to i32
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 6
  store i32 %49, i32 addrspace(1)* %50, align 4
  %51 = extractelement <4 x i16> %44, i64 2
  %52 = zext i16 %51 to i32
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 7
  store i32 %52, i32 addrspace(1)* %53, align 4
  %54 = extractelement <4 x i16> %44, i64 3
  %55 = zext i16 %54 to i32
  %56 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 8
  store i32 %55, i32 addrspace(1)* %56, align 4
  %57 = shufflevector <4 x float> %28, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %58 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i16) @"air.quad_shuffle.v2f32"(<2 x float> %57, i16 %38) convergent nounwind willreturn
  %59 = bitcast <2 x float> %58 to <2 x i32>
  %60 = extractelement <2 x i32> %59, i64 0
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 9
  store i32 %60, i32 addrspace(1)* %61, align 4
  %62 = extractelement <2 x i32> %59, i64 1
  %63 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 10
  store i32 %62, i32 addrspace(1)* %63, align 4
  %64 = freeze <4 x i32> %13
  %65 = extractelement <4 x i32> %64, i64 0
  %66 = tail call i32 (i32, i16) @"air.quad_shuffle.u.i32"(i32 %65, i16 %38) convergent nounwind willreturn
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 11
  store i32 %66, i32 addrspace(1)* %67, align 4
  %68 = extractelement <4 x i32> %64, i64 1
  %69 = tail call i32 (i32) @"air.quad_min.u.i32"(i32 %68) convergent nounwind willreturn
  %70 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 12
  store i32 %69, i32 addrspace(1)* %70, align 4
  %71 = tail call i32 (i32) @"air.quad_max.u.i32"(i32 %68) convergent nounwind willreturn
  %72 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 13
  store i32 %71, i32 addrspace(1)* %72, align 4
  %73 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, i16) @"air.quad_broadcast.v2f32"(<2 x float> %21, i16 2) convergent nounwind willreturn
  %74 = bitcast <2 x float> %73 to <2 x i32>
  %75 = extractelement <2 x i32> %74, i64 0
  %76 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 14
  store i32 %75, i32 addrspace(1)* %76, align 4
  %77 = extractelement <2 x i32> %74, i64 1
  %78 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 15
  store i32 %77, i32 addrspace(1)* %78, align 4
  %79 = shufflevector <4 x half> %42, <4 x half> poison, <2 x i32> <i32 0, i32 1>
  %80 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>, i16) @"air.quad_broadcast.v2f16"(<2 x half> %79, i16 2) convergent nounwind willreturn
  %81 = bitcast <2 x half> %80 to <2 x i16>
  %82 = extractelement <2 x i16> %81, i64 0
  %83 = zext i16 %82 to i32
  %84 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 16
  store i32 %83, i32 addrspace(1)* %84, align 4
  %85 = extractelement <2 x i16> %81, i64 1
  %86 = zext i16 %85 to i32
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 17
  store i32 %86, i32 addrspace(1)* %87, align 4
  %88 = extractelement <4 x i32> %64, i64 2
  %89 = trunc i32 %88 to i16
  %90 = insertelement <2 x i16> poison, i16 %89, i64 0
  %91 = extractelement <4 x i32> %64, i64 3
  %92 = trunc i32 %91 to i16
  %93 = insertelement <2 x i16> %90, i16 %92, i64 1
  %94 = tail call <2 x i16> (<2 x i16>, i16) @"air.quad_broadcast.u.v2i16"(<2 x i16> %93, i16 2) convergent nounwind willreturn
  %95 = extractelement <2 x i16> %94, i64 0
  %96 = zext i16 %95 to i32
  %97 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 18
  store i32 %96, i32 addrspace(1)* %97, align 4
  %98 = extractelement <2 x i16> %94, i64 1
  %99 = zext i16 %98 to i32
  %100 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 19
  store i32 %99, i32 addrspace(1)* %100, align 4
  %101 = tail call i32 (i32, i16) @"air.quad_broadcast.u.i32"(i32 %88, i16 2) convergent nounwind willreturn
  %102 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 20
  store i32 %101, i32 addrspace(1)* %102, align 4
  %103 = tail call i16 (i16, i16) @"air.quad_broadcast.u.i16"(i16 %92, i16 2) convergent nounwind willreturn
  %104 = zext i16 %103 to i32
  %105 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 21
  store i32 %104, i32 addrspace(1)* %105, align 4
  %106 = extractelement <4 x half> %42, i64 2
  %107 = tail call reassoc nnan ninf nsz arcp contract afn half (half, i16) @"air.quad_broadcast.f16"(half %106, i16 2) convergent nounwind willreturn
  %108 = bitcast half %107 to i16
  %109 = zext i16 %108 to i32
  %110 = getelementptr inbounds i32, i32 addrspace(1)* %18, i64 22
  store i32 %109, i32 addrspace(1)* %110, align 4
  ret void
}

declare i32 @"air.quad_sum.s.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x float> @"air.quad_shuffle_xor.v2f32"(<2 x float>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare float @"air.quad_shuffle_up.f32"(float, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare float @"air.quad_shuffle_rotate_down.f32"(float, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <4 x half> @"air.quad_shuffle.v4f16"(<4 x half>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x float> @"air.quad_shuffle.v2f32"(<2 x float>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.quad_shuffle.u.i32"(i32, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.quad_min.u.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.quad_max.u.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x float> @"air.quad_broadcast.v2f32"(<2 x float>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x half> @"air.quad_broadcast.v2f16"(<2 x half>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x i16> @"air.quad_broadcast.u.v2i16"(<2 x i16>, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.quad_broadcast.u.i32"(i32, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i16 @"air.quad_broadcast.u.i16"(i16, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare half @"air.quad_broadcast.f16"(half, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

!llvm.module.flags = !{!49, !50, !51, !52, !53, !54, !55, !56, !57}
!air.kernel = !{!66}
!air.compile_options = !{!67, !68, !69}
!llvm.ident = !{!70}
!air.version = !{!71}
!air.language_version = !{!72}
!air.source_file_name = !{!73}
!49 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!50 = !{i32 1, !"wchar_size", i32 4}
!51 = !{i32 7, !"frame-pointer", i32 2}
!52 = !{i32 7, !"air.max_device_buffers", i32 31}
!53 = !{i32 7, !"air.max_constant_buffers", i32 31}
!54 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!55 = !{i32 7, !"air.max_textures", i32 128}
!56 = !{i32 7, !"air.max_read_write_textures", i32 8}
!57 = !{i32 7, !"air.max_samplers", i32 16}
!58 = !{}
!59 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"fin"}
!60 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"hin"}
!61 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"uin"}
!62 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"iin"}
!63 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!64 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!65 = !{!59, !60, !61, !62, !63, !64}
!66 = !{void (<4 x float> addrspace(1)*, <4 x half> addrspace(1)*, <4 x i32> addrspace(1)*, i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_quad_variant_leftovers", !58, !65}
!67 = !{!"air.compile.denorms_disable"}
!68 = !{!"air.compile.fast_math_enable"}
!69 = !{!"air.compile.framebuffer_fetch_enable"}
!70 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!71 = !{i32 2, i32 8, i32 0}
!72 = !{!"Metal", i32 4, i32 0, i32 0}
!73 = !{!"/private/tmp/quad/k.metal"}
