; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simd_quad_and_null_texture.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_simd_quad_and_null_texture"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i8 addrspace(1)* readonly nocapture %2, i32 noundef %3) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = alloca half, i32 1, align 2
  %6 = zext i32 %3 to i64
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %6
  %8 = bitcast i32 addrspace(1)* %7 to float addrspace(1)*
  %9 = load float, float addrspace(1)* %8, align 4
  %10 = fptrunc float %9 to half
  %11 = bitcast half* %5 to i8*
  %12 = call reassoc nnan ninf nsz arcp contract afn half (half, half*) @"air.sincos.f16"(half %10, half* writeonly nocapture nonnull %5) argmemonly nounwind willreturn
  %13 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.simd_max.f16"(half %10) convergent nounwind willreturn
  %14 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.simd_min.f16"(half %10) convergent nounwind willreturn
  %15 = trunc i32 %3 to i16
  %16 = add i16 %15, -10
  %17 = tail call i16 (i16) @"air.simd_min.s.i16"(i16 %16) convergent nounwind willreturn
  %18 = tail call i16 (i16, i16) @"air.simd_broadcast.s.i16"(i16 %16, i16 0) convergent nounwind willreturn
  %19 = and i32 %3, 7
  %20 = shl nuw nsw i32 1, %19
  %21 = trunc i32 %20 to i8
  %22 = tail call i8 (i8) @"air.simd_or.u.i8"(i8 %21) convergent nounwind willreturn
  %23 = icmp eq i32 %3, 7
  %24 = tail call i1 (i1) @"air.simd_any"(i1 %23) convergent nounwind willreturn
  %25 = tail call i32 (i32) @"air.simd_prefix_exclusive_sum.s.i32"(i32 %3) convergent nounwind willreturn
  %26 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.u.i32"(i32 %3) readnone nounwind willreturn
  %27 = insertelement <3 x half> undef, half %26, i64 0
  %28 = fmul reassoc nnan ninf nsz arcp contract afn half %26, 0xH4000
  %29 = insertelement <3 x half> %27, half %28, i64 1
  %30 = fmul reassoc nnan ninf nsz arcp contract afn half %26, 0xH4400
  %31 = insertelement <3 x half> %29, half %30, i64 2
  %32 = tail call reassoc nnan ninf nsz arcp contract afn <3 x half> (<3 x half>) @"air.quad_sum.v3f16"(<3 x half> %31) convergent nounwind willreturn
  %33 = insertelement <2 x half> undef, half %26, i64 0
  %34 = fmul reassoc nnan ninf nsz arcp contract afn half %26, 0xH4800
  %35 = insertelement <2 x half> %33, half %34, i64 1
  %36 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>) @"air.quad_sum.v2f16"(<2 x half> %35) convergent nounwind willreturn
  %37 = tail call reassoc nnan ninf nsz arcp contract afn half (half) @"air.quad_sum.f16"(half %26) convergent nounwind willreturn
  %38 = fadd reassoc nnan ninf nsz arcp contract afn half %10, 0xHC3C0
  %39 = fsub reassoc nnan ninf nsz arcp contract afn half 0xH43C0, %10
  %40 = insertelement <4 x half> <half poison, half poison, half 0xH4000, half 0xHC000>, half %38, i64 0
  %41 = insertelement <4 x half> %40, half %39, i64 1
  %42 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.sign.v4f16"(<4 x half> %41) readnone nounwind willreturn
  %43 = tail call i8 addrspace(1)* () @"air.get_null_texture_3d"() inaccessiblememonly readonly nounwind willreturn
  %44 = shl i32 %3, 4
  %45 = bitcast half %12 to i16
  %46 = zext i16 %45 to i32
  %47 = zext i32 %44 to i64
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %47
  store i32 %46, i32 addrspace(1)* %48, align 4
  %49 = bitcast half* %5 to i16*
  %50 = load i16, i16* %49, align 2
  %51 = zext i16 %50 to i32
  %52 = or i32 %44, 1
  %53 = zext i32 %52 to i64
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %53
  store i32 %51, i32 addrspace(1)* %54, align 4
  %55 = bitcast half %13 to i16
  %56 = zext i16 %55 to i32
  %57 = or i32 %44, 2
  %58 = zext i32 %57 to i64
  %59 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %58
  store i32 %56, i32 addrspace(1)* %59, align 4
  %60 = bitcast half %14 to i16
  %61 = zext i16 %60 to i32
  %62 = or i32 %44, 3
  %63 = zext i32 %62 to i64
  %64 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %63
  store i32 %61, i32 addrspace(1)* %64, align 4
  %65 = sext i16 %17 to i32
  %66 = or i32 %44, 4
  %67 = zext i32 %66 to i64
  %68 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %67
  store i32 %65, i32 addrspace(1)* %68, align 4
  %69 = sext i16 %18 to i32
  %70 = or i32 %44, 5
  %71 = zext i32 %70 to i64
  %72 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %71
  store i32 %69, i32 addrspace(1)* %72, align 4
  %73 = zext i8 %22 to i32
  %74 = or i32 %44, 6
  %75 = zext i32 %74 to i64
  %76 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %75
  store i32 %73, i32 addrspace(1)* %76, align 4
  %77 = zext i1 %24 to i32
  %78 = or i32 %44, 7
  %79 = zext i32 %78 to i64
  %80 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %79
  store i32 %77, i32 addrspace(1)* %80, align 4
  %81 = or i32 %44, 8
  %82 = zext i32 %81 to i64
  %83 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %82
  store i32 %25, i32 addrspace(1)* %83, align 4
  %84 = bitcast <3 x half> %32 to <3 x i16>
  %85 = extractelement <3 x i16> %84, i64 2
  %86 = zext i16 %85 to i32
  %87 = or i32 %44, 9
  %88 = zext i32 %87 to i64
  %89 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %88
  store i32 %86, i32 addrspace(1)* %89, align 4
  %90 = bitcast <2 x half> %36 to <2 x i16>
  %91 = extractelement <2 x i16> %90, i64 1
  %92 = zext i16 %91 to i32
  %93 = or i32 %44, 10
  %94 = zext i32 %93 to i64
  %95 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %94
  store i32 %92, i32 addrspace(1)* %95, align 4
  %96 = bitcast half %37 to i16
  %97 = zext i16 %96 to i32
  %98 = or i32 %44, 11
  %99 = zext i32 %98 to i64
  %100 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %99
  store i32 %97, i32 addrspace(1)* %100, align 4
  %101 = bitcast <4 x half> %42 to <4 x i16>
  %102 = extractelement <4 x i16> %101, i64 0
  %103 = zext i16 %102 to i32
  %104 = or i32 %44, 12
  %105 = zext i32 %104 to i64
  %106 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %105
  store i32 %103, i32 addrspace(1)* %106, align 4
  %107 = extractelement <4 x i16> %101, i64 1
  %108 = zext i16 %107 to i32
  %109 = or i32 %44, 13
  %110 = zext i32 %109 to i64
  %111 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %110
  store i32 %108, i32 addrspace(1)* %111, align 4
  %112 = tail call i1 (i8 addrspace(1)*) @"air.is_null_texture_3d"(i8 addrspace(1)* readonly nocapture %43) argmemonly readonly nounwind willreturn
  %113 = zext i1 %112 to i32
  %114 = or i32 %44, 14
  %115 = zext i32 %114 to i64
  %116 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %115
  store i32 %113, i32 addrspace(1)* %116, align 4
  %117 = tail call i1 (i8 addrspace(1)*) @"air.is_null_texture_3d"(i8 addrspace(1)* readonly nocapture %2) argmemonly readonly nounwind willreturn
  %118 = zext i1 %117 to i32
  %119 = or i32 %44, 15
  %120 = zext i32 %119 to i64
  %121 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %120
  store i32 %118, i32 addrspace(1)* %121, align 4
  ret void
}

declare half @"air.convert.f.f16.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.sincos.f16"(half, half* writeonly nocapture) local_unnamed_addr argmemonly nounwind willreturn mustprogress

declare i1 @"air.simd_any"(i1) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <4 x half> @"air.sign.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.simd_max.f16"(half) local_unnamed_addr convergent nounwind willreturn mustprogress

declare half @"air.simd_min.f16"(half) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i16 @"air.simd_min.s.i16"(i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i16 @"air.simd_broadcast.s.i16"(i16, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i8 @"air.simd_or.u.i8"(i8) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.simd_prefix_exclusive_sum.s.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <3 x half> @"air.quad_sum.v3f16"(<3 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare <2 x half> @"air.quad_sum.v2f16"(<2 x half>) local_unnamed_addr convergent nounwind willreturn mustprogress

declare half @"air.quad_sum.f16"(half) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i8 addrspace(1)* @"air.get_null_texture_3d"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare i1 @"air.is_null_texture_3d"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress



!llvm.module.flags = !{!45, !46, !47, !48, !49, !50, !51, !52, !53}
!air.kernel = !{!60}
!air.compile_options = !{!61, !62, !63}
!llvm.ident = !{!64}
!air.version = !{!65}
!air.language_version = !{!66}
!air.source_file_name = !{!67}
!45 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!46 = !{i32 1, !"wchar_size", i32 4}
!47 = !{i32 7, !"frame-pointer", i32 2}
!48 = !{i32 7, !"air.max_device_buffers", i32 31}
!49 = !{i32 7, !"air.max_constant_buffers", i32 31}
!50 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!51 = !{i32 7, !"air.max_textures", i32 128}
!52 = !{i32 7, !"air.max_read_write_textures", i32 8}
!53 = !{i32 7, !"air.max_samplers", i32 16}
!54 = !{}
!55 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!56 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!57 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture3d<float, sample>", !"air.arg_name", !"bound"}
!58 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!59 = !{!55, !56, !57, !58}
!60 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i8 addrspace(1)*, i32)* @"kernel_simd_quad_and_null_texture", !54, !59}
!61 = !{!"air.compile.denorms_disable"}
!62 = !{!"air.compile.fast_math_enable"}
!63 = !{!"air.compile.framebuffer_fetch_enable"}
!64 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!65 = !{i32 2, i32 8, i32 0}
!66 = !{!"Metal", i32 3, i32 2, i32 0}
!67 = !{!"kernel_simd_quad_and_null_texture.metal"}
