; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_pack_pow_tail.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_pack_pow_tail"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = load half, half addrspace(1)* %1, align 2
  %6 = insertelement <4 x half> undef, half %5, i64 0
  %7 = getelementptr inbounds half, half addrspace(1)* %1, i64 1
  %8 = load half, half addrspace(1)* %7, align 2
  %9 = insertelement <4 x half> %6, half %8, i64 1
  %10 = getelementptr inbounds half, half addrspace(1)* %1, i64 2
  %11 = load half, half addrspace(1)* %10, align 2
  %12 = insertelement <4 x half> %9, half %11, i64 2
  %13 = getelementptr inbounds half, half addrspace(1)* %1, i64 3
  %14 = load half, half addrspace(1)* %13, align 2
  %15 = insertelement <4 x half> %12, half %14, i64 3
  %16 = getelementptr inbounds half, half addrspace(1)* %1, i64 4
  %17 = load half, half addrspace(1)* %16, align 2
  %18 = insertelement <4 x half> undef, half %17, i64 0
  %19 = getelementptr inbounds half, half addrspace(1)* %1, i64 5
  %20 = load half, half addrspace(1)* %19, align 2
  %21 = insertelement <4 x half> %18, half %20, i64 1
  %22 = getelementptr inbounds half, half addrspace(1)* %1, i64 6
  %23 = load half, half addrspace(1)* %22, align 2
  %24 = insertelement <4 x half> %21, half %23, i64 2
  %25 = getelementptr inbounds half, half addrspace(1)* %1, i64 7
  %26 = load half, half addrspace(1)* %25, align 2
  %27 = insertelement <4 x half> %24, half %26, i64 3
  %28 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>, <4 x half>) @"air.pow.v4f16"(<4 x half> %15, <4 x half> %27) readnone nounwind willreturn
  %29 = getelementptr inbounds half, half addrspace(1)* %1, i64 8
  %30 = load half, half addrspace(1)* %29, align 2
  %31 = insertelement <2 x half> undef, half %30, i64 0
  %32 = getelementptr inbounds half, half addrspace(1)* %1, i64 9
  %33 = load half, half addrspace(1)* %32, align 2
  %34 = insertelement <2 x half> %31, half %33, i64 1
  %35 = getelementptr inbounds half, half addrspace(1)* %1, i64 10
  %36 = load half, half addrspace(1)* %35, align 2
  %37 = insertelement <2 x half> undef, half %36, i64 0
  %38 = getelementptr inbounds half, half addrspace(1)* %1, i64 11
  %39 = load half, half addrspace(1)* %38, align 2
  %40 = insertelement <2 x half> %37, half %39, i64 1
  %41 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x half>, <2 x half>) @"air.powr.v2f16"(<2 x half> %34, <2 x half> %40) readnone nounwind willreturn
  %42 = load float, float addrspace(1)* %2, align 4
  %43 = insertelement <2 x float> undef, float %42, i64 0
  %44 = getelementptr inbounds float, float addrspace(1)* %2, i64 1
  %45 = load float, float addrspace(1)* %44, align 4
  %46 = insertelement <2 x float> %43, float %45, i64 1
  %47 = getelementptr inbounds float, float addrspace(1)* %2, i64 2
  %48 = load float, float addrspace(1)* %47, align 4
  %49 = insertelement <2 x float> undef, float %48, i64 0
  %50 = getelementptr inbounds float, float addrspace(1)* %2, i64 3
  %51 = load float, float addrspace(1)* %50, align 4
  %52 = insertelement <2 x float> %49, float %51, i64 1
  %53 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (<2 x float>, <2 x float>) @"air.fast_pow.v2f32"(<2 x float> %46, <2 x float> %52) readnone nounwind willreturn
  %54 = getelementptr inbounds half, half addrspace(1)* %1, i64 12
  %55 = load half, half addrspace(1)* %54, align 2
  %56 = insertelement <2 x half> undef, half %55, i64 0
  %57 = getelementptr inbounds half, half addrspace(1)* %1, i64 13
  %58 = load half, half addrspace(1)* %57, align 2
  %59 = insertelement <2 x half> %56, half %58, i64 1
  %60 = tail call i32 (<2 x half>) @"air.pack.unorm2x16.v2f16"(<2 x half> %59) readnone nounwind willreturn
  %61 = getelementptr inbounds half, half addrspace(1)* %1, i64 14
  %62 = load half, half addrspace(1)* %61, align 2
  %63 = insertelement <3 x half> undef, half %62, i64 0
  %64 = getelementptr inbounds half, half addrspace(1)* %1, i64 15
  %65 = load half, half addrspace(1)* %64, align 2
  %66 = insertelement <3 x half> %63, half %65, i64 1
  %67 = getelementptr inbounds half, half addrspace(1)* %1, i64 16
  %68 = load half, half addrspace(1)* %67, align 2
  %69 = insertelement <3 x half> %66, half %68, i64 2
  %70 = tail call i16 (<3 x half>) @"air.pack.unorm.rgb565.v3f16"(<3 x half> %69) readnone nounwind willreturn
  %71 = load i32, i32 addrspace(1)* %3, align 4
  %72 = tail call reassoc nnan ninf nsz arcp contract afn <2 x float> (i32) @"air.unpack.unorm2x16.v2f32"(i32 %71) readnone nounwind willreturn
  %73 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 1
  %74 = load i32, i32 addrspace(1)* %73, align 4
  %75 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (i32) @"air.unpack.unorm2x16.v2f16"(i32 %74) readnone nounwind willreturn
  %76 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 2
  %77 = load i32, i32 addrspace(1)* %76, align 4
  %78 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (i32) @"air.unpack.unorm.rgb10a2.v4f16"(i32 %77) readnone nounwind willreturn
  %79 = bitcast <4 x half> %28 to <4 x i16>
  %80 = extractelement <4 x i16> %79, i64 0
  %81 = zext i16 %80 to i32
  store i32 %81, i32 addrspace(1)* %0, align 4
  %82 = extractelement <4 x i16> %79, i64 1
  %83 = zext i16 %82 to i32
  %84 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  store i32 %83, i32 addrspace(1)* %84, align 4
  %85 = extractelement <4 x i16> %79, i64 2
  %86 = zext i16 %85 to i32
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %86, i32 addrspace(1)* %87, align 4
  %88 = extractelement <4 x i16> %79, i64 3
  %89 = zext i16 %88 to i32
  %90 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %89, i32 addrspace(1)* %90, align 4
  %91 = bitcast <2 x half> %41 to <2 x i16>
  %92 = extractelement <2 x i16> %91, i64 0
  %93 = zext i16 %92 to i32
  %94 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %93, i32 addrspace(1)* %94, align 4
  %95 = extractelement <2 x i16> %91, i64 1
  %96 = zext i16 %95 to i32
  %97 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %96, i32 addrspace(1)* %97, align 4
  %98 = bitcast <2 x float> %53 to <2 x i32>
  %99 = extractelement <2 x i32> %98, i64 0
  %100 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  store i32 %99, i32 addrspace(1)* %100, align 4
  %101 = extractelement <2 x i32> %98, i64 1
  %102 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  store i32 %101, i32 addrspace(1)* %102, align 4
  %103 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  store i32 %60, i32 addrspace(1)* %103, align 4
  %104 = zext i16 %70 to i32
  %105 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 9
  store i32 %104, i32 addrspace(1)* %105, align 4
  %106 = bitcast <2 x float> %72 to <2 x i32>
  %107 = extractelement <2 x i32> %106, i64 0
  %108 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 10
  store i32 %107, i32 addrspace(1)* %108, align 4
  %109 = extractelement <2 x i32> %106, i64 1
  %110 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 11
  store i32 %109, i32 addrspace(1)* %110, align 4
  %111 = bitcast <2 x half> %75 to <2 x i16>
  %112 = extractelement <2 x i16> %111, i64 0
  %113 = zext i16 %112 to i32
  %114 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 12
  store i32 %113, i32 addrspace(1)* %114, align 4
  %115 = extractelement <2 x i16> %111, i64 1
  %116 = zext i16 %115 to i32
  %117 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 13
  store i32 %116, i32 addrspace(1)* %117, align 4
  %118 = bitcast <4 x half> %78 to <4 x i16>
  %119 = extractelement <4 x i16> %118, i64 0
  %120 = zext i16 %119 to i32
  %121 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 14
  store i32 %120, i32 addrspace(1)* %121, align 4
  %122 = extractelement <4 x i16> %118, i64 1
  %123 = zext i16 %122 to i32
  %124 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 15
  store i32 %123, i32 addrspace(1)* %124, align 4
  %125 = extractelement <4 x i16> %118, i64 2
  %126 = zext i16 %125 to i32
  %127 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 16
  store i32 %126, i32 addrspace(1)* %127, align 4
  %128 = extractelement <4 x i16> %118, i64 3
  %129 = zext i16 %128 to i32
  %130 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 17
  store i32 %129, i32 addrspace(1)* %130, align 4
  ret void
}

declare <4 x half> @"air.pow.v4f16"(<4 x half>, <4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x half> @"air.powr.v2f16"(<2 x half>, <2 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.fast_pow.v2f32"(<2 x float>, <2 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.pack.unorm2x16.v2f16"(<2 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.pack.unorm.rgb565.v3f16"(<3 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x float> @"air.unpack.unorm2x16.v2f32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x half> @"air.unpack.unorm2x16.v2f16"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.unpack.unorm.rgb10a2.v4f16"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50, !51}
!air.kernel = !{!58}
!air.compile_options = !{!59, !60, !61}
!llvm.ident = !{!62}
!air.version = !{!63}
!air.language_version = !{!64}
!air.source_file_name = !{!65}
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
!53 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!54 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"hin"}
!55 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fin"}
!56 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"uin"}
!57 = !{!53, !54, !55, !56}
!58 = !{void (i32 addrspace(1)*, half addrspace(1)*, float addrspace(1)*, i32 addrspace(1)*)* @"kernel_pack_pow_tail", !52, !57}
!59 = !{!"air.compile.denorms_disable"}
!60 = !{!"air.compile.fast_math_enable"}
!61 = !{!"air.compile.framebuffer_fetch_enable"}
!62 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!63 = !{i32 2, i32 8, i32 0}
!64 = !{!"Metal", i32 4, i32 0, i32 0}
!65 = !{!"kernel_pack_pow_tail.metal"}
