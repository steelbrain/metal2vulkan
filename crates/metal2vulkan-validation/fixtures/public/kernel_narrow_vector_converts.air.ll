; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_narrow_vector_converts.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_narrow_vector_converts"(<4 x float> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, <2 x i32> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, <2 x i64> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, <2 x i32> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3, <4 x i16> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %4, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %5, i32 noundef %6) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %8 = zext i32 %6 to i64
  %9 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %0, i64 %8
  %10 = load <4 x float>, <4 x float> addrspace(1)* %9, align 16
  %11 = tail call <4 x i64> (<4 x float>) @"air.convert.u.v4i64.f.v4f32"(<4 x float> %10) readnone nounwind willreturn
  %12 = getelementptr inbounds <2 x i32>, <2 x i32> addrspace(1)* %1, i64 %8
  %13 = load <2 x i32>, <2 x i32> addrspace(1)* %12, align 8
  %14 = tail call <2 x i8> (<2 x i32>) @"air.convert.u.v2i8.u.v2i32"(<2 x i32> %13) readnone nounwind willreturn
  %15 = getelementptr inbounds <2 x i64>, <2 x i64> addrspace(1)* %2, i64 %8
  %16 = load <2 x i64>, <2 x i64> addrspace(1)* %15, align 16
  %17 = tail call <2 x i32> (<2 x i64>) @"air.convert.u.v2i32.u.v2i64"(<2 x i64> %16) readnone nounwind willreturn
  %18 = getelementptr inbounds <2 x i32>, <2 x i32> addrspace(1)* %3, i64 %8
  %19 = load <2 x i32>, <2 x i32> addrspace(1)* %18, align 8
  %20 = tail call reassoc nnan ninf nsz arcp contract afn <2 x half> (<2 x i32>) @"air.convert.f.v2f16.s.v2i32"(<2 x i32> %19) readnone nounwind willreturn
  %21 = getelementptr inbounds <4 x i16>, <4 x i16> addrspace(1)* %4, i64 %8
  %22 = load <4 x i16>, <4 x i16> addrspace(1)* %21, align 8
  %23 = shufflevector <4 x i16> %22, <4 x i16> poison, <3 x i32> <i32 0, i32 1, i32 2>
  %24 = tail call <3 x i8> (<3 x i16>) @"air.convert.u.v3i8.s.v3i16"(<3 x i16> %23) readnone nounwind willreturn
  %25 = tail call <3 x i16> (<3 x i8>) @"air.convert.s.v3i16.u.v3i8"(<3 x i8> %24) readnone nounwind willreturn
  %26 = tail call <2 x i16> (<2 x i32>) @"air.convert.s.v2i16.u.v2i32"(<2 x i32> %13) readnone nounwind willreturn
  %27 = shufflevector <4 x i16> %22, <4 x i16> poison, <2 x i32> <i32 0, i32 1>
  %28 = tail call <2 x i8> (<2 x i16>) @"air.convert.s.v2i8.s.v2i16"(<2 x i16> %27) readnone nounwind willreturn
  %29 = tail call <2 x i16> (<2 x i8>) @"air.convert.s.v2i16.s.v2i8"(<2 x i8> %28) readnone nounwind willreturn
  %30 = extractelement <2 x i32> %19, i64 0
  %31 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.s.i32"(i32 %30) readnone nounwind willreturn
  %32 = extractelement <2 x i32> %13, i64 0
  %33 = tail call reassoc nnan ninf nsz arcp contract afn half (i32) @"air.convert.f.f16.u.i32"(i32 %32) readnone nounwind willreturn
  %34 = mul i32 %6, 13
  %35 = extractelement <4 x i64> %11, i64 0
  %36 = trunc i64 %35 to i32
  %37 = zext i32 %34 to i64
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %37
  store i32 %36, i32 addrspace(1)* %38, align 4
  %39 = lshr i64 %35, 32
  %40 = trunc i64 %39 to i32
  %41 = add i32 %34, 1
  %42 = zext i32 %41 to i64
  %43 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %42
  store i32 %40, i32 addrspace(1)* %43, align 4
  %44 = extractelement <4 x i64> %11, i64 3
  %45 = trunc i64 %44 to i32
  %46 = add i32 %34, 2
  %47 = zext i32 %46 to i64
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %47
  store i32 %45, i32 addrspace(1)* %48, align 4
  %49 = lshr i64 %44, 32
  %50 = trunc i64 %49 to i32
  %51 = add i32 %34, 3
  %52 = zext i32 %51 to i64
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %52
  store i32 %50, i32 addrspace(1)* %53, align 4
  %54 = extractelement <2 x i8> %14, i64 0
  %55 = zext i8 %54 to i32
  %56 = extractelement <2 x i8> %14, i64 1
  %57 = zext i8 %56 to i32
  %58 = shl nuw nsw i32 %57, 8
  %59 = or i32 %58, %55
  %60 = add i32 %34, 4
  %61 = zext i32 %60 to i64
  %62 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %61
  store i32 %59, i32 addrspace(1)* %62, align 4
  %63 = extractelement <2 x i32> %17, i64 0
  %64 = add i32 %34, 5
  %65 = zext i32 %64 to i64
  %66 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %65
  store i32 %63, i32 addrspace(1)* %66, align 4
  %67 = extractelement <2 x i32> %17, i64 1
  %68 = add i32 %34, 6
  %69 = zext i32 %68 to i64
  %70 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %69
  store i32 %67, i32 addrspace(1)* %70, align 4
  %71 = bitcast <2 x half> %20 to <2 x i16>
  %72 = extractelement <2 x i16> %71, i64 0
  %73 = zext i16 %72 to i32
  %74 = extractelement <2 x i16> %71, i64 1
  %75 = zext i16 %74 to i32
  %76 = shl nuw i32 %75, 16
  %77 = or i32 %76, %73
  %78 = add i32 %34, 7
  %79 = zext i32 %78 to i64
  %80 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %79
  store i32 %77, i32 addrspace(1)* %80, align 4
  %81 = extractelement <3 x i8> %24, i64 0
  %82 = zext i8 %81 to i32
  %83 = extractelement <3 x i8> %24, i64 1
  %84 = zext i8 %83 to i32
  %85 = shl nuw nsw i32 %84, 8
  %86 = or i32 %85, %82
  %87 = extractelement <3 x i8> %24, i64 2
  %88 = zext i8 %87 to i32
  %89 = shl nuw nsw i32 %88, 16
  %90 = or i32 %86, %89
  %91 = add i32 %34, 8
  %92 = zext i32 %91 to i64
  %93 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %92
  store i32 %90, i32 addrspace(1)* %93, align 4
  %94 = extractelement <3 x i16> %25, i64 0
  %95 = zext i16 %94 to i32
  %96 = extractelement <3 x i16> %25, i64 1
  %97 = zext i16 %96 to i32
  %98 = shl nuw i32 %97, 16
  %99 = or i32 %98, %95
  %100 = add i32 %34, 9
  %101 = zext i32 %100 to i64
  %102 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %101
  store i32 %99, i32 addrspace(1)* %102, align 4
  %103 = extractelement <2 x i16> %26, i64 0
  %104 = zext i16 %103 to i32
  %105 = extractelement <2 x i16> %26, i64 1
  %106 = zext i16 %105 to i32
  %107 = shl nuw i32 %106, 16
  %108 = or i32 %107, %104
  %109 = add i32 %34, 10
  %110 = zext i32 %109 to i64
  %111 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %110
  store i32 %108, i32 addrspace(1)* %111, align 4
  %112 = extractelement <2 x i16> %29, i64 0
  %113 = zext i16 %112 to i32
  %114 = extractelement <2 x i16> %29, i64 1
  %115 = zext i16 %114 to i32
  %116 = shl nuw i32 %115, 16
  %117 = or i32 %116, %113
  %118 = add i32 %34, 11
  %119 = zext i32 %118 to i64
  %120 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %119
  store i32 %117, i32 addrspace(1)* %120, align 4
  %121 = bitcast half %31 to i16
  %122 = zext i16 %121 to i32
  %123 = bitcast half %33 to i16
  %124 = zext i16 %123 to i32
  %125 = shl nuw i32 %124, 16
  %126 = or i32 %125, %122
  %127 = add i32 %34, 12
  %128 = zext i32 %127 to i64
  %129 = getelementptr inbounds i32, i32 addrspace(1)* %5, i64 %128
  store i32 %126, i32 addrspace(1)* %129, align 4
  ret void
}

declare <4 x i64> @"air.convert.u.v4i64.f.v4f32"(<4 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i8> @"air.convert.u.v2i8.u.v2i32"(<2 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i32> @"air.convert.u.v2i32.u.v2i64"(<2 x i64>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x half> @"air.convert.f.v2f16.s.v2i32"(<2 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i8> @"air.convert.u.v3i8.s.v3i16"(<3 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i16> @"air.convert.s.v3i16.u.v3i8"(<3 x i8>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i16> @"air.convert.s.v2i16.u.v2i32"(<2 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i8> @"air.convert.s.v2i8.s.v2i16"(<2 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i16> @"air.convert.s.v2i16.s.v2i8"(<2 x i8>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.convert.f.f16.s.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare half @"air.convert.f.f16.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!52, !53, !54, !55, !56, !57, !58, !59, !60}
!air.kernel = !{!70}
!air.compile_options = !{!71, !72, !73}
!llvm.ident = !{!74}
!air.version = !{!75}
!air.language_version = !{!76}
!air.source_file_name = !{!77}
!52 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!53 = !{i32 1, !"wchar_size", i32 4}
!54 = !{i32 7, !"frame-pointer", i32 2}
!55 = !{i32 7, !"air.max_device_buffers", i32 31}
!56 = !{i32 7, !"air.max_constant_buffers", i32 31}
!57 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!58 = !{i32 7, !"air.max_textures", i32 128}
!59 = !{i32 7, !"air.max_read_write_textures", i32 8}
!60 = !{i32 7, !"air.max_samplers", i32 16}
!61 = !{}
!62 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"fin"}
!63 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint2", !"air.arg_name", !"uin"}
!64 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"ulong2", !"air.arg_name", !"lin"}
!65 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"int2", !"air.arg_name", !"iin"}
!66 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"short4", !"air.arg_name", !"hin"}
!67 = !{i32 5, !"air.buffer", !"air.location_index", i32 5, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!68 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!69 = !{!62, !63, !64, !65, !66, !67, !68}
!70 = !{void (<4 x float> addrspace(1)*, <2 x i32> addrspace(1)*, <2 x i64> addrspace(1)*, <2 x i32> addrspace(1)*, <4 x i16> addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_narrow_vector_converts", !61, !69}
!71 = !{!"air.compile.denorms_disable"}
!72 = !{!"air.compile.fast_math_enable"}
!73 = !{!"air.compile.framebuffer_fetch_enable"}
!74 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!75 = !{i32 2, i32 8, i32 0}
!76 = !{!"Metal", i32 4, i32 0, i32 0}
!77 = !{!"/private/tmp/mkfix/vc2.metal"}
