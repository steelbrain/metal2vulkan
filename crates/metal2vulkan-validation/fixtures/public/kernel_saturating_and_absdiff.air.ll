; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_saturating_and_absdiff.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_saturating_and_absdiff"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i8 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i16 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = load i8, i8 addrspace(1)* %1, align 1
  %6 = insertelement <3 x i8> undef, i8 %5, i64 0
  %7 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 1
  %8 = load i8, i8 addrspace(1)* %7, align 1
  %9 = insertelement <3 x i8> %6, i8 %8, i64 1
  %10 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 2
  %11 = load i8, i8 addrspace(1)* %10, align 1
  %12 = insertelement <3 x i8> %9, i8 %11, i64 2
  %13 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 3
  %14 = load i8, i8 addrspace(1)* %13, align 1
  %15 = insertelement <3 x i8> undef, i8 %14, i64 0
  %16 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 4
  %17 = load i8, i8 addrspace(1)* %16, align 1
  %18 = insertelement <3 x i8> %15, i8 %17, i64 1
  %19 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 5
  %20 = load i8, i8 addrspace(1)* %19, align 1
  %21 = insertelement <3 x i8> %18, i8 %20, i64 2
  %22 = tail call <3 x i8> (<3 x i8>, <3 x i8>) @"air.add_sat.u.v3i8"(<3 x i8> %12, <3 x i8> %21) readnone nounwind willreturn
  %23 = tail call <3 x i8> (<3 x i8>, <3 x i8>) @"air.sub_sat.u.v3i8"(<3 x i8> %12, <3 x i8> %21) readnone nounwind willreturn
  %24 = load i16, i16 addrspace(1)* %2, align 2
  %25 = insertelement <4 x i16> undef, i16 %24, i64 0
  %26 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 1
  %27 = load i16, i16 addrspace(1)* %26, align 2
  %28 = insertelement <4 x i16> %25, i16 %27, i64 1
  %29 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 2
  %30 = load i16, i16 addrspace(1)* %29, align 2
  %31 = insertelement <4 x i16> %28, i16 %30, i64 2
  %32 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 3
  %33 = load i16, i16 addrspace(1)* %32, align 2
  %34 = insertelement <4 x i16> %31, i16 %33, i64 3
  %35 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 4
  %36 = load i16, i16 addrspace(1)* %35, align 2
  %37 = insertelement <4 x i16> undef, i16 %36, i64 0
  %38 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 5
  %39 = load i16, i16 addrspace(1)* %38, align 2
  %40 = insertelement <4 x i16> %37, i16 %39, i64 1
  %41 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 6
  %42 = load i16, i16 addrspace(1)* %41, align 2
  %43 = insertelement <4 x i16> %40, i16 %42, i64 2
  %44 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 7
  %45 = load i16, i16 addrspace(1)* %44, align 2
  %46 = insertelement <4 x i16> %43, i16 %45, i64 3
  %47 = tail call <4 x i16> (<4 x i16>, <4 x i16>) @"air.abs_diff.u.v4i16"(<4 x i16> %34, <4 x i16> %46) readnone nounwind willreturn
  %48 = insertelement <2 x i16> undef, i16 %24, i64 0
  %49 = insertelement <2 x i16> %48, i16 %27, i64 1
  %50 = insertelement <2 x i16> undef, i16 %36, i64 0
  %51 = insertelement <2 x i16> %50, i16 %39, i64 1
  %52 = tail call <2 x i16> (<2 x i16>, <2 x i16>) @"air.abs_diff.u.v2i16"(<2 x i16> %49, <2 x i16> %51) readnone nounwind willreturn
  %53 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 8
  %54 = load i16, i16 addrspace(1)* %53, align 2
  %55 = getelementptr inbounds i16, i16 addrspace(1)* %2, i64 9
  %56 = load i16, i16 addrspace(1)* %55, align 2
  %57 = tail call i16 (i16, i16) @"air.rhadd.u.i16"(i16 %54, i16 %56) readnone nounwind willreturn
  %58 = load i32, i32 addrspace(1)* %3, align 4
  %59 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 1
  %60 = load i32, i32 addrspace(1)* %59, align 4
  %61 = tail call i32 (i32, i32) @"air.abs_diff.u.i32"(i32 %58, i32 %60) readnone nounwind willreturn
  %62 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 2
  %63 = load i32, i32 addrspace(1)* %62, align 4
  %64 = insertelement <4 x i32> undef, i32 %63, i64 0
  %65 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 3
  %66 = load i32, i32 addrspace(1)* %65, align 4
  %67 = insertelement <4 x i32> %64, i32 %66, i64 1
  %68 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 4
  %69 = load i32, i32 addrspace(1)* %68, align 4
  %70 = insertelement <4 x i32> %67, i32 %69, i64 2
  %71 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 5
  %72 = load i32, i32 addrspace(1)* %71, align 4
  %73 = insertelement <4 x i32> %70, i32 %72, i64 3
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 6
  %75 = load i32, i32 addrspace(1)* %74, align 4
  %76 = insertelement <4 x i32> undef, i32 %75, i64 0
  %77 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 7
  %78 = load i32, i32 addrspace(1)* %77, align 4
  %79 = insertelement <4 x i32> %76, i32 %78, i64 1
  %80 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 8
  %81 = load i32, i32 addrspace(1)* %80, align 4
  %82 = insertelement <4 x i32> %79, i32 %81, i64 2
  %83 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 9
  %84 = load i32, i32 addrspace(1)* %83, align 4
  %85 = insertelement <4 x i32> %82, i32 %84, i64 3
  %86 = tail call <4 x i32> (<4 x i32>, <4 x i32>) @"air.abs_diff.s.v4i32"(<4 x i32> %73, <4 x i32> %85) readnone nounwind willreturn
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 10
  %88 = load i32, i32 addrspace(1)* %87, align 4
  %89 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 11
  %90 = load i32, i32 addrspace(1)* %89, align 4
  %91 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 12
  %92 = load i32, i32 addrspace(1)* %91, align 4
  %93 = tail call i32 (i32, i32, i32) @"air.mad_sat.s.i32"(i32 %88, i32 %90, i32 %92) readnone nounwind willreturn
  %94 = extractelement <3 x i8> %22, i64 0
  %95 = zext i8 %94 to i32
  store i32 %95, i32 addrspace(1)* %0, align 4
  %96 = extractelement <3 x i8> %22, i64 1
  %97 = zext i8 %96 to i32
  %98 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  store i32 %97, i32 addrspace(1)* %98, align 4
  %99 = extractelement <3 x i8> %22, i64 2
  %100 = zext i8 %99 to i32
  %101 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %100, i32 addrspace(1)* %101, align 4
  %102 = extractelement <3 x i8> %23, i64 0
  %103 = zext i8 %102 to i32
  %104 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %103, i32 addrspace(1)* %104, align 4
  %105 = extractelement <3 x i8> %23, i64 1
  %106 = zext i8 %105 to i32
  %107 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %106, i32 addrspace(1)* %107, align 4
  %108 = extractelement <3 x i8> %23, i64 2
  %109 = zext i8 %108 to i32
  %110 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %109, i32 addrspace(1)* %110, align 4
  %111 = extractelement <4 x i16> %47, i64 0
  %112 = zext i16 %111 to i32
  %113 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  store i32 %112, i32 addrspace(1)* %113, align 4
  %114 = extractelement <4 x i16> %47, i64 1
  %115 = zext i16 %114 to i32
  %116 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  store i32 %115, i32 addrspace(1)* %116, align 4
  %117 = extractelement <4 x i16> %47, i64 2
  %118 = zext i16 %117 to i32
  %119 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  store i32 %118, i32 addrspace(1)* %119, align 4
  %120 = extractelement <4 x i16> %47, i64 3
  %121 = zext i16 %120 to i32
  %122 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 9
  store i32 %121, i32 addrspace(1)* %122, align 4
  %123 = extractelement <2 x i16> %52, i64 0
  %124 = zext i16 %123 to i32
  %125 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 10
  store i32 %124, i32 addrspace(1)* %125, align 4
  %126 = extractelement <2 x i16> %52, i64 1
  %127 = zext i16 %126 to i32
  %128 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 11
  store i32 %127, i32 addrspace(1)* %128, align 4
  %129 = zext i16 %57 to i32
  %130 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 12
  store i32 %129, i32 addrspace(1)* %130, align 4
  %131 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 13
  store i32 %61, i32 addrspace(1)* %131, align 4
  %132 = extractelement <4 x i32> %86, i64 0
  %133 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 14
  store i32 %132, i32 addrspace(1)* %133, align 4
  %134 = extractelement <4 x i32> %86, i64 1
  %135 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 15
  store i32 %134, i32 addrspace(1)* %135, align 4
  %136 = extractelement <4 x i32> %86, i64 2
  %137 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 16
  store i32 %136, i32 addrspace(1)* %137, align 4
  %138 = extractelement <4 x i32> %86, i64 3
  %139 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 17
  store i32 %138, i32 addrspace(1)* %139, align 4
  %140 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 18
  store i32 %93, i32 addrspace(1)* %140, align 4
  ret void
}

declare <3 x i8> @"air.add_sat.u.v3i8"(<3 x i8>, <3 x i8>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x i8> @"air.sub_sat.u.v3i8"(<3 x i8>, <3 x i8>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x i16> @"air.abs_diff.u.v4i16"(<4 x i16>, <4 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i16> @"air.abs_diff.u.v2i16"(<2 x i16>, <2 x i16>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.rhadd.u.i16"(i16, i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.abs_diff.u.i32"(i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x i32> @"air.abs_diff.s.v4i32"(<4 x i32>, <4 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.mad_sat.s.i32"(i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!54 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"b8"}
!55 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"ushort", !"air.arg_name", !"b16"}
!56 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b32"}
!57 = !{!53, !54, !55, !56}
!58 = !{void (i32 addrspace(1)*, i8 addrspace(1)*, i16 addrspace(1)*, i32 addrspace(1)*)* @"kernel_saturating_and_absdiff", !52, !57}
!59 = !{!"air.compile.denorms_disable"}
!60 = !{!"air.compile.fast_math_enable"}
!61 = !{!"air.compile.framebuffer_fetch_enable"}
!62 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!63 = !{i32 2, i32 8, i32 0}
!64 = !{!"Metal", i32 4, i32 0, i32 0}
!65 = !{!"kernel_saturating_and_absdiff.metal"}
