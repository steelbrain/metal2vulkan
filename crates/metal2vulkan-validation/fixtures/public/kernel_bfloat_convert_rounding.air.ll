; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_bfloat_convert_rounding.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_bfloat_convert_rounding"(i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i64 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, <4 x i32> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, <4 x i16> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %3, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %4, i32 noundef %5) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %7 = zext i32 %5 to i64
  %8 = getelementptr inbounds <4 x i16>, <4 x i16> addrspace(1)* %3, i64 %7
  %9 = bitcast <4 x i16> addrspace(1)* %8 to <4 x bfloat> addrspace(1)*
  %10 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %9, align 8
  %11 = extractelement <4 x bfloat> %10, i64 0
  %12 = fneg reassoc nnan ninf nsz arcp contract afn bfloat %11
  %13 = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %2, i64 %7
  %14 = load <4 x i32>, <4 x i32> addrspace(1)* %13, align 16
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %7
  %16 = load i32, i32 addrspace(1)* %15, align 4
  %17 = tail call reassoc nnan ninf nsz arcp contract afn bfloat (i32) @"air.convert.f.bf16.u.i32"(i32 %16) readnone nounwind willreturn
  %18 = getelementptr inbounds i64, i64 addrspace(1)* %1, i64 %7
  %19 = load i64, i64 addrspace(1)* %18, align 8
  %20 = tail call reassoc nnan ninf nsz arcp contract afn bfloat (i64) @"air.convert.f.bf16.u.i64"(i64 %19) readnone nounwind willreturn
  %21 = tail call reassoc nnan ninf nsz arcp contract afn <4 x bfloat> (<4 x i32>) @"air.convert.f.v4bf16.s.v4i32"(<4 x i32> %14) readnone nounwind willreturn
  %22 = tail call reassoc nnan ninf nsz arcp contract afn <4 x bfloat> (<4 x i32>) @"air.convert.f.v4bf16.u.v4i32"(<4 x i32> %14) readnone nounwind willreturn
  %23 = trunc i32 %16 to i16
  %24 = tail call reassoc nnan ninf nsz arcp contract afn bfloat (i16) @"air.convert.f.bf16.u.i16"(i16 %23) readnone nounwind willreturn
  %25 = tail call <4 x i32> (<4 x bfloat>) @"air.convert.s.v4i32.f.v4bf16"(<4 x bfloat> %10) readnone nounwind willreturn
  %26 = mul i32 %5, 20
  %27 = bitcast bfloat %17 to i16
  %28 = zext i16 %27 to i32
  %29 = zext i32 %26 to i64
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %29
  store i32 %28, i32 addrspace(1)* %30, align 4
  %31 = bitcast bfloat %20 to i16
  %32 = zext i16 %31 to i32
  %33 = or i32 %26, 1
  %34 = zext i32 %33 to i64
  %35 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %34
  store i32 %32, i32 addrspace(1)* %35, align 4
  %36 = bitcast <4 x bfloat> %21 to <4 x i16>
  %37 = extractelement <4 x i16> %36, i64 0
  %38 = zext i16 %37 to i32
  %39 = or i32 %26, 2
  %40 = zext i32 %39 to i64
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %40
  store i32 %38, i32 addrspace(1)* %41, align 4
  %42 = extractelement <4 x i16> %36, i64 1
  %43 = zext i16 %42 to i32
  %44 = or i32 %26, 3
  %45 = zext i32 %44 to i64
  %46 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %45
  store i32 %43, i32 addrspace(1)* %46, align 4
  %47 = extractelement <4 x i16> %36, i64 2
  %48 = zext i16 %47 to i32
  %49 = add i32 %26, 4
  %50 = zext i32 %49 to i64
  %51 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %50
  store i32 %48, i32 addrspace(1)* %51, align 4
  %52 = extractelement <4 x i16> %36, i64 3
  %53 = zext i16 %52 to i32
  %54 = add i32 %26, 5
  %55 = zext i32 %54 to i64
  %56 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %55
  store i32 %53, i32 addrspace(1)* %56, align 4
  %57 = bitcast <4 x bfloat> %22 to <4 x i16>
  %58 = extractelement <4 x i16> %57, i64 0
  %59 = zext i16 %58 to i32
  %60 = add i32 %26, 6
  %61 = zext i32 %60 to i64
  %62 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %61
  store i32 %59, i32 addrspace(1)* %62, align 4
  %63 = extractelement <4 x i16> %57, i64 1
  %64 = zext i16 %63 to i32
  %65 = add i32 %26, 7
  %66 = zext i32 %65 to i64
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %66
  store i32 %64, i32 addrspace(1)* %67, align 4
  %68 = extractelement <4 x i16> %57, i64 2
  %69 = zext i16 %68 to i32
  %70 = add i32 %26, 8
  %71 = zext i32 %70 to i64
  %72 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %71
  store i32 %69, i32 addrspace(1)* %72, align 4
  %73 = extractelement <4 x i16> %57, i64 3
  %74 = zext i16 %73 to i32
  %75 = add i32 %26, 9
  %76 = zext i32 %75 to i64
  %77 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %76
  store i32 %74, i32 addrspace(1)* %77, align 4
  %78 = tail call i64 (bfloat) @"air.convert.s.i64.f.bf16"(bfloat %12) readnone nounwind willreturn
  %79 = trunc i64 %78 to i32
  %80 = add i32 %26, 10
  %81 = zext i32 %80 to i64
  %82 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %81
  store i32 %79, i32 addrspace(1)* %82, align 4
  %83 = tail call i64 (bfloat) @"air.convert.u.i64.f.bf16"(bfloat %11) readnone nounwind willreturn
  %84 = trunc i64 %83 to i32
  %85 = add i32 %26, 11
  %86 = zext i32 %85 to i64
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %86
  store i32 %84, i32 addrspace(1)* %87, align 4
  %88 = tail call i32 (bfloat) @"air.convert.u.i32.f.bf16"(bfloat %11) readnone nounwind willreturn
  %89 = add i32 %26, 12
  %90 = zext i32 %89 to i64
  %91 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %90
  store i32 %88, i32 addrspace(1)* %91, align 4
  %92 = tail call i16 (bfloat) @"air.convert.u.i16.f.bf16"(bfloat %11) readnone nounwind willreturn
  %93 = zext i16 %92 to i32
  %94 = add i32 %26, 13
  %95 = zext i32 %94 to i64
  %96 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %95
  store i32 %93, i32 addrspace(1)* %96, align 4
  %97 = tail call i8 (bfloat) @"air.convert.u.i8.f.bf16"(bfloat %11) readnone nounwind willreturn
  %98 = zext i8 %97 to i32
  %99 = add i32 %26, 14
  %100 = zext i32 %99 to i64
  %101 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %100
  store i32 %98, i32 addrspace(1)* %101, align 4
  %102 = extractelement <4 x i32> %25, i64 0
  %103 = add i32 %26, 15
  %104 = zext i32 %103 to i64
  %105 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %104
  store i32 %102, i32 addrspace(1)* %105, align 4
  %106 = extractelement <4 x i32> %25, i64 1
  %107 = add i32 %26, 16
  %108 = zext i32 %107 to i64
  %109 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %108
  store i32 %106, i32 addrspace(1)* %109, align 4
  %110 = extractelement <4 x i32> %25, i64 2
  %111 = add i32 %26, 17
  %112 = zext i32 %111 to i64
  %113 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %112
  store i32 %110, i32 addrspace(1)* %113, align 4
  %114 = extractelement <4 x i32> %25, i64 3
  %115 = add i32 %26, 18
  %116 = zext i32 %115 to i64
  %117 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %116
  store i32 %114, i32 addrspace(1)* %117, align 4
  %118 = bitcast bfloat %24 to i16
  %119 = zext i16 %118 to i32
  %120 = add i32 %26, 19
  %121 = zext i32 %120 to i64
  %122 = getelementptr inbounds i32, i32 addrspace(1)* %4, i64 %121
  store i32 %119, i32 addrspace(1)* %122, align 4
  ret void
}

declare bfloat @"air.convert.f.bf16.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare bfloat @"air.convert.f.bf16.u.i64"(i64) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x bfloat> @"air.convert.f.v4bf16.s.v4i32"(<4 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x bfloat> @"air.convert.f.v4bf16.u.v4i32"(<4 x i32>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare bfloat @"air.convert.f.bf16.u.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x i32> @"air.convert.s.v4i32.f.v4bf16"(<4 x bfloat>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i64 @"air.convert.s.i64.f.bf16"(bfloat) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i64 @"air.convert.u.i64.f.bf16"(bfloat) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.convert.u.i32.f.bf16"(bfloat) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i16 @"air.convert.u.i16.f.bf16"(bfloat) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 @"air.convert.u.i8.f.bf16"(bfloat) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!48, !49, !50, !51, !52, !53, !54, !55, !56}
!air.kernel = !{!65}
!air.compile_options = !{!66, !67, !68}
!llvm.ident = !{!69}
!air.version = !{!70}
!air.language_version = !{!71}
!air.source_file_name = !{!72}
!48 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!49 = !{i32 1, !"wchar_size", i32 4}
!50 = !{i32 7, !"frame-pointer", i32 2}
!51 = !{i32 7, !"air.max_device_buffers", i32 31}
!52 = !{i32 7, !"air.max_constant_buffers", i32 31}
!53 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!54 = !{i32 7, !"air.max_textures", i32 128}
!55 = !{i32 7, !"air.max_read_write_textures", i32 8}
!56 = !{i32 7, !"air.max_samplers", i32 16}
!57 = !{}
!58 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"u32in"}
!59 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"u64in"}
!60 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"int4", !"air.arg_name", !"i4in"}
!61 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ushort4", !"air.arg_name", !"bqin"}
!62 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!63 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!64 = !{!58, !59, !60, !61, !62, !63}
!65 = !{void (i32 addrspace(1)*, i64 addrspace(1)*, <4 x i32> addrspace(1)*, <4 x i16> addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_bfloat_convert_rounding", !57, !64}
!66 = !{!"air.compile.denorms_disable"}
!67 = !{!"air.compile.fast_math_enable"}
!68 = !{!"air.compile.framebuffer_fetch_enable"}
!69 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!70 = !{i32 2, i32 8, i32 0}
!71 = !{!"Metal", i32 4, i32 0, i32 0}
!72 = !{!"kernel_bfloat_convert_rounding.metal"}
