; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_half4_exp_and_logs.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_half4_exp_and_logs"(<4 x half> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = load <4 x half>, <4 x half> addrspace(1)* %0, align 8
  %4 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.exp.v4f16"(<4 x half> %3) readnone nounwind willreturn
  %5 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %0, i64 1
  %6 = load <4 x half>, <4 x half> addrspace(1)* %5, align 8
  %7 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.exp.v4f16"(<4 x half> %6) readnone nounwind willreturn
  %8 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %0, i64 2
  %9 = load <4 x half>, <4 x half> addrspace(1)* %8, align 8
  %10 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.log.v4f16"(<4 x half> %9) readnone nounwind willreturn
  %11 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %0, i64 3
  %12 = load <4 x half>, <4 x half> addrspace(1)* %11, align 8
  %13 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.log.v4f16"(<4 x half> %12) readnone nounwind willreturn
  %14 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %0, i64 4
  %15 = load <4 x half>, <4 x half> addrspace(1)* %14, align 8
  %16 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.log2.v4f16"(<4 x half> %15) readnone nounwind willreturn
  %17 = getelementptr inbounds <4 x half>, <4 x half> addrspace(1)* %0, i64 5
  %18 = load <4 x half>, <4 x half> addrspace(1)* %17, align 8
  %19 = tail call reassoc nnan ninf nsz arcp contract afn <4 x half> (<4 x half>) @"air.log2.v4f16"(<4 x half> %18) readnone nounwind willreturn
  %20 = bitcast <4 x half> %4 to <4 x i16>
  %21 = extractelement <4 x i16> %20, i64 0
  %22 = zext i16 %21 to i32
  store i32 %22, i32 addrspace(1)* %1, align 4
  %23 = extractelement <4 x i16> %20, i64 1
  %24 = zext i16 %23 to i32
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  store i32 %24, i32 addrspace(1)* %25, align 4
  %26 = extractelement <4 x i16> %20, i64 2
  %27 = zext i16 %26 to i32
  %28 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 2
  store i32 %27, i32 addrspace(1)* %28, align 4
  %29 = extractelement <4 x i16> %20, i64 3
  %30 = zext i16 %29 to i32
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 3
  store i32 %30, i32 addrspace(1)* %31, align 4
  %32 = bitcast <4 x half> %7 to <4 x i16>
  %33 = extractelement <4 x i16> %32, i64 0
  %34 = zext i16 %33 to i32
  %35 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 4
  store i32 %34, i32 addrspace(1)* %35, align 4
  %36 = extractelement <4 x i16> %32, i64 1
  %37 = zext i16 %36 to i32
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 5
  store i32 %37, i32 addrspace(1)* %38, align 4
  %39 = extractelement <4 x i16> %32, i64 2
  %40 = zext i16 %39 to i32
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 6
  store i32 %40, i32 addrspace(1)* %41, align 4
  %42 = extractelement <4 x i16> %32, i64 3
  %43 = zext i16 %42 to i32
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 7
  store i32 %43, i32 addrspace(1)* %44, align 4
  %45 = bitcast <4 x half> %10 to <4 x i16>
  %46 = extractelement <4 x i16> %45, i64 0
  %47 = zext i16 %46 to i32
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 8
  store i32 %47, i32 addrspace(1)* %48, align 4
  %49 = extractelement <4 x i16> %45, i64 1
  %50 = zext i16 %49 to i32
  %51 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 9
  store i32 %50, i32 addrspace(1)* %51, align 4
  %52 = extractelement <4 x i16> %45, i64 2
  %53 = zext i16 %52 to i32
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 10
  store i32 %53, i32 addrspace(1)* %54, align 4
  %55 = extractelement <4 x i16> %45, i64 3
  %56 = zext i16 %55 to i32
  %57 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 11
  store i32 %56, i32 addrspace(1)* %57, align 4
  %58 = bitcast <4 x half> %13 to <4 x i16>
  %59 = extractelement <4 x i16> %58, i64 0
  %60 = zext i16 %59 to i32
  %61 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 12
  store i32 %60, i32 addrspace(1)* %61, align 4
  %62 = extractelement <4 x i16> %58, i64 1
  %63 = zext i16 %62 to i32
  %64 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 13
  store i32 %63, i32 addrspace(1)* %64, align 4
  %65 = extractelement <4 x i16> %58, i64 2
  %66 = zext i16 %65 to i32
  %67 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 14
  store i32 %66, i32 addrspace(1)* %67, align 4
  %68 = extractelement <4 x i16> %58, i64 3
  %69 = zext i16 %68 to i32
  %70 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 15
  store i32 %69, i32 addrspace(1)* %70, align 4
  %71 = bitcast <4 x half> %16 to <4 x i16>
  %72 = extractelement <4 x i16> %71, i64 0
  %73 = zext i16 %72 to i32
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 16
  store i32 %73, i32 addrspace(1)* %74, align 4
  %75 = extractelement <4 x i16> %71, i64 1
  %76 = zext i16 %75 to i32
  %77 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 17
  store i32 %76, i32 addrspace(1)* %77, align 4
  %78 = extractelement <4 x i16> %71, i64 2
  %79 = zext i16 %78 to i32
  %80 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 18
  store i32 %79, i32 addrspace(1)* %80, align 4
  %81 = extractelement <4 x i16> %71, i64 3
  %82 = zext i16 %81 to i32
  %83 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 19
  store i32 %82, i32 addrspace(1)* %83, align 4
  %84 = bitcast <4 x half> %19 to <4 x i16>
  %85 = extractelement <4 x i16> %84, i64 0
  %86 = zext i16 %85 to i32
  %87 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 20
  store i32 %86, i32 addrspace(1)* %87, align 4
  %88 = extractelement <4 x i16> %84, i64 1
  %89 = zext i16 %88 to i32
  %90 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 21
  store i32 %89, i32 addrspace(1)* %90, align 4
  %91 = extractelement <4 x i16> %84, i64 2
  %92 = zext i16 %91 to i32
  %93 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 22
  store i32 %92, i32 addrspace(1)* %93, align 4
  %94 = extractelement <4 x i16> %84, i64 3
  %95 = zext i16 %94 to i32
  %96 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 23
  store i32 %95, i32 addrspace(1)* %96, align 4
  ret void
}

declare <4 x half> @"air.exp.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.log.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <4 x half> @"air.log2.v4f16"(<4 x half>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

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
!49 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"v"}
!50 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!51 = !{!49, !50}
!52 = !{void (<4 x half> addrspace(1)*, i32 addrspace(1)*)* @"kernel_half4_exp_and_logs", !48, !51}
!53 = !{!"air.compile.denorms_disable"}
!54 = !{!"air.compile.fast_math_enable"}
!55 = !{!"air.compile.framebuffer_fetch_enable"}
!56 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!57 = !{i32 2, i32 8, i32 0}
!58 = !{!"Metal", i32 4, i32 0, i32 0}
!59 = !{!"/private/tmp/hf/k.metal"}
