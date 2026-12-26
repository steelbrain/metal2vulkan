; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_bitfield_and_wide_counts.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_bitfield_and_wide_counts"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i64 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load i32, i32 addrspace(1)* %1, align 4
  %5 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  %6 = load i32, i32 addrspace(1)* %5, align 4
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 2
  %8 = load i32, i32 addrspace(1)* %7, align 4
  %9 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 3
  %10 = load i32, i32 addrspace(1)* %9, align 4
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 4
  %12 = load i32, i32 addrspace(1)* %11, align 4
  %13 = tail call i32 (i32, i32, i32, i32) @"air.insert_bits.u.i32"(i32 %4, i32 %6, i32 %8, i32 %10) readnone nounwind willreturn
  %14 = tail call i32 (i32, i32, i32, i32) @"air.insert_bits.s.i32"(i32 %12, i32 %6, i32 %8, i32 %10) readnone nounwind willreturn
  %15 = load i64, i64 addrspace(1)* %2, align 8
  %16 = getelementptr inbounds i64, i64 addrspace(1)* %2, i64 1
  %17 = load i64, i64 addrspace(1)* %16, align 8
  %18 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 5
  %19 = load i32, i32 addrspace(1)* %18, align 4
  %20 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 6
  %21 = load i32, i32 addrspace(1)* %20, align 4
  %22 = tail call i64 (i64, i64, i32, i32) @"air.insert_bits.u.i64"(i64 %15, i64 %17, i32 %19, i32 %21) readnone nounwind willreturn
  %23 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 7
  %24 = load i32, i32 addrspace(1)* %23, align 4
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 8
  %26 = load i32, i32 addrspace(1)* %25, align 4
  %27 = tail call i32 (i32, i32, i32) @"air.extract_bits.s.i32"(i32 %12, i32 %24, i32 %26) readnone nounwind willreturn
  %28 = getelementptr inbounds i64, i64 addrspace(1)* %2, i64 2
  %29 = load i64, i64 addrspace(1)* %28, align 8
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 9
  %31 = load i32, i32 addrspace(1)* %30, align 4
  %32 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 10
  %33 = load i32, i32 addrspace(1)* %32, align 4
  %34 = tail call i64 (i64, i32, i32) @"air.extract_bits.u.i64"(i64 %29, i32 %31, i32 %33) readnone nounwind willreturn
  %35 = getelementptr inbounds i64, i64 addrspace(1)* %2, i64 3
  %36 = load i64, i64 addrspace(1)* %35, align 8
  %37 = insertelement <2 x i64> undef, i64 %36, i64 0
  %38 = getelementptr inbounds i64, i64 addrspace(1)* %2, i64 4
  %39 = load i64, i64 addrspace(1)* %38, align 8
  %40 = insertelement <2 x i64> %37, i64 %39, i64 1
  %41 = tail call <2 x i64> (<2 x i64>) @"air.popcount.v2i64"(<2 x i64> %40) readnone nounwind willreturn
  store i32 %13, i32 addrspace(1)* %0, align 4
  %42 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  store i32 %14, i32 addrspace(1)* %42, align 4
  %43 = trunc i64 %22 to i32
  %44 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %43, i32 addrspace(1)* %44, align 4
  %45 = lshr i64 %22, 32
  %46 = trunc i64 %45 to i32
  %47 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %46, i32 addrspace(1)* %47, align 4
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %27, i32 addrspace(1)* %48, align 4
  %49 = trunc i64 %34 to i32
  %50 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %49, i32 addrspace(1)* %50, align 4
  %51 = lshr i64 %34, 32
  %52 = trunc i64 %51 to i32
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 6
  store i32 %52, i32 addrspace(1)* %53, align 4
  %54 = bitcast <2 x i64> %41 to <4 x i32>
  %55 = extractelement <4 x i32> %54, i64 0
  %56 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 7
  store i32 %55, i32 addrspace(1)* %56, align 4
  %57 = extractelement <4 x i32> %54, i64 2
  %58 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 8
  store i32 %57, i32 addrspace(1)* %58, align 4
  %59 = getelementptr inbounds i64, i64 addrspace(1)* %2, i64 5
  %60 = load i64, i64 addrspace(1)* %59, align 8
  %61 = tail call i64 (i64, i1) @"air.clz.i64"(i64 %60, i1 false) readnone nounwind willreturn
  %62 = trunc i64 %61 to i32
  %63 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 9
  store i32 %62, i32 addrspace(1)* %63, align 4
  %64 = tail call i64 (i64, i1) @"air.ctz.i64"(i64 %60, i1 false) readnone nounwind willreturn
  %65 = trunc i64 %64 to i32
  %66 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 10
  store i32 %65, i32 addrspace(1)* %66, align 4
  %67 = getelementptr inbounds i64, i64 addrspace(1)* %2, i64 6
  %68 = load i64, i64 addrspace(1)* %67, align 8
  %69 = tail call i64 (i64, i1) @"air.clz.i64"(i64 %68, i1 false) readnone nounwind willreturn
  %70 = trunc i64 %69 to i32
  %71 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 11
  store i32 %70, i32 addrspace(1)* %71, align 4
  %72 = tail call i64 (i64, i1) @"air.ctz.i64"(i64 %68, i1 false) readnone nounwind willreturn
  %73 = trunc i64 %72 to i32
  %74 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 12
  store i32 %73, i32 addrspace(1)* %74, align 4
  ret void
}

declare i32 @"air.insert_bits.u.i32"(i32, i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.insert_bits.s.i32"(i32, i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i64 @"air.insert_bits.u.i64"(i64, i64, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i32 @"air.extract_bits.s.i32"(i32, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i64 @"air.extract_bits.u.i64"(i64, i32, i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <2 x i64> @"air.popcount.v2i64"(<2 x i64>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i64 @"air.clz.i64"(i64, i1) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i64 @"air.ctz.i64"(i64, i1) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!40, !41, !42, !43, !44, !45, !46, !47, !48}
!air.kernel = !{!54}
!air.compile_options = !{!55, !56, !57}
!llvm.ident = !{!58}
!air.version = !{!59}
!air.language_version = !{!60}
!air.source_file_name = !{!61}
!40 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!41 = !{i32 1, !"wchar_size", i32 4}
!42 = !{i32 7, !"frame-pointer", i32 2}
!43 = !{i32 7, !"air.max_device_buffers", i32 31}
!44 = !{i32 7, !"air.max_constant_buffers", i32 31}
!45 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!46 = !{i32 7, !"air.max_textures", i32 128}
!47 = !{i32 7, !"air.max_read_write_textures", i32 8}
!48 = !{i32 7, !"air.max_samplers", i32 16}
!49 = !{}
!50 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!51 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"u"}
!52 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"w"}
!53 = !{!50, !51, !52}
!54 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i64 addrspace(1)*)* @"kernel_bitfield_and_wide_counts", !49, !53}
!55 = !{!"air.compile.denorms_disable"}
!56 = !{!"air.compile.fast_math_enable"}
!57 = !{!"air.compile.framebuffer_fetch_enable"}
!58 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!59 = !{i32 2, i32 8, i32 0}
!60 = !{!"Metal", i32 4, i32 0, i32 0}
!61 = !{!"kernel_bitfield_and_wide_counts.metal"}
