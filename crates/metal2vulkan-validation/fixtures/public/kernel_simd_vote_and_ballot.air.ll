; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simd_vote_and_ballot.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_simd_vote_and_ballot"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = load i32, i32 addrspace(1)* %1, align 4
  %5 = and i32 %2, 31
  %6 = shl nuw i32 1, %5
  %7 = and i32 %4, %6
  %8 = icmp ne i32 %7, 0
  %9 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 1
  %10 = load i32, i32 addrspace(1)* %9, align 4
  %11 = and i32 %10, %6
  %12 = icmp ne i32 %11, 0
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 2
  %14 = load i32, i32 addrspace(1)* %13, align 4
  %15 = and i32 %14, %6
  %16 = icmp ne i32 %15, 0
  %17 = tail call i64 (i1) @"air.simd_ballot.i64"(i1 %8) convergent nounwind willreturn
  %18 = tail call i64 (i1) @"air.simd_ballot.i64"(i1 %12) convergent nounwind willreturn
  %19 = tail call i64 (i1) @"air.simd_ballot.i64"(i1 %16) convergent nounwind willreturn
  %20 = shl i32 %2, 3
  %21 = zext i32 %20 to i64
  %22 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %21
  %23 = trunc i64 %17 to i32
  store i32 %23, i32 addrspace(1)* %22, align 4
  %24 = lshr i64 %17, 32
  %25 = trunc i64 %24 to i32
  %26 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 1
  store i32 %25, i32 addrspace(1)* %26, align 4
  %27 = trunc i64 %18 to i32
  %28 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 2
  store i32 %27, i32 addrspace(1)* %28, align 4
  %29 = trunc i64 %19 to i32
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 3
  store i32 %29, i32 addrspace(1)* %30, align 4
  %31 = tail call i1 (i1) @"air.simd_any"(i1 %8) convergent nounwind willreturn
  %32 = zext i1 %31 to i32
  %33 = tail call i1 (i1) @"air.simd_all"(i1 %8) convergent nounwind willreturn
  %34 = select i1 %33, i32 2, i32 0
  %35 = or i32 %34, %32
  %36 = tail call i1 (i1) @"air.simd_any"(i1 %12) convergent nounwind willreturn
  %37 = select i1 %36, i32 4, i32 0
  %38 = or i32 %35, %37
  %39 = tail call i1 (i1) @"air.simd_all"(i1 %12) convergent nounwind willreturn
  %40 = select i1 %39, i32 8, i32 0
  %41 = or i32 %38, %40
  %42 = tail call i1 (i1) @"air.simd_any"(i1 %16) convergent nounwind willreturn
  %43 = select i1 %42, i32 16, i32 0
  %44 = or i32 %41, %43
  %45 = tail call i1 (i1) @"air.simd_all"(i1 %16) convergent nounwind willreturn
  %46 = select i1 %45, i32 32, i32 0
  %47 = or i32 %44, %46
  %48 = tail call i1 () @"air.simd_is_first"() convergent nounwind willreturn
  %49 = select i1 %48, i32 64, i32 0
  %50 = or i32 %47, %49
  %51 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 4
  store i32 %50, i32 addrspace(1)* %51, align 4
  %52 = add i32 %2, 100
  %53 = tail call i32 (i32) @"air.simd_broadcast_first.u.i32"(i32 %52) convergent nounwind willreturn
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 5
  store i32 %53, i32 addrspace(1)* %54, align 4
  %55 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 6
  store i32 %2, i32 addrspace(1)* %55, align 4
  %56 = lshr i64 %18, 32
  %57 = trunc i64 %56 to i32
  %58 = getelementptr inbounds i32, i32 addrspace(1)* %22, i64 7
  store i32 %57, i32 addrspace(1)* %58, align 4
  ret void
}

declare i64 @"air.simd_ballot.i64"(i1) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.simd_any"(i1) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.simd_all"(i1) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i1 @"air.simd_is_first"() local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.simd_broadcast_first.u.i32"(i32) local_unnamed_addr convergent nounwind willreturn mustprogress

!llvm.module.flags = !{!41, !42, !43, !44, !45, !46, !47, !48, !49}
!air.kernel = !{!55}
!air.compile_options = !{!56, !57, !58}
!llvm.ident = !{!59}
!air.version = !{!60}
!air.language_version = !{!61}
!air.source_file_name = !{!62}
!41 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!42 = !{i32 1, !"wchar_size", i32 4}
!43 = !{i32 7, !"frame-pointer", i32 2}
!44 = !{i32 7, !"air.max_device_buffers", i32 31}
!45 = !{i32 7, !"air.max_constant_buffers", i32 31}
!46 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!47 = !{i32 7, !"air.max_textures", i32 128}
!48 = !{i32 7, !"air.max_read_write_textures", i32 8}
!49 = !{i32 7, !"air.max_samplers", i32 16}
!50 = !{}
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"masks"}
!53 = !{i32 2, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
!54 = !{!51, !52, !53}
!55 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_simd_vote_and_ballot", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 3, i32 2, i32 0}
!62 = !{!"kernel_simd_vote_and_ballot.metal"}
