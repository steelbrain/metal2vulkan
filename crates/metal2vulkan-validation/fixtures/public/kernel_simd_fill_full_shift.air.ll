; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_simd_fill_full_shift.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_simd_fill_full_shift"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = add i32 %1, 100
  %4 = add i32 %1, 200
  %5 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_up.u.i32"(i32 %3, i32 %4, i16 0, i16 32) convergent nounwind willreturn
  %6 = shl i32 %1, 3
  %7 = zext i32 %6 to i64
  %8 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %7
  store i32 %5, i32 addrspace(1)* %8, align 4
  %9 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_up.u.i32"(i32 %3, i32 %4, i16 1, i16 32) convergent nounwind willreturn
  %10 = or i32 %6, 1
  %11 = zext i32 %10 to i64
  %12 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %11
  store i32 %9, i32 addrspace(1)* %12, align 4
  %13 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_up.u.i32"(i32 %3, i32 %4, i16 32, i16 32) convergent nounwind willreturn
  %14 = or i32 %6, 2
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %15
  store i32 %13, i32 addrspace(1)* %16, align 4
  %17 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_down.u.i32"(i32 %3, i32 %4, i16 32, i16 32) convergent nounwind willreturn
  %18 = or i32 %6, 3
  %19 = zext i32 %18 to i64
  %20 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %19
  store i32 %17, i32 addrspace(1)* %20, align 4
  %21 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_up.u.i32"(i32 %3, i32 %4, i16 8, i16 8) convergent nounwind willreturn
  %22 = or i32 %6, 4
  %23 = zext i32 %22 to i64
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %23
  store i32 %21, i32 addrspace(1)* %24, align 4
  %25 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_down.u.i32"(i32 %3, i32 %4, i16 8, i16 8) convergent nounwind willreturn
  %26 = or i32 %6, 5
  %27 = zext i32 %26 to i64
  %28 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %27
  store i32 %25, i32 addrspace(1)* %28, align 4
  %29 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_up.u.i32"(i32 %3, i32 %4, i16 3, i16 8) convergent nounwind willreturn
  %30 = or i32 %6, 6
  %31 = zext i32 %30 to i64
  %32 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %31
  store i32 %29, i32 addrspace(1)* %32, align 4
  %33 = tail call i32 (i32, i32, i16, i16) @"air.simd_shuffle_and_fill_down.u.i32"(i32 %3, i32 %4, i16 3, i16 8) convergent nounwind willreturn
  %34 = or i32 %6, 7
  %35 = zext i32 %34 to i64
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %35
  store i32 %33, i32 addrspace(1)* %36, align 4
  ret void
}

declare i32 @"air.simd_shuffle_and_fill_up.u.i32"(i32, i32, i16, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

declare i32 @"air.simd_shuffle_and_fill_down.u.i32"(i32, i32, i16, i16) local_unnamed_addr convergent nounwind willreturn mustprogress

!llvm.module.flags = !{!38, !39, !40, !41, !42, !43, !44, !45, !46}
!air.kernel = !{!51}
!air.compile_options = !{!52, !53, !54}
!llvm.ident = !{!55}
!air.version = !{!56}
!air.language_version = !{!57}
!air.source_file_name = !{!58}
!38 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!39 = !{i32 1, !"wchar_size", i32 4}
!40 = !{i32 7, !"frame-pointer", i32 2}
!41 = !{i32 7, !"air.max_device_buffers", i32 31}
!42 = !{i32 7, !"air.max_constant_buffers", i32 31}
!43 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!44 = !{i32 7, !"air.max_textures", i32 128}
!45 = !{i32 7, !"air.max_read_write_textures", i32 8}
!46 = !{i32 7, !"air.max_samplers", i32 16}
!47 = !{}
!48 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!49 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
!50 = !{!48, !49}
!51 = !{void (i32 addrspace(1)*, i32)* @"kernel_simd_fill_full_shift", !47, !50}
!52 = !{!"air.compile.denorms_disable"}
!53 = !{!"air.compile.fast_math_enable"}
!54 = !{!"air.compile.framebuffer_fetch_enable"}
!55 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!56 = !{i32 2, i32 8, i32 0}
!57 = !{!"Metal", i32 4, i32 0, i32 0}
!58 = !{!"kernel_simd_fill_full_shift.metal"}
