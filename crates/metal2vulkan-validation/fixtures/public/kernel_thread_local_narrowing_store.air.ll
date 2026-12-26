; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "g.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_thread_local_narrowing_store"(i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = alloca [2 x i64], i32 1, align 8
  %5 = bitcast [2 x i64]* %4 to i8*
  %6 = zext i32 %2 to i64
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %6
  %8 = load i32, i32 addrspace(1)* %7, align 4
  %9 = and i32 %8, 1
  %10 = xor i32 %9, 1
  %11 = zext i32 %9 to i64
  %12 = getelementptr inbounds [2 x i64], [2 x i64]* %4, i64 0, i64 %11
  store i64 -2401053089206453570, i64* %12, align 8
  %13 = zext i32 %10 to i64
  %14 = getelementptr inbounds [2 x i64], [2 x i64]* %4, i64 0, i64 %13
  store i64 81985529216486895, i64* %14, align 8
  %15 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %8) readnone nounwind willreturn
  %16 = fadd reassoc nnan ninf nsz arcp contract afn float %15, 0x3FE0000000000000
  %17 = bitcast i64* %12 to float*
  store float %16, float* %17, align 8
  %18 = load i64, i64* %12, align 8
  %19 = trunc i64 %18 to i32
  %20 = mul i32 %2, 3
  %21 = zext i32 %20 to i64
  %22 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %21
  store i32 %19, i32 addrspace(1)* %22, align 4
  %23 = lshr i64 %18, 32
  %24 = trunc i64 %23 to i32
  %25 = add i32 %20, 1
  %26 = zext i32 %25 to i64
  %27 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %26
  store i32 %24, i32 addrspace(1)* %27, align 4
  %28 = add i32 %20, 2
  %29 = zext i32 %28 to i64
  %30 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %29
  store i32 -1985229329, i32 addrspace(1)* %30, align 4
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress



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
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!53 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!54 = !{!51, !52, !53}
!55 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_thread_local_narrowing_store", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 3, i32 0, i32 0}
!62 = !{!"/private/tmp/fx6/g.metal"}
