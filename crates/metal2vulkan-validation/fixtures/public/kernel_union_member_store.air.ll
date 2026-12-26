; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "v3.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"union.Slot" = type { i64 }

define void @"kernel_union_member_store"(i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 %2) local_unnamed_addr argmemonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = alloca [2 x %"union.Slot"], i32 1, align 8
  %5 = bitcast [2 x %"union.Slot"]* %4 to i8*
  %6 = zext i32 %2 to i64
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %6
  %8 = load i32, i32 addrspace(1)* %7, align 4
  %9 = and i32 %8, 1
  %10 = xor i32 %9, 1
  %11 = zext i32 %9 to i64
  %12 = getelementptr inbounds [2 x %"union.Slot"], [2 x %"union.Slot"]* %4, i64 0, i64 %11
  %13 = getelementptr %"union.Slot", %"union.Slot"* %12, i64 0, i32 0
  store i64 -2401053089206453570, i64* %13, align 8
  %14 = zext i32 %10 to i64
  %15 = getelementptr inbounds [2 x %"union.Slot"], [2 x %"union.Slot"]* %4, i64 0, i64 %14
  %16 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %8) readnone nounwind willreturn
  %17 = fadd reassoc nnan ninf nsz arcp contract afn float %16, 0x3FE0000000000000
  %18 = bitcast %"union.Slot"* %12 to float*
  store float %17, float* %18, align 8
  %19 = add i32 %8, 3
  %20 = insertelement <2 x i32> <i32 poison, i32 -17958194>, i32 %19, i64 0
  %21 = bitcast %"union.Slot"* %15 to <2 x i32>*
  store <2 x i32> %20, <2 x i32>* %21, align 8
  %22 = add i32 %2, 8
  %23 = zext i32 %22 to i64
  %24 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %23
  %25 = load i32, i32 addrspace(1)* %24, align 4
  %26 = and i32 %25, 1
  %27 = zext i32 %26 to i64
  %28 = getelementptr inbounds [2 x %"union.Slot"], [2 x %"union.Slot"]* %4, i64 0, i64 %27, i32 0
  %29 = load i64, i64* %28, align 8
  %30 = trunc i64 %29 to i32
  %31 = shl i32 %2, 1
  %32 = zext i32 %31 to i64
  %33 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %32
  store i32 %30, i32 addrspace(1)* %33, align 4
  %34 = lshr i64 %29, 32
  %35 = trunc i64 %34 to i32
  %36 = or i32 %31, 1
  %37 = zext i32 %36 to i64
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %37
  store i32 %35, i32 addrspace(1)* %38, align 4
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
!55 = !{void (i32 addrspace(1)*, i32 addrspace(1)*, i32)* @"kernel_union_member_store", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 3, i32 0, i32 0}
!62 = !{!"/private/tmp/uc/v3.metal"}
