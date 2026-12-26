; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_divide_shapes.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"divshapes"(i32 addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i8 addrspace(1)* readonly nocapture "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %2, i32 %3) local_unnamed_addr argmemonly nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = zext i32 %3 to i64
  %6 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %5
  %7 = load i32, i32 addrspace(1)* %6, align 4
  %8 = add i32 %3, 8
  %9 = zext i32 %8 to i64
  %10 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 %9
  %11 = load i32, i32 addrspace(1)* %10, align 4
  %12 = udiv i32 %7, %11
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %5
  store i32 %12, i32 addrspace(1)* %13, align 4
  %14 = urem i32 %7, %11
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %9
  store i32 %14, i32 addrspace(1)* %15, align 4
  %16 = sdiv i32 %7, %11
  %17 = add i32 %3, 16
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %18
  store i32 %16, i32 addrspace(1)* %19, align 4
  %20 = srem i32 %7, %11
  %21 = add i32 %3, 24
  %22 = zext i32 %21 to i64
  %23 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %22
  store i32 %20, i32 addrspace(1)* %23, align 4
  %24 = insertelement <2 x i32> undef, i32 %7, i64 0
  %25 = lshr i32 %7, 3
  %26 = insertelement <2 x i32> %24, i32 %25, i64 1
  %27 = insertelement <2 x i32> undef, i32 %11, i64 0
  %28 = or i32 %11, 1
  %29 = insertelement <2 x i32> %27, i32 %28, i64 1
  %30 = udiv <2 x i32> %26, %29
  %31 = extractelement <2 x i32> %30, i64 0
  %32 = add i32 %3, 32
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %33
  store i32 %31, i32 addrspace(1)* %34, align 4
  %35 = extractelement <2 x i32> %30, i64 1
  %36 = add i32 %3, 40
  %37 = zext i32 %36 to i64
  %38 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %37
  store i32 %35, i32 addrspace(1)* %38, align 4
  %39 = zext i32 %7 to i64
  %40 = shl nuw nsw i64 %39, 20
  %41 = zext i32 %11 to i64
  %42 = or i64 %40, %41
  %43 = add nuw nsw i64 %41, 1
  %44 = udiv i64 %42, %43
  %45 = trunc i64 %44 to i32
  %46 = add i32 %3, 48
  %47 = zext i32 %46 to i64
  %48 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %47
  store i32 %45, i32 addrspace(1)* %48, align 4
  %49 = urem i64 %42, %43
  %50 = trunc i64 %49 to i32
  %51 = add i32 %3, 56
  %52 = zext i32 %51 to i64
  %53 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %52
  store i32 %50, i32 addrspace(1)* %53, align 4
  %54 = shl i32 %7, 2
  %55 = and i32 %54, 28
  %56 = zext i32 %55 to i64
  %57 = getelementptr inbounds i8, i8 addrspace(1)* %1, i64 %56
  %58 = bitcast i8 addrspace(1)* %57 to i32 addrspace(1)*
  %59 = load i32, i32 addrspace(1)* %58, align 4
  %60 = add i32 %3, 64
  %61 = zext i32 %60 to i64
  %62 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %61
  store i32 %59, i32 addrspace(1)* %62, align 4
  ret void
}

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
!53 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!54 = !{i32 1, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"raw"}
!55 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!56 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!57 = !{!53, !54, !55, !56}
!58 = !{void (i32 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, i32)* @"divshapes", !52, !57}
!59 = !{!"air.compile.denorms_disable"}
!60 = !{!"air.compile.fast_math_enable"}
!61 = !{!"air.compile.framebuffer_fetch_enable"}
!62 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!63 = !{i32 2, i32 8, i32 0}
!64 = !{!"Metal", i32 3, i32 0, i32 0}
!65 = !{!"/private/tmp/divcase/kernel_divide_shapes.metal"}
