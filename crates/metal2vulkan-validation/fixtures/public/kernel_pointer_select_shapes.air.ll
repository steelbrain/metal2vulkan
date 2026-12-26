; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_pointer_select_shapes.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"ptrsel"(float addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture "air-buffer-no-alias" %1, i8 addrspace(1)* readonly nocapture "air-buffer-no-alias" %2, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %3, i32 %4) local_unnamed_addr convergent nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = and i32 %4, 1
  %7 = icmp ne i32 %6, 0
  %8 = select i1 %7, float addrspace(1)* %0, float addrspace(1)* %1
  %9 = tail call reassoc nnan ninf nsz arcp contract afn fastcc float (float addrspace(1)*, i32) @"_ZL7read_atPU9MTLdeviceKfj"(float addrspace(1)* %8, i32 %4) nobuiltin "no-builtins"
  %10 = zext i32 %4 to i64
  %11 = getelementptr inbounds float, float addrspace(1)* %3, i64 %10
  store float %9, float addrspace(1)* %11, align 4
  %12 = add i32 %4, 3
  %13 = and i32 %12, 7
  %14 = zext i32 %13 to i64
  %15 = getelementptr inbounds float, float addrspace(1)* %8, i64 %14
  %16 = load float, float addrspace(1)* %15, align 4
  %17 = add i32 %4, 8
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds float, float addrspace(1)* %3, i64 %18
  store float %16, float addrspace(1)* %19, align 4
  br i1 %7, label %20, label %24

20:
  %21 = and i32 %4, 3
  %22 = zext i32 %21 to i64
  %23 = getelementptr inbounds float, float addrspace(1)* %0, i64 %22
  br label %29

24:
  %25 = lshr i32 %4, 1
  %26 = and i32 %25, 3
  %27 = zext i32 %26 to i64
  %28 = getelementptr inbounds float, float addrspace(1)* %1, i64 %27
  br label %29

29:
  %30 = phi float addrspace(1)* [ %23, %20 ], [ %28, %24 ]
  %31 = load float, float addrspace(1)* %30, align 4
  %32 = add i32 %4, 16
  %33 = zext i32 %32 to i64
  %34 = getelementptr inbounds float, float addrspace(1)* %3, i64 %33
  store float %31, float addrspace(1)* %34, align 4
  %35 = getelementptr inbounds float, float addrspace(1)* %30, i64 1
  %36 = load float, float addrspace(1)* %35, align 4
  %37 = tail call reassoc nnan ninf nsz arcp contract afn fastcc float (float addrspace(1)*, i32) @"_ZL7read_atPU9MTLdeviceKfj"(float addrspace(1)* %30, i32 2) nobuiltin "no-builtins"
  %38 = fadd reassoc nnan ninf nsz arcp contract afn float %37, %36
  %39 = add i32 %4, 24
  %40 = zext i32 %39 to i64
  %41 = getelementptr inbounds float, float addrspace(1)* %3, i64 %40
  store float %38, float addrspace(1)* %41, align 4
  %42 = shl nuw nsw i32 %6, 4
  %43 = xor i32 %42, 16
  %44 = zext i32 %43 to i64
  %45 = getelementptr i8, i8 addrspace(1)* %2, i64 %44
  %46 = shl i32 %4, 2
  %47 = and i32 %46, 12
  %48 = tail call fastcc i32 (i8 addrspace(1)*, i32) @"_ZL9read_wordPU9MTLdeviceKhj"(i8 addrspace(1)* %45, i32 %47) nobuiltin "no-builtins"
  %49 = add i32 %4, 32
  %50 = zext i32 %49 to i64
  %51 = getelementptr inbounds float, float addrspace(1)* %3, i64 %50
  %52 = bitcast float addrspace(1)* %51 to i32 addrspace(1)*
  store i32 %48, i32 addrspace(1)* %52, align 4
  ret void
}

define internal fastcc float @"_ZL7read_atPU9MTLdeviceKfj"(float addrspace(1)* readonly nocapture %0, i32 %1) unnamed_addr argmemonly readonly noinline nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds float, float addrspace(1)* %0, i64 %3
  %5 = load float, float addrspace(1)* %4, align 4
  ret float %5
}

define internal fastcc i32 @"_ZL9read_wordPU9MTLdeviceKhj"(i8 addrspace(1)* readonly nocapture %0, i32 %1) unnamed_addr argmemonly readonly noinline nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds i8, i8 addrspace(1)* %0, i64 %3
  %5 = bitcast i8 addrspace(1)* %4 to i32 addrspace(1)*
  %6 = load i32, i32 addrspace(1)* %5, align 4
  ret i32 %6
}

!llvm.module.flags = !{!48, !49, !50, !51, !52, !53, !54, !55, !56}
!air.kernel = !{!64}
!air.compile_options = !{!65, !66, !67}
!llvm.ident = !{!68}
!air.version = !{!69}
!air.language_version = !{!70}
!air.source_file_name = !{!71}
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
!58 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!59 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!60 = !{i32 2, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"raw"}
!61 = !{i32 3, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!62 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!63 = !{!58, !59, !60, !61, !62}
!64 = !{void (float addrspace(1)*, float addrspace(1)*, i8 addrspace(1)*, float addrspace(1)*, i32)* @"ptrsel", !57, !63}
!65 = !{!"air.compile.denorms_disable"}
!66 = !{!"air.compile.fast_math_enable"}
!67 = !{!"air.compile.framebuffer_fetch_enable"}
!68 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!69 = !{i32 2, i32 8, i32 0}
!70 = !{!"Metal", i32 3, i32 0, i32 0}
!71 = !{!"/private/tmp/ptrcase/kernel_pointer_select_shapes.metal"}
