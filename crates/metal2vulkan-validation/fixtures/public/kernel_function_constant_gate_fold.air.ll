; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_function_constant_gate_fold.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZL4mode" = internal unnamed_addr addrspace(2) global i32 undef, align 4
@"_Z4mode.MTL_FC_INIT_0_i" = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
@"llvm.global_ctors" = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @"_GLOBAL__sub_I_kernel_function_constant_gate_fold.metal", i8* null }]

define void @"fcfold"(float addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 %2) local_unnamed_addr nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = zext i32 %2 to i64
  %5 = getelementptr inbounds float, float addrspace(1)* %0, i64 %4
  %6 = load float, float addrspace(1)* %5, align 4
  %7 = fadd reassoc nnan ninf nsz arcp contract afn float %6, 0x3FF0000000000000
  %8 = getelementptr inbounds float, float addrspace(1)* %1, i64 %4
  store float %7, float addrspace(1)* %8, align 4
  %9 = load i32, i32 addrspace(2)* @"_ZL4mode", align 4
  %10 = icmp eq i32 %9, 0
  br i1 %10, label %11, label %13

11:
  %12 = fmul reassoc nnan ninf nsz arcp contract afn float %6, 0x408F400000000000
  br label %18

13:
  %14 = add i32 %2, 8
  %15 = zext i32 %14 to i64
  %16 = getelementptr inbounds float, float addrspace(1)* %1, i64 %15
  %17 = fmul reassoc nnan ninf nsz arcp contract afn float %6, 0x408F400000000000
  store float %17, float addrspace(1)* %16, align 4
  br label %18

18:
  %19 = phi float [ %12, %11 ], [ %17, %13 ]
  %20 = icmp sgt i32 %9, 0
  %21 = fadd reassoc nnan ninf nsz arcp contract afn float %6, 0xBFF0000000000000
  %22 = select reassoc nnan ninf nsz arcp contract afn i1 %20, float %19, float %21
  %23 = add i32 %2, 16
  %24 = zext i32 %23 to i64
  %25 = getelementptr inbounds float, float addrspace(1)* %1, i64 %24
  store float %22, float addrspace(1)* %25, align 4
  switch i32 %9, label %30 [ i32 1, label %31 i32 2, label %26 i32 3, label %28 ]

26:
  %27 = fmul reassoc nnan ninf nsz arcp contract afn float %6, 0x409F400000000000
  br label %31

28:
  %29 = fmul reassoc nnan ninf nsz arcp contract afn float %6, 0x40A7700000000000
  br label %31

30:
  br label %31

31:
  %32 = phi float [ %27, %26 ], [ %29, %28 ], [ %19, %18 ], [ %6, %30 ]
  %33 = add i32 %2, 24
  %34 = zext i32 %33 to i64
  %35 = getelementptr inbounds float, float addrspace(1)* %1, i64 %34
  store float %32, float addrspace(1)* %35, align 4
  ret void
}

define internal void @"_GLOBAL__sub_I_kernel_function_constant_gate_fold.metal"() writeonly nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" section "air.static_init" {
  %1 = load i32, i32 addrspace(2)* @"_Z4mode.MTL_FC_INIT_0_i", align 4
  store i32 %1, i32 addrspace(2)* @"_ZL4mode", align 4
  ret void
}

!llvm.module.flags = !{!48, !49, !50, !51, !52, !53, !54, !55, !56}
!air.kernel = !{!62}
!air.compile_options = !{!63, !64, !65}
!air.function_constants = !{!66}
!llvm.ident = !{!67}
!air.version = !{!68}
!air.language_version = !{!69}
!air.source_file_name = !{!70}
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
!58 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!59 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!60 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!61 = !{!58, !59, !60}
!62 = !{void (float addrspace(1)*, float addrspace(1)*, i32)* @"fcfold", !57, !61}
!63 = !{!"air.compile.denorms_disable"}
!64 = !{!"air.compile.fast_math_enable"}
!65 = !{!"air.compile.framebuffer_fetch_enable"}
!66 = !{i32 addrspace(2)* @"_Z4mode.MTL_FC_INIT_0_i", !"int", !"mode", i32 0}
!67 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!68 = !{i32 2, i32 8, i32 0}
!69 = !{!"Metal", i32 3, i32 0, i32 0}
!70 = !{!"/private/tmp/fc2/kernel_function_constant_gate_fold.metal"}
