; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_absent_texture_reads_zero.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_Z14provide_absent.MTL_FC_INIT_0_b" = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@"__metal_implicit_fc_pred_0" = internal addrspace(2) global i8 0, align 1
@"_ZL33__metal_implicit_attr_int_expr_0" = internal addrspace(2) global i32 0, align 4
@"_ZL33__metal_implicit_attr_int_expr_1" = internal addrspace(2) global i32 0, align 4
@"llvm.global_ctors" = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @"_GLOBAL__sub_I_kernel_absent_texture_reads_zero", i8* null }]
@"llvm.compiler.used" = appending global [1 x i8*] [i8* addrspacecast (i8 addrspace(2)* @"__metal_implicit_fc_pred_0" to i8*)], section "llvm.metadata"

define void @"absent_texture_reads_zero"(i8 addrspace(1)* %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2, i8 addrspace(1)* %3, <2 x i32> %4) local_unnamed_addr nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %6 = extractelement <2 x i32> %4, i64 0
  %7 = icmp eq i32 %6, 0
  %8 = extractelement <2 x i32> %4, i64 1
  %9 = icmp eq i32 %8, 0
  %10 = select i1 %7, i1 %9, i1 false
  br i1 %10, label %11, label %15

11:
  %12 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %13 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %2, i8 addrspace(2)* %12, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1) argmemonly readonly nounwind willreturn
  %14 = extractvalue { <4 x float>, i8 } %13, 0
  tail call void (i8 addrspace(1)*, <2 x i32>, <4 x float>, i32, i32) @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture %3, <2 x i32> %4, <4 x float> %14, i32 0, i32 2) argmemonly nounwind willreturn
  br label %15

15:
  %16 = icmp eq i32 %6, 1
  %17 = select i1 %16, i1 %9, i1 false
  br i1 %17, label %18, label %22

18:
  %19 = tail call i8 addrspace(2)* () @"air.get_read_sampler"() inaccessiblememonly readonly nounwind willreturn
  %20 = tail call { <4 x float>, i8 } (i8 addrspace(1)*, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture %0, i8 addrspace(2)* %19, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1) argmemonly readonly nounwind willreturn
  %21 = extractvalue { <4 x float>, i8 } %20, 0
  tail call void (i8 addrspace(1)*, <2 x i32>, <4 x float>, i32, i32) @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture %3, <2 x i32> %4, <4 x float> %21, i32 0, i32 2) argmemonly nounwind willreturn
  br label %22

22:
  %23 = icmp eq i32 %8, 1
  br i1 %23, label %24, label %25

24:
  tail call void (i8 addrspace(1)*, <2 x i32>, <4 x float>, i32, i32) @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture %3, <2 x i32> %4, <4 x float> <float 0x4045000000000000, float 0x4045000000000000, float 0x4045000000000000, float 0x4045000000000000>, i32 0, i32 2) argmemonly nounwind willreturn
  br label %25

25:
  tail call void (i8 addrspace(1)*, <2 x i32>, <4 x float>, i32, i32) @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture %1, <2 x i32> %4, <4 x float> <float 0xBFF0000000000000, float 0xBFF0000000000000, float 0xBFF0000000000000, float 0xBFF0000000000000>, i32 0, i32 2) argmemonly nounwind willreturn
  ret void
}

declare i8 @"air.normalize_function_constant_predicate.i8"(i8) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare i8 addrspace(2)* @"air.get_read_sampler"() local_unnamed_addr inaccessiblememonly readonly nounwind willreturn nofree mustprogress

declare { <4 x float>, i8 } @"air.read_texture_2d.v4f32"(i8 addrspace(1)* readonly nocapture, i8 addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare void @"air.write_texture_2d.v4f32"(i8 addrspace(1)* nocapture, <2 x i32>, <4 x float>, i32, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

define internal void @"_GLOBAL__sub_I_kernel_absent_texture_reads_zero"() nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" section "air.static_init" {
  %1 = load i8, i8 addrspace(2)* @"_Z14provide_absent.MTL_FC_INIT_0_b", align 1, !range !75
  %2 = tail call i8 (i8) @"air.normalize_function_constant_predicate.i8"(i8 %1) readnone nounwind willreturn
  store i8 %2, i8 addrspace(2)* @"__metal_implicit_fc_pred_0", align 1
  store i32 0, i32 addrspace(2)* @"_ZL33__metal_implicit_attr_int_expr_0", align 4
  store i32 0, i32 addrspace(2)* @"_ZL33__metal_implicit_attr_int_expr_1", align 4
  ret void
}

!llvm.module.flags = !{!49, !50, !51, !52, !53, !54, !55, !56, !57}
!air.kernel = !{!66}
!air.compile_options = !{!67, !68, !69}
!air.function_constants = !{!70}
!llvm.ident = !{!71}
!air.version = !{!72}
!air.language_version = !{!73}
!air.source_file_name = !{!74}
!49 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!50 = !{i32 1, !"wchar_size", i32 4}
!51 = !{i32 7, !"frame-pointer", i32 2}
!52 = !{i32 7, !"air.max_device_buffers", i32 31}
!53 = !{i32 7, !"air.max_constant_buffers", i32 31}
!54 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!55 = !{i32 7, !"air.max_textures", i32 128}
!56 = !{i32 7, !"air.max_read_write_textures", i32 8}
!57 = !{i32 7, !"air.max_samplers", i32 16}
!58 = !{}
!59 = !{i8 addrspace(2)* @"__metal_implicit_fc_pred_0", !"bool", !"provide_absent"}
!60 = !{i32 0, !"air.function_constant", !59, !"air.texture", !"air.location_index", i32 addrspace(2)* @"_ZL33__metal_implicit_attr_int_expr_0", i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"absent_source"}
!61 = !{i32 1, !"air.function_constant", !59, !"air.texture", !"air.location_index", i32 addrspace(2)* @"_ZL33__metal_implicit_attr_int_expr_1", i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"absent_sink"}
!62 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"present"}
!63 = !{i32 3, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"dest"}
!64 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!65 = !{!60, !61, !62, !63, !64}
!66 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, <2 x i32>)* @"absent_texture_reads_zero", !58, !65}
!67 = !{!"air.compile.denorms_disable"}
!68 = !{!"air.compile.fast_math_enable"}
!69 = !{!"air.compile.framebuffer_fetch_enable"}
!70 = !{i8 addrspace(2)* @"_Z14provide_absent.MTL_FC_INIT_0_b", !"bool", !"provide_absent", i32 0}
!71 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!72 = !{i32 2, i32 8, i32 0}
!73 = !{!"Metal", i32 3, i32 0, i32 0}
!74 = !{!"kernel_absent_texture_reads_zero.metal"}
!75 = !{i8 0, i8 2}
