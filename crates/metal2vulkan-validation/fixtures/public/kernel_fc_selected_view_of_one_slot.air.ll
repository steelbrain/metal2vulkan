; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_fc_selected_view_of_one_slot.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZL15kWeightsAreHalf" = internal unnamed_addr addrspace(2) global i8 undef, align 1
@"_Z15kWeightsAreHalf.MTL_FC_INIT_0_b" = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@"__metal_implicit_fc_pred_0" = internal addrspace(2) global i8 0, align 1
@"__metal_implicit_fc_pred_1" = internal addrspace(2) global i8 0, align 1
@"llvm.global_ctors" = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @"_GLOBAL__sub_I_k.metal", i8* null }]
@"llvm.compiler.used" = appending global [2 x i8*] [i8* addrspacecast (i8 addrspace(2)* @"__metal_implicit_fc_pred_0" to i8*), i8* addrspacecast (i8 addrspace(2)* @"__metal_implicit_fc_pred_1" to i8*)], section "llvm.metadata"

define void @"read_the_fc_selected_view_of_one_slot"(half addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = load i8, i8 addrspace(2)* @"_ZL15kWeightsAreHalf", align 1, !range !87
  %6 = icmp eq i8 %5, 0
  %7 = zext i32 %3 to i64
  br i1 %6, label %12, label %8

8:
  %9 = getelementptr inbounds half, half addrspace(1)* %0, i64 %7
  %10 = load half, half addrspace(1)* %9, align 2
  %11 = fpext half %10 to float
  br label %15

12:
  %13 = getelementptr inbounds float, float addrspace(1)* %1, i64 %7
  %14 = load float, float addrspace(1)* %13, align 4
  br label %15

15:
  %16 = phi reassoc nnan ninf nsz arcp contract afn float [ %14, %12 ], [ %11, %8 ]
  %17 = getelementptr inbounds float, float addrspace(1)* %2, i64 %7
  store float %16, float addrspace(1)* %17, align 4
  ret void
}

declare i8 @"air.normalize_function_constant_predicate.i8"(i8) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

define internal void @"_GLOBAL__sub_I_k.metal"() nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" section "air.static_init" {
  %1 = load i8, i8 addrspace(2)* @"_Z15kWeightsAreHalf.MTL_FC_INIT_0_b", align 1, !range !88
  store i8 %1, i8 addrspace(2)* @"_ZL15kWeightsAreHalf", align 1
  %2 = xor i8 %1, 1
  %3 = tail call i8 (i8) @"air.normalize_function_constant_predicate.i8"(i8 %1) readnone nounwind willreturn
  store i8 %3, i8 addrspace(2)* @"__metal_implicit_fc_pred_0", align 1
  %4 = tail call i8 (i8) @"air.normalize_function_constant_predicate.i8"(i8 %2) readnone nounwind willreturn
  store i8 %4, i8 addrspace(2)* @"__metal_implicit_fc_pred_1", align 1
  ret void
}

!llvm.module.flags = !{!56, !57, !58, !59, !60, !61, !62, !63, !64}
!air.kernel = !{!73}
!air.compile_options = !{!74, !75, !76}
!air.function_constants = !{!77}
!llvm.ident = !{!78}
!air.version = !{!79}
!air.language_version = !{!80}
!air.source_file_name = !{!81}
!56 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!57 = !{i32 1, !"wchar_size", i32 4}
!58 = !{i32 7, !"frame-pointer", i32 2}
!59 = !{i32 7, !"air.max_device_buffers", i32 31}
!60 = !{i32 7, !"air.max_constant_buffers", i32 31}
!61 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!62 = !{i32 7, !"air.max_textures", i32 128}
!63 = !{i32 7, !"air.max_read_write_textures", i32 8}
!64 = !{i32 7, !"air.max_samplers", i32 16}
!65 = !{}
!66 = !{i8 addrspace(2)* @"__metal_implicit_fc_pred_0", !"bool", !"kWeightsAreHalf"}
!67 = !{i32 0, !"air.function_constant", !66, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"wh"}
!68 = !{i8 addrspace(2)* @"__metal_implicit_fc_pred_1", !"bool", !"kWeightsAreFloat"}
!69 = !{i32 1, !"air.function_constant", !68, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"wf"}
!70 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!71 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!72 = !{!67, !69, !70, !71}
!73 = !{void (half addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32)* @"read_the_fc_selected_view_of_one_slot", !65, !72}
!74 = !{!"air.compile.denorms_disable"}
!75 = !{!"air.compile.fast_math_enable"}
!76 = !{!"air.compile.framebuffer_fetch_enable"}
!77 = !{i8 addrspace(2)* @"_Z15kWeightsAreHalf.MTL_FC_INIT_0_b", !"bool", !"kWeightsAreHalf", i32 0}
!78 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!79 = !{i32 2, i32 8, i32 0}
!80 = !{!"Metal", i32 4, i32 0, i32 0}
!81 = !{!"kernel_fc_selected_view_of_one_slot.metal"}
!87 = !{i8 0, i8 2}
!88 = !{i8 0, i8 2}
