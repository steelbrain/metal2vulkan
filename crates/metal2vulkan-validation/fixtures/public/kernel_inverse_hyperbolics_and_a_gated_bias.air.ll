; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_inverse_hyperbolics_and_a_gated_bias.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@"_ZL8has_bias" = internal unnamed_addr addrspace(2) global i16 undef, align 2
@"_Z8has_bias.MTL_FC_INIT_0_s" = linkonce_odr hidden local_unnamed_addr addrspace(2) externally_initialized constant i16 undef, section "air.fc_initializer", align 2
@"__metal_implicit_fc_pred_0" = internal addrspace(2) global i16 0, align 2
@"llvm.global_ctors" = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @"_GLOBAL__sub_I_k.metal", i8* null }]
@"llvm.compiler.used" = appending global [1 x i16*] [i16* addrspacecast (i16 addrspace(2)* @"__metal_implicit_fc_pred_0" to i16*)], section "llvm.metadata"

define void @"kernel_inverse_hyperbolics_and_a_gated_bias"(float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %0, <3 x float> addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %1, float addrspace(1)* readonly nocapture noundef "air-buffer-no-alias" %2, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %3) local_unnamed_addr nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = load float, float addrspace(1)* %0, align 4
  %6 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_acosh.f32"(float %5) readnone nounwind willreturn
  %7 = bitcast i32 addrspace(1)* %3 to float addrspace(1)*
  store float %6, float addrspace(1)* %7, align 4
  %8 = getelementptr inbounds float, float addrspace(1)* %0, i64 1
  %9 = load float, float addrspace(1)* %8, align 4
  %10 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_acosh.f32"(float %9) readnone nounwind willreturn
  %11 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 1
  %12 = bitcast i32 addrspace(1)* %11 to float addrspace(1)*
  store float %10, float addrspace(1)* %12, align 4
  %13 = getelementptr inbounds float, float addrspace(1)* %0, i64 2
  %14 = load float, float addrspace(1)* %13, align 4
  %15 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asinh.f32"(float %14) readnone nounwind willreturn
  %16 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 2
  %17 = bitcast i32 addrspace(1)* %16 to float addrspace(1)*
  store float %15, float addrspace(1)* %17, align 4
  %18 = getelementptr inbounds float, float addrspace(1)* %0, i64 3
  %19 = load float, float addrspace(1)* %18, align 4
  %20 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asinh.f32"(float %19) readnone nounwind willreturn
  %21 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 3
  %22 = bitcast i32 addrspace(1)* %21 to float addrspace(1)*
  store float %20, float addrspace(1)* %22, align 4
  %23 = getelementptr inbounds float, float addrspace(1)* %0, i64 4
  %24 = load float, float addrspace(1)* %23, align 4
  %25 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_asinh.f32"(float %24) readnone nounwind willreturn
  %26 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 4
  %27 = bitcast i32 addrspace(1)* %26 to float addrspace(1)*
  store float %25, float addrspace(1)* %27, align 4
  %28 = getelementptr inbounds float, float addrspace(1)* %0, i64 5
  %29 = load float, float addrspace(1)* %28, align 4
  %30 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atanh.f32"(float %29) readnone nounwind willreturn
  %31 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 5
  %32 = bitcast i32 addrspace(1)* %31 to float addrspace(1)*
  store float %30, float addrspace(1)* %32, align 4
  %33 = getelementptr inbounds float, float addrspace(1)* %0, i64 6
  %34 = load float, float addrspace(1)* %33, align 4
  %35 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atanh.f32"(float %34) readnone nounwind willreturn
  %36 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 6
  %37 = bitcast i32 addrspace(1)* %36 to float addrspace(1)*
  store float %35, float addrspace(1)* %37, align 4
  %38 = getelementptr inbounds float, float addrspace(1)* %0, i64 7
  %39 = load float, float addrspace(1)* %38, align 4
  %40 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atanh.f32"(float %39) readnone nounwind willreturn
  %41 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 7
  %42 = bitcast i32 addrspace(1)* %41 to float addrspace(1)*
  store float %40, float addrspace(1)* %42, align 4
  %43 = getelementptr inbounds float, float addrspace(1)* %0, i64 8
  %44 = load float, float addrspace(1)* %43, align 4
  %45 = tail call reassoc nnan ninf nsz arcp contract afn float (float) @"air.fast_atanh.f32"(float %44) readnone nounwind willreturn
  %46 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 8
  %47 = bitcast i32 addrspace(1)* %46 to float addrspace(1)*
  store float %45, float addrspace(1)* %47, align 4
  %48 = load <3 x float>, <3 x float> addrspace(1)* %1, align 16
  %49 = tail call reassoc nnan ninf nsz arcp contract afn <3 x float> (<3 x float>) @"air.fast_tan.v3f32"(<3 x float> %48) readnone nounwind willreturn
  %50 = bitcast <3 x float> %49 to <3 x i32>
  %51 = extractelement <3 x i32> %50, i64 0
  %52 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 9
  store i32 %51, i32 addrspace(1)* %52, align 4
  %53 = extractelement <3 x i32> %50, i64 1
  %54 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 10
  store i32 %53, i32 addrspace(1)* %54, align 4
  %55 = extractelement <3 x i32> %50, i64 2
  %56 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 11
  store i32 %55, i32 addrspace(1)* %56, align 4
  %57 = getelementptr inbounds float, float addrspace(1)* %0, i64 9
  %58 = load float, float addrspace(1)* %57, align 4
  %59 = load i16, i16 addrspace(2)* @"_ZL8has_bias", align 2
  %60 = icmp eq i16 %59, 0
  br i1 %60, label %64, label %61

61:
  %62 = load float, float addrspace(1)* %2, align 4
  %63 = fadd reassoc nnan ninf nsz arcp contract afn float %62, %58
  br label %64

64:
  %65 = phi float [ %63, %61 ], [ %58, %4 ]
  %66 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 12
  %67 = bitcast i32 addrspace(1)* %66 to float addrspace(1)*
  store float %65, float addrspace(1)* %67, align 4
  ret void
}

declare i16 @"air.normalize_function_constant_predicate.i16"(i16) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_acosh.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_asinh.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare float @"air.fast_atanh.f32"(float) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare <3 x float> @"air.fast_tan.v3f32"(<3 x float>) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

define internal void @"_GLOBAL__sub_I_k.metal"() nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" section "air.static_init" {
  %1 = load i16, i16 addrspace(2)* @"_Z8has_bias.MTL_FC_INIT_0_s", align 2
  store i16 %1, i16 addrspace(2)* @"_ZL8has_bias", align 2
  %2 = tail call i16 (i16) @"air.normalize_function_constant_predicate.i16"(i16 %1) readnone nounwind willreturn
  store i16 %2, i16 addrspace(2)* @"__metal_implicit_fc_pred_0", align 2
  ret void
}

!llvm.module.flags = !{!51, !52, !53, !54, !55, !56, !57, !58, !59}
!air.kernel = !{!67}
!air.compile_options = !{!68, !69, !70}
!air.function_constants = !{!71}
!llvm.ident = !{!72}
!air.version = !{!73}
!air.language_version = !{!74}
!air.source_file_name = !{!75}
!51 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!52 = !{i32 1, !"wchar_size", i32 4}
!53 = !{i32 7, !"frame-pointer", i32 2}
!54 = !{i32 7, !"air.max_device_buffers", i32 31}
!55 = !{i32 7, !"air.max_constant_buffers", i32 31}
!56 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!57 = !{i32 7, !"air.max_textures", i32 128}
!58 = !{i32 7, !"air.max_read_write_textures", i32 8}
!59 = !{i32 7, !"air.max_samplers", i32 16}
!60 = !{}
!61 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"fin"}
!62 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float3", !"air.arg_name", !"vin"}
!63 = !{i16 addrspace(2)* @"__metal_implicit_fc_pred_0", !"short", !"has_bias"}
!64 = !{i32 2, !"air.function_constant", !63, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"bias"}
!65 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!66 = !{!61, !62, !64, !65}
!67 = !{void (float addrspace(1)*, <3 x float> addrspace(1)*, float addrspace(1)*, i32 addrspace(1)*)* @"kernel_inverse_hyperbolics_and_a_gated_bias", !60, !66}
!68 = !{!"air.compile.denorms_disable"}
!69 = !{!"air.compile.fast_math_enable"}
!70 = !{!"air.compile.framebuffer_fetch_enable"}
!71 = !{i16 addrspace(2)* @"_Z8has_bias.MTL_FC_INIT_0_s", !"short", !"has_bias", i32 0}
!72 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!73 = !{i32 2, i32 8, i32 0}
!74 = !{!"Metal", i32 4, i32 0, i32 0}
!75 = !{!"/private/tmp/ft/k.metal"}
