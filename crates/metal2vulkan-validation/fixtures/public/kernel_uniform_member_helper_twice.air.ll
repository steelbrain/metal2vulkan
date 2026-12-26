; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_uniform_member_helper_twice.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Coef" = type { float, float, float, float }
%"struct.Params" = type { %"struct.Coef", %"struct.Coef", float }

define void @"uniform_member_helper_twice"(%"struct.Params" addrspace(2)* align 4 dereferenceable(36) readonly nocapture noundef "air-buffer-no-alias" %0, float addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr convergent argmemonly writeonly nounwind willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = getelementptr inbounds %"struct.Params", %"struct.Params" addrspace(2)* %0, i64 0, i32 0
  %5 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %2) readnone nounwind willreturn
  %6 = tail call reassoc nnan ninf nsz arcp contract afn fastcc float (%"struct.Coef" addrspace(2)*, float) @"_ZL4polyRU11MTLconstantK4Coeff"(%"struct.Coef" addrspace(2)* align 4 dereferenceable(16) noundef %4, float noundef %5) nobuiltin "no-builtins"
  %7 = and i32 %2, 1
  %8 = icmp eq i32 %7, 0
  br i1 %8, label %13, label %9

9:
  %10 = fadd reassoc nnan ninf nsz arcp contract afn float %5, 0x3FF0000000000000
  %11 = tail call reassoc nnan ninf nsz arcp contract afn fastcc float (%"struct.Coef" addrspace(2)*, float) @"_ZL4polyRU11MTLconstantK4Coeff"(%"struct.Coef" addrspace(2)* align 4 dereferenceable(16) noundef %4, float noundef %10) nobuiltin "no-builtins"
  %12 = fadd reassoc nnan ninf nsz arcp contract afn float %11, %6
  br label %13

13:
  %14 = phi float [ %12, %9 ], [ %6, %3 ]
  %15 = getelementptr inbounds %"struct.Params", %"struct.Params" addrspace(2)* %0, i64 0, i32 2
  %16 = load float, float addrspace(2)* %15, align 4
  %17 = fmul reassoc nnan ninf nsz arcp contract afn float %16, %14
  %18 = zext i32 %2 to i64
  %19 = getelementptr inbounds float, float addrspace(1)* %1, i64 %18
  store float %17, float addrspace(1)* %19, align 4
  ret void
}

define internal fastcc float @"_ZL4polyRU11MTLconstantK4Coeff"(%"struct.Coef" addrspace(2)* align 4 dereferenceable(16) readonly nocapture noundef %0, float noundef %1) unnamed_addr readnone noinline nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %3 = fcmp reassoc nnan ninf nsz arcp contract afn olt float %1, 0x0000000000000000
  br i1 %3, label %4, label %7

4:
  %5 = getelementptr inbounds %"struct.Coef", %"struct.Coef" addrspace(2)* %0, i64 0, i32 0
  %6 = load float, float addrspace(2)* %5, align 4
  br label %22

7:
  %8 = getelementptr inbounds %"struct.Coef", %"struct.Coef" addrspace(2)* %0, i64 0, i32 3
  %9 = load float, float addrspace(2)* %8, align 4
  %10 = fmul reassoc nnan ninf nsz arcp contract afn float %9, %1
  %11 = getelementptr inbounds %"struct.Coef", %"struct.Coef" addrspace(2)* %0, i64 0, i32 2
  %12 = load float, float addrspace(2)* %11, align 4
  %13 = fadd reassoc nnan ninf nsz arcp contract afn float %10, %12
  %14 = fmul reassoc nnan ninf nsz arcp contract afn float %13, %1
  %15 = getelementptr inbounds %"struct.Coef", %"struct.Coef" addrspace(2)* %0, i64 0, i32 1
  %16 = load float, float addrspace(2)* %15, align 4
  %17 = fadd reassoc nnan ninf nsz arcp contract afn float %14, %16
  %18 = fmul reassoc nnan ninf nsz arcp contract afn float %17, %1
  %19 = getelementptr inbounds %"struct.Coef", %"struct.Coef" addrspace(2)* %0, i64 0, i32 0
  %20 = load float, float addrspace(2)* %19, align 4
  %21 = fadd reassoc nnan ninf nsz arcp contract afn float %18, %20
  br label %22

22:
  %23 = phi float [ %6, %4 ], [ %21, %7 ]
  ret float %23
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

!llvm.module.flags = !{!62, !63, !64, !65, !66, !67, !68, !69, !70}
!air.kernel = !{!78}
!air.compile_options = !{!79, !80, !81}
!llvm.ident = !{!82}
!air.version = !{!83}
!air.language_version = !{!84}
!air.source_file_name = !{!85}
!62 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!63 = !{i32 1, !"wchar_size", i32 4}
!64 = !{i32 7, !"frame-pointer", i32 2}
!65 = !{i32 7, !"air.max_device_buffers", i32 31}
!66 = !{i32 7, !"air.max_constant_buffers", i32 31}
!67 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!68 = !{i32 7, !"air.max_textures", i32 128}
!69 = !{i32 7, !"air.max_read_write_textures", i32 8}
!70 = !{i32 7, !"air.max_samplers", i32 16}
!71 = !{}
!72 = !{i32 0, i32 4, i32 0, !"float", !"c0", i32 4, i32 4, i32 0, !"float", !"c1", i32 8, i32 4, i32 0, !"float", !"c2", i32 12, i32 4, i32 0, !"float", !"c3"}
!73 = !{!"air.struct_type_info", !72, i32 0, i32 16, i32 0, !"Coef", !"a", !"air.struct_type_info", !72, i32 16, i32 16, i32 0, !"Coef", !"b", i32 32, i32 4, i32 0, !"float", !"scale"}
!74 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 36, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !73, !"air.arg_type_size", i32 36, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Params", !"air.arg_name", !"p"}
!75 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!76 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!77 = !{!74, !75, !76}
!78 = !{void (%"struct.Params" addrspace(2)*, float addrspace(1)*, i32)* @"uniform_member_helper_twice", !71, !77}
!79 = !{!"air.compile.denorms_disable"}
!80 = !{!"air.compile.fast_math_enable"}
!81 = !{!"air.compile.framebuffer_fetch_enable"}
!82 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!83 = !{i32 2, i32 8, i32 0}
!84 = !{!"Metal", i32 4, i32 0, i32 0}
!85 = !{!"kernel_uniform_member_helper_twice.metal"}
