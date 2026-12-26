; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_atomic_xor_and_subtract.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_atomic" = type { i32 }
%"struct.metal::_atomic.0" = type { i32 }
%"struct.metal::_atomic.1" = type { float }
@"_ZZ30kernel_atomic_xor_and_subtractPU9MTLdeviceN5metal7_atomicIjvEEPU9MTLdeviceNS0_IivEEPU9MTLdeviceNS0_IfvEEjE10tile_total" = internal addrspace(3) global %"struct.metal::_atomic" zeroinitializer, align 4

define void @"kernel_atomic_xor_and_subtract"(%"struct.metal::_atomic" addrspace(1)* nocapture noundef "air-buffer-no-alias" %0, %"struct.metal::_atomic.0" addrspace(1)* nocapture noundef "air-buffer-no-alias" %1, %"struct.metal::_atomic.1" addrspace(1)* nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr convergent nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = icmp eq i32 %3, 0
  br i1 %5, label %6, label %7

6:
  tail call void (%"struct.metal::_atomic" addrspace(3)*, i32, i32, i32, i1) @"air.atomic.local.store.i32"(%"struct.metal::_atomic" addrspace(3)* nocapture @"_ZZ30kernel_atomic_xor_and_subtractPU9MTLdeviceN5metal7_atomicIjvEEPU9MTLdeviceNS0_IivEEPU9MTLdeviceNS0_IfvEEjE10tile_total", i32 0, i32 0, i32 1, i1 true) nounwind willreturn
  br label %7

7:
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  %8 = mul i32 %3, -1640531535
  %9 = getelementptr inbounds %"struct.metal::_atomic", %"struct.metal::_atomic" addrspace(1)* %0, i64 0, i32 0
  %10 = tail call i32 (i32 addrspace(1)*, i32, i32, i32, i1) @"air.atomic.global.xor.u.i32"(i32 addrspace(1)* nocapture %9, i32 %8, i32 0, i32 2, i1 true) nounwind willreturn
  %11 = add nsw i32 %3, 1
  %12 = getelementptr inbounds %"struct.metal::_atomic.0", %"struct.metal::_atomic.0" addrspace(1)* %1, i64 0, i32 0
  %13 = tail call i32 (i32 addrspace(1)*, i32, i32, i32, i1) @"air.atomic.global.sub.s.i32"(i32 addrspace(1)* nocapture %12, i32 %11, i32 0, i32 2, i1 true) nounwind willreturn
  %14 = tail call reassoc nnan ninf nsz arcp contract afn float (i32) @"air.convert.f.f32.u.i32"(i32 %11) readnone nounwind willreturn
  %15 = getelementptr inbounds %"struct.metal::_atomic.1", %"struct.metal::_atomic.1" addrspace(1)* %2, i64 0, i32 0
  %16 = tail call reassoc nnan ninf nsz arcp contract afn float (float addrspace(1)*, float, i32, i32, i1) @"air.atomic.global.sub.f32"(float addrspace(1)* nocapture %15, float %14, i32 0, i32 2, i1 true) nounwind willreturn
  %17 = tail call i32 (%"struct.metal::_atomic" addrspace(3)*, i32, i32, i32, i1) @"air.atomic.local.sub.u.i32"(%"struct.metal::_atomic" addrspace(3)* nocapture @"_ZZ30kernel_atomic_xor_and_subtractPU9MTLdeviceN5metal7_atomicIjvEEPU9MTLdeviceNS0_IivEEPU9MTLdeviceNS0_IfvEEjE10tile_total", i32 %11, i32 0, i32 1, i1 true) nounwind willreturn
  tail call void (i32, i32) @"air.wg.barrier"(i32 2, i32 1) convergent nounwind willreturn
  br i1 %5, label %18, label %21

18:
  %19 = getelementptr inbounds %"struct.metal::_atomic", %"struct.metal::_atomic" addrspace(1)* %0, i64 1, i32 0
  %20 = tail call i32 (%"struct.metal::_atomic" addrspace(3)*, i32, i32, i1) @"air.atomic.local.load.i32"(%"struct.metal::_atomic" addrspace(3)* nocapture @"_ZZ30kernel_atomic_xor_and_subtractPU9MTLdeviceN5metal7_atomicIjvEEPU9MTLdeviceNS0_IivEEPU9MTLdeviceNS0_IfvEEjE10tile_total", i32 0, i32 1, i1 true) nounwind willreturn
  tail call void (i32 addrspace(1)*, i32, i32, i32, i1) @"air.atomic.global.store.i32"(i32 addrspace(1)* nocapture %19, i32 %20, i32 0, i32 2, i1 true) nounwind willreturn
  br label %21

21:
  ret void
}

declare float @"air.convert.f.f32.u.i32"(i32) local_unnamed_addr readnone nounwind willreturn nofree nosync mustprogress

declare void @"air.wg.barrier"(i32, i32) local_unnamed_addr convergent nounwind willreturn mustprogress

declare void @"air.atomic.local.store.i32"(%"struct.metal::_atomic" addrspace(3)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare i32 @"air.atomic.global.xor.u.i32"(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare i32 @"air.atomic.global.sub.s.i32"(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare float @"air.atomic.global.sub.f32"(float addrspace(1)* nocapture, float, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare i32 @"air.atomic.local.sub.u.i32"(%"struct.metal::_atomic" addrspace(3)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare i32 @"air.atomic.local.load.i32"(%"struct.metal::_atomic" addrspace(3)* nocapture, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

declare void @"air.atomic.global.store.i32"(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr nounwind willreturn mustprogress

!llvm.module.flags = !{!46, !47, !48, !49, !50, !51, !52, !53, !54}
!air.kernel = !{!64}
!air.compile_options = !{!65, !66, !67}
!llvm.ident = !{!68}
!air.version = !{!69}
!air.language_version = !{!70}
!air.source_file_name = !{!71}
!46 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!47 = !{i32 1, !"wchar_size", i32 4}
!48 = !{i32 7, !"frame-pointer", i32 2}
!49 = !{i32 7, !"air.max_device_buffers", i32 31}
!50 = !{i32 7, !"air.max_constant_buffers", i32 31}
!51 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!52 = !{i32 7, !"air.max_textures", i32 128}
!53 = !{i32 7, !"air.max_read_write_textures", i32 8}
!54 = !{i32 7, !"air.max_samplers", i32 16}
!55 = !{}
!56 = !{i32 0, i32 4, i32 0, !"uint", !"__s"}
!57 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !56, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"metal::_atomic", !"air.arg_name", !"unsigned_words"}
!58 = !{i32 0, i32 4, i32 0, !"int", !"__s"}
!59 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !58, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"metal::_atomic", !"air.arg_name", !"signed_total"}
!60 = !{i32 0, i32 4, i32 0, !"float", !"__s"}
!61 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !60, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"metal::_atomic", !"air.arg_name", !"float_total"}
!62 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!63 = !{!57, !59, !61, !62}
!64 = !{void (%"struct.metal::_atomic" addrspace(1)*, %"struct.metal::_atomic.0" addrspace(1)*, %"struct.metal::_atomic.1" addrspace(1)*, i32)* @"kernel_atomic_xor_and_subtract", !55, !63}
!65 = !{!"air.compile.denorms_disable"}
!66 = !{!"air.compile.fast_math_enable"}
!67 = !{!"air.compile.framebuffer_fetch_enable"}
!68 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!69 = !{i32 2, i32 8, i32 0}
!70 = !{!"Metal", i32 4, i32 0, i32 0}
!71 = !{!"kernel_atomic_xor_and_subtract.metal"}
