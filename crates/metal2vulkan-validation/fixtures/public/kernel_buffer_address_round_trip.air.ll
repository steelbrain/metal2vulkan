; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_buffer_address_round_trip.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Params" = type { i32 }
%"struct.Row" = type { i16, i16, i16 }

define void @"buffer_address_round_trip"(i8 addrspace(2)* noundef "air-buffer-no-alias" %0, %"struct.Params" addrspace(2)* align 4 dereferenceable(4) readonly nocapture noundef "air-buffer-no-alias" %1, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr argmemonly writeonly nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = ptrtoint i8 addrspace(2)* %0 to i64
  %6 = getelementptr inbounds %"struct.Params", %"struct.Params" addrspace(2)* %1, i64 0, i32 0
  %7 = load i32, i32 addrspace(2)* %6, align 4
  %8 = zext i32 %7 to i64
  %9 = add i64 %8, %5
  %10 = inttoptr i64 %9 to %"struct.Row" addrspace(2)*
  %11 = zext i32 %3 to i64
  %12 = getelementptr inbounds %"struct.Row", %"struct.Row" addrspace(2)* %10, i64 %11, i32 0
  %13 = load i16, i16 addrspace(2)* %12, align 2
  %14 = getelementptr inbounds %"struct.Row", %"struct.Row" addrspace(2)* %10, i64 %11, i32 1
  %15 = load i16, i16 addrspace(2)* %14, align 2
  %16 = getelementptr inbounds %"struct.Row", %"struct.Row" addrspace(2)* %10, i64 %11, i32 2
  %17 = load i16, i16 addrspace(2)* %16, align 2
  %18 = zext i16 %13 to i32
  %19 = zext i16 %15 to i32
  %20 = shl nuw nsw i32 %19, 8
  %21 = or i32 %20, %18
  %22 = zext i16 %17 to i32
  %23 = shl nuw i32 %22, 16
  %24 = or i32 %21, %23
  %25 = getelementptr inbounds i32, i32 addrspace(1)* %2, i64 %11
  store i32 %24, i32 addrspace(1)* %25, align 4
  ret void
}

!llvm.module.flags = !{!52, !53, !54, !55, !56, !57, !58, !59, !60}
!air.kernel = !{!69}
!air.compile_options = !{!70, !71, !72}
!llvm.ident = !{!73}
!air.version = !{!74}
!air.language_version = !{!75}
!air.source_file_name = !{!76}
!52 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!53 = !{i32 1, !"wchar_size", i32 4}
!54 = !{i32 7, !"frame-pointer", i32 2}
!55 = !{i32 7, !"air.max_device_buffers", i32 31}
!56 = !{i32 7, !"air.max_constant_buffers", i32 31}
!57 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!58 = !{i32 7, !"air.max_textures", i32 128}
!59 = !{i32 7, !"air.max_read_write_textures", i32 8}
!60 = !{i32 7, !"air.max_samplers", i32 16}
!61 = !{}
!62 = !{i32 0, i32 2, i32 0, !"ushort", !"a", i32 2, i32 2, i32 0, !"ushort", !"b", i32 4, i32 2, i32 0, !"ushort", !"c"}
!63 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !62, !"air.arg_type_size", i32 6, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"Row", !"air.arg_name", !"base"}
!64 = !{i32 0, i32 4, i32 0, !"uint", !"byte_offset"}
!65 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !64, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Params", !"air.arg_name", !"p"}
!66 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!67 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!68 = !{!63, !65, !66, !67}
!69 = !{void (i8 addrspace(2)*, %"struct.Params" addrspace(2)*, i32 addrspace(1)*, i32)* @"buffer_address_round_trip", !61, !68}
!70 = !{!"air.compile.denorms_disable"}
!71 = !{!"air.compile.fast_math_enable"}
!72 = !{!"air.compile.framebuffer_fetch_enable"}
!73 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!74 = !{i32 2, i32 8, i32 0}
!75 = !{!"Metal", i32 4, i32 0, i32 0}
!76 = !{!"kernel_buffer_address_round_trip.metal"}
