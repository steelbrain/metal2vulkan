; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_record_stride_not_a_multiple_of_four.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Rec" = type { [5 x i16], [7 x i8] }

define void @"record_stride_not_a_multiple_of_four"(%"struct.Rec" addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %1, i32 noundef %2) local_unnamed_addr argmemonly writeonly nounwind norecurse willreturn nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = zext i32 %2 to i64
  %5 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %4
  store i32 18002, i32 addrspace(1)* %5, align 4
  %6 = trunc i32 %2 to i16
  %7 = mul i16 %6, 7
  %8 = add i16 %7, 1
  %9 = getelementptr inbounds %"struct.Rec", %"struct.Rec" addrspace(1)* %0, i64 %4, i32 0, i64 3
  store i16 %8, i16 addrspace(1)* %9, align 2
  %10 = trunc i32 %2 to i8
  %11 = xor i8 %10, -91
  %12 = getelementptr inbounds %"struct.Rec", %"struct.Rec" addrspace(1)* %0, i64 %4, i32 1, i64 1
  store i8 %11, i8 addrspace(1)* %12, align 1
  ret void
}

!llvm.module.flags = !{!48, !49, !50, !51, !52, !53, !54, !55, !56}
!air.kernel = !{!63}
!air.compile_options = !{!64, !65, !66}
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
!58 = !{i32 0, i32 2, i32 5, !"short", !"a", i32 10, i32 1, i32 7, !"uchar", !"b"}
!59 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !58, !"air.arg_type_size", i32 18, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"Rec", !"air.arg_name", !"recs"}
!60 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"sizes"}
!61 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!62 = !{!59, !60, !61}
!63 = !{void (%"struct.Rec" addrspace(1)*, i32 addrspace(1)*, i32)* @"record_stride_not_a_multiple_of_four", !57, !62}
!64 = !{!"air.compile.denorms_disable"}
!65 = !{!"air.compile.fast_math_enable"}
!66 = !{!"air.compile.framebuffer_fetch_enable"}
!67 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!68 = !{i32 2, i32 8, i32 0}
!69 = !{!"Metal", i32 4, i32 0, i32 0}
!70 = !{!"kernel_record_stride_not_a_multiple_of_four.metal"}
