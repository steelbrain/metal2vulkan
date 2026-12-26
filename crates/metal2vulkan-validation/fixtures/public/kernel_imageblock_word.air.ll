; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_imageblock_word.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

define void @"imageblock_word"(%"struct.metal::_imageblock_base" %"block", i32 addrspace(1)* %"output", <2 x i16> %"thread_position") {
  %1 = call i32 addrspace(4)* (<2 x i16>, i32, i16) @"air.imageblock_data"(<2 x i16> %"thread_position", i32 0, i16 0)
  store i32 42, i32 addrspace(4)* %1, align 4
  %2 = load i32, i32 addrspace(4)* %1, align 4
  store i32 %2, i32 addrspace(1)* %"output", align 4
  ret void
}

declare i32 addrspace(4)* @"air.imageblock_data"(<2 x i16>, i32, i16)

!air.kernel = !{!31}
!25 = !{}
!26 = !{i32 0, i32 4, i32 0, !"uint", !"value"}
!27 = !{i32 0, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 4, !"air.struct_type_info", !26, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"imageblock<ImageblockWord, layout_explicit>", !"air.arg_name", !"block"}
!28 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"output"}
!29 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"thread_position"}
!30 = !{!27, !28, !29}
!31 = !{void (%"struct.metal::_imageblock_base", i32 addrspace(1)*, <2 x i16>)* @"imageblock_word", !25, !30}
!air.version = !{!32}
!32 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!33}
!33 = !{!"Metal", i32 4, i32 0, i32 0}
