; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_implicit_imageblock_half2"(i8 addrspace(4)* %"block", <2 x i16> %"position") {

"entry":
  %0 = call <2 x half> (i32, <2 x i16>, i32, i16) @"air.load.implicit_imageblock.v2f16"(i32 0, <2 x i16> %"position", i32 0, i16 0)
  call void (<2 x half>, i32, <2 x i16>, i32, i16) @"air.store.implicit_imageblock.v2f16"(<2 x half> %0, i32 0, <2 x i16> %"position", i32 0, i16 0)
  ret void
}

declare <2 x half> @"air.load.implicit_imageblock.v2f16"(i32, <2 x i16>, i32, i16)

declare void @"air.store.implicit_imageblock.v2f16"(<2 x half>, i32, <2 x i16>, i32, i16)

!air.kernel = !{!20}
!15 = !{}
!16 = !{i32 0, i32 4, i32 0, !"half2", !"value", !"air.render_target", i32 0}
!17 = !{i32 0, !"air.imageblock", !"implicit", !"air.struct_type_info", !16, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"imageblock<ImplicitColor, layout_implicit>"}
!18 = !{i32 1, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2"}
!19 = !{!17, !18}
!20 = !{void (i8 addrspace(4)*, <2 x i16>)* @"kernel_implicit_imageblock_half2", !15, !19}
!air.version = !{!21}
!21 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!22}
!22 = !{!"Metal", i32 4, i32 0, i32 0}
