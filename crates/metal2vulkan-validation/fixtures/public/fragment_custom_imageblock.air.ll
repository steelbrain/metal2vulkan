; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"Depth" = type { half }

define { <4 x half>, %"Depth" } @"fragment_custom_imageblock"(%"Depth" %"input") {

"entry":
  %0 = extractvalue %"Depth" %"input", 0
  %1 = fadd half %0, 0xH3C00
  %2 = insertelement <4 x half> zeroinitializer, half %0, i32 0
  %3 = insertvalue %"Depth" poison, half %1, 0
  %4 = insertvalue { <4 x half>, %"Depth" } poison, <4 x half> %2, 0
  %5 = insertvalue { <4 x half>, %"Depth" } %4, %"Depth" %3, 1
  ret { <4 x half>, %"Depth" } %5
}

!air.fragment = !{!26}
!19 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!20 = !{i32 0, i32 2, i32 0, !"half", !"user(depth)"}
!21 = !{i32 0, i32 2, i32 0, !"half", !"user(warped_type)", !"air.raster_order_group", i32 0, i32 2, i32 2, i32 0, !"half", !"user(depth)", !"air.raster_order_group", i32 0, i32 4, i32 2, i32 0, !"half", !"user(blending_weight)", !"air.raster_order_group", i32 0, i32 6, i32 2, i32 0, !"half", !"user(depth_buffer)", !"air.raster_order_group", i32 0}
!22 = !{!"air.imageblock_data", !"air.imageblock_data_size", i32 8, !"air.struct_type_info", !20, !"air.imageblock_master", !21, !"air.arg_name", !""}
!23 = !{!19, !22}
!24 = !{i32 0, !"air.imageblock_data", !"air.imageblock_data_size", i32 8, !"air.struct_type_info", !20, !"air.imageblock_master", !21, !"air.arg_name", !""}
!25 = !{!24}
!26 = !{{ <4 x half>, %"Depth" } (%"Depth")* @"fragment_custom_imageblock", !23, !25}
!air.version = !{!27}
!27 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!28}
!28 = !{!"Metal", i32 4, i32 0, i32 0}
