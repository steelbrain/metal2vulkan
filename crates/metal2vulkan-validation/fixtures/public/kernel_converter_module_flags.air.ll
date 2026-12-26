; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_converter_module_flags.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"


define void @"converter_flags_store"(i32 addrspace(1)* %"out") {
  store i32 42, i32 addrspace(1)* %"out", align 4
  ret void
}

!llvm.module.flags = !{!19, !20, !21, !22}
!air.kernel = !{!26}
!19 = !{i32 7, !"agx.allow_mismatched_component_counts", i32 1}
!20 = !{i32 1, !"irc.version_major", i32 3}
!21 = !{i32 1, !"irc.version_minor", i32 0}
!22 = !{i32 1, !"irc.version_patch", i32 0}
!23 = !{}
!24 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"out"}
!25 = !{!24}
!26 = !{void (i32 addrspace(1)*)* @"converter_flags_store", !23, !25}
!air.version = !{!27}
!27 = !{i32 2, i32 6, i32 0}
!air.language_version = !{!28}
!28 = !{!"Metal", i32 3, i32 1, i32 0}
