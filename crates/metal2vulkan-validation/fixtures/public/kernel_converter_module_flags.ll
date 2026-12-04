; Owned synthetic fixture: a compute function whose module carries the module flags
; agx.allow_mismatched_component_counts and irc.version_*, in the form seen in modules Apple's
; Metal shader converter wrote (irc.version 3.0.0). Written by hand; not derived from a
; third-party metallib.
source_filename = "kernel_converter_module_flags.ll"
target triple = "air64-apple-macosx14.0.0"

define void @converter_flags_store(ptr addrspace(1) %out) {
  store i32 42, ptr addrspace(1) %out, align 4
  ret void
}

!llvm.module.flags = !{!10, !11, !12, !13}
!10 = !{i32 7, !"agx.allow_mismatched_component_counts", i32 1}
!11 = !{i32 1, !"irc.version_major", i32 3}
!12 = !{i32 1, !"irc.version_minor", i32 0}
!13 = !{i32 1, !"irc.version_patch", i32 0}

!air.kernel = !{!0}
!0 = !{ptr @converter_flags_store, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"out"}
