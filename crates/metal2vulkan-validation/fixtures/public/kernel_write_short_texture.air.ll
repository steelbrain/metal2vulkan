; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_write_short_texture.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_write_short_texture"(i8 addrspace(1)* nocapture %0, <2 x i32> noundef %1) local_unnamed_addr argmemonly nounwind willreturn mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  tail call void (i8 addrspace(1)*, <2 x i32>, <4 x i16>, i32, i32) @"air.write_texture_2d.s.v4i16"(i8 addrspace(1)* nocapture %0, <2 x i32> %1, <4 x i16> <i16 -32768, i16 -129, i16 128, i16 32767>, i32 0, i32 2) argmemonly nounwind willreturn
  ret void
}

declare void @"air.write_texture_2d.s.v4i16"(i8 addrspace(1)* nocapture, <2 x i32>, <4 x i16>, i32, i32) local_unnamed_addr argmemonly nounwind willreturn mustprogress

!llvm.module.flags = !{!36, !37, !38, !39, !40, !41, !42, !43, !44}
!air.kernel = !{!49}
!air.compile_options = !{!50, !51, !52}
!llvm.ident = !{!53}
!air.version = !{!54}
!air.language_version = !{!55}
!air.source_file_name = !{!56}
!36 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!37 = !{i32 1, !"wchar_size", i32 4}
!38 = !{i32 7, !"frame-pointer", i32 2}
!39 = !{i32 7, !"air.max_device_buffers", i32 31}
!40 = !{i32 7, !"air.max_constant_buffers", i32 31}
!41 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!42 = !{i32 7, !"air.max_textures", i32 128}
!43 = !{i32 7, !"air.max_read_write_textures", i32 8}
!44 = !{i32 7, !"air.max_samplers", i32 16}
!45 = !{}
!46 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<short, write>", !"air.arg_name", !"out"}
!47 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!48 = !{!46, !47}
!49 = !{void (i8 addrspace(1)*, <2 x i32>)* @"kernel_write_short_texture", !45, !48}
!50 = !{!"air.compile.denorms_disable"}
!51 = !{!"air.compile.fast_math_enable"}
!52 = !{!"air.compile.framebuffer_fetch_enable"}
!53 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!54 = !{i32 2, i32 8, i32 0}
!55 = !{!"Metal", i32 4, i32 0, i32 0}
!56 = !{!"kernel_write_short_texture.metal"}
