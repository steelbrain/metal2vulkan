; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "kernel_device_pointer_chain_phi.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Node" = type { i8 addrspace(1)*, i32 }

define void @"kernel_device_pointer_chain_phi"(%"struct.Node" addrspace(1)* readonly nocapture "air-buffer-no-alias" %0, i32 addrspace(1)* writeonly nocapture "air-buffer-no-alias" %1, i32 addrspace(2)* align 4 dereferenceable(4) readonly nocapture "air-buffer-no-alias" %2, i32 %3) local_unnamed_addr nounwind norecurse nofree nosync mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %5 = load i32, i32 addrspace(2)* %2, align 4
  %6 = icmp eq i32 %5, 0
  br i1 %6, label %7, label %15

7:
  %8 = phi i32 [ 0, %4 ], [ %21, %15 ]
  %9 = phi %"struct.Node" addrspace(1)* [ %0, %4 ], [ %25, %15 ]
  %10 = getelementptr inbounds %"struct.Node", %"struct.Node" addrspace(1)* %9, i64 0, i32 1
  %11 = load i32, i32 addrspace(1)* %10, align 8
  %12 = add i32 %11, %8
  %13 = zext i32 %3 to i64
  %14 = getelementptr inbounds i32, i32 addrspace(1)* %1, i64 %13
  store i32 %12, i32 addrspace(1)* %14, align 4
  ret void

15:
  %16 = phi %"struct.Node" addrspace(1)* [ %25, %15 ], [ %0, %4 ]
  %17 = phi i32 [ %26, %15 ], [ 0, %4 ]
  %18 = phi i32 [ %21, %15 ], [ 0, %4 ]
  %19 = getelementptr inbounds %"struct.Node", %"struct.Node" addrspace(1)* %16, i64 0, i32 1
  %20 = load i32, i32 addrspace(1)* %19, align 8
  %21 = add i32 %20, %18
  %22 = bitcast %"struct.Node" addrspace(1)* %16 to %"struct.Node" addrspace(1)* addrspace(1)*
  %23 = load %"struct.Node" addrspace(1)*, %"struct.Node" addrspace(1)* addrspace(1)* %22, align 8
  %24 = icmp eq %"struct.Node" addrspace(1)* %23, null
  %25 = select i1 %24, %"struct.Node" addrspace(1)* %16, %"struct.Node" addrspace(1)* %23
  %26 = add nuw i32 %17, 1
  %27 = icmp eq i32 %26, %5
  br i1 %27, label %7, label %15, !llvm.loop !76
}

!llvm.module.flags = !{!50, !51, !52, !53, !54, !55, !56, !57, !58}
!air.kernel = !{!68}
!air.compile_options = !{!69, !70, !71}
!llvm.ident = !{!72}
!air.version = !{!73}
!air.language_version = !{!74}
!air.source_file_name = !{!75}
!50 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!51 = !{i32 1, !"wchar_size", i32 4}
!52 = !{i32 7, !"frame-pointer", i32 2}
!53 = !{i32 7, !"air.max_device_buffers", i32 31}
!54 = !{i32 7, !"air.max_constant_buffers", i32 31}
!55 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!56 = !{i32 7, !"air.max_textures", i32 128}
!57 = !{i32 7, !"air.max_read_write_textures", i32 8}
!58 = !{i32 7, !"air.max_samplers", i32 16}
!59 = !{}
!60 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"next"}
!61 = !{i32 1, !"air.indirect_constant", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"value"}
!62 = !{i32 0, i32 8, i32 0, !"uint", !"next", !"air.indirect_argument", !60, i32 8, i32 4, i32 0, !"uint", !"value", !"air.indirect_argument", !61}
!63 = !{i32 0, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !62, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Node", !"air.arg_name", !"root"}
!64 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!65 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"steps"}
!66 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!67 = !{!63, !64, !65, !66}
!68 = !{void (%"struct.Node" addrspace(1)*, i32 addrspace(1)*, i32 addrspace(2)*, i32)* @"kernel_device_pointer_chain_phi", !59, !67}
!69 = !{!"air.compile.denorms_disable"}
!70 = !{!"air.compile.fast_math_enable"}
!71 = !{!"air.compile.framebuffer_fetch_enable"}
!72 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!73 = !{i32 2, i32 8, i32 0}
!74 = !{!"Metal", i32 3, i32 0, i32 0}
!75 = !{!"kernel_device_pointer_chain_phi.metal"}
!77 = !{!"llvm.loop.mustprogress"}
!76 = distinct !{!76, !77}
