; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_visible_function_table_query.metal"
target datalayout = "e-i64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v96:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"


define void @"kernel_visible_function_table_query"(i32 addrspace(1)* writeonly nocapture noundef "air-buffer-no-alias" %0, i8 addrspace(1)* %1, i8 addrspace(1)* %2) local_unnamed_addr nounwind willreturn nofree mustprogress "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" {
  %4 = tail call i1 (i8 addrspace(1)*) @"air.is_null_visible_function_table"(i8 addrspace(1)* readonly nocapture %1) argmemonly readonly nounwind willreturn
  %5 = select i1 %4, i32 7, i32 3
  store i32 %5, i32 addrspace(1)* %0, align 4
  %6 = tail call i32 (i8 addrspace(1)*) @"air.get_size_visible_function_table"(i8 addrspace(1)* readonly nocapture %1) argmemonly readonly nounwind willreturn
  %7 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 1
  store i32 %6, i32 addrspace(1)* %7, align 4
  %8 = icmp eq i32 %6, 0
  %9 = select i1 %8, i32 11, i32 5
  %10 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 2
  store i32 %9, i32 addrspace(1)* %10, align 4
  %11 = tail call i1 (i8 addrspace(1)*) @"air.is_null_visible_function_table"(i8 addrspace(1)* readonly nocapture %2) argmemonly readonly nounwind willreturn
  %12 = select i1 %11, i32 17, i32 13
  %13 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 3
  store i32 %12, i32 addrspace(1)* %13, align 4
  %14 = tail call i32 (i8 addrspace(1)*) @"air.get_size_visible_function_table"(i8 addrspace(1)* readonly nocapture %2) argmemonly readonly nounwind willreturn
  %15 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 4
  store i32 %14, i32 addrspace(1)* %15, align 4
  %16 = add i32 %6, %14
  %17 = getelementptr inbounds i32, i32 addrspace(1)* %0, i64 5
  store i32 %16, i32 addrspace(1)* %17, align 4
  ret void
}

declare i1 @"air.is_null_visible_function_table"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

declare i32 @"air.get_size_visible_function_table"(i8 addrspace(1)* readonly nocapture) local_unnamed_addr argmemonly readonly nounwind willreturn nofree mustprogress

!llvm.module.flags = !{!41, !42, !43, !44, !45, !46, !47, !48, !49}
!air.kernel = !{!55}
!air.compile_options = !{!56, !57, !58}
!llvm.ident = !{!59}
!air.version = !{!60}
!air.language_version = !{!61}
!air.source_file_name = !{!62}
!41 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!42 = !{i32 1, !"wchar_size", i32 4}
!43 = !{i32 7, !"frame-pointer", i32 2}
!44 = !{i32 7, !"air.max_device_buffers", i32 31}
!45 = !{i32 7, !"air.max_constant_buffers", i32 31}
!46 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!47 = !{i32 7, !"air.max_textures", i32 128}
!48 = !{i32 7, !"air.max_read_write_textures", i32 8}
!49 = !{i32 7, !"air.max_samplers", i32 16}
!50 = !{}
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!52 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table", !"air.arg_name", !"few"}
!53 = !{i32 2, !"air.visible_function_table", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table", !"air.arg_name", !"many"}
!54 = !{!51, !52, !53}
!55 = !{void (i32 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*)* @"kernel_visible_function_table_query", !50, !54}
!56 = !{!"air.compile.denorms_disable"}
!57 = !{!"air.compile.fast_math_enable"}
!58 = !{!"air.compile.framebuffer_fetch_enable"}
!59 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!60 = !{i32 2, i32 8, i32 0}
!61 = !{!"Metal", i32 4, i32 0, i32 0}
!62 = !{!"kernel_visible_function_table_query.metal"}
