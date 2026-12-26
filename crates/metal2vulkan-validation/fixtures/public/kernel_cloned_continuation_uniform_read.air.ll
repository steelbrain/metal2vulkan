; The typed-pointer spelling of the .ll beside this file, by metal2vulkan-validation's air_writer.
; Written by metal2vulkan-validation air_writer (typed pointers).
source_filename = "validation/fixtures/public/kernel_cloned_continuation_uniform_read.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.Coef" = type { float, float, float, float }
%"struct.Params" = type { %"struct.Coef", %"struct.Coef" }

define void @"cloned_continuation_uniform_read"(%"struct.Params" addrspace(2)* %"params", float addrspace(1)* %"out", i32 %"gid") {

"entry":
  %0 = icmp ult i32 %"gid", 4
  br i1 %0, label %"outerT", label %"outerF"

"outerT":
  %1 = icmp ult i32 %"gid", 2
  br i1 %1, label %"innerA", label %"innerB"

"innerA":
  br label %"cont"

"innerB":
  br label %"merge"

"outerF":
  br label %"cont"

"cont":
  %2 = getelementptr inbounds %"struct.Params", %"struct.Params" addrspace(2)* %"params", i64 0, i32 1
  %3 = call fastcc float (%"struct.Coef" addrspace(2)*, float) @"coef"(%"struct.Coef" addrspace(2)* %2, float 0x3FE0000000000000)
  br label %"merge"

"merge":
  %4 = phi float [ %3, %"cont" ], [ 0x401C000000000000, %"innerB" ]
  %5 = zext i32 %"gid" to i64
  %6 = getelementptr inbounds float, float addrspace(1)* %"out", i64 %5
  store float %4, float addrspace(1)* %6, align 4
  ret void
}

define internal fastcc float @"coef"(%"struct.Coef" addrspace(2)* %"c", float %"x") {

"head":
  %0 = getelementptr inbounds %"struct.Coef", %"struct.Coef" addrspace(2)* %"c", i64 0, i32 2
  %1 = load float, float addrspace(2)* %0, align 4
  %2 = fadd float %1, %"x"
  ret float %2
}

!air.kernel = !{!41}
!34 = !{}
!35 = !{i32 0, i32 4, i32 0, !"float", !"c0", i32 4, i32 4, i32 0, !"float", !"c1", i32 8, i32 4, i32 0, !"float", !"c2", i32 12, i32 4, i32 0, !"float", !"c3"}
!36 = !{!"air.struct_type_info", !35, i32 0, i32 16, i32 0, !"Coef", !"a", !"air.struct_type_info", !35, i32 16, i32 16, i32 0, !"Coef", !"b"}
!37 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !36, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Params", !"air.arg_name", !"params"}
!38 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!39 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!40 = !{!37, !38, !39}
!41 = !{void (%"struct.Params" addrspace(2)*, float addrspace(1)*, i32)* @"cloned_continuation_uniform_read", !34, !40}
!air.version = !{!42}
!42 = !{i32 2, i32 8, i32 0}
!air.language_version = !{!43}
!43 = !{!"Metal", i32 4, i32 0, i32 0}
