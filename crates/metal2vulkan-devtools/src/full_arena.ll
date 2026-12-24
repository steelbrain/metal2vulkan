; SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
source_filename = "full_arena.metal"
@words = internal addrspace(3) global [8192 x i32] undef, align 8
declare <4 x half> @air.simd_sum.v4f16(<4 x half>) convergent
declare void @air.wg.barrier(i32, i32) convergent

define void @full_arena(ptr addrspace(1) %out, i32 %t) {
entry:
  %slot = mul i32 %t, 5
  %p = getelementptr inbounds [8192 x i32], ptr addrspace(3) @words, i32 0, i32 %slot
  %tag = add i32 %t, 1000
  store i32 %tag, ptr addrspace(3) %p, align 4
  %offset = add i32 %slot, 1
  %q = getelementptr inbounds [8192 x i32], ptr addrspace(3) @words, i32 0, i32 %offset
  store <4 x i32> <i32 7, i32 11, i32 13, i32 17>, ptr addrspace(3) %q, align 4
  call void @air.wg.barrier(i32 2, i32 1)
  %bit = and i32 %t, 1
  %active = icmp eq i32 %bit, 0
  br i1 %active, label %reduce, label %join
reduce:
  %a = call fast <4 x half> @air.simd_sum.v4f16(<4 x half> <half 1.0, half 2.0, half 3.0, half 4.0>)
  %b = call fast <4 x half> @air.simd_sum.v4f16(<4 x half> %a)
  %v = extractelement <4 x half> %b, i32 3
  %u = fptoui half %v to i32
  br label %join
join:
  %sum = phi i32 [ %u, %reduce ], [ 0, %entry ]
  call void @air.wg.barrier(i32 2, i32 1)
  %other = xor i32 %t, 1
  %index = mul i32 %other, 5
  %r = getelementptr inbounds [8192 x i32], ptr addrspace(3) @words, i32 0, i32 %index
  %x = load i32, ptr addrspace(3) %r, align 4
  %extra = add i32 %index, 4
  %s = getelementptr inbounds [8192 x i32], ptr addrspace(3) @words, i32 0, i32 %extra
  %y = load i32, ptr addrspace(3) %s, align 4
  %z = add i32 %x, %y
  %answer = add i32 %z, %sum
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %answer, ptr addrspace(1) %o, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @full_arena, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
