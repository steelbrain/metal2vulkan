//! OpenCL mode (`ComputePipelineDescriptor::open_cl_mode_enabled`): a kernel in the shape Apple's
//! OpenCL compiler writes (`__entry_<name>` calling the kernel, an internal function, which calls
//! the work-item functions through internal wrappers) compiles, reflects and records its mode as a
//! pipeline of OpenCL mode binds it, on every committed profile that compiles it.
//!
//! The reflection is the M3 Max's (macOS 27.0.1) for kernels of these shapes: the kernel's
//! arguments, each buffer 3 past its index and threadgroup memory at its own, then
//! `__global_offset_and_num_dims` (index 0, read-only `uint`, 4 bytes aligned to 4),
//! `__printf_buffer` (1, read-write `char`, 1 byte aligned to 1) and
//! `__image_order_data_type_table` (2, read-only `uint`), every binding used; an argument passed
//! by value is a read-only buffer of its own type, size and alignment, a struct's `Struct`. The
//! modules are LLVM text written here (`llvm-as`).

use crate::budget::Budget;
use crate::error::{DescriptorError, Error, Feature, LowerFamily};
use crate::library::Library;
use crate::lower::select::LowerInputs;
use crate::metal::{BindingAccess, BindingType, DataType};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::testing::AssembleError;
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};

use super::engine_argument_tables::device;

/// `__kernel void k(__global const float *a, __global float *c, __local float *tmp,
/// __constant uint *n)`: `tmp[l] = a[i]`, a barrier, `c[i] = tmp[l] + get_global_offset(0) +
/// get_work_dim() + n[0]` for `i = get_global_id(0)` and `l = get_local_id(0)`, in the shape the
/// OpenCL compiler writes it.
const MODULE: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_k(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(3) %2, ptr addrspace(2) %3) #0 {\n\
entry:\n\
  tail call fastcc void @k(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(3) %2, ptr addrspace(2) %3)\n\
  ret void\n}\n\
define internal fastcc void @k(ptr addrspace(1) %a, ptr addrspace(1) %c, ptr addrspace(3) %tmp, ptr addrspace(2) %n) #1 {\n\
entry:\n\
  %i = tail call fastcc i64 @_Z13get_global_idj(i32 0)\n\
  %l = tail call fastcc i64 @_Z12get_local_idj(i32 0)\n\
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %i\n\
  %va = load float, ptr addrspace(1) %pa, align 4\n\
  %pt = getelementptr inbounds float, ptr addrspace(3) %tmp, i64 %l\n\
  store float %va, ptr addrspace(3) %pt, align 4\n\
  tail call fastcc void @_Z7barrierj(i32 1)\n\
  %vt = load float, ptr addrspace(3) %pt, align 4\n\
  %o = tail call fastcc i64 @_Z17get_global_offsetj(i32 0)\n\
  %w = tail call fastcc i32 @_Z12get_work_dimv()\n\
  %vn = load i32, ptr addrspace(2) %n, align 4\n\
  %ow = trunc i64 %o to i32\n\
  %s1 = add i32 %ow, %w\n\
  %s2 = add i32 %s1, %vn\n\
  %f = uitofp i32 %s2 to float\n\
  %r = fadd float %vt, %f\n\
  %pc = getelementptr inbounds float, ptr addrspace(1) %c, i64 %i\n\
  store float %r, ptr addrspace(1) %pc, align 4\n\
  ret void\n}\n\
define internal fastcc i64 @_Z13get_global_idj(i32 %0) #2 {\n\
  %2 = tail call i32 @air.get_global_id.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}\n\
define internal fastcc i64 @_Z12get_local_idj(i32 %0) #2 {\n\
  %2 = tail call i32 @air.get_local_id.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}\n\
define internal fastcc i64 @_Z17get_global_offsetj(i32 %0) #2 {\n\
  %2 = tail call i32 @air.get_global_offset.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}\n\
define internal fastcc i32 @_Z12get_work_dimv() #2 {\n\
  %1 = tail call i32 @air.get_work_dim.i32() #3\n\
  ret i32 %1\n}\n\
define internal fastcc void @_Z7barrierj(i32 %0) #4 {\n\
  call void @air.wg.barrier(i32 %0, i32 5, i32 1) #5\n\
  ret void\n}\n\
declare i32 @air.get_global_id.i32(i32) #3\n\
declare i32 @air.get_local_id.i32(i32) #3\n\
declare i32 @air.get_global_offset.i32(i32) #3\n\
declare i32 @air.get_work_dim.i32() #3\n\
declare void @air.wg.barrier(i32, i32, i32) #5\n\
attributes #0 = { nounwind }\n\
attributes #1 = { convergent nounwind }\n\
attributes #2 = { nounwind optsize }\n\
attributes #3 = { nounwind readnone willreturn }\n\
attributes #4 = { convergent nounwind }\n\
attributes #5 = { convergent nounwind willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!7}\n\
!air.language_version = !{!8}\n\
!0 = !{ptr @__entry_k, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3, !4, !5, !6}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"a\"}\n\
!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"c\"}\n\
!5 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 3, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"tmp\"}\n\
!6 = !{i32 3, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"n\"}\n\
!7 = !{i32 2, i32 9, i32 0}\n\
!8 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// `__kernel void v(__global float *o, float k, struct S s)`, `struct S { float a; int b; }`:
/// `o[get_global_id(0)] = k + s.a`, each argument passed by value read from its constant pointer
/// as the OpenCL compiler writes it (the struct copied to a private `byval` copy).
const BY_VALUE: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
%struct.S = type { float, i32 }\n\
define void @__entry_v(ptr addrspace(1) %0, ptr addrspace(2) %1, ptr addrspace(2) %2) #0 {\n\
entry:\n\
  %3 = alloca i64, align 8\n\
  %4 = load float, ptr addrspace(2) %1, align 4\n\
  %5 = load i64, ptr addrspace(2) %2, align 4\n\
  store i64 %5, ptr %3, align 8\n\
  tail call fastcc void @v(ptr addrspace(1) %0, float %4, ptr nonnull byval(%struct.S) %3)\n\
  ret void\n}\n\
define internal fastcc void @v(ptr addrspace(1) %o, float %k, ptr byval(%struct.S) align 4 %s) #1 {\n\
entry:\n\
  %i = tail call fastcc i64 @_Z13get_global_idj(i32 0)\n\
  %pa = getelementptr inbounds %struct.S, ptr %s, i64 0, i32 0\n\
  %a = load float, ptr %pa, align 4\n\
  %r = fadd float %k, %a\n\
  %po = getelementptr inbounds float, ptr addrspace(1) %o, i64 %i\n\
  store float %r, ptr addrspace(1) %po, align 4\n\
  ret void\n}\n\
define internal fastcc i64 @_Z13get_global_idj(i32 %0) #2 {\n\
  %2 = tail call i32 @air.get_global_id.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}\n\
declare i32 @air.get_global_id.i32(i32) #3\n\
attributes #0 = { nounwind }\n\
attributes #1 = { convergent nounwind }\n\
attributes #2 = { nounwind optsize }\n\
attributes #3 = { nounwind readnone willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!7}\n\
!air.language_version = !{!8}\n\
!0 = !{ptr @__entry_v, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3, !4, !5}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"o\"}\n\
!4 = !{i32 1, !\"air.constant\", !\"air.location_index\", i32 1, i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"k\"}\n\
!5 = !{i32 2, !\"air.constant\", !\"air.location_index\", i32 2, i32 1, !\"air.struct_type_info\", !6, !\"air.arg_type_size\", i32 8, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"S\", !\"air.arg_name\", !\"s\"}\n\
!6 = !{i32 0, i32 4, i32 0, !\"float\", !\"a\", i32 4, i32 4, i32 0, !\"int\", !\"b\"}\n\
!7 = !{i32 2, i32 9, i32 0}\n\
!8 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// `__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void wg(__global float *o)`:
/// `o[get_global_id(0)] = get_local_size(0)`.
const WG: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_wg(ptr addrspace(1) %0) #0 {\n\
entry:\n\
  tail call fastcc void @wg(ptr addrspace(1) %0)\n\
  ret void\n}\n\
define internal fastcc void @wg(ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %i = tail call i32 @air.get_global_id.i32(i32 0) #2\n\
  %n = tail call i32 @air.get_local_size.i32(i32 0) #2\n\
  %f = uitofp i32 %n to float\n\
  %po = getelementptr inbounds float, ptr addrspace(1) %o, i32 %i\n\
  store float %f, ptr addrspace(1) %po, align 4\n\
  ret void\n}\n\
declare i32 @air.get_global_id.i32(i32) #2\n\
declare i32 @air.get_local_size.i32(i32) #2\n\
attributes #0 = { nounwind }\n\
attributes #1 = { convergent nounwind }\n\
attributes #2 = { nounwind readnone willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!5}\n\
!air.language_version = !{!6}\n\
!0 = !{ptr @__entry_wg, !1, !2, !4}\n\
!1 = !{}\n\
!2 = !{!3}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"o\"}\n\
!4 = !{!\"air.work_group_size\", i32 64, i32 1, i32 1}\n\
!5 = !{i32 2, i32 9, i32 0}\n\
!6 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// `__kernel void lines(__read_only image1d_t a, __read_only image1d_array_t b, __write_only
/// image1d_t w, __global int *o)`: `w` takes `read_imagef(a, x) + read_imagef(b, (int2)(x, 1))` at
/// `x = get_global_id(0)`, and `o[0]` `get_image_channel_order(a)`, in the shape the OpenCL
/// compiler writes them (macOS 27.0.1).
const LINES: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_lines(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3) #0 {\n\
entry:\n\
  tail call fastcc void @lines(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3)\n\
  ret void\n}\n\
define internal fastcc void @lines(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %w, ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %x = tail call i32 @air.get_global_id.i32(i32 0) #2\n\
  %rs = tail call ptr addrspace(2) @air.get_read_sampler() #2\n\
  %ra = tail call { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1) %a, ptr addrspace(2) %rs, i32 %x, i32 0, i32 1) #2\n\
  %ta = extractvalue { <4 x float>, i8 } %ra, 0\n\
  %rb = tail call { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1) %b, ptr addrspace(2) %rs, i32 %x, i32 1, i32 0, i32 1) #2\n\
  %tb = extractvalue { <4 x float>, i8 } %rb, 0\n\
  %t = fadd <4 x float> %ta, %tb\n\
  tail call void @air.write_texture_1d.v4f32(ptr addrspace(1) %w, i32 %x, <4 x float> %t, i32 0, i32 2) #3\n\
  %ord = tail call i32 @air.get_channel_order_texture_1d(ptr addrspace(1) %a) #2\n\
  store i32 %ord, ptr addrspace(1) %o, align 4\n\
  ret void\n}\n\
declare i32 @air.get_global_id.i32(i32) #2\n\
declare ptr addrspace(2) @air.get_read_sampler() #2\n\
declare { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #2\n\
declare { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32, i32) #2\n\
declare void @air.write_texture_1d.v4f32(ptr addrspace(1), i32, <4 x float>, i32, i32) #3\n\
declare i32 @air.get_channel_order_texture_1d(ptr addrspace(1)) #2\n\
attributes #0 = { nounwind }\n\
attributes #1 = { convergent nounwind }\n\
attributes #2 = { nounwind readonly willreturn }\n\
attributes #3 = { nounwind willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!7}\n\
!air.language_version = !{!8}\n\
!0 = !{ptr @__entry_lines, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3, !4, !5, !6}\n\
!3 = !{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d<unknown, read>\", !\"air.arg_name\", !\"a\"}\n\
!4 = !{i32 1, !\"air.texture\", !\"air.location_index\", i32 1, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d_array<unknown, read>\", !\"air.arg_name\", !\"b\"}\n\
!5 = !{i32 2, !\"air.texture\", !\"air.location_index\", i32 2, i32 1, !\"air.write\", !\"air.arg_type_name\", !\"texture1d<unknown, write>\", !\"air.arg_name\", !\"w\"}\n\
!6 = !{i32 3, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", !\"o\"}\n\
!7 = !{i32 2, i32 9, i32 0}\n\
!8 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// `__kernel void lr(__read_only image1d_t a, __read_only image1d_array_t b, __global float4 *o)`:
/// `o[0] = read_imagef(a, 2)` and `o[1] = read_imagef(b, (int2)(1, 1))`, in the shape the OpenCL
/// compiler writes them (macOS 27.0.1).
const LINE_READS: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_lr(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2) #0 {\n\
entry:\n\
  tail call fastcc void @lr(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2)\n\
  ret void\n}\n\
define internal fastcc void @lr(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %rs = tail call ptr addrspace(2) @air.get_read_sampler() #2\n\
  %ra = tail call { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1) %a, ptr addrspace(2) %rs, i32 2, i32 0, i32 1) #2\n\
  %ta = extractvalue { <4 x float>, i8 } %ra, 0\n\
  %rb = tail call { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1) %b, ptr addrspace(2) %rs, i32 1, i32 1, i32 0, i32 1) #2\n\
  %tb = extractvalue { <4 x float>, i8 } %rb, 0\n\
  store <4 x float> %ta, ptr addrspace(1) %o, align 16\n\
  %o1 = getelementptr inbounds <4 x float>, ptr addrspace(1) %o, i64 1\n\
  store <4 x float> %tb, ptr addrspace(1) %o1, align 16\n\
  ret void\n}\n\
declare ptr addrspace(2) @air.get_read_sampler() #2\n\
declare { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #2\n\
declare { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32, i32) #2\n\
attributes #0 = { nounwind }\n\
attributes #1 = { nounwind }\n\
attributes #2 = { nounwind readonly willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!7}\n\
!air.language_version = !{!8}\n\
!0 = !{ptr @__entry_lr, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3, !4, !5}\n\
!3 = !{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d<unknown, read>\", !\"air.arg_name\", !\"a\"}\n\
!4 = !{i32 1, !\"air.texture\", !\"air.location_index\", i32 1, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d_array<unknown, read>\", !\"air.arg_name\", !\"b\"}\n\
!5 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 16, !\"air.arg_type_align_size\", i32 16, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"o\"}\n\
!7 = !{i32 2, i32 9, i32 0}\n\
!8 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// The kernel's function, or `None` (a skip) without `llvm-as`.
fn kernel() -> Option<FunctionDescriptor> {
    function(MODULE, "__entry_k")
}

/// Function `entry` of the module `text`, or `None` (a skip) without `llvm-as`.
fn function(text: &str, entry: &str) -> Option<FunctionDescriptor> {
    let bitcode = match metal2vulkan_devtools::llvm_assemble_text(text) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return None;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the module: {why}"),
    };
    let lib = Library::from_air(&bitcode).expect("library");
    Some(FunctionDescriptor::new(lib.function(entry).expect(entry)))
}

/// The compute descriptor of `kernel`, in OpenCL mode where `open_cl_mode`.
fn descriptor(kernel: StageSource, open_cl_mode: bool) -> ComputePipelineDescriptor {
    let mut d = ComputePipelineDescriptor::new(kernel);
    d.open_cl_mode_enabled = open_cl_mode;
    d
}

/// Each binding's name, type, index, access and use, and a buffer's data size, alignment and
/// data type.
type Row = (
    String,
    BindingType,
    u32,
    BindingAccess,
    bool,
    Option<(u64, u64, DataType)>,
);

fn rows(d: &ComputePipelineDescriptor) -> Vec<Row> {
    let r = d.reflection(&Budget::standard()).expect("reflection");
    r.bindings()
        .iter()
        .map(|b| {
            (
                b.name().to_owned(),
                b.binding_type(),
                b.index(),
                b.access(),
                b.is_used(),
                b.buffer().map(|x| {
                    (
                        x.buffer_data_size(),
                        x.buffer_alignment(),
                        x.buffer_data_type(),
                    )
                }),
            )
        })
        .collect()
}

#[test]
fn an_opencl_mode_pipeline_reflects_its_arguments_past_the_hidden_buffers() {
    let Some(k) = kernel() else {
        return;
    };
    let buffer = |name: &str, index, access, size, align, ty| {
        (
            name.to_owned(),
            BindingType::Buffer,
            index,
            access,
            true,
            Some((size, align, ty)),
        )
    };
    let tmp = (
        "tmp".to_owned(),
        BindingType::ThreadgroupMemory,
        0,
        BindingAccess::ReadWrite,
        true,
        None,
    );
    let float = DataType::Float;
    assert_eq!(
        rows(&descriptor(StageSource::Function(k.clone()), true)),
        [
            buffer("a", 3, BindingAccess::ReadOnly, 4, 4, float),
            buffer("c", 4, BindingAccess::ReadWrite, 4, 4, float),
            tmp.clone(),
            buffer("n", 5, BindingAccess::ReadOnly, 4, 4, DataType::UInt),
            buffer(
                "__global_offset_and_num_dims",
                0,
                BindingAccess::ReadOnly,
                4,
                4,
                DataType::UInt
            ),
            buffer(
                "__printf_buffer",
                1,
                BindingAccess::ReadWrite,
                1,
                1,
                DataType::Char
            ),
            buffer(
                "__image_order_data_type_table",
                2,
                BindingAccess::ReadOnly,
                4,
                4,
                DataType::UInt
            ),
        ]
    );
    // Without the mode the arguments are where their nodes put them, and no buffer is hidden.
    assert_eq!(
        rows(&descriptor(StageSource::Function(k.clone()), false)),
        [
            buffer("a", 0, BindingAccess::ReadOnly, 4, 4, float),
            buffer("c", 1, BindingAccess::ReadWrite, 4, 4, float),
            tmp,
            buffer("n", 2, BindingAccess::ReadOnly, 4, 4, DataType::UInt),
        ]
    );
    // Its slot writes name the same slots: the kernel's at their moved indices, then the hidden
    // buffers'.
    let writes = descriptor(StageSource::Function(k), true)
        .slot_writes(&Budget::standard())
        .expect("slot writes");
    let indices: Vec<_> = writes
        .kernel_slots()
        .iter()
        .map(|w| (w.name.clone(), w.index))
        .collect();
    assert_eq!(
        indices,
        [
            ("a".to_owned(), Some(3)),
            ("c".to_owned(), Some(4)),
            ("tmp".to_owned(), Some(0)),
            ("n".to_owned(), Some(5)),
            ("__global_offset_and_num_dims".to_owned(), Some(0)),
            ("__printf_buffer".to_owned(), Some(1)),
            ("__image_order_data_type_table".to_owned(), Some(2)),
        ]
    );
}

/// In OpenCL mode the kernel compiles, its key apart from the plain one's, and its artifact
/// records the mode; a compiled kernel serves only a pipeline of the mode it was compiled in
/// (`InvalidDescriptor(OpenClMode)`). Without the mode, `get_global_offset` and `get_work_dim`
/// have no value to read, and the compile refuses them, as Metal refuses a plain pipeline of the
/// kernel.
#[test]
fn an_opencl_mode_kernel_compiles_in_its_mode_alone() {
    let Some(k) = kernel() else {
        return;
    };
    let dev = device("moltenvk-m3");
    let b = Budget::standard();
    let cl = dev
        .compile_compute_pipeline(&descriptor(StageSource::Function(k.clone()), true), &b)
        .expect("an OpenCL-mode pipeline");
    let plain_key = dev.compute_pipeline_key(&descriptor(StageSource::Function(k.clone()), false));
    assert_ne!(cl.key, plain_key);
    let refused = dev
        .compile_compute_pipeline(&descriptor(StageSource::Function(k.clone()), false), &b)
        .map(|_| ());
    match refused {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::Lowering(LowerFamily::Dispatch), "{u:?}");
        }
        other => panic!("{other:?}"),
    }
    let mut inputs = LowerInputs::new();
    inputs.open_cl_mode = true;
    let compiled = dev.compile_function(&k, &inputs, &b).expect("compiled");
    assert!(compiled.artifact().facts.contains(&RuntimeFact::OpenClMode));
    let pipeline = |open_cl_mode| {
        dev.compile_compute_pipeline(
            &descriptor(StageSource::Compiled(compiled.clone()), open_cl_mode),
            &b,
        )
        .map(|_| ())
    };
    assert_eq!(pipeline(true), Ok(()));
    assert_eq!(
        pipeline(false),
        Err(Error::InvalidDescriptor(DescriptorError::OpenClMode {
            compiled: true
        }))
    );
}

/// An argument passed by value reflects as the M3 Max reflects it in OpenCL mode: a read-only
/// buffer 3 past its index, of its own type, size and alignment, a struct's data type `Struct`
/// (size 8, alignment 4 for `struct { float; int; }`). The kernel compiles.
#[test]
fn an_opencl_mode_argument_by_value_reflects_as_a_constant_buffer_of_its_type() {
    let Some(v) = function(BY_VALUE, "__entry_v") else {
        return;
    };
    let rows = rows(&descriptor(StageSource::Function(v.clone()), true));
    let own: Vec<_> = rows[..3]
        .iter()
        .map(|(name, ty, index, access, used, buffer)| {
            (name.as_str(), *ty, *index, *access, *used, *buffer)
        })
        .collect();
    assert_eq!(
        own,
        [
            (
                "o",
                BindingType::Buffer,
                3,
                BindingAccess::ReadWrite,
                true,
                Some((4, 4, DataType::Float))
            ),
            (
                "k",
                BindingType::Buffer,
                4,
                BindingAccess::ReadOnly,
                true,
                Some((4, 4, DataType::Float))
            ),
            (
                "s",
                BindingType::Buffer,
                5,
                BindingAccess::ReadOnly,
                true,
                Some((8, 4, DataType::Struct))
            ),
        ]
    );
    assert_eq!(rows.len(), 6);
    device("moltenvk-m3")
        .compile_compute_pipeline(
            &descriptor(StageSource::Function(v), true),
            &Budget::standard(),
        )
        .expect("an OpenCL-mode pipeline");
}

/// `__kernel void images(__read_only image1d_t f, __read_only image1d_t i, __read_only image1d_t
/// u, __read_only image1d_t h, __read_only image1d_array_t a, __write_only image1d_t w, __global
/// float *o)`: `o[x]` takes the sum of `read_imagef(f, x)`, `read_imagei(i, x)`,
/// `read_imageui(u, x)` and `read_imageh(h, x)`'s first lanes, and `w` at `x` takes
/// `read_imagef(a, (int2)(x, 1))`, for `x = get_global_id(0)`. AIR names every image's component
/// `unknown`, whatever the kernel reads it as.
const IMAGES: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_images(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6) #0 {\n\
entry:\n\
  tail call fastcc void @images(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6)\n\
  ret void\n}\n\
define internal fastcc void @images(ptr addrspace(1) %f, ptr addrspace(1) %i, ptr addrspace(1) %u, ptr addrspace(1) %h, ptr addrspace(1) %a, ptr addrspace(1) %w, ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %x = tail call i32 @air.get_global_id.i32(i32 0) #2\n\
  %rs = tail call ptr addrspace(2) @air.get_read_sampler() #2\n\
  %rf = tail call { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1) %f, ptr addrspace(2) %rs, i32 %x, i32 0, i32 1) #2\n\
  %vf = extractvalue { <4 x float>, i8 } %rf, 0\n\
  %ef = extractelement <4 x float> %vf, i32 0\n\
  %ri = tail call { <4 x i32>, i8 } @air.read_texture_1d.s.v4i32(ptr addrspace(1) %i, ptr addrspace(2) %rs, i32 %x, i32 0, i32 1) #2\n\
  %vi = extractvalue { <4 x i32>, i8 } %ri, 0\n\
  %ei = extractelement <4 x i32> %vi, i32 0\n\
  %fi = sitofp i32 %ei to float\n\
  %ru = tail call { <4 x i32>, i8 } @air.read_texture_1d.u.v4i32(ptr addrspace(1) %u, ptr addrspace(2) %rs, i32 %x, i32 0, i32 1) #2\n\
  %vu = extractvalue { <4 x i32>, i8 } %ru, 0\n\
  %eu = extractelement <4 x i32> %vu, i32 0\n\
  %fu = uitofp i32 %eu to float\n\
  %rh = tail call { <4 x half>, i8 } @air.read_texture_1d.v4f16(ptr addrspace(1) %h, ptr addrspace(2) %rs, i32 %x, i32 0, i32 1) #2\n\
  %vh = extractvalue { <4 x half>, i8 } %rh, 0\n\
  %eh = extractelement <4 x half> %vh, i32 0\n\
  %fh = fpext half %eh to float\n\
  %s1 = fadd float %ef, %fi\n\
  %s2 = fadd float %s1, %fu\n\
  %s3 = fadd float %s2, %fh\n\
  %xo = zext i32 %x to i64\n\
  %po = getelementptr inbounds float, ptr addrspace(1) %o, i64 %xo\n\
  store float %s3, ptr addrspace(1) %po, align 4\n\
  %ra = tail call { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1) %a, ptr addrspace(2) %rs, i32 %x, i32 1, i32 0, i32 1) #2\n\
  %va = extractvalue { <4 x float>, i8 } %ra, 0\n\
  tail call void @air.write_texture_1d.v4f32(ptr addrspace(1) %w, i32 %x, <4 x float> %va, i32 0, i32 2) #3\n\
  ret void\n}\n\
declare i32 @air.get_global_id.i32(i32) #2\n\
declare ptr addrspace(2) @air.get_read_sampler() #2\n\
declare { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #2\n\
declare { <4 x i32>, i8 } @air.read_texture_1d.s.v4i32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #2\n\
declare { <4 x i32>, i8 } @air.read_texture_1d.u.v4i32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #2\n\
declare { <4 x half>, i8 } @air.read_texture_1d.v4f16(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #2\n\
declare { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32, i32) #2\n\
declare void @air.write_texture_1d.v4f32(ptr addrspace(1), i32, <4 x float>, i32, i32) #3\n\
attributes #0 = { nounwind }\n\
attributes #1 = { convergent nounwind }\n\
attributes #2 = { nounwind readonly willreturn }\n\
attributes #3 = { nounwind willreturn }\n\
!air.kernel = !{!0}\n\
!air.version = !{!10}\n\
!air.language_version = !{!11}\n\
!0 = !{ptr @__entry_images, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3, !4, !5, !6, !7, !8, !9}\n\
!3 = !{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d<unknown, read>\", !\"air.arg_name\", !\"f\"}\n\
!4 = !{i32 1, !\"air.texture\", !\"air.location_index\", i32 1, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d<unknown, read>\", !\"air.arg_name\", !\"i\"}\n\
!5 = !{i32 2, !\"air.texture\", !\"air.location_index\", i32 2, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d<unknown, read>\", !\"air.arg_name\", !\"u\"}\n\
!6 = !{i32 3, !\"air.texture\", !\"air.location_index\", i32 3, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d<unknown, read>\", !\"air.arg_name\", !\"h\"}\n\
!7 = !{i32 4, !\"air.texture\", !\"air.location_index\", i32 4, i32 1, !\"air.sample\", !\"air.arg_type_name\", !\"texture1d_array<unknown, read>\", !\"air.arg_name\", !\"a\"}\n\
!8 = !{i32 5, !\"air.texture\", !\"air.location_index\", i32 5, i32 1, !\"air.write\", !\"air.arg_type_name\", !\"texture1d<unknown, write>\", !\"air.arg_name\", !\"w\"}\n\
!9 = !{i32 6, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"o\"}\n\
!10 = !{i32 2, i32 9, i32 0}\n\
!11 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// Each image argument reflects as the M3 Max reflects it in a pipeline of OpenCL mode (the
/// conformance crate's `probes/opencl_image_reflection.m`, macOS 27.0.1): the texture Apple's
/// OpenCL binds for it, an `image1d_t` a 2D texture and an `image1d_array_t` a 2D array, at its own
/// index, read-only or write-only as declared, of data type `None` whether the kernel reads it as
/// float, int, uint or half (AIR names each component `unknown`), not depth, of array length 1;
/// the buffer 3 past its index, then the three hidden buffers.
#[test]
fn an_opencl_mode_pipeline_reflects_its_images_as_the_textures_bound_of_no_data_type() {
    use crate::metal::TextureType;
    let Some(f) = function(IMAGES, "__entry_images") else {
        return;
    };
    let d = descriptor(StageSource::Function(f), true);
    let r = d.reflection(&Budget::standard()).expect("reflection");
    let textures: Vec<_> = (r.bindings().iter())
        .filter_map(|b| {
            let t = b.texture()?;
            let texture = (t.texture_type(), t.texture_data_type());
            let shape = (t.is_depth_texture(), t.array_length());
            Some((b.name().to_owned(), b.index(), b.access(), texture, shape))
        })
        .collect();
    let image = |name: &str, index, access, texture_type| {
        let texture = (texture_type, DataType::None);
        (name.to_owned(), index, access, texture, (false, 1))
    };
    let read = BindingAccess::ReadOnly;
    assert_eq!(
        textures,
        [
            image("f", 0, read, TextureType::Type2D),
            image("i", 1, read, TextureType::Type2D),
            image("u", 2, read, TextureType::Type2D),
            image("h", 3, read, TextureType::Type2D),
            image("a", 4, read, TextureType::Type2DArray),
            image("w", 5, BindingAccess::WriteOnly, TextureType::Type2D),
        ]
    );
    let buffers: Vec<_> = rows(&d)
        .into_iter()
        .filter(|row| row.1 == BindingType::Buffer)
        .map(|(name, _, index, access, used, _)| (name, index, access, used))
        .collect();
    let buffer = |name: &str, index, access| (name.to_owned(), index, access, true);
    assert_eq!(
        buffers,
        [
            buffer("o", 3, BindingAccess::ReadWrite),
            buffer("__global_offset_and_num_dims", 0, read),
            buffer("__printf_buffer", 1, BindingAccess::ReadWrite),
            buffer("__image_order_data_type_table", 2, read),
        ]
    );
}

/// A kernel's required work-group size (`reqd_work_group_size(64, 1, 1)`) caps the pipeline's
/// `maxTotalThreadsPerThreadgroup` at its 64 threads, Metal's answer and the device's, as the M3
/// Max answers; a kernel without one answers the profile's 1024.
#[test]
fn a_required_work_group_size_caps_the_threadgroup() {
    let (Some(wg), Some(k)) = (function(WG, "__entry_wg"), kernel()) else {
        return;
    };
    let dev = device("moltenvk-m3");
    let b = Budget::standard();
    let maxima = |f: FunctionDescriptor| {
        let p = dev
            .compile_compute_pipeline(&descriptor(StageSource::Function(f), true), &b)
            .expect("an OpenCL-mode pipeline");
        (
            p.metal_info.max_total_threads_per_threadgroup,
            p.metal_info.metal_max_total_threads_per_threadgroup,
        )
    };
    assert_eq!(maxima(wg), (64, 64));
    assert_eq!(maxima(k), (1024, 1024));
}

/// In OpenCL mode a 1D image's slot is the 2D texture Apple's OpenCL binds for it, and an image
/// array's the 2D array texture (as the M3 Max's and the Radeon Pro 5300M's reflections state
/// them), so a 2D texture of height 1 binds there; `get_image_channel_order` reads the third hidden
/// buffer. Without the mode the query has no table to read, and the compile refuses it, as Metal
/// refuses a plain pipeline of the kernel.
#[test]
fn an_opencl_mode_kernel_binds_its_1d_images_as_2d_textures() {
    use crate::metal::TextureType;
    use crate::pipeline::interface::SlotInterface;
    let Some(k) = function(LINES, "__entry_lines") else {
        return;
    };
    let dev = device("moltenvk-m3");
    let b = Budget::standard();
    let p = dev
        .compile_compute_pipeline(&descriptor(StageSource::Function(k.clone()), true), &b)
        .expect("an OpenCL-mode pipeline");
    let textures: Vec<_> = p
        .interface
        .slots
        .iter()
        .filter_map(|(slot, s)| match s {
            SlotInterface::Texture(t) => Some((slot.index, t.texture_type, t.access.write)),
            _ => None,
        })
        .collect();
    assert_eq!(
        textures,
        [
            (0, TextureType::Type2D, false),
            (1, TextureType::Type2DArray, false),
            (2, TextureType::Type2D, true),
        ]
    );
    match dev
        .compile_compute_pipeline(&descriptor(StageSource::Function(k), false), &b)
        .map(|_| ())
    {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::Lowering(LowerFamily::Texture), "{u:?}");
        }
        other => panic!("{other:?}"),
    }
}

/// Under the identity domains a kernel of OpenCL mode reads each 1D image as the 2D texture Apple's
/// OpenCL binds for it, with no `RuntimeFact::OpenClLineTexture` and no variant: `__entry_lr`
/// compiles and passes L3 on every profile the identity domains derive, its images the sampled
/// float 2D and 2D-array classes' elements. On the CPU interpreter, over a 2D texture of 4 × 1 at
/// element 3 and a 2D array of 4 × 1 and two layers at element 5, `o[0]` is texel 2 of the
/// first's row and `o[1]` texel 1 of the second's layer 1. A 1D texture bound there is the
/// consumer's refusal (the runtime's `Gap::OpenClLineTexture`).
#[test]
fn an_opencl_mode_kernels_1d_images_read_their_2d_textures_under_the_identity_domains() {
    use super::engine_word_phases::{bounds_word, identity_profiles, slot_word, ZERO_UNMAPPED};
    use crate::lower::dispatch::region_bytes;
    use crate::pipeline::interface::PushLoc;
    use crate::pipeline::link::{link, LinkInputs};
    use crate::pipeline::sym::{
        HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, SampledType,
        SlotClass, StorageFormatClass,
    };
    use crate::pipeline::testing::{compile_kept_with, link_and_validate};
    use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Resources};
    const OUT: u64 = 0x2_0000_0000;
    const A: u32 = 3;
    const B: u32 = 5;
    // The output buffer's index, past the three hidden buffers an OpenCL-mode kernel takes first.
    const HIDDEN: u32 = 3;
    let bitcode = match metal2vulkan_devtools::llvm_assemble_text(LINE_READS) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the module: {why}"),
    };
    let mut inputs = LowerInputs::new();
    inputs.open_cl_mode = true;
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    let class = |arrayed| {
        ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
            dim: ImageDim::D2,
            arrayed,
            multisampled: false,
            sampled_type: SampledType::Float,
            depth_compare: false,
            access: ImageAccess::Sampled,
            format: StorageFormatClass::NotStorage,
        }))
    };
    let texel = |layer: u32, x: u32| {
        [
            100.0 * layer as f32 + x as f32 + 0.5,
            10.0 + x as f32,
            20.0,
            -1.0,
        ]
        .map(f32::to_bits)
    };
    for (stem, p) in profiles {
        let (a, plan, module) = compile_kept_with(&bitcode, "__entry_lr", &p, &inputs)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        assert!(a.facts.contains(&RuntimeFact::OpenClMode), "{stem}");
        assert!(
            !(a.facts.iter()).any(|f| matches!(f, RuntimeFact::OpenClLineTexture { .. })),
            "{stem}: {:?}",
            a.facts
        );
        let linked =
            link(&[&a], &LinkInputs::standalone(), &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let mut sampled: Vec<_> = (linked.table.bindings.iter())
            .filter(|(_, b)| **b == (1, 0))
            .map(|(s, _)| s.kind)
            .collect();
        sampled.sort();
        let mut want = vec![class(false), class(true)];
        want.sort();
        assert_eq!(sampled, want, "{stem}: the sampled classes");
        let (Some(plane), Some(array)) = (
            (linked.table.bindings.keys()).find(|s| s.kind == class(false)),
            (linked.table.bindings.keys()).find(|s| s.kind == class(true)),
        ) else {
            panic!("{stem}: the classes' slots");
        };
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        for f in &plan.push.fields {
            let PushLoc::Push { offset } = f.loc else {
                panic!("{stem}: {f:?} spilled");
            };
            let o = offset as usize;
            match f.field {
                PushField::SlotGuestBase(s) => {
                    let word = match (s.class, s.index) {
                        (SlotClass::Texture, 0) => u64::from(A),
                        (SlotClass::Texture, 1) => u64::from(B),
                        (SlotClass::Buffer, HIDDEN) => slot_word(OUT),
                        _ => panic!("{stem}: unexpected slot {s:?}"),
                    };
                    push[o..o + 8].copy_from_slice(&word.to_le_bytes());
                }
                PushField::SlotBounds(_) => push[o..o + 8].copy_from_slice(&bounds_word(32, 0)),
                PushField::ZeroAddress => {
                    push[o..o + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes())
                }
                PushField::DispatchRegion => {
                    let region = region_bytes([0; 3], [1; 3], [1; 3]).expect("packs");
                    push[o..o + 32].copy_from_slice(&region);
                }
                other => panic!("{stem}: unexpected push field {other:?}"),
            }
        }
        let mut images: Vec<Image> = (0..A)
            .map(|e| Image::new(*plane, [1, 1, 1], 1, 1, 1).at_element(e))
            .collect();
        let mut line = Image::new(*plane, [4, 1, 1], 1, 1, 1).at_element(A);
        line.texels = (0..4).map(|x| texel(0, x)).collect();
        images.push(line);
        images.extend((0..B).map(|e| Image::new(*array, [1, 1, 1], 1, 1, 1).at_element(e)));
        let mut lines = Image::new(*array, [4, 1, 1], 2, 1, 1).at_element(B);
        lines.texels = (0..2)
            .flat_map(|l| (0..4).map(move |x| texel(l, x)))
            .collect();
        images.push(lines);
        let res = Resources {
            buffers: vec![Buffer {
                slot: None,
                address: Some(OUT),
                bytes: vec![0xA5; 32],
            }],
            push,
            spec: std::collections::BTreeMap::from(crate::pipeline::threadgroup_constants([
                1, 1, 1,
            ])),
        };
        let (got, _) = run_with_images(&module, &Config::default(), res, images)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let want: Vec<u8> = [texel(0, 2), texel(1, 1)]
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(got.buffers[0], want, "{stem}");
    }
}

/// `__kernel void vsh(__global const float *a, __global half *o)`: `vstore_half_rtz(a[i], i, o)`,
/// and `__kernel void trunc(__global const float *a, __global half *o)`: `o[i] = (half)a[i]`, for
/// `i = get_global_id(0)`, in the shape the OpenCL compiler writes them.
const HALF_STORES: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_vsh(ptr addrspace(1) %0, ptr addrspace(1) %1) #0 {\n\
entry:\n\
  tail call fastcc void @vsh(ptr addrspace(1) %0, ptr addrspace(1) %1)\n\
  ret void\n}\n\
define internal fastcc void @vsh(ptr addrspace(1) %a, ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %i = tail call fastcc i64 @_Z13get_global_idj(i32 0)\n\
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %i\n\
  %x = load float, ptr addrspace(1) %pa, align 4\n\
  tail call void @air.vstore_half.global.rtz.f32(float %x, i64 %i, ptr addrspace(1) %o) #4\n\
  ret void\n}\n\
define void @__entry_trunc(ptr addrspace(1) %0, ptr addrspace(1) %1) #0 {\n\
entry:\n\
  tail call fastcc void @trunc(ptr addrspace(1) %0, ptr addrspace(1) %1)\n\
  ret void\n}\n\
define internal fastcc void @trunc(ptr addrspace(1) %a, ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %i = tail call fastcc i64 @_Z13get_global_idj(i32 0)\n\
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %i\n\
  %x = load float, ptr addrspace(1) %pa, align 4\n\
  %h = fptrunc float %x to half\n\
  %po = getelementptr inbounds half, ptr addrspace(1) %o, i64 %i\n\
  store half %h, ptr addrspace(1) %po, align 2\n\
  ret void\n}\n\
define internal fastcc i64 @_Z13get_global_idj(i32 %0) #2 {\n\
  %2 = tail call i32 @air.get_global_id.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}\n\
declare i32 @air.get_global_id.i32(i32) #3\n\
declare void @air.vstore_half.global.rtz.f32(float, i64, ptr addrspace(1)) #4\n\
attributes #0 = { nounwind }\n\
attributes #1 = { nounwind }\n\
attributes #2 = { nounwind optsize }\n\
attributes #3 = { nounwind readnone willreturn }\n\
attributes #4 = { nounwind willreturn memory(argmem: write) }\n\
!air.kernel = !{!0, !5}\n\
!0 = !{ptr @__entry_vsh, !1, !2}\n\
!1 = !{}\n\
!2 = !{!3, !4}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"a\"}\n\
!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 2, !\"air.arg_type_align_size\", i32 2, !\"air.arg_type_name\", !\"half\", !\"air.arg_name\", !\"o\"}\n\
!5 = !{ptr @__entry_trunc, !1, !2}\n\
!air.version = !{!7}\n\
!air.language_version = !{!8}\n\
!7 = !{i32 2, i32 9, i32 0}\n\
!8 = !{!\"Metal\", i32 1, i32 1, i32 0}\n";

/// A `float` narrowed to a stored `half` (`vstore_half_rtz`, and a plain `fptrunc` stored) is the
/// device's conversion, whose NaN's bits are its own (NVIDIA's 0x7fff where Metal stores 0x7e00):
/// on every committed profile the kernel's module records `NativeNanEncoding`, which the runtime
/// announces as `native-nan-encoding`.
#[test]
fn an_opencl_mode_half_store_records_the_devices_nan_encoding() {
    use crate::pipeline::PrecisionNote;
    let b = Budget::standard();
    let mut checked = 0;
    for entry in ["__entry_vsh", "__entry_trunc"] {
        let Some(k) = function(HALF_STORES, entry) else {
            return;
        };
        for (stem, dev) in crate::metal::format::tests::committed_devices() {
            let what = format!("{entry} on {stem}");
            let p = match dev
                .compile_compute_pipeline(&descriptor(StageSource::Function(k.clone()), true), &b)
            {
                Ok(p) => p,
                Err(Error::NeedsInput(_) | Error::Unsupported(_)) => continue,
                Err(e) => panic!("{what}: {e}"),
            };
            let notes = &p.stage.precision_notes;
            assert!(
                notes.contains(&PrecisionNote::NativeNanEncoding),
                "{what}: {notes:?}"
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
}

/// `__kernel void b(__global float *x, __local float *t)` in the shape Apple's OpenCL compiler
/// writes it (AIR 2.3): `t[l] = x[i]`, the barriers `calls` makes, then `x[i] = t[l] + 1`, for
/// `i = get_global_id(0)` and `l = get_local_id(0)`; `defs` are the functions and declarations the
/// calls reach. Each thread reads only what it wrote, so the program's barriers are the module's
/// only ones.
fn barrier_kernel(calls: &str, defs: &str) -> String {
    format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v23-apple-macosx14.0.0\"\n\
define void @__entry_b(ptr addrspace(1) %0, ptr addrspace(3) %1) #0 {{\n\
entry:\n\
  tail call fastcc void @b(ptr addrspace(1) %0, ptr addrspace(3) %1)\n\
  ret void\n}}\n\
define internal fastcc void @b(ptr addrspace(1) %x, ptr addrspace(3) %t) #1 {{\n\
entry:\n\
  %i = tail call fastcc i64 @_Z13get_global_idj(i32 0)\n\
  %l = tail call fastcc i64 @_Z12get_local_idj(i32 0)\n\
  %px = getelementptr inbounds float, ptr addrspace(1) %x, i64 %i\n\
  %vx = load float, ptr addrspace(1) %px, align 4\n\
  %pt = getelementptr inbounds float, ptr addrspace(3) %t, i64 %l\n\
  store float %vx, ptr addrspace(3) %pt, align 4\n\
{calls}\
  %vt = load float, ptr addrspace(3) %pt, align 4\n\
  %r = fadd float %vt, 1.000000e+00\n\
  store float %r, ptr addrspace(1) %px, align 4\n\
  ret void\n}}\n\
define internal fastcc i64 @_Z13get_global_idj(i32 %0) #2 {{\n\
  %2 = tail call i32 @air.get_global_id.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}}\n\
define internal fastcc i64 @_Z12get_local_idj(i32 %0) #2 {{\n\
  %2 = tail call i32 @air.get_local_id.i32(i32 %0) #3\n\
  %3 = zext i32 %2 to i64\n\
  ret i64 %3\n}}\n\
{defs}\
declare i32 @air.get_global_id.i32(i32) #3\n\
declare i32 @air.get_local_id.i32(i32) #3\n\
attributes #0 = {{ nounwind }}\n\
attributes #1 = {{ convergent nounwind }}\n\
attributes #2 = {{ nounwind optsize }}\n\
attributes #3 = {{ nounwind readnone willreturn }}\n\
attributes #4 = {{ convergent noinline nounwind }}\n\
attributes #5 = {{ convergent nounwind willreturn }}\n\
!air.kernel = !{{!0}}\n\
!air.version = !{{!5}}\n\
!air.language_version = !{{!6}}\n\
!0 = !{{ptr @__entry_b, !1, !2}}\n\
!1 = !{{}}\n\
!2 = !{{!3, !4}}\n\
!3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"x\"}}\n\
!4 = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 3, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"t\"}}\n\
!5 = !{{i32 2, i32 3, i32 0}}\n\
!6 = !{{!\"Metal\", i32 1, i32 1, i32 0}}\n"
    )
}

/// OpenCL C's `barrier(flags)` as Apple's OpenCL compiler writes it: an internal function passing
/// its parameter on as `air.wg.barrier`'s flags, in the two-operand form (flags, threadgroup).
const BARRIER_TWO_OPERANDS: &str = "define internal fastcc void @_Z7barrierj(i32 %0) #4 {\n\
  tail call void @air.wg.barrier(i32 %0, i32 1) #5\n\
  ret void\n}\n\
declare void @air.wg.barrier(i32, i32) #5\n";

/// The same in the three-operand form (flags, `seq_cst`, threadgroup).
const BARRIER_THREE_OPERANDS: &str = "define internal fastcc void @_Z7barrierj(i32 %0) #4 {\n\
  call void @air.wg.barrier(i32 %0, i32 5, i32 1) #5\n\
  ret void\n}\n\
declare void @air.wg.barrier(i32, i32, i32) #5\n";

/// `barrier(flags)` for each of OpenCL's flags `flags`, through the wrapper.
fn wrapper_calls(flags: &[u32]) -> String {
    flags
        .iter()
        .map(|f| format!("  tail call fastcc void @_Z7barrierj(i32 noundef {f})\n"))
        .collect()
}

/// The barrier routes of a kernel's flags, each `(route, calls, defs)` of [`barrier_kernel`] with
/// barriers of `CLK_LOCAL_MEM_FENCE` (1), `CLK_GLOBAL_MEM_FENCE` (2) and both (3), in that order:
/// `air.wg.barrier` called with the constant; the wrapper of two operands and of three; and a
/// function of the kernel passing its own parameter on to a wrapper (of another name), each of its
/// three call sites binding its own flags.
fn barrier_routes() -> [(&'static str, String, String); 4] {
    let passed = "define internal fastcc void @step(i32 %f) #4 {\n\
  tail call fastcc void @wait(i32 %f)\n\
  ret void\n}\n\
define internal fastcc void @wait(i32 %0) #4 {\n\
  tail call void @air.wg.barrier(i32 %0, i32 1) #5\n\
  ret void\n}\n\
declare void @air.wg.barrier(i32, i32) #5\n";
    [
        (
            "inline",
            (1..=3)
                .map(|f| format!("  tail call void @air.wg.barrier(i32 {f}, i32 1) #5\n"))
                .collect(),
            "declare void @air.wg.barrier(i32, i32) #5\n".to_owned(),
        ),
        (
            "wrapper of two operands",
            wrapper_calls(&[1, 2, 3]),
            BARRIER_TWO_OPERANDS.to_owned(),
        ),
        (
            "wrapper of three operands",
            wrapper_calls(&[1, 2, 3]),
            BARRIER_THREE_OPERANDS.to_owned(),
        ),
        (
            "passed through a call site",
            (1..=3)
                .map(|f| format!("  tail call fastcc void @step(i32 {f})\n"))
                .collect(),
            passed.to_owned(),
        ),
    ]
}

/// `UniformMemory`, `WorkgroupMemory` and `ImageMemory`: the storage classes a barrier's semantics
/// name.
const STORAGE: u32 = 0x40 | 0x100 | 0x800;

/// Each `OpControlBarrier` of module `words`, in order: its execution scope, its memory scope, the
/// storage classes its semantics name ([`STORAGE`]), and whether its order is `AcquireRelease`.
fn control_barriers(words: &[u32]) -> Vec<(u32, u32, u32, bool)> {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::Op;
    use std::collections::BTreeMap;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("the module parses");
    let constants: BTreeMap<u32, u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::Constant)
        .filter_map(|i| match (i.result_id, i.operands.as_slice()) {
            (Some(id), [Operand::Word(v)]) => Some((id, *v)),
            _ => None,
        })
        .collect();
    let value = |o: &Operand| match o {
        Operand::IdScope(id) | Operand::IdMemorySemantics(id) => *constants
            .get(id)
            .unwrap_or_else(|| panic!("%{id} is no 32-bit constant")),
        other => panic!("{other:?} is no scope or semantics"),
    };
    (module.instructions.iter())
        .filter(|i| i.opcode == Op::ControlBarrier)
        .map(|i| {
            let [exec, memory, semantics] = i.operands.as_slice() else {
                panic!("{i:?}");
            };
            let s = value(semantics);
            (value(exec), value(memory), s & STORAGE, s & 0x8 != 0)
        })
        .collect()
}

/// Every committed profile's device under the runtime's policy (`DevicePolicy::default`), by
/// stem; one the policy refuses is left out.
fn runtime_devices() -> Vec<(String, crate::device::Device)> {
    crate::metal::format::tests::committed_descriptions()
        .into_iter()
        .filter_map(|(stem, desc)| {
            let policy = crate::device::DevicePolicy::default();
            Some((
                stem,
                crate::device::Device::from_queries(desc, policy).ok()?,
            ))
        })
        .collect()
}

/// In OpenCL mode an `air.wg.barrier`'s flags are OpenCL's `cl_mem_fence_flags`, as Apple's
/// `cl_kernel.h` defines them: `CLK_LOCAL_MEM_FENCE` (1) orders threadgroup memory
/// (`WorkgroupMemory`, and no `UniformMemory`), `CLK_GLOBAL_MEM_FENCE` (2) device memory
/// (`UniformMemory`) and both (3) both, by every route the flags reach the barrier: a constant, a
/// wrapper of two operands or of three, and a parameter each call site binds. Without the mode the
/// same AIR's flags are Metal's `mem_flags`: 1 is `mem_device` and 2 `mem_threadgroup`. Each
/// barrier is `OpControlBarrier(Workgroup, Workgroup, AcquireRelease | ..)` in the pipeline's
/// module, on every committed profile that takes threadgroup memory, under the runtime's policy.
#[test]
fn an_opencl_mode_barrier_orders_the_memory_its_opencl_flags_name() {
    let b = Budget::standard();
    let devices = runtime_devices();
    let (uniform, workgroup) = (0x40, 0x100);
    let barrier = |storage| (2, 2, storage, true);
    let opencl = [
        barrier(workgroup),
        barrier(uniform),
        barrier(uniform | workgroup),
    ];
    let metal = [
        barrier(uniform),
        barrier(workgroup),
        barrier(uniform | workgroup),
    ];
    let mut compiled = std::collections::BTreeSet::new();
    for (route, calls, defs) in barrier_routes() {
        let Some(k) = function(&barrier_kernel(&calls, &defs), "__entry_b") else {
            return;
        };
        for (stem, dev) in &devices {
            for (open_cl_mode, want) in [(true, &opencl), (false, &metal)] {
                let what = format!("{route}, OpenCL mode {open_cl_mode}, on {stem}");
                let d = descriptor(StageSource::Function(k.clone()), open_cl_mode);
                let p = match dev.compile_compute_pipeline(&d, &b) {
                    Ok(p) => p,
                    Err(e)
                        if crate::spirv::testing::refuses_threadgroup_memory(&e, dev.profile()) =>
                    {
                        continue;
                    }
                    Err(e) => panic!("{what}: {e}"),
                };
                assert_eq!(control_barriers(&p.stage.spirv), want, "{what}");
                compiled.insert(stem.clone());
            }
        }
    }
    for stem in ["amd-780m-radv", "nvidia-rtx50-linux", "lavapipe"] {
        assert!(compiled.contains(stem), "{stem}: {compiled:?}");
    }
}

/// In OpenCL mode a barrier whose flags set a bit `cl_mem_fence_flags` does not name (4, which
/// Metal's `mem_flags` read as `mem_texture`) is refused as an intrinsic outside the modeled set,
/// as a constant and through the wrapper; without the mode the same AIR orders texture memory
/// (`ImageMemory`), on the 780M's profile under the runtime's policy.
#[test]
fn an_opencl_mode_barrier_of_a_flag_opencl_does_not_name_is_refused() {
    let b = Budget::standard();
    let (_, dev) = (runtime_devices().into_iter())
        .find(|(stem, _)| stem == "amd-780m-radv")
        .expect("the 780M's profile");
    let routes = [
        (
            "inline",
            "  tail call void @air.wg.barrier(i32 4, i32 1) #5\n".to_owned(),
            "declare void @air.wg.barrier(i32, i32) #5\n",
        ),
        ("wrapper", wrapper_calls(&[4]), BARRIER_TWO_OPERANDS),
    ];
    for (route, calls, defs) in routes {
        let Some(k) = function(&barrier_kernel(&calls, defs), "__entry_b") else {
            return;
        };
        let refused = dev
            .compile_compute_pipeline(&descriptor(StageSource::Function(k.clone()), true), &b)
            .map(|_| ());
        match refused {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::UnknownIntrinsic, "{route}: {u:?}");
            }
            other => panic!("{route}: {other:?}"),
        }
        let metal = dev
            .compile_compute_pipeline(&descriptor(StageSource::Function(k), false), &b)
            .unwrap_or_else(|e| panic!("{route} without the mode: {e}"));
        assert_eq!(
            control_barriers(&metal.stage.spirv),
            [(2, 2, 0x800, true)],
            "{route} without the mode"
        );
    }
}

/// In OpenCL mode an `air.simdgroup.barrier` keeps Metal's flags: Apple's `cl_kernel.h` declares no
/// barrier of a simdgroup on `cl_mem_fence_flags`, and the simdgroup barrier canonicalization
/// writes itself (an asynchronous copy's wait, `mem_threadgroup`) is Metal's. `mem_threadgroup`
/// (2) orders threadgroup memory (`WorkgroupMemory`) alone in both modes, on the 780M's profile
/// under the runtime's policy.
#[test]
fn an_opencl_mode_simdgroup_barrier_keeps_metals_flags() {
    let b = Budget::standard();
    let (_, dev) = (runtime_devices().into_iter())
        .find(|(stem, _)| stem == "amd-780m-radv")
        .expect("the 780M's profile");
    let calls = "  tail call void @air.simdgroup.barrier(i32 2, i32 4) #5\n";
    let defs = "declare void @air.simdgroup.barrier(i32, i32) #5\n";
    let Some(k) = function(&barrier_kernel(calls, defs), "__entry_b") else {
        return;
    };
    for open_cl_mode in [true, false] {
        let p = dev
            .compile_compute_pipeline(
                &descriptor(StageSource::Function(k.clone()), open_cl_mode),
                &b,
            )
            .unwrap_or_else(|e| panic!("OpenCL mode {open_cl_mode}: {e}"));
        let storage: Vec<u32> = (control_barriers(&p.stage.spirv).into_iter())
            .map(|(_, _, storage, _)| storage)
            .collect();
        assert_eq!(storage, [0x100], "OpenCL mode {open_cl_mode}");
    }
}

/// The barriers our own passes write keep Metal's flags while the program's are read as OpenCL's.
/// Specialization writes no `air.wg.barrier` before it reads the program's flags (an asynchronous
/// copy's wait is a simdgroup barrier); the lockstep pass writes its own after specialization, in
/// Metal's `mem_flags`, where it runs: under the resident-table domains, here on the 780M's
/// profile. The kernel holds barriers of `CLK_LOCAL_MEM_FENCE`, `CLK_GLOBAL_MEM_FENCE` and both,
/// then stores to its `__local` slot again right before it reads it: two threads of one simdgroup
/// share a slot in a threadgroup narrower than 32, and no barrier orders that pair, so the pass
/// inserts one. In the ordered entry each barrier the program wrote orders what OpenCL's flags name,
/// and each the pass inserted what its operand names in Metal's `mem_flags`, threadgroup memory
/// among it.
#[test]
fn an_opencl_mode_kernel_keeps_the_flags_of_the_barriers_we_insert() {
    use crate::air::intrinsics::{AirIntrinsic, MemFlags, Sync};
    use crate::air::ir::{Callee, Const, InstKind, Value};
    use crate::device::DevicePolicy;
    use crate::library::FunctionConstantValues;
    use crate::pipeline::compile::{specialized_bitcode_entry, EntryRef};
    use crate::pipeline::testing::{meter, profile};
    let calls = format!(
        "{}  store float 2.000000e+00, ptr addrspace(3) %pt, align 4\n",
        wrapper_calls(&[1, 2, 3])
    );
    let text = barrier_kernel(&calls, BARRIER_TWO_OPERANDS);
    let bitcode = match metal2vulkan_devtools::llvm_assemble_text(&text) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the module: {why}"),
    };
    let p = profile("amd-780m-radv", DevicePolicy::RESIDENT_TABLES).expect("the 780M's profile");
    let mut inputs = LowerInputs::new();
    inputs.open_cl_mode = true;
    let consts = FunctionConstantValues::defaults();
    let entry = specialized_bitcode_entry(
        &bitcode,
        EntryRef::Name("__entry_b"),
        (&consts, &[], &inputs),
        &p,
        &mut meter(),
    )
    .expect("the ordered entry");
    let body = (entry.module.func(entry.func))
        .and_then(|f| f.body.as_ref())
        .expect("the entry's body");
    let (mut program, mut inserted) = (Vec::new(), Vec::new());
    for (id, inst) in body.insts.iter() {
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        let Callee::Air {
            op: AirIntrinsic::Sync(Sync::Barrier { flags, .. }),
            ..
        } = call.callee
        else {
            continue;
        };
        let raw = match call.args.first() {
            Some(Value::Const(c)) => match entry.module.consts().get(*c).map(|k| &k.value) {
                Some(Const::Int(v)) => *v,
                other => panic!("flags {other:?}"),
            },
            other => panic!("flags {other:?}"),
        };
        if entry.lockstep.inserted(id) {
            inserted.push((raw, flags));
        } else {
            program.push((raw, flags));
        }
    }
    let local = MemFlags {
        threadgroup: true,
        ..MemFlags::default()
    };
    let global = MemFlags {
        device: true,
        ..MemFlags::default()
    };
    let both = MemFlags {
        device: true,
        threadgroup: true,
        ..MemFlags::default()
    };
    assert_eq!(program, [(1, local), (2, global), (3, both)]);
    assert!(!inserted.is_empty(), "the lockstep pass inserted nothing");
    for (raw, flags) in inserted {
        assert_eq!(Some(flags), MemFlags::from_raw(raw), "an inserted barrier");
        assert!(flags.threadgroup, "an inserted barrier: {flags:?}");
    }
}
