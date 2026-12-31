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

use crate::budget::{Budget, Meter};
use crate::error::{DescriptorError, Error, Feature, LowerFamily};
use crate::library::Library;
use crate::lower::select::LowerInputs;
use crate::metal::{BindingAccess, BindingType, DataType};
use crate::pipeline::compile::{compile_stage_from, InputsFrom, StageEntries};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::reflection::{Binding, BufferBinding};

use crate::pipeline::testing::device;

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

/// The kernel's function.
fn kernel() -> FunctionDescriptor {
    function(MODULE, "__entry_k")
}

/// Function `entry` of the module `text`.
fn function(text: &str, entry: &str) -> FunctionDescriptor {
    let bitcode = metal2vulkan_devtools::llvm_assemble_text(text);
    let lib = Library::from_air(&bitcode).expect("library");
    FunctionDescriptor::new(lib.function(entry).expect("the function"))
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
    let k = kernel();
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
        rows(&descriptor(StageSource::Function(k), false)),
        [
            buffer("a", 0, BindingAccess::ReadOnly, 4, 4, float),
            buffer("c", 1, BindingAccess::ReadWrite, 4, 4, float),
            tmp,
            buffer("n", 2, BindingAccess::ReadOnly, 4, 4, DataType::UInt),
        ]
    );
}

/// A vector of 8 or 16, a `double` and a pointer to `void` reflect as Metal answers them on an M3 Max
/// (macOS 27.0.1, the conformance crate's probe `opencl_kernel_forms.m`): the first by data types no
/// header declares, the last of size 0, alignment 0 (4 of a `__constant` one) and data type 0.
#[test]
fn an_opencl_mode_pipeline_reflects_wide_double_and_untyped_arguments() {
    use metal2vulkan_devtools::opencl_arguments::{arguments, module, retyped};
    let types = [
        ("float8", Some((32, 32))),
        ("uchar16", Some((16, 16))),
        ("double", Some((8, 8))),
        ("double3", Some((32, 32))),
        ("half16", Some((32, 32))),
        ("void", None),
        ("ulong16", Some((128, 128))),
        ("void", None),
    ];
    let text = retyped(&module(&arguments(6, 2)), &types);
    let k = function(&text, "__entry_many");
    let answers: Vec<_> = (rows(&descriptor(StageSource::Function(k), true))
        .iter()
        .take(8))
    .map(|(_, _, index, _, _, buffer)| {
        let (size, align, ty) = buffer.expect("a buffer");
        (*index, size, align, ty.as_raw())
    })
    .collect();
    let want = [
        (3, 32, 32, 93),
        (4, 16, 16, 108),
        (5, 8, 8, 89),
        (6, 32, 32, 91),
        (7, 32, 32, 96),
        (8, 0, 0, 0),
        (9, 128, 128, 112),
        (10, 0, 4, 0),
    ];
    assert_eq!(answers, want);
}

/// In OpenCL mode the kernel compiles, its key apart from the plain one's, and its artifact
/// records the mode; a compiled kernel serves only a pipeline of the mode it was compiled in
/// (`InvalidDescriptor(OpenClMode)`). Without the mode, `get_global_offset` and `get_work_dim`
/// have no value to read, and the compile refuses them, as Metal refuses a plain pipeline of the
/// kernel.
#[test]
fn an_opencl_mode_kernel_compiles_in_its_mode_alone() {
    let k = kernel();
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
/// (size 8, alignment 4 for `struct { float; int; }`). It says that it is passed by value, as the
/// kernel's own reflection does, and a pointer does not. The kernel compiles.
#[test]
fn an_opencl_mode_argument_by_value_reflects_as_a_constant_buffer_of_its_type() {
    let v = function(BY_VALUE, "__entry_v");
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
    let by_value = |bindings: &[Binding]| -> Vec<String> {
        (bindings.iter())
            .filter(|b| b.buffer().is_some_and(BufferBinding::is_by_value))
            .map(|b| b.name().to_owned())
            .collect()
    };
    let d = descriptor(StageSource::Function(v.clone()), true);
    let pipeline = d.reflection(&Budget::standard()).expect("reflection");
    assert_eq!(by_value(pipeline.bindings()), ["k", "s"]);
    let own = (v
        .function
        .reflection(&Budget::standard())
        .expect("reflection"))
    .expect("a kernel's");
    assert_eq!(by_value(own.bindings()), ["k", "s"]);
    let constant =
        (own.bindings().iter()).map(|b| b.buffer().is_some_and(BufferBinding::is_constant));
    assert_eq!(constant.collect::<Vec<_>>(), [false, true, true]);
    // A stage compiled from a decode its library's entries share, as a runtime's device compiles
    // every one, says it too: the code it copies has no metadata.
    let mut inputs = LowerInputs::new();
    inputs.open_cl_mode = true;
    let compiled = compile_stage_from(
        &v,
        device("moltenvk-m3").profile(),
        InputsFrom::Given(&inputs),
        &StageEntries::new(),
        &mut Meter::new(&Budget::standard()),
    )
    .expect("compiled from a shared decode");
    let made = descriptor(StageSource::Compiled(compiled), true);
    let made = made.reflection(&Budget::standard()).expect("reflection");
    assert_eq!(by_value(made.bindings()), ["k", "s"]);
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
    let f = function(IMAGES, "__entry_images");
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
    let (wg, k) = (function(WG, "__entry_wg"), kernel());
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
    let k = function(LINES, "__entry_lines");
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
/// OpenCL binds for it, with no variant: `__entry_lr`
/// compiles and passes L3 on every profile the identity domains derive, its images the sampled
/// float 2D and 2D-array classes' elements. On the CPU interpreter, over a 2D texture of 4 × 1 at
/// element 3 and a 2D array of 4 × 1 and two layers at element 5, `o[0]` is texel 2 of the
/// first's row and `o[1]` texel 1 of the second's layer 1. A 1D texture bound there is the
/// consumer's refusal (the runtime's `Gap::OpenClLineTexture`).
#[test]
fn an_opencl_mode_kernels_1d_images_read_their_2d_textures_under_the_identity_domains() {
    use super::engine_word_phases::{bounds_word, identity_profiles, slot_word};
    use crate::lower::dispatch::region_bytes;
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
    let bitcode = metal2vulkan_devtools::llvm_assemble_text(LINE_READS);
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
        let push = super::identity_harness::push_block(&plan, |field| match field {
            PushField::SlotGuestBase(s) => {
                let word = match (s.class, s.index) {
                    (SlotClass::Texture, 0) => u64::from(A),
                    (SlotClass::Texture, 1) => u64::from(B),
                    (SlotClass::Buffer, HIDDEN) => slot_word(OUT),
                    _ => panic!("{stem}: unexpected slot {s:?}"),
                };
                Some(word.to_le_bytes().to_vec())
            }
            PushField::SlotBounds(_) => Some(bounds_word(32, 0).to_vec()),
            PushField::DispatchRegion => Some(
                region_bytes([0; 3], [1; 3], [1; 3])
                    .expect("packs")
                    .to_vec(),
            ),
            _ => None,
        });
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
        let k = function(HALF_STORES, entry);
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

/// Every committed profile's device, by stem; one `Device::from_queries` refuses is left out.
fn runtime_devices() -> Vec<(String, crate::device::Device)> {
    crate::metal::format::tests::committed_descriptions()
        .into_iter()
        .filter_map(|(stem, desc)| Some((stem, crate::device::Device::from_queries(desc).ok()?)))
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
        let k = function(&barrier_kernel(&calls, &defs), "__entry_b");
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
        let k = function(&barrier_kernel(&calls, defs), "__entry_b");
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
    let k = function(&barrier_kernel(calls, defs), "__entry_b");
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

/// The pipeline of OpenCL mode of the kernel of `pointers` pointers and `values` values
/// (`metal2vulkan_devtools::opencl_arguments`).
fn many(pointers: usize, values: usize) -> ComputePipelineDescriptor {
    use metal2vulkan_devtools::opencl_arguments::{arguments, module};
    let f = function(&module(&arguments(pointers, values)), "__entry_many");
    descriptor(StageSource::Function(f), true)
}

/// A kernel of OpenCL mode takes its buffer arguments at plain indices however many there are, as
/// its AIR states them: 3 past each argument's own, past Metal's 31 included. It compiles for
/// every kind of device, one that binds a kernel's buffers and one that addresses them, and
/// reaches every slot past the table at its address: set 0 binds slots of the table alone. The
/// limit is 1,024 arguments, and one more is `AbiError::SlotPastTable`, which a plain pipeline
/// answers past 31.
#[test]
fn an_opencl_mode_kernel_takes_arguments_past_metals_buffer_table() {
    use crate::air::error::{AbiError, InputErrorKind};
    use crate::pipeline::sym::{PushField, SlotClass};
    use crate::pipeline::BindingSource;
    let b = Budget::standard();
    let mut forms = [0; 2];
    for stem in [
        "moltenvk-m3",
        "lavapipe",
        "amd-780m-radv",
        "nvidia-rtx50-linux",
        "intel-irisxe-anv",
    ] {
        let dev = device(stem);
        let binds = dev.profile().binds_kernel_buffers();
        forms[usize::from(binds)] += 1;
        for (pointers, values) in [
            (28, 0),
            (29, 0),
            (31, 0),
            (32, 0),
            (36, 0),
            (2, 34),
            (200, 56),
        ] {
            let what = format!("{stem}: {pointers} pointers, {values} values");
            let d = many(pointers, values);
            let own = rows(&d)
                .iter()
                .filter(|(name, ..)| name.starts_with('a'))
                .map(|(_, _, index, ..)| *index)
                .collect::<Vec<_>>();
            let want: Vec<u32> = (3..3 + (pointers + values) as u32).collect();
            assert_eq!(own, want, "{what}: reflected indices");
            let made = (dev.compile_compute_pipeline(&d, &b))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let slots = &made.interface.slots;
            for index in want {
                assert!(
                    slots
                        .keys()
                        .any(|s| s.class == SlotClass::Buffer && s.index == index),
                    "{what}: slot {index} is no slot of the interface"
                );
            }
            let bound: Vec<u32> = (made.layout.sets.iter())
                .filter(|set| set.set == 0)
                .flat_map(|set| &set.bindings)
                .filter_map(|binding| match binding.source {
                    BindingSource::Buffer(slot) => Some(slot.index),
                    _ => None,
                })
                .collect();
            assert_eq!(!bound.is_empty(), binds, "{what}: {bound:?}");
            assert!(bound.iter().all(|&slot| slot < 31), "{what}: {bound:?}");
            let addressed = |index: u32| {
                (made.interface.push.iter().flat_map(|p| &p.fields))
                    .any(|f| matches!(f.field, PushField::SlotGuestBase(s) if s.index == index))
            };
            for index in 31..3 + (pointers + values) as u32 {
                assert!(addressed(index), "{what}: slot {index} has no address");
            }
        }
    }
    println!("devices that address and that bind a kernel's buffers: {forms:?}");
    assert!(forms[0] > 0 && forms[1] > 0, "{forms:?}");
    let dev = device("moltenvk-m3");
    let compiled = |d: &ComputePipelineDescriptor| dev.compile_compute_pipeline(d, &b).map(|_| ());
    let past = |d: &ComputePipelineDescriptor| match compiled(d) {
        Err(Error::InvalidInput(e)) => e.kind == InputErrorKind::Abi(AbiError::SlotPastTable),
        other => panic!("{other:?}"),
    };
    assert_eq!(compiled(&many(1, 1023)), Ok(()));
    assert!(past(&many(1, 1024)));
    let mut plain = many(32, 0);
    plain.open_cl_mode_enabled = false;
    assert!(past(&plain));
}

/// A kernel that reads 200 buffers in turn loads each one's address and limit from the parameter
/// block where it reads the buffer, not all at its top, where a driver would hold them in
/// registers it does not have.
#[test]
fn a_kernel_of_many_buffers_loads_each_address_where_it_reads_the_buffer() {
    use metal2vulkan_devtools::opencl_arguments::fold_module;
    for stem in ["lavapipe", "amd-780m-radv", "nvidia-rtx50-linux"] {
        let f = function(&fold_module(200, false), "__entry_many");
        let d = descriptor(StageSource::Function(f), true);
        let made = (device(stem).compile_compute_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|error| panic!("{stem}: {error}"));
        let insts = crate::pipeline::testing::spirv_insts(&made.stage.spirv);
        let load = crate::spv::Op::Load as u32;
        // A line of the block is a load aligned to 16; a word of a buffer, one aligned to 4.
        let mut held = 0i32;
        let mut most = 0;
        let mut lines = 0;
        for inst in insts.iter().filter(|inst| inst[0] & 0xFFFF == load) {
            match inst.get(5) {
                Some(16) => (held, lines) = (held + 1, lines + 1),
                Some(4) => held -= 1,
                _ => {}
            }
            most = most.max(held);
        }
        assert!(lines >= 169, "{stem}: {lines} lines of the block");
        assert!(most <= 34, "{stem}: {most} lines loaded ahead of the reads");
    }
}
