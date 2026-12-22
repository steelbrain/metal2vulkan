// metal-std: macos-metal2.3
// metal-macos-min: 11.0
// air-rename: _Z8rfs_copymPU14MTLthreadgroupvmmDv2_mPU9MTLdeviceKvmmDv2_lS4_i air.simdgroup_async_copy_2d.p3i8.p1i8
// air-rename: _Z8rfs_waitiPP9rfs_event air.wait_simdgroup_events
// Owned fixture: the asynchronous 2D copy as Metal 2.3 declares it, with one number before the
// destination, the element's size, where a later compile states the element's alignment after it
// (`rfs_async_copy`). This source declares `rfs_copy` and `rfs_wait` and never defines them, and
// the directives above rename every call to the intrinsics in both companions
// (scripts/regen-air-fixtures).
#include <metal_stdlib>
using namespace metal;

struct rfs_event;
thread rfs_event *rfs_copy(ulong size, threadgroup void *dst, ulong dst_epr, ulong dst_stride,
                           ulong2 dst_tile, const device void *src, ulong src_epr,
                           ulong src_stride, long2 src_tile, long2 offset, int clamp);
void rfs_wait(int n, thread rfs_event **events);

#define TG_BYTES 4096

// One threadgroup fills TG_BYTES of threadgroup memory with 0xee, then every simdgroup copies the
// tile `p` describes into it, in elements of `T` through pointers to `M`, and waits:
// p: [0] dst_epr [1] dst_stride [2, 3] dst_tile [4] src_epr [5] src_stride [6, 7] src_tile
// [8, 9] offset [10] dst byte offset [11] src byte offset [12] the byte offset between the
// simdgroups' destinations.
// out: the TG_BYTES / 4 words of threadgroup memory after a threadgroup barrier.
template <typename T, typename M>
static void copy_kernel(threadgroup M *tg, device const M *src, device uint *out,
                        constant long *p, uint lid, uint sg, uint ntg) {
  for (uint i = lid; i < TG_BYTES / sizeof(M); i += ntg) {
    tg[i] = M(0xeeeeeeeeu);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong dst_off = ulong(p[10] + long(sg) * p[12]) / sizeof(M);
  ulong src_off = ulong(p[11]) / sizeof(M);
  thread rfs_event *ev = rfs_copy(sizeof(T), (threadgroup void *)(tg + dst_off), ulong(p[0]),
                                  ulong(p[1]), ulong2(ulong(p[2]), ulong(p[3])),
                                  (const device void *)(src + src_off), ulong(p[4]), ulong(p[5]),
                                  long2(p[6], p[7]), long2(p[8], p[9]), 0);
  rfs_wait(1, &ev);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint *t = (threadgroup uint *)tg;
  for (uint i = lid; i < TG_BYTES / 4; i += ntg) {
    out[i] = t[i];
  }
}

kernel void rfs_async_copy_sized_1(device const uchar *src [[buffer(0)]],
                                   device uint *out [[buffer(1)]], constant long *p [[buffer(2)]],
                                   uint lid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint ntg [[threads_per_threadgroup]]) {
  threadgroup uchar tg[TG_BYTES];
  copy_kernel<uchar>(tg, src, out, p, lid, sg, ntg);
}

kernel void rfs_async_copy_sized_2(device const uchar *src [[buffer(0)]],
                                   device uint *out [[buffer(1)]], constant long *p [[buffer(2)]],
                                   uint lid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint ntg [[threads_per_threadgroup]]) {
  threadgroup uchar tg[TG_BYTES];
  copy_kernel<ushort>(tg, src, out, p, lid, sg, ntg);
}

kernel void rfs_async_copy_sized_4(device const uchar *src [[buffer(0)]],
                                   device uint *out [[buffer(1)]], constant long *p [[buffer(2)]],
                                   uint lid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint ntg [[threads_per_threadgroup]]) {
  threadgroup uchar tg[TG_BYTES];
  copy_kernel<uint>(tg, src, out, p, lid, sg, ntg);
}

// The same copy of words through pointers to words, whose addresses are multiples of 4.
kernel void rfs_async_copy_sized_words(device const uint *src [[buffer(0)]],
                                       device uint *out [[buffer(1)]],
                                       constant long *p [[buffer(2)]],
                                       uint lid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint ntg [[threads_per_threadgroup]]) {
  threadgroup uint tg[TG_BYTES / 4];
  copy_kernel<uint>(tg, src, out, p, lid, sg, ntg);
}
