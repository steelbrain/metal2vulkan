// metal-std: metal4.0
// Owned fixture: atomics of flags, of 64 bits and of floats, and atomics that lie in structures, in
// lists and behind a pointer a condition picks, in device and in threadgroup memory. What the
// threads leave is the same in whatever order they run: a thread writes what it alone knows, or
// what all of them made, read behind a barrier. A loop that exchanges gives up after 65,536 tries.
// Thread t takes four words of the input (`words`) and writes four words from 4t on. Written for
// this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

#define RELAXED memory_order_relaxed

struct Flags {
    atomic_bool near[32];
    atomic_uint firsts[4];
};

// Eight flags of each memory, each set by four threads: one of them finds it unset.
kernel void ak_flags(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     device atomic_bool *far [[buffer(2)]], threadgroup Flags &flags [[threadgroup(0)]],
                     uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_bool *near = flags.near;
    threadgroup atomic_uint *firsts = flags.firsts;
    atomic_store_explicit(&near[t], (t & 8) != 0, RELAXED);
    atomic_store_explicit(&far[t], (t & 16) != 0, RELAXED);
    atomic_store_explicit(&firsts[t & 3], 0, RELAXED);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    bool was = atomic_exchange_explicit(&near[t & 7], true, RELAXED);
    bool far_was = atomic_exchange_explicit(&far[t & 7], true, RELAXED);
    atomic_fetch_add_explicit(&firsts[0], !was, RELAXED);
    atomic_fetch_add_explicit(&firsts[1], !far_was, RELAXED);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One of the four puts it back.
    bool set = true;
    for (uint i = 0; i < 65536 && set; ++i) {
        if (atomic_compare_exchange_weak_explicit(&near[t & 7], &set, false, RELAXED, RELAXED)) {
            atomic_fetch_add_explicit(&firsts[2], 1, RELAXED);
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint left = 0;
    for (uint i = 0; i < 32; ++i)
        left = left << 1 | (atomic_load_explicit(&near[i], RELAXED) != atomic_load_explicit(&far[i], RELAXED));
    tell(out, t, atomic_load_explicit(&firsts[0], RELAXED) * 100 + atomic_load_explicit(&firsts[1], RELAXED),
         atomic_load_explicit(&firsts[2], RELAXED), left ^ in[0]);
}

struct Bin {
    uint before;
    atomic_uint count;
    atomic_int ends[2];
    ushort2 beside;
    atomic_uint bits[3];
};

template <typename P> static void binned(P bin, uint4 w) {
    atomic_fetch_add_explicit(&bin->count, w.x & 1023, RELAXED);
    atomic_fetch_min_explicit(&bin->ends[0], int(w.y), RELAXED);
    atomic_fetch_max_explicit(&bin->ends[1], int(w.y), RELAXED);
    atomic_fetch_or_explicit(&bin->bits[0], w.z, RELAXED);
    atomic_fetch_and_explicit(&bin->bits[1], w.z, RELAXED);
    atomic_fetch_xor_explicit(&bin->bits[2], w.z, RELAXED);
}

template <typename P> static void emptied(P bin, uint t) {
    bin->before = t;
    bin->beside = ushort2(t, 2 * t);
    atomic_store_explicit(&bin->count, 0, RELAXED);
    atomic_store_explicit(&bin->ends[0], INT_MAX, RELAXED);
    atomic_store_explicit(&bin->ends[1], INT_MIN, RELAXED);
    atomic_store_explicit(&bin->bits[0], 0, RELAXED);
    atomic_store_explicit(&bin->bits[1], ~0u, RELAXED);
    atomic_store_explicit(&bin->bits[2], 0, RELAXED);
}

template <typename P> static uint told(P bin) {
    uint s = bin->before + bin->beside.y;
    s = s * 31 + atomic_load_explicit(&bin->count, RELAXED);
    s = s * 31 + uint(atomic_load_explicit(&bin->ends[0], RELAXED));
    s = s * 31 + uint(atomic_load_explicit(&bin->ends[1], RELAXED));
    for (uint i = 0; i < 3; ++i) s = s * 31 + atomic_load_explicit(&bin->bits[i], RELAXED);
    return s;
}

kernel void ak_structures(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                          device Bin *far [[buffer(2)]], threadgroup Bin *near [[threadgroup(0)]],
                          uint t [[thread_index_in_threadgroup]]) {
    emptied(&far[t], t);
    emptied(&near[t], t + 100);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint4 w = words(in, t);
    binned(&far[t & 3], w);
    binned(&near[w.w & 7], w.yzwx);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    tell(out, t, told(&far[t]), told(&near[t]), 0);
}

// The least and the greatest of 64 bits.
kernel void ak_wide(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                    device atomic_ulong *far [[buffer(2)]], uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    device ulong *plain = reinterpret_cast<device ulong *>(far);
    plain[t] = t & 1 ? 0 : ~0ul;
    threadgroup_barrier(mem_flags::mem_device);
    ulong wide = ulong(w.x) << 32 | w.y;
    atomic_min_explicit(&far[t & 6], wide, RELAXED);
    atomic_max_explicit(&far[(t & 6) + 1], wide, RELAXED);
    atomic_max_explicit(&far[9], ulong(w.z & 1) << 32 | t, RELAXED);
    threadgroup_barrier(mem_flags::mem_device);
    tell(out, t, uint(plain[t]), uint(plain[t] >> 32), 0);
}

// Sums of whole floats, and the greatest by an exchange.
kernel void ak_floats(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      device atomic_float *far [[buffer(2)]], uint t [[thread_index_in_threadgroup]]) {
    device atomic_float *near = far + 32;
    uint4 w = words(in, t);
    atomic_store_explicit(&far[t], 0, RELAXED);
    atomic_store_explicit(&near[t], 0, RELAXED);
    threadgroup_barrier(mem_flags::mem_device);
    atomic_fetch_add_explicit(&far[t & 3], float(w.x & 1023), RELAXED);
    atomic_fetch_sub_explicit(&far[t & 7], float(w.y & 1023) * 0.5f, RELAXED);
    float want = 0, mine = float(w.z & 4095);
    for (uint i = 0; i < 65536 && want < mine; ++i)
        if (atomic_compare_exchange_weak_explicit(&near[t & 3], &want, mine, RELAXED, RELAXED)) break;
    threadgroup_barrier(mem_flags::mem_device);
    tell(out, t, uint(int(atomic_load_explicit(&far[t & 7], RELAXED) * 2)),
         uint(atomic_load_explicit(&near[t & 3], RELAXED)), 0);
}

struct Wanted {
    uint tries;
    uint want[2];
};

// An exchange that keeps what it wants in a structure and in a list, of an atomic a condition picks.
kernel void ak_wanted(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      device atomic_uint *far [[buffer(2)]], threadgroup atomic_uint *near [[threadgroup(0)]],
                      uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    atomic_store_explicit(&far[t], 1, RELAXED);
    atomic_store_explicit(&near[t], 2, RELAXED);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    Wanted wanted = {0, {1, 2}};
    device atomic_uint *one = w.x & 1 ? &far[0] : &far[1];
    threadgroup atomic_uint *two = w.y & 1 ? &near[0] : &near[1];
    bool done = false;
    for (; wanted.tries < 65536 && !done; ++wanted.tries)
        done = atomic_compare_exchange_weak_explicit(one, &wanted.want[0], wanted.want[0] + (w.z & 15), RELAXED, RELAXED);
    done = false;
    for (uint i = 0; i < 65536 && !done; ++i)
        done = atomic_compare_exchange_weak_explicit(two, &wanted.want[w.w & 1], wanted.want[w.w & 1] ^ w.z, RELAXED, RELAXED);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    tell(out, t, atomic_load_explicit(&far[t & 1], RELAXED), atomic_load_explicit(&near[t & 1], RELAXED), done);
}
