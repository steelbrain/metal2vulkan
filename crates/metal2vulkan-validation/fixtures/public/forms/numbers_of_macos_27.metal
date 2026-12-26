// metal-macos-min: 27.0
// Owned fixture: functions that Metal's compiler calls by other names, or has only, where a library
// is for macOS 27: `frexp` and `ilogb`, and the atomics of `float` in threadgroup memory.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// What a function gives on four lanes, on three and one, and on two.
template <typename T>
static void put(device vec<T, 4> *thread &out, T one, vec<T, 2> two, vec<T, 3> three, vec<T, 4> four) {
    out[0] = four;
    out[1] = vec<T, 4>(three, one);
    out[2] = vec<T, 4>(two, 0, 1);
    out += 3;
}

#define SPLIT(NAME, S, SPACE)                                                                        \
    kernel void NAME(constant S##4 *in [[buffer(0)]], device S##4 *out [[buffer(1)]],                \
                     device int4 *whole [[buffer(2)]]) {                                             \
        S##4 x = in[0];                                                                              \
        int one; int2 two; int3 three; int4 four;                                                    \
        S##2 first = SPACE::frexp(x.xy, two); S##3 second = SPACE::frexp(x.xyz, three);              \
        put(out, SPACE::frexp(x.x, one), first, second, SPACE::frexp(x, four));                      \
        put(whole, one, two, three, four);                                                           \
        put(whole, SPACE::ilogb(x.x), SPACE::ilogb(x.xy), SPACE::ilogb(x.xyz), SPACE::ilogb(x));     \
    }
SPLIT(split_fast, float, metal::fast)
SPLIT(split_precise, float, metal::precise)
SPLIT(split_half, half, metal)

// Thread 0 gives the cells their values, the others each make one call of each function, and
// thread 0 stores what they hold.
kernel void threadgroup_float(threadgroup atomic_float *cells [[threadgroup(0)]],
                              device float *memory [[buffer(0)]], device float *olds [[buffer(1)]],
                              uint t [[thread_position_in_threadgroup]]) {
    if (t == 0)
        for (uint i = 0; i < 6; i++) atomic_store_explicit(cells + i, memory[i], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t != 0) {
        olds += 4 * (t - 1);
        float v = t + 6;
        olds[0] = atomic_load_explicit(cells + 0, memory_order_relaxed);
        atomic_store_explicit(cells + 1, v, memory_order_relaxed);
        olds[1] = atomic_exchange_explicit(cells + 2, v, memory_order_relaxed);
        for (uint tries = 0; tries < 16; tries++) {
            float expected = 1000;
            if (atomic_compare_exchange_weak_explicit(cells + 3, &expected, v, memory_order_relaxed, memory_order_relaxed)) break;
        }
        olds[2] = atomic_fetch_add_explicit(cells + 4, v, memory_order_relaxed);
        olds[3] = atomic_fetch_sub_explicit(cells + 5, v, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0)
        for (uint i = 0; i < 6; i++) memory[i] = atomic_load_explicit(cells + i, memory_order_relaxed);
}
