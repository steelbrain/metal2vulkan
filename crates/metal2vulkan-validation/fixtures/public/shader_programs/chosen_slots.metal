// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: structs of pointers of no named address space, an empty or a filled one returned
// by a function, and one of an array chosen by a word. Read by the conformance suite's
// `refused_constants` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Held {
    const float *a;
    const float *b;
    const float *c;
    uint n;
};

// 1 for device memory, 2 for the thread's, 3 for the threadgroup's, 4 for none.
__attribute__((noinline)) float space(const float *p) {
    return is_device_addrspace(p)        ? 1.0f
           : is_thread_addrspace(p)      ? 2.0f
           : is_threadgroup_addrspace(p) ? 3.0f
                                         : 4.0f;
}

__attribute__((noinline)) Held made(const float *a, uint n) {
    if (n > 2) {
        return Held{};
    }
    return Held{a, a + 1, nullptr, n};
}

kernel void cs_returned(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    Held q = made(in, t);
    out[t] = space(q.a) + 10 * space(q.b) + 100 * q.n;
}

__attribute__((noinline)) float told(thread const Held &r, uint k) {
    return r.a[k] + 10 * space(r.b) + 100 * space(r.c) + 1000 * r.n;
}

kernel void cs_chosen(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                      constant uint *pick [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    float own[2] = {float(t), float(t) + 1};
    Held held[3] = {{in, own, nullptr, t}, {own, in, nullptr, 1}, {in + 1, nullptr, own, 2}};
    Held one = held[pick[t] % 3];
    out[t] = told(one, t & 1);
}
