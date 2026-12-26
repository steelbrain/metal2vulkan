// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: structs that hold pointers of no named address space, copied whole, inside another
// struct, and reached through a pointer that was null first. Read by the conformance
// suite's `words_and_slots` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Held {
    const float *a;
    const float *b;
    const float *c;
    uint n;
};

struct Both {
    Held of[2];
    float beside[3];
};

// 1 for device memory, 2 for the thread's, 3 for the threadgroup's, 4 for none.
__attribute__((noinline)) float space(const float *p) {
    return is_device_addrspace(p)        ? 1.0f
           : is_thread_addrspace(p)      ? 2.0f
           : is_threadgroup_addrspace(p) ? 3.0f
                                         : 4.0f;
}

__attribute__((noinline)) float told(thread const Held &r, uint k) {
    return r.a[k] + 10 * space(r.b) + 100 * space(r.c) + 1000 * r.n;
}

__attribute__((noinline)) void filled(thread Held &r, const float *a, const float *b, uint n) {
    r.a = a;
    r.b = b;
    r.c = nullptr;
    r.n = n;
}

kernel void gs_copied(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    float local[2] = {float(t), float(t) + 1};
    Held r;
    filled(r, in, local, t);
    Held q;
    q = r;
    if (t & 1) {
        q.c = local;
    }
    Both both = {};
    both.of[1] = q;
    both.of[0] = r;
    Both again = both;
    out[t] = told(again.of[1], t & 1) + 0.25f * told(again.of[0], 0);
}

struct Teller {
    thread Held *of;
    device float *out;
    uint t;
    void operator()(uint k) const;
};

__attribute__((noinline)) void Teller::operator()(uint k) const {
    out[k] = of->a[t & 1] + 10 * space(of->b);
}

kernel void gs_reached(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    float local[2] = {float(t), float(t) + 1};
    Held r = {in, local, nullptr, t};
    Teller teller;
    teller.of = nullptr;
    teller.out = out + 2 * t;
    teller.t = t;
    if (in[t] >= 0) {
        teller.of = &r;
    }
    teller(1);
}
