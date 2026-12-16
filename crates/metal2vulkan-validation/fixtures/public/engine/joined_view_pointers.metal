// Owned fixture: a struct of a device pointer and a count, which a helper the compiler keeps out of
// line returns, called on one of two pointers as each thread's pick word says: a buffer argument's
// own pointer (`direct`, count 4), or the pointer the argument buffer `held` holds (count 8).
// Metal's compiler joins the two helper results in a phi of the struct. The kernel reads through
// the chosen struct's pointer, so the one value the two pointers are joined into is read on both
// sides: out[t] = pick[t] != 0 ? direct[t % 4] : held.data[t % 8]. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Source {
    device float *data;
};

struct View {
    device float *data;
    uint count;
};

__attribute__((noinline)) View jvp_view(device float *data, uint count) {
    View v;
    v.data = data;
    v.count = count;
    return v;
}

kernel void jvp_views(device float *direct [[buffer(0)]],
                      constant Source &held [[buffer(1)]],
                      constant uint *pick [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      uint t [[thread_position_in_grid]]) {
    View v = pick[t] != 0u ? jvp_view(direct, 4u) : jvp_view(held.data, 8u);
    out[t] = v.data[t % v.count];
}
