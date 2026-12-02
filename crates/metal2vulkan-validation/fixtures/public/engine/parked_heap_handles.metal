// Owned fixture: a sampler and a texture loaded from argument buffers (heap handles), passed by
// value to a thread struct's constructor, which stores each as a pointer into its field. The
// struct also holds an array of rows and an array of weights that a loop writes at an index only
// the run knows, and a function the compiler keeps out of line takes it by reference. The stores
// stay in the module because the call may read any field.
// - `parked_heap_handles`: the callee reads a weight at an index only the run knows; no
//   instruction reads the handle fields back, and the kernel samples through the handles it
//   loaded, not the parked ones.
// - `parked_heap_handles_read`: the callee samples through the parked handles, so they are read
//   back from the struct.
// - `parked_heap_handles_copied`: the struct is copied whole into a second one before the first
//   is written again, and the callee samples through the copy's handles, so the parked handles
//   are read through the copy.
// - `parked_heap_handles_stepped`: the callee takes the address of a weight at an index only the
//   run knows and reads the weight after it through that address.
#include <metal_stdlib>
using namespace metal;

struct ParkedSamplers {
    sampler s;
};

struct ParkedTextures {
    texture2d<float> t;
};

struct Parked {
    float4 v;
    int4 rows[4];
    float w[4];
    sampler s;
    texture2d<float> t;
    Parked(float4 v, sampler s, texture2d<float> t) : v(v), s(s), t(t) {}
};

// Writes the first `n` rows and weights, each at an index only the run knows.
static void fill(thread Parked &p, uint n) {
    for (uint i = 0; i < n; i++) {
        p.rows[i & 3] = int4(int(i));
        p.w[i & 3] = float(i);
    }
}

// Writes the value field and reads it with a row and a weight.
__attribute__((noinline)) static float4 scale(thread Parked &p, uint n) {
    p.v *= 2.0f;
    return p.v + float4(p.rows[1]) + p.w[n & 3];
}

// Writes the value field and samples through the handle fields.
__attribute__((noinline)) static float4 look(thread Parked &p, uint n) {
    p.v *= 2.0f;
    return p.v + p.w[n & 3] + p.t.sample(p.s, float2(0.5f), level(0.0f));
}

// Reads the weight after the one at a run-time index, through that one's address.
__attribute__((noinline)) static float4 stepped(thread Parked &p, uint n) {
    thread float *e = &p.w[n & 1];
    p.v *= 2.0f;
    return p.v + e[2];
}

kernel void parked_heap_handles(const device ParkedSamplers &samplers [[buffer(28)]],
                                const device ParkedTextures &textures [[buffer(29)]],
                                device float4 *out [[buffer(0)]],
                                constant uint &n [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    fill(p, n);
    out[gid] = scale(p, n) + textures.t.sample(samplers.s, float2(0.5f), level(0.0f));
}

kernel void parked_heap_handles_read(const device ParkedSamplers &samplers [[buffer(28)]],
                                     const device ParkedTextures &textures [[buffer(29)]],
                                     device float4 *out [[buffer(0)]],
                                     constant uint &n [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    fill(p, n);
    out[gid] = look(p, n);
}

kernel void parked_heap_handles_copied(const device ParkedSamplers &samplers [[buffer(28)]],
                                       const device ParkedTextures &textures [[buffer(29)]],
                                       device float4 *out [[buffer(0)]],
                                       constant uint &n [[buffer(1)]],
                                       uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    fill(p, n);
    Parked q = p;
    float4 a = scale(p, n);
    out[gid] = a + look(q, n);
}

kernel void parked_heap_handles_stepped(const device ParkedSamplers &samplers [[buffer(28)]],
                                        const device ParkedTextures &textures [[buffer(29)]],
                                        device float4 *out [[buffer(0)]],
                                        constant uint &n [[buffer(1)]],
                                        uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    fill(p, n);
    out[gid] = stepped(p, n) + textures.t.sample(samplers.s, float2(0.5f), level(0.0f));
}
