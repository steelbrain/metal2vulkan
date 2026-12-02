// Owned fixture: a sampler and a texture loaded from argument buffers (heap handles), passed by
// value to a thread struct's constructor, which stores each as a pointer into its field; a
// function the compiler keeps out of line takes the struct by reference. The stores stay in the
// module because the call may read any field; once the call is inlined, the struct is a
// forwarding cell whose every access is visible.
// - `parked_heap_handles`: no instruction reads the handle fields back, so their stores are
//   unobserved.
// - `parked_heap_handles_read`: the callee samples through the parked handles, so they are read
//   back from the cell.
// - `parked_heap_handles_copied`: the struct is copied whole into a second one before the first
//   is written again, and the callee samples through the copy's handles, so the parked handles
//   are read through the copy.
// Loop-free.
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
    sampler s;
    texture2d<float> t;
    Parked(float4 v, sampler s, texture2d<float> t) : v(v), s(s), t(t) {}
};

// Writes and reads the value field alone.
__attribute__((noinline)) static float4 scale(thread Parked &p) {
    p.v *= 2.0f;
    return p.v;
}

// Writes the value field and samples through the handle fields.
__attribute__((noinline)) static float4 look(thread Parked &p) {
    p.v *= 2.0f;
    return p.v + p.t.sample(p.s, float2(0.5f), level(0.0f));
}

kernel void parked_heap_handles(const device ParkedSamplers &samplers [[buffer(28)]],
                                const device ParkedTextures &textures [[buffer(29)]],
                                device float4 *out [[buffer(0)]],
                                uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    out[gid] = scale(p);
}

kernel void parked_heap_handles_read(const device ParkedSamplers &samplers [[buffer(28)]],
                                     const device ParkedTextures &textures [[buffer(29)]],
                                     device float4 *out [[buffer(0)]],
                                     uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    out[gid] = look(p);
}

kernel void parked_heap_handles_copied(const device ParkedSamplers &samplers [[buffer(28)]],
                                       const device ParkedTextures &textures [[buffer(29)]],
                                       device float4 *out [[buffer(0)]],
                                       uint gid [[thread_position_in_grid]]) {
    Parked p(float4(float(gid)), samplers.s, textures.t);
    Parked q = p;
    float4 a = scale(p);
    out[gid] = a + look(q);
}
