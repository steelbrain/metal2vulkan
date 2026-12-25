// Owned fixture: the kernels the conformance cases of resources, argument buffers and compute state
// run: words copied and filled, texels written and read, an argument buffer that holds pointers and
// textures and is itself copied by a kernel, a chain of pointers, constants of 4 KiB, threadgroup
// memory passed between threads, the sizes of SIMD groups, a threadgroup's depth, and a texture
// read where none is bound. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

// out[i] = in[i] * k.x + k.y.
kernel void arp_words(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                      constant uint2 &k [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * k.x + k.y;
}

// Texel (x, y) of an 8-wide texture takes (y * 8 + x) * k.x + k.y.
kernel void arp_fill(texture2d<uint, access::write> t [[texture(0)]],
                     constant uint2 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    t.write(uint4((p.y * 8u + p.x) * k.x + k.y), p);
}

// The texel under each thread, as a word.
kernel void arp_texels(texture2d<uint, access::read> t [[texture(0)]],
                       device uint *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * 8u + p.x] = t.read(p).x;
}

// Each texel takes itself times k.x plus k.y.
kernel void arp_step(texture2d<uint, access::read_write> t [[texture(0)]],
                     constant uint2 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    t.write(uint4(t.read(p).x * k.x + k.y), p);
}

// Three links of a chain, 16 bytes each, the last one's first 8 unread.
struct ArpThird {
    ulong unread;
    uint value;
};

struct ArpSecond {
    const device ArpThird *next;
    uint value;
};

struct ArpFirst {
    const device ArpSecond *next;
    uint value;
};

// What an argument buffer holds: two pointers, the second to a chain of links, a texture read, a
// texture written, and a number.
struct ArpHeld {
    device uint *out;
    const device ArpFirst *first;
    texture2d<uint, access::read> from;
    texture2d<uint, access::write> to;
    uint added;
};

// out[i] = the texel under the thread + the third link's value + the number; the written texture
// takes twice that.
kernel void arp_held(constant ArpHeld &held [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    uint value = held.from.read(p).x + held.first->next->next->value + held.added;
    held.out[p.y * 8u + p.x] = value;
    held.to.write(uint4(value * 2u), p);
}

// An argument buffer written by a thread: the members of another, the number one more.
kernel void arp_hand_on(device ArpHeld &to [[buffer(0)]], const device ArpHeld &from [[buffer(1)]]) {
    to.out = from.out;
    to.first = from.first;
    to.from = from.from;
    to.to = from.to;
    to.added = from.added + 1u;
}

// 1,024 words of constants, each written plus its place.
kernel void arp_constants(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = in[i] + i;
}

// Each thread leaves a word in threadgroup memory and takes the next thread's.
kernel void arp_passed(device uint *out [[buffer(0)]], threadgroup uint *held [[threadgroup(0)]],
                       constant uint &first [[buffer(1)]], uint i [[thread_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]],
                       uint threads [[threads_per_threadgroup]]) {
    held[lane] = first + i * 3u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = held[(lane + 1u) % threads];
}

// Four words a thread: how many threads its SIMD group runs, the threads it says it has, its
// thread's place in it, and its place in the threadgroup.
kernel void arp_lanes(device uint4 *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                      uint threads [[threads_per_simdgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint group [[simdgroup_index_in_threadgroup]]) {
    out[i] = uint4(simd_sum(1u), threads, lane, group);
}

// A threadgroup's depth: each thread's z, and the size it reads.
kernel void arp_depth(device uint2 *out [[buffer(0)]],
                      uint3 p [[thread_position_in_threadgroup]],
                      uint3 threads [[threads_per_threadgroup]]) {
    out[p.z] = uint2(p.z * 5u + 1u, threads.z);
}

// Reads of a texture that is bound and of two that are not, and a write of a third.
kernel void arp_unbound(texture2d<float> bound [[texture(0)]], texture2d<float> nil [[texture(1)]],
                        texture2d<float> never [[texture(2)]],
                        texture2d<float, access::write> nowhere [[texture(3)]],
                        device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    nowhere.write(float4(1.0), uint2(i, 0u));
    out[0] = pack_float_to_unorm4x8(bound.read(uint2(0u)));
    out[1] = pack_float_to_unorm4x8(nil.read(uint2(0u)));
    out[2] = pack_float_to_unorm4x8(nil.sample(nearest, float2(0.5), level(0.0)));
    out[3] = pack_float_to_unorm4x8(never.read(uint2(0u)));
    out[4] = pack_float_to_unorm4x8(never.sample(nearest, float2(0.5), level(0.0)));
    out[5] = is_null_texture(bound) ? 1u : 0u;
    out[6] = is_null_texture(nil) ? 1u : 0u;
    out[7] = is_null_texture(never) ? 1u : 0u;
}
