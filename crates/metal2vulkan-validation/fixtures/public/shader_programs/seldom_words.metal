// Memory reached through volatile pointers, and memory written behind a discard.
#include <metal_stdlib>
using namespace metal;

struct Named {
    volatile device uint *words;
    volatile device uchar *bytes;
};

// Volatile words and bytes, bound, in threadgroup memory, chosen between two bindings, and named by
// an argument buffer.
kernel void sw_volatile(volatile device uint *bound [[buffer(0)]], constant Named &named [[buffer(1)]],
                        volatile device uint *other [[buffer(2)]], constant uint &pick [[buffer(3)]],
                        volatile threadgroup uint *shared [[threadgroup(0)]],
                        uint i [[thread_position_in_grid]]) {
    volatile device uint *chosen = (pick >> i & 1) ? bound : other;
    const uint first = chosen[i];
    chosen[i] = first + 100;
    shared[i] = named.words[i] * 3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    named.words[i] = shared[i ^ 1] + first;
    named.bytes[i] = uchar(named.bytes[i] + 7);
    volatile thread uint kept[2] = {first, i};
    kept[i & 1] += 5;
    bound[16 + i] = kept[0] * 1000 + kept[1];
}

struct Placed {
    float4 at [[position]];
};

vertex Placed sw_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0, 1)};
}

// A write to memory, a write to a texture and an atomic, each behind a discard that some pixels take.
fragment float4 sw_behind_a_discard(Placed in [[stage_in]], device uint *out [[buffer(0)]],
                                    device atomic_uint *counted [[buffer(1)]],
                                    texture2d<uint, access::write> into [[texture(0)]],
                                    texture2d<float> from [[texture(1)]]) {
    const uint2 at = uint2(in.at.xy);
    constexpr sampler nearest(coord::pixel);
    if (((at.x + at.y) & 1) == 0) {
        discard_fragment();
    }
    out[at.y * 8 + at.x] = at.x + 1;
    into.write(uint4(at, 3, 4), at);
    atomic_fetch_add_explicit(counted, 1, memory_order_relaxed);
    return from.sample(nearest, in.at.xy);
}
