// Owned fixture: what the threads of a quadgroup give one another, in a kernel and in a fragment
// function. Read by the conformance suite's `quiet_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

// Threadgroups of 16, each quadgroup whole. A shuffle that would leave the quadgroup takes the
// filling, and one without a filling stays inside.
kernel void sq_quads(device uint4 *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     uint i [[thread_position_in_grid]],
                     uint q [[thread_index_in_quadgroup]]) {
    const uint x = in[i], y = in[i + 16];
    device uint4 *o = out + 7 * i;
    o[0] = uint4(quad_shuffle_rotate_down(x, 1), quad_shuffle_rotate_up(x, 1),
                 quad_shuffle_and_fill_down(x, y, 1), quad_shuffle_and_fill_up(x, y, 2));
    o[1] = uint4(quad_shuffle_and_fill_down(x, y, 1, 2), quad_shuffle_and_fill_up(x, y, 1, 2),
                 quad_broadcast_first(x), quad_shuffle(x, ushort(3 - q)));
    o[2] = uint4(quad_shuffle_xor(x, 3), quad_and(x), quad_or(x), quad_xor(x));
    o[3] = uint4(quad_sum(x & 0xffff), quad_product(x & 15), quad_min(x), quad_max(x));
    o[4] = uint4(quad_prefix_inclusive_sum(x & 0xffff), quad_prefix_exclusive_sum(x & 0xffff),
                 quad_prefix_inclusive_product(x & 7), quad_prefix_exclusive_product(x & 7));
    uint odd = 9, first = 7;
    if (q & 1) {
        odd = quad_broadcast_first(x);
        first = quad_is_first() ? 1 : 0;
    }
    o[5] = uint4(odd, first, quad_all((x & 1) != 0) ? 1 : 0, quad_any((x & 1) != 0) ? 1 : 0);
    o[6] = as_type<uint4>(quad_sum(int4(int(x & 255) - 128, 1, int(q), -3)));
}

vertex float4 sq_covers(uint v [[vertex_id]]) {
    return float4(float(v & 1) * 4 - 1, float(v >> 1) * 4 - 1, 0, 1);
}

struct Drawn {
    float4 first [[color(0)]];
    float4 second [[color(1)]];
};

// The pixels of a target 4 by 4: each quad is whole.
fragment Drawn sq_drawn(float4 position [[position]], uint q [[thread_index_in_quadgroup]],
                        constant uint &by [[buffer(0)]]) {
    const float x = floor(position.x) + 4 * floor(position.y);
    const float down = quad_shuffle_down(x, ushort(by)), up = quad_shuffle_up(x, ushort(by));
    return {float4(float(q), quad_shuffle_xor(x, 3), quad_sum(x), quad_broadcast(x, 2)),
            float4(quad_broadcast_first(x), q + by < 4 ? down : -1, q >= by ? up : -1,
                   quad_prefix_inclusive_sum(x))};
}
