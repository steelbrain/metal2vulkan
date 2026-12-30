// Arrays of pointers taken by a reference of no length, in the constant and the device space. The
// compiler states the size of one pointer beside the members of what the pointer leads to, so the
// structs here are larger than a pointer. Every element behind every pointer holds numbers of its
// own. The `.air` beside the text is kept because only its pointers have types.
#include <metal_stdlib>
using namespace metal;

struct Wide {
    uint4 key;
    uint load;
    uint tail[3];
};

struct Held {
    constant Wide *wide;
    constant uint *words;
    uint at;
};

struct Led {
    constant Wide *constant *wide;
    device uint *sums;
    uint at;
};

kernel void follows_wide(constant Wide *constant (&open [[buffer(0)]])[],
                         device Wide *constant (&shown [[buffer(1)]])[],
                         constant uint *at [[buffer(2)]],
                         device uint4 *out [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[2 * i] = uint4(open[k][1].key.w, open[k]->load, open[i][k & 1].tail[2], open[1][i & 1].tail[k % 3]);
    out[2 * i + 1] = uint4(shown[i]->key.y, shown[k][1].tail[1], open[3][0].key[k], open[2][1].load);
    shown[i][0].tail[0] = shown[i][1].load + i;
}

kernel void follows_wide_in_device(constant Wide *device (&open [[buffer(0)]])[],
                                   constant uint *at [[buffer(1)]],
                                   device uint2 *out [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
    out[i] = uint2(open[at[i]][1].tail[2], open[i]->key.z);
}

kernel void follows_holders(constant Held *constant (&held [[buffer(0)]])[],
                            constant uint *at [[buffer(1)]],
                            device uint4 *out [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    uint k = at[i] & 1;
    out[i] = uint4(held[k]->at, held[k][1].wide[i & 1].tail[1], held[i & 1]->words[held[k]->at], held[1][1].wide->key.x);
}

kernel void follows_twice(constant Wide *constant *constant (&rows [[buffer(0)]])[],
                          constant Led *constant (&led [[buffer(1)]])[],
                          constant uint *at [[buffer(2)]],
                          device uint4 *out [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    uint k = at[i] & 1;
    out[i] = uint4(rows[k][i & 1][1].tail[2], rows[1][k]->load, led[k]->wide[i & 1][1].key.y, led[i & 1][1].at);
    led[k]->sums[i] = rows[0][1]->tail[i % 3];
}

kernel void follows_numbers(constant uint *constant (&words [[buffer(0)]])[],
                            constant packed_float3 *constant (&points [[buffer(1)]])[],
                            constant float4x4 *constant (&turns [[buffer(2)]])[],
                            constant Wide (*constant (&pairs [[buffer(3)]])[])[2],
                            constant uint *at [[buffer(4)]],
                            device uint4 *out [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[i] = uint4(words[k & 1][i], uint(points[k & 1][i].y), uint(turns[i & 1][1][k][i]), pairs[k & 1][1][i & 1].tail[0]);
}
