// Owned fixture: matrices of bfloat in device memory: whole, at a place among other bytes, and as a
// structure holds them.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

typedef matrix<bfloat, 4, 4> Block;
typedef matrix<bfloat, 2, 4> Pair;

struct Mixed {
    uint head;
    Block block;
    ushort between;
    Pair pair;
    uint last;
};

kernel void widens_blocks(device const Block *blocks [[buffer(0)]], device float4x4 *wide [[buffer(1)]],
                          device half4x4 *narrow [[buffer(2)]], device float4 *sums [[buffer(3)]],
                          uint t [[thread_position_in_grid]]) {
    wide[t] = float4x4(blocks[t]);
    narrow[t] = half4x4(blocks[t]);
    sums[t] = float4x4(blocks[t]) * float4(1.0f, 2.0f, 4.0f, 8.0f);
}

// A block at `places[t]` bytes, and of it one column and one number.
kernel void blocks_among_other_bytes(device const uchar *bytes [[buffer(0)]], constant uint *places [[buffer(1)]],
                                     device float4x4 *wide [[buffer(2)]], device float *one [[buffer(3)]],
                                     device float2x4 *pairs [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    device const Block *block = (device const Block *)(bytes + places[t]);
    wide[t] = float4x4(*block);
    one[t] = float((*block)[t & 3][(t >> 2) & 3]);
    pairs[t] = float2x4(*(device const Pair *)(bytes + places[t] + 16));
}

kernel void blocks_in_a_structure(device const Mixed *from [[buffer(0)]], device Mixed *to [[buffer(1)]],
                                  device float *seen [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    device const Mixed &mixed = from[t];
    float4x4 block = float4x4(mixed.block);
    float2x4 pair = float2x4(mixed.pair);
    device float *own = seen + 27 * t;
    own[0] = float(mixed.head);
    for (uint i = 0; i < 16; ++i) own[1 + i] = block[i / 4][i % 4];
    own[17] = float(mixed.between);
    for (uint i = 0; i < 8; ++i) own[18 + i] = pair[i / 4][i % 4];
    own[26] = float(mixed.last);
    device Mixed &made = to[t];
    made.head = mixed.last;
    made.block = Block(transpose(block));
    made.between = mixed.between + 1;
    made.pair = Pair(bfloat4(block[1]), mixed.pair[0]);
    made.last = mixed.head;
}
