// Owned fixture: unions of a function's own and of a buffer. Metal's compiler reads their members out
// of one integer as wide as the whole: 96, 128 or 256 bits. Read by the conformance suite's
// `shader_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

constant uint THREADS = 8;

union Rows { uint first; uint3 rows[3]; long4 longs[2]; };
union Halves { packed_half3 p; struct { packed_float3 x; half2 y; } s; ushort h[8]; uint4 w; };
union Again { uint3 three; ulong whole; };

// Rows of three words in thirty-two bytes that four longs were stored to.
kernel void ou_rows(device const uint4 *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]])
{
    Rows r;
    r.longs[0] = long4(as_type<long2>(in[i]), as_type<long2>(in[(i + 1u) % THREADS]));
    r.longs[1] = r.longs[0].wzyx + long4(i);
    uint3 a = r.rows[0], b = r.rows[1], c = r.rows[2];
    a = a * 3u ^ b.zxy;
    out[i * 10] = a.x;
    out[i * 10 + 1] = a.y;
    out[i * 10 + 2] = a.z;
    out[i * 10 + 3] = b.x;
    out[i * 10 + 4] = b.y;
    out[i * 10 + 5] = b.z;
    out[i * 10 + 6] = c.x;
    out[i * 10 + 7] = c.y;
    out[i * 10 + 8] = c.z;
    out[i * 10 + 9] = r.first;
}

// Sixteen bytes copied whole on one way of two, and changed on both.
kernel void ou_picked(device const uint4 *in [[buffer(0)]], device uint *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]])
{
    uint4 z = in[i];
    Halves a;
    a.w = z.wzyx + 5u;
    a.h[2] = ushort(z.y + 3u);
    Halves b = a;
    a.p = half3(float3(z.xyz & 255u));
    if (z.w & 4u) {
        b = a;
        a.s.x = float3(z.w & 255u);
    }
    out[i * 7] = a.w.x ^ a.w.y ^ a.w.z ^ a.w.w;
    a = b;
    out[i * 7 + 1] = as_type<uint>(a.s.x.x);
    out[i * 7 + 2] = as_type<uint>(a.s.x.y);
    out[i * 7 + 3] = as_type<uint>(a.s.x.z);
    a.h[0] = ushort(z.z + 7u);
    out[i * 7 + 4] = as_type<ushort>(a.p.x);
    out[i * 7 + 5] = as_type<ushort>(a.p.y);
    out[i * 7 + 6] = as_type<ushort>(a.p.z);
}

// Three words of a buffer read as a long and again as themselves.
kernel void ou_again(device const Again *in [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]])
{
    device const Again &a = in[i];
    uint3 v = a.three;
    ulong l = a.whole;
    out[i * 4] = v.x * 3u + v.z;
    out[i * 4 + 1] = uint(l) ^ uint(l >> 32);
    out[i * 4 + 2] = uint(l >> 9);
    out[i * 4 + 3] = v.y;
}
