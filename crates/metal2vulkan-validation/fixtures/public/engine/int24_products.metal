// Owned fixture: `mul24` and `mad24`, unsigned and signed, at every width MSL spells them on macOS
// (a scalar and 2, 3 and 4 lanes). Thread `i` takes its operands from a 12-value row of each sign,
// rotated by `i` so every value meets every other, and its addends from a third row of full 32-bit
// values: `mad24` adds the product to all 32 bits of `z`. Each lane of a vector form takes the
// operands of a different rotation, so no two lanes of one call ask the same question. Every
// operand is read from a buffer so nothing folds, and every result lane is stored as its bits,
// one word at a time: 40 words a thread.
#include <metal_stdlib>
using namespace metal;

kernel void int24_products(device const uint *ux [[buffer(0)]],
                           device const int *sx [[buffer(1)]],
                           device const uint *zs [[buffer(2)]],
                           device uint *out [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    const uint N = 12;
    uint u0 = ux[i % N], u1 = ux[(i + 1) % N], u2 = ux[(i + 2) % N], u3 = ux[(i + 3) % N];
    uint u4 = ux[(i + 5) % N], u5 = ux[(i + 7) % N], u6 = ux[(i + 9) % N], u7 = ux[(i + 11) % N];
    int s0 = sx[i % N], s1 = sx[(i + 1) % N], s2 = sx[(i + 2) % N], s3 = sx[(i + 3) % N];
    int s4 = sx[(i + 5) % N], s5 = sx[(i + 7) % N], s6 = sx[(i + 9) % N], s7 = sx[(i + 11) % N];
    uint z0 = zs[i % N], z1 = zs[(i + 4) % N], z2 = zs[(i + 8) % N], z3 = zs[(i + 10) % N];
    int t0 = as_type<int>(z0), t1 = as_type<int>(z1), t2 = as_type<int>(z2), t3 = as_type<int>(z3);
    device uint *o = out + i * 40;

    o[0] = mul24(u0, u1);
    o[1] = mad24(u0, u1, z0);
    o[2] = as_type<uint>(mul24(s0, s1));
    o[3] = as_type<uint>(mad24(s0, s1, t0));

    uint2 a2 = uint2(u2, u4), b2 = uint2(u3, u5);
    uint2 m2 = mul24(a2, b2), d2 = mad24(a2, b2, uint2(z1, z2));
    o[4] = m2.x; o[5] = m2.y;
    o[6] = d2.x; o[7] = d2.y;
    uint3 a3 = uint3(u1, u4, u6), b3 = uint3(u5, u7, u0);
    uint3 m3 = mul24(a3, b3), d3 = mad24(a3, b3, uint3(z2, z3, z0));
    o[8] = m3.x; o[9] = m3.y; o[10] = m3.z;
    o[11] = d3.x; o[12] = d3.y; o[13] = d3.z;
    uint4 a4 = uint4(u0, u2, u4, u6), b4 = uint4(u7, u5, u3, u1);
    uint4 m4 = mul24(a4, b4), d4 = mad24(a4, b4, uint4(z3, z2, z1, z0));
    o[14] = m4.x; o[15] = m4.y; o[16] = m4.z; o[17] = m4.w;
    o[18] = d4.x; o[19] = d4.y; o[20] = d4.z; o[21] = d4.w;

    int2 c2 = int2(s2, s4), e2 = int2(s3, s5);
    int2 n2 = mul24(c2, e2), f2 = mad24(c2, e2, int2(t1, t2));
    o[22] = as_type<uint>(n2.x); o[23] = as_type<uint>(n2.y);
    o[24] = as_type<uint>(f2.x); o[25] = as_type<uint>(f2.y);
    int3 c3 = int3(s1, s4, s6), e3 = int3(s5, s7, s0);
    int3 n3 = mul24(c3, e3), f3 = mad24(c3, e3, int3(t2, t3, t0));
    o[26] = as_type<uint>(n3.x); o[27] = as_type<uint>(n3.y); o[28] = as_type<uint>(n3.z);
    o[29] = as_type<uint>(f3.x); o[30] = as_type<uint>(f3.y); o[31] = as_type<uint>(f3.z);
    int4 c4 = int4(s0, s2, s4, s6), e4 = int4(s7, s5, s3, s1);
    int4 n4 = mul24(c4, e4), f4 = mad24(c4, e4, int4(t3, t2, t1, t0));
    o[32] = as_type<uint>(n4.x); o[33] = as_type<uint>(n4.y);
    o[34] = as_type<uint>(n4.z); o[35] = as_type<uint>(n4.w);
    o[36] = as_type<uint>(f4.x); o[37] = as_type<uint>(f4.y);
    o[38] = as_type<uint>(f4.z); o[39] = as_type<uint>(f4.w);
}
