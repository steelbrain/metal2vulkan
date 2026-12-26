// Owned fixture: the expressions compilers' pattern tables look for, over floats and halves, whose every step is exact:
// shifts and masks that are a bit field, a rotate or a byte, sums and products that are one instruction,
// clamps, choices, tests of a sign or a bit, divisions by a constant. Every operand is computed, and each
// expression is taken over sixteen sets of operands a thread, folded to one word. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
constant uint EDGES[16] = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x80000001u, 0xffu, 0x100u,
                           0xffffu, 0x10000u, 0x12345678u, 0xfedcba98u, 0x00ff00ffu, 7u, 0xfffffff8u, 0x5a5a1234u};
#define KEEP(e) kept[at] = kept[at] * 31u + uint(int(64 * (e))); at++;
// The operands of a round: `a` to `d` near the edges, as signed numbers too, `n` a shift, `w` a width.
#define OPERANDS \
    const uint set = turn + thread_ * 16u; \
    const uint a = EDGES[(set + *zero) & 15u] + (thread_ & 16u) * 0x01010101u, b = EDGES[(set >> 4 ^ turn * 5u) & 15u]; \
    const uint c = EDGES[(set * 7u + thread_) & 15u] ^ thread_, d = EDGES[(set * 11u + 3u) & 15u] + turn; \
    const uint n = (turn * 3u + thread_) & 31u, w = ((turn + thread_ * 5u) & 15u) + 1u; \
    const int i = int(a), j = int(b), k = int(c); \
    const float x = words[(turn + thread_) & 63u], y = words[(turn * 5u + thread_ * 3u + 1u) & 63u], z = words[(turn * 11u + thread_ * 7u + 2u) & 63u]; \
    const half hx = half(rint(x * 2)) * 0.5h, hy = half(rint(y * 2)) * 0.5h, hz = half(rint(z * 2)) * 0.5h;
#define KERNEL(name, expressions) \
kernel void name(device const uint *zero [[buffer(0)]], device const float *words [[buffer(2)]], device uint *out [[buffer(1)]], uint thread_ [[thread_position_in_grid]]) { \
    uint kept[48] = {}; \
    for (uint turn = 0; turn < 16u; turn++) { OPERANDS uint at = 0; expressions } \
    for (uint at = 0; at < 48u; at++) out[thread_ * 48u + at] = kept[at]; \
}
KERNEL(floats_0, \
    KEEP(x * y + z) \
    KEEP(z - x * y) \
    KEEP(-(x * y) - z) \
    KEEP(-(x * y + z)) \
    KEEP(x * y - z * x) \
    KEEP(x * x + y * y) \
    KEEP(fma(x, y, z)) \
    KEEP(fma(-x, y, z)) \
    KEEP(fma(x, y, -z)) \
    KEEP(-fma(x, y, z)) \
    KEEP(x * 2 + y) \
    KEEP((x + y) * 2) \
    KEEP((x + y) * 0.5f) \
    KEEP(x * 0.5f * y) \
    KEEP(x * 4 * y) \
    KEEP(x * -1 + y) \
    KEEP(-x) \
    KEEP(abs(x)) \
    KEEP(-abs(x)) \
    KEEP(abs(-x)) \
    KEEP(abs(x) * y) \
    KEEP(-abs(x) * y + z) \
    KEEP(abs(x - y)) \
    KEEP(abs(x + y) + z) \
    KEEP(max(x, -x)) \
    KEEP(min(x, -x)) \
    KEEP(x < 0 ? -x : x) \
    KEEP(x > 0 ? x : -x) \
    KEEP(x > 0 ? x : 0.f) \
    KEEP(x < 0 ? 0.f : x) \
    KEEP(max(x, 0.f)) \
    KEEP(min(x, 0.f)) \
    KEEP(saturate(x)) \
    KEEP(saturate(-x)) \
    KEEP(1 - saturate(x)) \
    KEEP(saturate(1 - x)) \
    KEEP(min(max(x, 0.f), 1.f)) \
    KEEP(max(min(x, 1.f), 0.f)) \
    KEEP(clamp(x, 0.f, 1.f)) \
    KEEP(clamp(x, -1.f, 1.f)) \
    KEEP(saturate(x + y)) \
    KEEP(saturate(x * y + z)) \
    KEEP(saturate(x) * y) \
    KEEP(saturate(max(x, y))) \
    KEEP(max(saturate(x), y)) \
    KEEP(x < 0 ? 0.f : x > 1 ? 1.f : x) \
    KEEP(clamp(x, -2.5f, 7.f)) \
    KEEP(max(min(x, y), min(max(x, y), z))))
KERNEL(floats_1, \
    KEEP(min(min(x, y), z)) \
    KEEP(max(max(x, y), z)) \
    KEEP(max(x, y) - min(x, y)) \
    KEEP(max(x, y) * 2) \
    KEEP(min(x, y) + z) \
    KEEP(-max(x, y)) \
    KEEP(-min(-x, -y)) \
    KEEP(min(-x, y)) \
    KEEP(max(abs(x), abs(y))) \
    KEEP(min(abs(x), 4.f)) \
    KEEP(x < y ? x : y) \
    KEEP(x < y ? y : x) \
    KEEP(x <= y ? x : y) \
    KEEP(x > y ? x : y) \
    KEEP(x >= y ? x : y) \
    KEEP(y > x ? x : y) \
    KEEP(x < y ? z : 0.f) \
    KEEP(x < y ? 0.f : z) \
    KEEP(x < y ? 1.f : 0.f) \
    KEEP((x < y ? 1.f : 0.f) * z) \
    KEEP(x < y ? 1.f : -1.f) \
    KEEP(x < 0 ? -1.f : 1.f) \
    KEEP(x == y ? z : x) \
    KEEP(x != 0 ? y : z) \
    KEEP(x == 0 ? 0.f : x * y) \
    KEEP(float(x < y) * z) \
    KEEP(float(x < y) + z) \
    KEEP(step(x, y)) \
    KEEP(step(x, y) * z) \
    KEEP(1 - step(x, y)) \
    KEEP(sign(x)) \
    KEEP(sign(x) * y) \
    KEEP(sign(x) * abs(x)) \
    KEEP(copysign(x, y)) \
    KEEP(copysign(1.f, x)) \
    KEEP(copysign(abs(x), y)) \
    KEEP(select(x, y, x < y)) \
    KEEP(select(x, y, x < z)) \
    KEEP(mix(x, y, 0.5f)) \
    KEEP(mix(x, y, 1.f)) \
    KEEP(mix(x, y, float(x < z))) \
    KEEP(x + (y - x) * 0.25f) \
    KEEP((!(x < y)) ? z : x) \
    KEEP((x < y && y < z) ? x : z) \
    KEEP((x < y || y < z) ? x : z) \
    KEEP((x < z && y < z) ? x : z) \
    KEEP((x < y) != (y < z) ? x : z) \
    KEEP(floor(x)))
KERNEL(floats_2, \
    KEEP(ceil(x)) \
    KEEP(trunc(x)) \
    KEEP(rint(x)) \
    KEEP(round(x)) \
    KEEP(fract(x)) \
    KEEP(x - floor(x)) \
    KEEP(x - trunc(x)) \
    KEEP(x - rint(x)) \
    KEEP(floor(x + 0.5f)) \
    KEEP(ceil(x - 0.5f)) \
    KEEP(-floor(-x)) \
    KEEP(floor(x) + fract(x)) \
    KEEP(trunc(x * 0.125f) * 8) \
    KEEP(fmod(x, 4.f)) \
    KEEP(x - floor(x * 0.25f) * 4) \
    KEEP(fract(x * 0.25f) * 4) \
    KEEP(float(int(x))) \
    KEEP(float(uint(abs(x)))) \
    KEEP(float(int(floor(x)))) \
    KEEP(float(int(x + 0.5f))) \
    KEEP(float(short(x))) \
    KEEP(float(char(x))) \
    KEEP(float(uchar(abs(x)))) \
    KEEP(float(half(x))) \
    KEEP(float(half(x) * half(2))) \
    KEEP(float(half(x) + half(y))) \
    KEEP(ldexp(x, int(n & 7u) - 3)) \
    KEEP(x * float(1u << (n & 7u))) \
    KEEP(ldexp(1.f, int(n & 7u))) \
    KEEP(as_type<float>(as_type<uint>(x) ^ 0x80000000u)) \
    KEEP(as_type<float>(as_type<uint>(x) & 0x7fffffffu)) \
    KEEP(as_type<float>(as_type<uint>(x) + (1u << 23))) \
    KEEP(as_type<float>(as_type<uint>(x) & 0x80000000u | as_type<uint>(y) & 0x7fffffffu)) \
    KEEP(as_type<float>(as_type<uint>(x) & (0u - uint(x < y)))) \
    KEEP(float(a & 255u)) \
    KEEP(float(a >> 8 & 255u)) \
    KEEP(float(a >> 16 & 255u)) \
    KEEP(float(a >> 24)) \
    KEEP(float(as_type<uchar4>(a).z)) \
    KEEP(float(as_type<char4>(a).y)) \
    KEEP(float(a & 65535u)) \
    KEEP(float(a >> 16)) \
    KEEP(float(short(a))) \
    KEEP(float(short(a >> 16))) \
    KEEP(float(a >> 12)) \
    KEEP(float(int(a) >> 12)) \
    KEEP(float(a & 1u)) \
    KEEP(float(a & 1u) * x))
KERNEL(floats_3, \
    KEEP(float(a & 255u) * y) \
    KEEP(float(a & 255u) + float(b & 255u)) \
    KEEP(float(a >> 31)) \
    KEEP(float((a & 255u) * (b & 255u))) \
    KEEP(float((a & 255u) + (b & 255u))) \
    KEEP(float(a >> n & 1u)) \
    KEEP(float(popcount(a))) \
    KEEP(float(clz(a))) \
    KEEP(float(as_type<half2>(uint2(0x3c00c000u, 0x4200b800u)[a & 1u]).x)) \
    KEEP(float(as_type<half2>(uint2(0x3c00c000u, 0x4200b800u)[a & 1u]).y)) \
    KEEP(float(half2(x, y).y)) \
    KEEP(float(as_type<half2>(as_type<uint>(half2(x, y))).x)) \
    KEEP(dot(float2(x, y), float2(y, z))) \
    KEEP(dot(float3(x, y, z), float3(z, x, y))) \
    KEEP(dot(float4(x, y, z, 1), float4(1, x, y, z))) \
    KEEP(dot(float2(x, y), float2(x, y))) \
    KEEP(dot(float3(x, y, z), float3(0, 1, 0))) \
    KEEP(dot(float4(x, y, z, 1), float4(1))) \
    KEEP(cross(float3(x, y, z), float3(y, z, x)).x) \
    KEEP(cross(float3(x, y, z), float3(y, z, x)).z) \
    KEEP(x * y + z * x + y * z) \
    KEEP((x + y) + (z + x)) \
    KEEP(x + x) \
    KEEP(x + x + x) \
    KEEP(x * 3 - x) \
    KEEP(x - (x - y)) \
    KEEP(x * y * 0) \
    KEEP(x + 0) \
    KEEP(x * 1) \
    KEEP(0 - x) \
    KEEP((x + y) - y) \
    KEEP(-(x - y)) \
    KEEP(-(-x)) \
    KEEP(-(x * -y)) \
    KEEP(abs(x * y)) \
    KEEP(abs(x) * abs(y)) \
    KEEP(abs(x) < abs(y) ? x : y) \
    KEEP(x * x < y * y ? x : y) \
    KEEP((x < 0) == (y < 0) ? z : -z) \
    KEEP(max(x * y, z)) \
    KEEP(min(x + y, z * x)) \
    KEEP(clamp(x * y, -z * z, z * z)) \
    KEEP(max3(x, y, z)) \
    KEEP(min3(x, y, z)) \
    KEEP(median3(x, y, z)) \
    KEEP(max3(-x, abs(y), z)) \
    KEEP(median3(x, 0.f, 1.f)) \
    KEEP(float(isnan(x))))
KERNEL(floats_4, \
    KEEP(float(isinf(x))) \
    KEEP(float(signbit(x))) \
    KEEP(float(signbit(x)) * y) \
    KEEP(x / 2) \
    KEEP(x / 0.25f) \
    KEEP((x * 8) / 8) \
    KEEP(x / -4) \
    KEEP(float(hx * hy + hz)) \
    KEEP(float(hz - hx * hy)) \
    KEEP(float(-(hx * hy) - hz)) \
    KEEP(float(-(hx * hy + hz))) \
    KEEP(float(fma(hx, hy, hz))) \
    KEEP(float(fma(-hx, hy, hz))) \
    KEEP(float(fma(hx, hy, -hz))) \
    KEEP(float(-fma(hx, hy, hz))) \
    KEEP(float(hx * 2 + hy)) \
    KEEP(float((hx + hy) * 2)) \
    KEEP(float((hx + hy) * 0.5h)) \
    KEEP(float(hx * 0.5h * hy)) \
    KEEP(float(hx * -1 + hy)) \
    KEEP(float(-hx)) \
    KEEP(float(abs(hx))) \
    KEEP(float(-abs(hx))) \
    KEEP(float(abs(-hx))) \
    KEEP(float(abs(hx) * hy)) \
    KEEP(float(-abs(hx) * hy + hz)) \
    KEEP(float(abs(hx - hy))) \
    KEEP(float(abs(hx + hy) + hz)) \
    KEEP(float(max(hx, -hx))) \
    KEEP(float(min(hx, -hx))) \
    KEEP(float(hx < 0 ? -hx : hx)) \
    KEEP(float(hx > 0 ? hx : -hx)) \
    KEEP(float(hx > 0 ? hx : 0.0h)) \
    KEEP(float(hx < 0 ? 0.0h : hx)) \
    KEEP(float(max(hx, 0.0h))) \
    KEEP(float(min(hx, 0.0h))) \
    KEEP(float(saturate(hx))) \
    KEEP(float(saturate(-hx))) \
    KEEP(float(1 - saturate(hx))) \
    KEEP(float(saturate(1 - hx))) \
    KEEP(float(min(max(hx, 0.0h), 1.0h))) \
    KEEP(float(max(min(hx, 1.0h), 0.0h))) \
    KEEP(float(clamp(hx, 0.0h, 1.0h))) \
    KEEP(float(clamp(hx, -1.0h, 1.0h))) \
    KEEP(float(saturate(hx + hy))) \
    KEEP(float(saturate(hx * hy + hz))) \
    KEEP(float(saturate(hx) * hy)) \
    KEEP(float(saturate(max(hx, hy)))))
KERNEL(floats_5, \
    KEEP(float(max(saturate(hx), hy))) \
    KEEP(float(hx < 0 ? 0.0h : hx > 1 ? 1.0h : hx)) \
    KEEP(float(clamp(hx, -2.5h, 7.0h))) \
    KEEP(float(max(min(hx, hy), min(max(hx, hy), hz)))) \
    KEEP(float(min(min(hx, hy), hz))) \
    KEEP(float(max(max(hx, hy), hz))) \
    KEEP(float(max(hx, hy) - min(hx, hy))) \
    KEEP(float(max(hx, hy) * 2)) \
    KEEP(float(min(hx, hy) + hz)) \
    KEEP(float(-max(hx, hy))) \
    KEEP(float(-min(-hx, -hy))) \
    KEEP(float(min(-hx, hy))) \
    KEEP(float(max(abs(hx), abs(hy)))) \
    KEEP(float(min(abs(hx), 4.0h))) \
    KEEP(float(hx < hy ? hx : hy)) \
    KEEP(float(hx < hy ? hy : hx)) \
    KEEP(float(hx <= hy ? hx : hy)) \
    KEEP(float(hx > hy ? hx : hy)) \
    KEEP(float(hx >= hy ? hx : hy)) \
    KEEP(float(hy > hx ? hx : hy)) \
    KEEP(float(hx < hy ? hz : 0.0h)) \
    KEEP(float(hx < hy ? 0.0h : hz)) \
    KEEP(float(hx < hy ? 1.0h : 0.0h)) \
    KEEP(float((hx < hy ? 1.0h : 0.0h) * hz)) \
    KEEP(float(hx < hy ? 1.0h : -1.0h)) \
    KEEP(float(hx < 0 ? -1.0h : 1.0h)) \
    KEEP(float(hx == hy ? hz : hx)) \
    KEEP(float(hx != 0 ? hy : hz)) \
    KEEP(float(hx == 0 ? 0.0h : hx * hy)) \
    KEEP(float(step(hx, hy))) \
    KEEP(float(step(hx, hy) * hz)) \
    KEEP(float(1 - step(hx, hy))) \
    KEEP(float(sign(hx))) \
    KEEP(float(sign(hx) * hy)) \
    KEEP(float(sign(hx) * abs(hx))) \
    KEEP(float(copysign(hx, hy))) \
    KEEP(float(copysign(1.0h, hx))) \
    KEEP(float(copysign(abs(hx), hy))) \
    KEEP(float(select(hx, hy, hx < hy))) \
    KEEP(float(select(hx, hy, hx < hz))) \
    KEEP(float(mix(hx, hy, 0.5h))) \
    KEEP(float(mix(hx, hy, 1.0h))) \
    KEEP(float((!(hx < hy)) ? hz : hx)) \
    KEEP(float((hx < hy && hy < hz) ? hx : hz)) \
    KEEP(float((hx < hy || hy < hz) ? hx : hz)) \
    KEEP(float((hx < hz && hy < hz) ? hx : hz)) \
    KEEP(float((hx < hy) != (hy < hz) ? hx : hz)) \
    KEEP(float(floor(hx))))
KERNEL(floats_6, \
    KEEP(float(ceil(hx))) \
    KEEP(float(trunc(hx))) \
    KEEP(float(round(hx))) \
    KEEP(float(fract(hx))) \
    KEEP(float(hx - floor(hx))) \
    KEEP(float(hx - trunc(hx))) \
    KEEP(float(floor(hx + 0.5h))) \
    KEEP(float(ceil(hx - 0.5h))) \
    KEEP(float(-floor(-hx))) \
    KEEP(float(floor(hx) + fract(hx))) \
    KEEP(float(fmod(hx, 4.0h))) \
    KEEP(float((hx + hy) + (hz + hx))) \
    KEEP(float(hx + hx)) \
    KEEP(float(hx + hx + hx)) \
    KEEP(float(hx * 3 - hx)) \
    KEEP(float(hx - (hx - hy))) \
    KEEP(float(hx * hy * 0)) \
    KEEP(float(hx + 0)) \
    KEEP(float(hx * 1)) \
    KEEP(float(0 - hx)) \
    KEEP(float((hx + hy) - hy)) \
    KEEP(float(-(hx - hy))) \
    KEEP(float(-(-hx))) \
    KEEP(float(-(hx * -hy))) \
    KEEP(float(abs(hx * hy))) \
    KEEP(float(abs(hx) * abs(hy))) \
    KEEP(float(abs(hx) < abs(hy) ? hx : hy)) \
    KEEP(float((hx < 0) == (hy < 0) ? hz : -hz)) \
    KEEP(float(max(hx * hy, hz))) \
    KEEP(float(min(hx + hy, hz * hx))) \
    KEEP(float(max3(hx, hy, hz))) \
    KEEP(float(min3(hx, hy, hz))) \
    KEEP(float(median3(hx, hy, hz))) \
    KEEP(float(max3(-hx, abs(hy), hz))) \
    KEEP(float(median3(hx, 0.0h, 1.0h))) \
    KEEP(float(hx / 2)) \
    KEEP(float(hx / 0.25h)) \
    KEEP(float((hx * 8) / 8)))
