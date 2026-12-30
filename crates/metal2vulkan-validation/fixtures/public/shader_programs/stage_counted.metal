// metal-std: metal4.0
//
// Owned fixture: draws and kernels that count in device memory, drawn by lot by
// scripts/drawn-programs/stage_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The two triangles that cover a target.
vertex float4 covers(uint v [[vertex_id]]) {
    return float4(float(v & 1u) * 2.0f - 1.0f, float(v >> 1u) * 2.0f - 1.0f, 0.0f, 1.0f);
}

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

fragment void counted_0_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_and_explicit(&u[64u + (i + 9u) % 1u], uint(mix(i * 16488u + in[3])), memory_order_relaxed);
    atomic_fetch_add_explicit(&f[64u + (i + 12u) % 3u], float(float(mix(i * 52670u + in[5]) & 255u)), memory_order_relaxed);
    {
    float more = float(mix(i * 57085u + in[0]) & 255u);
    float got = atomic_fetch_add_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 0u] = uint(int(got));
    }
    {
    int more = int(mix(i * 59491u + in[6]) >> 12) - 524288;
    int got = atomic_load_explicit(&n[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&n[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 1u] = uint(int(got));
    }
    {
    int got = atomic_load_explicit(&n[64u + (i + 12u) % 16u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
}

fragment void counted_0_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_and_explicit(&u[64u + (i + 4u) % 1u], uint(mix(i * 33435u + in[5])), memory_order_relaxed);
    {
    float got = atomic_load_explicit(&f[64u + (i + 58u) % 16u], memory_order_relaxed);
    out[i * 8u + 3u] = uint(int(got));
    }
    {
    int got = atomic_load_explicit(&n[(i + 49u) % 64u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(int(got));
    }
    {
    int got = atomic_load_explicit(&n[64u + (i + 63u) % 16u], memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
}

fragment void counted_0_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_max_explicit(&n[64u + (i + 14u) % 3u], int(int(mix(i * 42921u + in[3]) >> 12) - 524288), memory_order_relaxed);
    {
    int more = int(mix(i * 32824u + in[5]) >> 12) - 524288;
    int got = atomic_fetch_or_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 6u] = uint(int(got));
    }
    {
    float more = float(mix(i * 22989u + in[7]) & 255u);
    atomic_store_explicit(&f[i], more, memory_order_relaxed);
    float got = more;
    out[i * 8u + 7u] = uint(int(got));
    }
}

kernel void counted_1_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    atomic_fetch_xor_explicit(&n[64u + (i + 15u) % 3u], int(int(mix(i * 20288u + in[4]) >> 12) - 524288), memory_order_relaxed);
    {
    float got = atomic_load_explicit(&f[64u + (i + 33u) % 16u], memory_order_relaxed);
    out[i * 8u + 0u] = uint(int(got));
    }
    {
    float got = atomic_load_explicit(&f[64u + (i + 20u) % 16u], memory_order_relaxed);
    out[i * 8u + 1u] = uint(int(got));
    }
}

vertex void counted_1_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    {
    int got = atomic_load_explicit(&n[(i + 51u) % 64u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
    atomic_fetch_or_explicit(&n[64u + (i + 3u) % 16u], int(int(mix(i * 3851u + in[0]) >> 12) - 524288), memory_order_relaxed);
}

vertex void counted_1_2(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    {
    int got = atomic_load_explicit(&n[64u + (i + 57u) % 16u], memory_order_relaxed);
    out[i * 8u + 3u] = uint(int(got));
    }
    {
    uint got = atomic_load_explicit(&u[64u + (i + 18u) % 16u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(got);
    }
}

vertex void counted_1_3(constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    atomic_fetch_and_explicit(&u[64u + (i + 1u) % 3u], uint(mix(i * 3723u + in[5])), memory_order_relaxed);
}

fragment void counted_1_4(constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_add_explicit(&u[64u + (i + 2u) % 1u], uint(mix(i * 1661u + in[0])), memory_order_relaxed);
    atomic_fetch_sub_explicit(&f[64u + (i + 4u) % 3u], float(float(mix(i * 53304u + in[2]) & 255u)), memory_order_relaxed);
    atomic_fetch_sub_explicit(&f[64u + (i + 12u) % 1u], float(float(mix(i * 38631u + in[0]) & 255u)), memory_order_relaxed);
}

vertex void counted_1_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    atomic_fetch_min_explicit(&u[64u + (i + 3u) % 16u], uint(mix(i * 18746u + in[5])), memory_order_relaxed);
    atomic_fetch_min_explicit(&n[64u + (i + 1u) % 3u], int(int(mix(i * 59115u + in[4]) >> 12) - 524288), memory_order_relaxed);
    {
    int got = atomic_load_explicit(&n[(i + 31u) % 64u], memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
}

vertex void counted_1_6(constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    atomic_fetch_and_explicit(&n[64u + (i + 4u) % 3u], int(int(mix(i * 33967u + in[6]) >> 12) - 524288), memory_order_relaxed);
}

vertex void counted_1_7(device uint *out [[buffer(0)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    {
    int got = atomic_load_explicit(&n[64u + (i + 56u) % 16u], memory_order_relaxed);
    out[i * 8u + 6u] = uint(int(got));
    }
}

fragment void counted_1_8(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    int got = atomic_load_explicit(&n[(i + 42u) % 64u], memory_order_relaxed);
    out[i * 8u + 7u] = uint(int(got));
    }
    {
    uint got = atomic_load_explicit(&u[(i + 43u) % 64u], memory_order_relaxed);
    }
}

fragment void counted_1_9(constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 8632u + in[2]);
    uint got = atomic_fetch_add_explicit(&u[i], more, memory_order_relaxed);
    }
    atomic_fetch_or_explicit(&u[64u + (i + 7u) % 16u], uint(mix(i * 33310u + in[0])), memory_order_relaxed);
}

fragment void counted_2_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 16436u + in[1]);
    uint got = atomic_fetch_sub_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 0u] = uint(got);
    }
    atomic_fetch_sub_explicit(&f[64u + (i + 13u) % 3u], float(float(mix(i * 18268u + in[0]) & 255u)), memory_order_relaxed);
    atomic_fetch_or_explicit(&u[64u + (i + 5u) % 3u], uint(mix(i * 7286u + in[1])), memory_order_relaxed);
}

fragment void counted_2_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_max_explicit(&u[64u + (i + 3u) % 1u], uint(mix(i * 14245u + in[0])), memory_order_relaxed);
    {
    float more = float(mix(i * 20299u + in[6]) & 255u);
    atomic_store_explicit(&f[i], more, memory_order_relaxed);
    float got = more;
    out[i * 8u + 1u] = uint(int(got));
    }
    atomic_fetch_max_explicit(&u[64u + (i + 13u) % 3u], uint(mix(i * 33522u + in[0])), memory_order_relaxed);
    {
    int got = atomic_load_explicit(&n[64u + (i + 59u) % 16u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
    {
    uint more = mix(i * 1277u + in[1]);
    uint got = atomic_load_explicit(&u[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&u[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 3u] = uint(got);
    }
    {
    int more = int(mix(i * 1249u + in[6]) >> 12) - 524288;
    int got = atomic_load_explicit(&n[i], memory_order_relaxed) + more;
    out[i * 8u + 4u] = uint(int(got));
    }
    atomic_fetch_max_explicit(&u[64u + (i + 0u) % 16u], uint(mix(i * 53220u + in[7])), memory_order_relaxed);
    {
    uint more = mix(i * 31842u + in[7]);
    uint got = atomic_fetch_max_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 5u] = uint(got);
    }
}

fragment void counted_2_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint got = atomic_load_explicit(&u[(i + 1u) % 64u], memory_order_relaxed);
    out[i * 8u + 6u] = uint(got);
    }
    {
    uint more = mix(i * 61294u + in[1]);
    uint got = atomic_load_explicit(&u[i], memory_order_relaxed) + more;
    out[i * 8u + 7u] = uint(got);
    }
}

fragment void counted_2_3(constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 7587u + in[5]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    }
    {
    int more = int(mix(i * 49387u + in[5]) >> 12) - 524288;
    int got = atomic_exchange_explicit(&n[i], more, memory_order_relaxed);
    }
    atomic_fetch_and_explicit(&n[64u + (i + 3u) % 1u], int(int(mix(i * 5277u + in[5]) >> 12) - 524288), memory_order_relaxed);
}

kernel void counted_3_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&f[64u + (i + 15u) % 16u], float(float(mix(i * 50936u + in[0]) & 255u)), memory_order_relaxed);
    {
    float more = float(mix(i * 23435u + in[7]) & 255u);
    float got = atomic_exchange_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 0u] = uint(int(got));
    }
    {
    uint more = mix(i * 31733u + in[7]);
    uint got = atomic_load_explicit(&u[i], memory_order_relaxed) + more;
    out[i * 8u + 1u] = uint(got);
    }
}

kernel void counted_3_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    {
    float more = float(mix(i * 15180u + in[2]) & 255u);
    atomic_store_explicit(&f[i], more, memory_order_relaxed);
    float got = more;
    out[i * 8u + 2u] = uint(int(got));
    }
    {
    int got = atomic_load_explicit(&n[64u + (i + 28u) % 16u], memory_order_relaxed);
    out[i * 8u + 3u] = uint(int(got));
    }
    atomic_fetch_add_explicit(&f[64u + (i + 11u) % 1u], float(float(mix(i * 11544u + in[2]) & 255u)), memory_order_relaxed);
}

kernel void counted_3_2(constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    atomic_fetch_max_explicit(&n[64u + (i + 1u) % 1u], int(int(mix(i * 8423u + in[4]) >> 12) - 524288), memory_order_relaxed);
    atomic_fetch_max_explicit(&n[64u + (i + 10u) % 16u], int(int(mix(i * 28761u + in[2]) >> 12) - 524288), memory_order_relaxed);
}

fragment void counted_3_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint got = atomic_load_explicit(&u[(i + 63u) % 64u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(got);
    }
    atomic_fetch_and_explicit(&n[64u + (i + 7u) % 16u], int(int(mix(i * 46883u + in[4]) >> 12) - 524288), memory_order_relaxed);
}

vertex void counted_3_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    atomic_fetch_max_explicit(&n[64u + (i + 4u) % 3u], int(int(mix(i * 30583u + in[7]) >> 12) - 524288), memory_order_relaxed);
    {
    uint got = atomic_load_explicit(&u[64u + (i + 48u) % 16u], memory_order_relaxed);
    out[i * 8u + 5u] = uint(got);
    }
    {
    uint more = mix(i * 33435u + in[0]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 6u] = uint(got);
    }
}

kernel void counted_3_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    {
    int more = int(mix(i * 46229u + in[7]) >> 12) - 524288;
    int got = atomic_fetch_and_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 7u] = uint(int(got));
    }
    {
    int got = atomic_load_explicit(&n[64u + (i + 48u) % 16u], memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&f[64u + (i + 6u) % 16u], float(float(mix(i * 26393u + in[6]) & 255u)), memory_order_relaxed);
    atomic_fetch_add_explicit(&f[64u + (i + 14u) % 16u], float(float(mix(i * 42604u + in[2]) & 255u)), memory_order_relaxed);
}

fragment void counted_4_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 47807u + in[6]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 0u] = uint(got);
    }
    atomic_fetch_or_explicit(&u[64u + (i + 6u) % 16u], uint(mix(i * 17984u + in[3])), memory_order_relaxed);
    atomic_fetch_add_explicit(&f[64u + (i + 13u) % 16u], float(float(mix(i * 31593u + in[4]) & 255u)), memory_order_relaxed);
}

fragment void counted_4_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    float got = atomic_load_explicit(&f[64u + (i + 46u) % 16u], memory_order_relaxed);
    out[i * 8u + 1u] = uint(int(got));
    }
    atomic_fetch_and_explicit(&u[64u + (i + 15u) % 1u], uint(mix(i * 34942u + in[1])), memory_order_relaxed);
    {
    float more = float(mix(i * 60441u + in[5]) & 255u);
    float got = atomic_load_explicit(&f[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&f[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 2u] = uint(int(got));
    }
    {
    int more = int(mix(i * 30168u + in[0]) >> 12) - 524288;
    int got = atomic_fetch_xor_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 3u] = uint(int(got));
    }
    {
    float more = float(mix(i * 49783u + in[6]) & 255u);
    float got = atomic_fetch_sub_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 4u] = uint(int(got));
    }
    atomic_fetch_add_explicit(&n[64u + (i + 15u) % 1u], int(int(mix(i * 25013u + in[7]) >> 12) - 524288), memory_order_relaxed);
}

fragment void counted_4_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_or_explicit(&u[64u + (i + 11u) % 1u], uint(mix(i * 2230u + in[6])), memory_order_relaxed);
    {
    float more = float(mix(i * 57049u + in[4]) & 255u);
    float got = atomic_fetch_sub_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
    atomic_fetch_or_explicit(&n[64u + (i + 9u) % 16u], int(int(mix(i * 5028u + in[4]) >> 12) - 524288), memory_order_relaxed);
    {
    int more = int(mix(i * 42357u + in[4]) >> 12) - 524288;
    int got = atomic_load_explicit(&n[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&n[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 6u] = uint(int(got));
    }
    atomic_fetch_add_explicit(&f[64u + (i + 4u) % 3u], float(float(mix(i * 52289u + in[1]) & 255u)), memory_order_relaxed);
}

fragment void counted_4_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_or_explicit(&n[64u + (i + 7u) % 16u], int(int(mix(i * 34252u + in[4]) >> 12) - 524288), memory_order_relaxed);
    atomic_fetch_add_explicit(&u[64u + (i + 12u) % 16u], uint(mix(i * 56138u + in[5])), memory_order_relaxed);
    {
    uint more = mix(i * 5072u + in[5]);
    uint got = atomic_load_explicit(&u[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&u[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 7u] = uint(got);
    }
    {
    int more = int(mix(i * 32610u + in[7]) >> 12) - 524288;
    int got = atomic_exchange_explicit(&n[i], more, memory_order_relaxed);
    }
}

fragment void counted_5_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 14150u + in[4]);
    uint got = atomic_fetch_max_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 0u] = uint(got);
    }
    atomic_fetch_add_explicit(&n[64u + (i + 15u) % 1u], int(int(mix(i * 12423u + in[5]) >> 12) - 524288), memory_order_relaxed);
    {
    uint more = mix(i * 52108u + in[2]);
    uint got = atomic_exchange_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 1u] = uint(got);
    }
    {
    uint more = mix(i * 41479u + in[6]);
    uint got = atomic_fetch_xor_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 2u] = uint(got);
    }
    {
    int more = int(mix(i * 57579u + in[5]) >> 12) - 524288;
    int got = atomic_load_explicit(&n[i], memory_order_relaxed) + more;
    out[i * 8u + 3u] = uint(int(got));
    }
}

kernel void counted_5_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    {
    float got = atomic_load_explicit(&f[(i + 5u) % 64u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(int(got));
    }
    {
    int more = int(mix(i * 31720u + in[2]) >> 12) - 524288;
    int got = atomic_fetch_and_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
    {
    int more = int(mix(i * 31237u + in[1]) >> 12) - 524288;
    int got = atomic_fetch_or_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 6u] = uint(int(got));
    }
    {
    uint more = mix(i * 8327u + in[0]);
    uint got = atomic_fetch_and_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 7u] = uint(got);
    }
}

fragment void counted_6_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_and_explicit(&n[64u + (i + 13u) % 1u], int(int(mix(i * 550u + in[5]) >> 12) - 524288), memory_order_relaxed);
    {
    uint got = atomic_load_explicit(&u[64u + (i + 19u) % 16u], memory_order_relaxed);
    out[i * 8u + 0u] = uint(got);
    }
    atomic_fetch_sub_explicit(&f[64u + (i + 6u) % 3u], float(float(mix(i * 60698u + in[7]) & 255u)), memory_order_relaxed);
}

fragment void counted_6_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_max_explicit(&u[64u + (i + 10u) % 1u], uint(mix(i * 16449u + in[2])), memory_order_relaxed);
    {
    int more = int(mix(i * 5842u + in[5]) >> 12) - 524288;
    int got = atomic_load_explicit(&n[i], memory_order_relaxed) + more;
    out[i * 8u + 1u] = uint(int(got));
    }
    atomic_fetch_max_explicit(&u[64u + (i + 1u) % 16u], uint(mix(i * 22051u + in[5])), memory_order_relaxed);
    {
    float got = atomic_load_explicit(&f[64u + (i + 10u) % 16u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
    {
    uint more = mix(i * 51040u + in[4]);
    uint got = atomic_fetch_or_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 3u] = uint(got);
    }
    {
    uint more = mix(i * 37801u + in[1]);
    uint got = atomic_fetch_xor_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 4u] = uint(got);
    }
    {
    int got = atomic_load_explicit(&n[(i + 15u) % 64u], memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
}

fragment void counted_6_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    int more = int(mix(i * 40599u + in[5]) >> 12) - 524288;
    int got = atomic_fetch_or_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 6u] = uint(int(got));
    }
    {
    float got = atomic_load_explicit(&f[64u + (i + 38u) % 16u], memory_order_relaxed);
    out[i * 8u + 7u] = uint(int(got));
    }
}

kernel void counted_7_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    {
    float more = float(mix(i * 26988u + in[6]) & 255u);
    float got = atomic_fetch_sub_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 0u] = uint(int(got));
    }
    {
    float more = float(mix(i * 57597u + in[1]) & 255u);
    float got = atomic_fetch_add_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 1u] = uint(int(got));
    }
    {
    int got = atomic_load_explicit(&n[64u + (i + 60u) % 16u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
}

kernel void counted_7_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    {
    float got = atomic_load_explicit(&f[(i + 5u) % 64u], memory_order_relaxed);
    out[i * 8u + 3u] = uint(int(got));
    }
    {
    int more = int(mix(i * 52293u + in[0]) >> 12) - 524288;
    int got = atomic_fetch_or_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 4u] = uint(int(got));
    }
}

fragment void counted_7_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    float more = float(mix(i * 11347u + in[0]) & 255u);
    float got = atomic_fetch_sub_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
    {
    uint more = mix(i * 64445u + in[1]);
    uint got = atomic_fetch_max_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 6u] = uint(got);
    }
}

fragment void counted_7_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 4235u + in[7]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 7u] = uint(got);
    }
    {
    uint got = atomic_load_explicit(&u[64u + (i + 45u) % 16u], memory_order_relaxed);
    }
    {
    float got = atomic_load_explicit(&f[64u + (i + 13u) % 16u], memory_order_relaxed);
    }
}

fragment void counted_7_4(constant uint *in [[buffer(1)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_sub_explicit(&f[64u + (i + 7u) % 16u], float(float(mix(i * 9173u + in[5]) & 255u)), memory_order_relaxed);
    atomic_fetch_sub_explicit(&n[64u + (i + 3u) % 16u], int(int(mix(i * 16168u + in[1]) >> 12) - 524288), memory_order_relaxed);
}

fragment void counted_8_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_xor_explicit(&u[64u + (i + 12u) % 1u], uint(mix(i * 22069u + in[6])), memory_order_relaxed);
    {
    float got = atomic_load_explicit(&f[64u + (i + 59u) % 16u], memory_order_relaxed);
    out[i * 8u + 0u] = uint(int(got));
    }
}

fragment void counted_8_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_add_explicit(&f[64u + (i + 6u) % 1u], float(float(mix(i * 11369u + in[6]) & 255u)), memory_order_relaxed);
    {
    uint more = mix(i * 28238u + in[2]);
    uint got = atomic_load_explicit(&u[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&u[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 1u] = uint(got);
    }
    atomic_fetch_or_explicit(&n[64u + (i + 9u) % 3u], int(int(mix(i * 53183u + in[1]) >> 12) - 524288), memory_order_relaxed);
    {
    int more = int(mix(i * 34563u + in[7]) >> 12) - 524288;
    int got = atomic_load_explicit(&n[i], memory_order_relaxed) + more;
    out[i * 8u + 2u] = uint(int(got));
    }
    atomic_fetch_or_explicit(&n[64u + (i + 3u) % 1u], int(int(mix(i * 2007u + in[3]) >> 12) - 524288), memory_order_relaxed);
    {
    uint more = mix(i * 2563u + in[2]);
    uint got = atomic_fetch_min_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 3u] = uint(got);
    }
    atomic_fetch_add_explicit(&f[64u + (i + 15u) % 16u], float(float(mix(i * 35369u + in[0]) & 255u)), memory_order_relaxed);
    atomic_fetch_add_explicit(&f[64u + (i + 10u) % 16u], float(float(mix(i * 2502u + in[3]) & 255u)), memory_order_relaxed);
}

fragment void counted_8_2(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint got = atomic_load_explicit(&u[(i + 49u) % 64u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(got);
    }
}

fragment void counted_8_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 19124u + in[3]);
    uint got = atomic_fetch_max_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 5u] = uint(got);
    }
    {
    int more = int(mix(i * 37286u + in[1]) >> 12) - 524288;
    int got = atomic_fetch_xor_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 6u] = uint(int(got));
    }
    {
    int more = int(mix(i * 47217u + in[0]) >> 12) - 524288;
    int got = atomic_fetch_max_explicit(&n[i], more, memory_order_relaxed);
    out[i * 8u + 7u] = uint(int(got));
    }
    {
    int more = int(mix(i * 56498u + in[1]) >> 12) - 524288;
    int got = atomic_fetch_max_explicit(&n[i], more, memory_order_relaxed);
    }
}

fragment void counted_9_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 17137u + in[6]);
    uint got = atomic_load_explicit(&u[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&u[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 0u] = uint(got);
    }
    {
    float got = atomic_load_explicit(&f[(i + 58u) % 64u], memory_order_relaxed);
    out[i * 8u + 1u] = uint(int(got));
    }
}

vertex void counted_9_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    atomic_fetch_max_explicit(&u[64u + (i + 11u) % 3u], uint(mix(i * 25092u + in[7])), memory_order_relaxed);
    {
    int got = atomic_load_explicit(&n[64u + (i + 31u) % 16u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
}

vertex void counted_9_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    atomic_fetch_max_explicit(&n[64u + (i + 10u) % 16u], int(int(mix(i * 20281u + in[1]) >> 12) - 524288), memory_order_relaxed);
    {
    uint more = mix(i * 39655u + in[7]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 3u] = uint(got);
    }
}

vertex void counted_9_3(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
    uint got = atomic_load_explicit(&u[(i + 37u) % 64u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(got);
    }
}

vertex void counted_9_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    {
    uint got = atomic_load_explicit(&u[(i + 20u) % 64u], memory_order_relaxed);
    out[i * 8u + 5u] = uint(got);
    }
    atomic_fetch_and_explicit(&u[64u + (i + 10u) % 1u], uint(mix(i * 3839u + in[5])), memory_order_relaxed);
    {
    int more = int(mix(i * 53913u + in[7]) >> 12) - 524288;
    atomic_store_explicit(&n[i], more, memory_order_relaxed);
    int got = more;
    out[i * 8u + 6u] = uint(int(got));
    }
}

vertex void counted_9_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
    uint more = mix(i * 30844u + in[0]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 7u] = uint(got);
    }
}

fragment void counted_10_0(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    float got = atomic_load_explicit(&f[64u + (i + 10u) % 16u], memory_order_relaxed);
    out[i * 8u + 0u] = uint(int(got));
    }
    {
    uint got = atomic_load_explicit(&u[(i + 47u) % 64u], memory_order_relaxed);
    out[i * 8u + 1u] = uint(got);
    }
    {
    uint got = atomic_load_explicit(&u[64u + (i + 18u) % 16u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(got);
    }
}

fragment void counted_10_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    atomic_fetch_sub_explicit(&f[64u + (i + 7u) % 3u], float(float(mix(i * 9914u + in[4]) & 255u)), memory_order_relaxed);
    {
    uint got = atomic_load_explicit(&u[(i + 56u) % 64u], memory_order_relaxed);
    out[i * 8u + 3u] = uint(got);
    }
    {
    int got = atomic_load_explicit(&n[(i + 26u) % 64u], memory_order_relaxed);
    out[i * 8u + 4u] = uint(int(got));
    }
    {
    float more = float(mix(i * 42212u + in[3]) & 255u);
    float got = atomic_fetch_sub_explicit(&f[i], more, memory_order_relaxed);
    out[i * 8u + 5u] = uint(int(got));
    }
    atomic_fetch_sub_explicit(&n[64u + (i + 12u) % 16u], int(int(mix(i * 54034u + in[6]) >> 12) - 524288), memory_order_relaxed);
}

fragment void counted_10_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint more = mix(i * 25888u + in[7]);
    uint got = atomic_fetch_and_explicit(&u[i], more, memory_order_relaxed);
    out[i * 8u + 6u] = uint(got);
    }
    atomic_fetch_sub_explicit(&n[64u + (i + 1u) % 1u], int(int(mix(i * 34905u + in[1]) >> 12) - 524288), memory_order_relaxed);
    {
    float got = atomic_load_explicit(&f[(i + 4u) % 64u], memory_order_relaxed);
    out[i * 8u + 7u] = uint(int(got));
    }
    {
    int more = int(mix(i * 15167u + in[4]) >> 12) - 524288;
    int got = atomic_fetch_and_explicit(&n[i], more, memory_order_relaxed);
    }
    {
    uint more = mix(i * 23673u + in[7]);
    uint got = atomic_fetch_xor_explicit(&u[i], more, memory_order_relaxed);
    }
    atomic_fetch_sub_explicit(&f[64u + (i + 7u) % 16u], float(float(mix(i * 18328u + in[0]) & 255u)), memory_order_relaxed);
}

vertex void counted_11_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    uint i [[vertex_id]]) {
    atomic_fetch_or_explicit(&u[64u + (i + 10u) % 1u], uint(mix(i * 15810u + in[0])), memory_order_relaxed);
    {
    uint more = mix(i * 61778u + in[1]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 0u] = uint(got);
    }
    atomic_fetch_or_explicit(&u[64u + (i + 1u) % 1u], uint(mix(i * 20352u + in[4])), memory_order_relaxed);
    atomic_fetch_min_explicit(&n[64u + (i + 3u) % 3u], int(int(mix(i * 39714u + in[5]) >> 12) - 524288), memory_order_relaxed);
}

vertex void counted_11_1(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
    uint got = atomic_load_explicit(&u[(i + 24u) % 64u], memory_order_relaxed);
    out[i * 8u + 1u] = uint(got);
    }
}

fragment void counted_11_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_int *n [[buffer(3)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    int got = atomic_load_explicit(&n[(i + 10u) % 64u], memory_order_relaxed);
    out[i * 8u + 2u] = uint(int(got));
    }
    atomic_fetch_and_explicit(&u[64u + (i + 0u) % 3u], uint(mix(i * 22901u + in[0])), memory_order_relaxed);
    atomic_fetch_sub_explicit(&f[64u + (i + 13u) % 3u], float(float(mix(i * 15721u + in[2]) & 255u)), memory_order_relaxed);
}

fragment void counted_11_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    device atomic_float *f [[buffer(4)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint got = atomic_load_explicit(&u[64u + (i + 38u) % 16u], memory_order_relaxed);
    out[i * 8u + 3u] = uint(got);
    }
    {
    float more = float(mix(i * 11889u + in[4]) & 255u);
    float got = atomic_load_explicit(&f[i], memory_order_relaxed);
    bool done = false;
    for (uint k = 0; k < 64u && !done; k++) { done = atomic_compare_exchange_weak_explicit(&f[i], &got, more, memory_order_relaxed, memory_order_relaxed); }
    out[i * 8u + 4u] = uint(int(got));
    }
}

vertex void counted_11_4(device uint *out [[buffer(0)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
    uint got = atomic_load_explicit(&u[(i + 58u) % 64u], memory_order_relaxed);
    out[i * 8u + 5u] = uint(got);
    }
}

vertex void counted_11_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
    uint more = mix(i * 4149u + in[5]);
    atomic_store_explicit(&u[i], more, memory_order_relaxed);
    uint got = more;
    out[i * 8u + 6u] = uint(got);
    }
}

vertex void counted_11_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device atomic_uint *u [[buffer(2)]],
    uint i [[vertex_id]]) {
    atomic_fetch_or_explicit(&u[64u + (i + 0u) % 1u], uint(mix(i * 45362u + in[6])), memory_order_relaxed);
    {
    uint got = atomic_load_explicit(&u[(i + 38u) % 64u], memory_order_relaxed);
    out[i * 8u + 7u] = uint(got);
    }
}
