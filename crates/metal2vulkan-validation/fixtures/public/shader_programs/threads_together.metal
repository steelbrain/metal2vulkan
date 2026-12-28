// metal-std: metal4.0
//
// Owned fixture: kernels whose threads work together, drawn by lot by
// scripts/drawn-programs/threads_together.py. No thread touches what another writes between the
// same two barriers, atomics aside. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct together_0_s1_inner {
    packed_char3 m0[2];
    packed_uchar2 m1[4];
    char3 m2;
};
struct together_0_s1 {
    uchar m0[4];
    together_0_s1_inner m1;
    ushort3 m2;
    uint4 m3[4];
    half m4;
    uint4 m5;
};
kernel void together_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup together_0_s1 *s1 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup packed_float3 s0[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device packed_float4 *s2 = (device packed_float4 *)(room + g * 16384u + 0u);
    s0[(i + 6u) % n][0] = as_type<float>(uint(2357072719u + i * 6u + g));
    s0[(i + 6u) % n][1] = as_type<float>(uint(371375481u + i * 8u + g));
    s0[(i + 6u) % n][2] = as_type<float>(uint(2850818054u + i * 2u + g));
    s1[i].m0[0] = as_type<uchar>(uchar(133u + i * 7u + g));
    s1[i].m0[1] = as_type<uchar>(uchar(94u + i * 8u + g));
    s1[i].m0[2] = as_type<uchar>(uchar(187u + i * 1u + g));
    s1[i].m0[3] = as_type<uchar>(uchar(120u + i * 1u + g));
    s1[i].m1.m0[0][0] = as_type<char>(uchar(78u + i * 7u + g));
    s1[i].m1.m0[0][1] = as_type<char>(uchar(165u + i * 3u + g));
    s1[i].m1.m0[0][2] = as_type<char>(uchar(43u + i * 4u + g));
    s1[i].m1.m0[1][0] = as_type<char>(uchar(251u + i * 1u + g));
    s1[i].m1.m0[1][1] = as_type<char>(uchar(197u + i * 4u + g));
    s1[i].m1.m0[1][2] = as_type<char>(uchar(138u + i * 4u + g));
    s1[i].m1.m1[0][0] = as_type<uchar>(uchar(103u + i * 6u + g));
    s1[i].m1.m1[0][1] = as_type<uchar>(uchar(243u + i * 6u + g));
    s1[i].m1.m1[1][0] = as_type<uchar>(uchar(117u + i * 5u + g));
    s1[i].m1.m1[1][1] = as_type<uchar>(uchar(168u + i * 1u + g));
    s1[i].m1.m1[2][0] = as_type<uchar>(uchar(98u + i * 3u + g));
    s1[i].m1.m1[2][1] = as_type<uchar>(uchar(132u + i * 4u + g));
    s1[i].m1.m1[3][0] = as_type<uchar>(uchar(109u + i * 1u + g));
    s1[i].m1.m1[3][1] = as_type<uchar>(uchar(123u + i * 6u + g));
    s1[i].m1.m2.x = as_type<char>(uchar(145u + i * 4u + g));
    s1[i].m1.m2.y = as_type<char>(uchar(240u + i * 7u + g));
    s1[i].m1.m2.z = as_type<char>(uchar(124u + i * 6u + g));
    s1[i].m2.x = as_type<ushort>(ushort(27159u + i * 6u + g));
    s1[i].m2.y = as_type<ushort>(ushort(103u + i * 6u + g));
    s1[i].m2.z = as_type<ushort>(ushort(30025u + i * 1u + g));
    s1[i].m3[0].x = as_type<uint>(uint(3455599620u + i * 4u + g));
    s1[i].m3[0].y = as_type<uint>(uint(2728898079u + i * 3u + g));
    s1[i].m3[0].z = as_type<uint>(uint(2365480145u + i * 3u + g));
    s1[i].m3[0].w = as_type<uint>(uint(3698004907u + i * 2u + g));
    s1[i].m3[1].x = as_type<uint>(uint(3429269143u + i * 5u + g));
    s1[i].m3[1].y = as_type<uint>(uint(139410902u + i * 2u + g));
    s1[i].m3[1].z = as_type<uint>(uint(357487890u + i * 1u + g));
    s1[i].m3[1].w = as_type<uint>(uint(1945614990u + i * 1u + g));
    s1[i].m3[2].x = as_type<uint>(uint(3239029312u + i * 5u + g));
    s1[i].m3[2].y = as_type<uint>(uint(1071848707u + i * 5u + g));
    s1[i].m3[2].z = as_type<uint>(uint(470250062u + i * 3u + g));
    s1[i].m3[2].w = as_type<uint>(uint(1479284937u + i * 5u + g));
    s1[i].m3[3].x = as_type<uint>(uint(298566280u + i * 3u + g));
    s1[i].m3[3].y = as_type<uint>(uint(685586411u + i * 5u + g));
    s1[i].m3[3].z = as_type<uint>(uint(2265081540u + i * 3u + g));
    s1[i].m3[3].w = as_type<uint>(uint(2820318218u + i * 5u + g));
    s1[i].m4 = as_type<half>(ushort(42480u + i * 5u + g));
    s1[i].m5.x = as_type<uint>(uint(1952928634u + i * 6u + g));
    s1[i].m5.y = as_type<uint>(uint(2132424030u + i * 8u + g));
    s1[i].m5.z = as_type<uint>(uint(490445119u + i * 1u + g));
    s1[i].m5.w = as_type<uint>(uint(1340050970u + i * 7u + g));
    s2[n - 1u - i][0] = as_type<float>(uint(3419665888u + i * 4u + g));
    s2[n - 1u - i][1] = as_type<float>(uint(1109909025u + i * 2u + g));
    s2[n - 1u - i][2] = as_type<float>(uint(1088594442u + i * 4u + g));
    s2[n - 1u - i][3] = as_type<float>(uint(4147063736u + i * 7u + g));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s0[i][2] = as_type<float>(uint(g + i + 33u));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    ((device uchar *)&s2[i])[14] = uchar(g + i + 26u);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    packed_float4 taken57 = s2[(sum) % n];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s2[(i + 24u) % n] = taken57;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[(g + i + 20u) % n][0]);
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m0[2]));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m1.m0[1][0]));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[(g + i + 37u) % n].m1.m1[1][0]));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m1.m1[3][1]));
    end0 = end0 * 33u + uint(as_type<ushort>(s1[(sum) % n].m2.y));
    end0 = end0 * 33u + as_type<uint>(s1[i].m3[0].w);
    end0 = end0 * 33u + as_type<uint>(s1[i].m3[2].x);
    end0 = end0 * 33u + as_type<uint>(s1[i].m3[3].y);
    end0 = end0 * 33u + as_type<uint>(s1[i].m5.y);
    end0 = end0 * 33u + as_type<uint>(s2[i][2]);
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[(i * 20u) % n][1]);
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m0[3]));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m1.m0[1][1]));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m1.m1[1][1]));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m1.m2.x));
    end1 = end1 * 33u + uint(as_type<ushort>(s1[(g + i + 18u) % n].m2.z));
    end1 = end1 * 33u + as_type<uint>(s1[i].m3[1].x);
    end1 = end1 * 33u + as_type<uint>(s1[i].m3[2].y);
    end1 = end1 * 33u + as_type<uint>(s1[i].m3[3].z);
    end1 = end1 * 33u + as_type<uint>(s1[i].m5.z);
    end1 = end1 * 33u + as_type<uint>(s2[((sum >> 1u)) % n][3]);
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[i][2]);
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m1.m0[0][0]));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[(i * 19u) % n].m1.m0[1][2]));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m1.m1[2][0]));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m1.m2.y));
    end2 = end2 * 33u + as_type<uint>(s1[i].m3[0].x);
    end2 = end2 * 33u + as_type<uint>(s1[(9u + in[7]) % n].m3[1].y);
    end2 = end2 * 33u + as_type<uint>(s1[i].m3[2].z);
    end2 = end2 * 33u + as_type<uint>(s1[i].m3[3].w);
    end2 = end2 * 33u + as_type<uint>(s1[i].m5.w);
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m0[0]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[(sum) % n].m1.m0[0][1]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m1.m1[0][0]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[(sum) % n].m1.m1[2][1]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m1.m2.z));
    end3 = end3 * 33u + as_type<uint>(s1[i].m3[0].y);
    end3 = end3 * 33u + as_type<uint>(s1[i].m3[1].z);
    end3 = end3 * 33u + as_type<uint>(s1[i].m3[2].w);
    end3 = end3 * 33u + uint(as_type<ushort>(s1[i].m4));
    end3 = end3 * 33u + as_type<uint>(s2[i][0]);
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s1[(i * 38u) % n].m0[1]));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[(i * 37u) % n].m1.m0[0][2]));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[(19u + in[6]) % n].m1.m1[0][1]));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m1.m1[3][0]));
    end4 = end4 * 33u + uint(as_type<ushort>(s1[i].m2.x));
    end4 = end4 * 33u + as_type<uint>(s1[i].m3[0].z);
    end4 = end4 * 33u + as_type<uint>(s1[i].m3[1].w);
    end4 = end4 * 33u + as_type<uint>(s1[(g + i + 8u) % n].m3[3].x);
    end4 = end4 * 33u + as_type<uint>(s1[(i * 24u) % n].m5.x);
    end4 = end4 * 33u + as_type<uint>(s2[(i * 1u) % n][1]);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

kernel void together_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup float *s0 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint atoms[1];
    threadgroup atomic_uint count;
    threadgroup uint list[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    s0[(i + 13u) % n] = as_type<float>(uint(2363130019u + i * 5u + g));
    if (i == n - 1u) atomic_store_explicit(&atoms[0], 746178u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint was3 = atomic_load_explicit(&atoms[0], memory_order_relaxed);
    bool done3 = false;
    for (uint k = 0; k < 65536u && !done3; k++) { done3 = atomic_compare_exchange_weak_explicit(&atoms[0], &was3, was3 + (g + i + 3u) * 3u, memory_order_relaxed, memory_order_relaxed); }
    if (!done3) gave_up = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = sum * 31u + as_type<uint>(s0[(in[(i + 5u) & 7u]) % n]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint was10 = atomic_load_explicit(&atoms[0], memory_order_relaxed);
    bool done10 = false;
    for (uint k = 0; k < 65536u && !done10; k++) { done10 = atomic_compare_exchange_weak_explicit(&atoms[0], &was10, was10 + (i * 21u) * 3u, memory_order_relaxed, memory_order_relaxed); }
    if (!done10) gave_up = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint joined17 = simd_or(uint(i * 14u));
    if (simd_is_first()) atomic_fetch_or_explicit(&count, joined17, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = (sum ^ atomic_load_explicit(&count, memory_order_relaxed)) * 3u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong ballot24 = ulong(simd_vote::vote_t(simd_ballot(((sum) & 3u) != 0u)));
    if (simd_is_first()) atomic_fetch_add_explicit(&count, uint(popcount(ballot24)), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = (sum ^ atomic_load_explicit(&count, memory_order_relaxed)) * 3u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float taken31 = s0[(in[(i + 3u) & 7u]) % n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s0[i] = taken31;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[i]);
    uint end1 = 1u;
    uint end2 = 2u;
    uint end3 = 3u;
    uint end4 = 4u;
    sum = sum * 3u + atomic_load_explicit(&atoms[0], memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_2_s0 {
    packed_char2 m0;
    half m1;
};
struct together_2_atoms { atomic_uint a0; ushort beside0; atomic_uint a1; ushort beside1; atomic_uint a2; ushort beside2; };
kernel void together_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_2_s0 s0[16];
    threadgroup char s1[16];
    threadgroup together_2_atoms box;
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    s0[i].m0[0] = as_type<char>(uchar(74u + i * 6u + g));
    s0[i].m0[1] = as_type<char>(uchar(126u + i * 8u + g));
    s0[i].m1 = as_type<half>(ushort(56534u + i * 3u + g));
    s1[(i + 4u) % n] = as_type<char>(uchar(19u + i * 3u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 188289u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a1, 813914u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a2, 156828u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    char taken8 = s1[(i * 9u) % n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s1[i] = taken8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s0[(i + 25u) % n].m1 = as_type<half>(ushort(in[(i + 6u) & 7u]));
    s0[(i + 25u) % n].m0[0] = as_type<char>(uchar(g + i + 16u));
    s0[(i + 25u) % n].m0[1] = as_type<char>(uchar(in[(i + 1u) & 7u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((threadgroup uchar *)&s1[n - 1u - i])[0] = uchar(i * 22u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s1[i] = as_type<char>(uchar(i * 38u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<uchar>(s0[(g + i + 17u) % n].m0[0]));
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[1]));
    uint end2 = 2u;
    end2 = end2 * 33u + uint(as_type<ushort>(s0[(12u + in[6]) % n].m1));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i]));
    uint end4 = 4u;
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a1, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a2, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_3_s1 {
    uchar m0[4];
    uint2 m1;
    half m2[2];
};
static void together_3_wait() { threadgroup_barrier(mem_flags::mem_threadgroup); }
kernel void together_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup together_3_s1 *s1 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup int4 s0[16];
    threadgroup atomic_uint atoms[2];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    s0[(i + 10u) % n].x = as_type<int>(uint(3646389099u + i * 6u + g));
    s0[(i + 10u) % n].y = as_type<int>(uint(709437168u + i * 8u + g));
    s0[(i + 10u) % n].z = as_type<int>(uint(2553692236u + i * 2u + g));
    s0[(i + 10u) % n].w = as_type<int>(uint(3677682317u + i * 2u + g));
    s1[n - 1u - i].m0[0] = as_type<uchar>(uchar(45u + i * 3u + g));
    s1[n - 1u - i].m0[1] = as_type<uchar>(uchar(64u + i * 7u + g));
    s1[n - 1u - i].m0[2] = as_type<uchar>(uchar(55u + i * 1u + g));
    s1[n - 1u - i].m0[3] = as_type<uchar>(uchar(126u + i * 7u + g));
    s1[n - 1u - i].m1.x = as_type<uint>(uint(3080149800u + i * 6u + g));
    s1[n - 1u - i].m1.y = as_type<uint>(uint(1649167202u + i * 3u + g));
    s1[n - 1u - i].m2[0] = as_type<half>(ushort(35666u + i * 1u + g));
    s1[n - 1u - i].m2[1] = as_type<half>(ushort(34352u + i * 2u + g));
    if (i == n - 1u) atomic_store_explicit(&atoms[0], 847190u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&atoms[1], 267579u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum ^= atomic_load_explicit(&atoms[0], memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s0[i].w = as_type<int>(uint((sum >> 2u)));
    s0[i].y = as_type<int>(uint(g + i + 28u));
    s0[i].x = as_type<int>(uint(8u + in[6]));
    s0[i].z = as_type<int>(uint(sum));
    together_3_wait();
    sum ^= atomic_load_explicit(&atoms[0], memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_xor_explicit(&atoms[1], 2u + in[0], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s1[i].m0[2] = as_type<uchar>(uchar(in[(i + 4u) & 7u]));
    s1[i].m1.x = as_type<uint>(uint(in[(i + 7u) & 7u]));
    s1[i].m0[1] = as_type<uchar>(uchar(32u + in[5]));
    together_3_wait();
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[(g + i + 14u) % n].x);
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m0[1]));
    end0 = end0 * 33u + uint(as_type<ushort>(s1[((sum >> 7u)) % n].m2[0]));
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[(i * 8u) % n].y);
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m0[2]));
    end1 = end1 * 33u + uint(as_type<ushort>(s1[i].m2[1]));
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[i].z);
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m0[3]));
    uint end3 = 3u;
    end3 = end3 * 33u + as_type<uint>(s0[(in[(i + 2u) & 7u]) % n].w);
    end3 = end3 * 33u + as_type<uint>(s1[i].m1.x);
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m0[0]));
    end4 = end4 * 33u + as_type<uint>(s1[i].m1.y);
    sum = sum * 3u + atomic_load_explicit(&atoms[0], memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&atoms[1], memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_4_s1 {
    half m0;
    ushort2 m1;
    packed_uint3 m2;
    uchar3 m3[4];
};
struct together_4_atoms { atomic_uint a0; ushort beside0; atomic_uint a1; ushort beside1; };
static void together_4_wait() { threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }
kernel void together_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup packed_uint3 *s0 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_4_s1 s1[12];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device together_4_atoms &box = *(device together_4_atoms *)(room + g * 16384u + 0u);
    s0[n - 1u - i][0] = as_type<uint>(uint(3360698890u + i * 5u + g));
    s0[n - 1u - i][1] = as_type<uint>(uint(3634693686u + i * 3u + g));
    s0[n - 1u - i][2] = as_type<uint>(uint(3296386505u + i * 2u + g));
    s1[i].m0 = as_type<half>(ushort(22901u + i * 5u + g));
    s1[i].m1.x = as_type<ushort>(ushort(52317u + i * 7u + g));
    s1[i].m1.y = as_type<ushort>(ushort(57274u + i * 5u + g));
    s1[i].m2[0] = as_type<uint>(uint(653135532u + i * 8u + g));
    s1[i].m2[1] = as_type<uint>(uint(3577601630u + i * 5u + g));
    s1[i].m2[2] = as_type<uint>(uint(2081096686u + i * 3u + g));
    s1[i].m3[0].x = as_type<uchar>(uchar(119u + i * 1u + g));
    s1[i].m3[0].y = as_type<uchar>(uchar(69u + i * 2u + g));
    s1[i].m3[0].z = as_type<uchar>(uchar(190u + i * 7u + g));
    s1[i].m3[1].x = as_type<uchar>(uchar(17u + i * 6u + g));
    s1[i].m3[1].y = as_type<uchar>(uchar(17u + i * 8u + g));
    s1[i].m3[1].z = as_type<uchar>(uchar(5u + i * 3u + g));
    s1[i].m3[2].x = as_type<uchar>(uchar(129u + i * 3u + g));
    s1[i].m3[2].y = as_type<uchar>(uchar(176u + i * 2u + g));
    s1[i].m3[2].z = as_type<uchar>(uchar(102u + i * 5u + g));
    s1[i].m3[3].x = as_type<uchar>(uchar(154u + i * 5u + g));
    s1[i].m3[3].y = as_type<uchar>(uchar(53u + i * 4u + g));
    s1[i].m3[3].z = as_type<uchar>(uchar(60u + i * 6u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 282139u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a1, 71884u, memory_order_relaxed);
    together_4_wait();
    uint was24 = atomic_load_explicit(&box.a1, memory_order_relaxed);
    bool done24 = false;
    for (uint k = 0; k < 65536u && !done24; k++) { done24 = atomic_compare_exchange_weak_explicit(&box.a1, &was24, was24 + ((sum >> 0u)) * 3u, memory_order_relaxed, memory_order_relaxed); }
    if (!done24) gave_up = 1u;
    together_4_wait();
    sum ^= atomic_load_explicit(&box.a1, memory_order_relaxed) * 7u;
    together_4_wait();
    sum ^= atomic_load_explicit(&box.a0, memory_order_relaxed) * 7u;
    together_4_wait();
    ((threadgroup uchar *)&s0[(i + 16u) % n])[9] = uchar(in[(i + 3u) & 7u]);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum ^= atomic_load_explicit(&box.a0, memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 31u + uint(as_type<uchar>(s1[(in[(i + 6u) & 7u]) % n].m3[0].z));
    together_4_wait();
    uint was39 = atomic_load_explicit(&box.a0, memory_order_relaxed);
    bool done39 = false;
    for (uint k = 0; k < 65536u && !done39; k++) { done39 = atomic_compare_exchange_weak_explicit(&box.a0, &was39, was39 + (38u + in[7]) * 3u, memory_order_relaxed, memory_order_relaxed); }
    if (!done39) gave_up = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[i][0]);
    end0 = end0 * 33u + uint(as_type<ushort>(s1[i].m1.y));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m3[0].y));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m3[2].x));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[(7u + in[2]) % n].m3[3].z));
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[i][1]);
    end1 = end1 * 33u + as_type<uint>(s1[i].m2[0]);
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m3[0].z));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m3[2].y));
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[(9u + in[2]) % n][2]);
    end2 = end2 * 33u + as_type<uint>(s1[i].m2[1]);
    end2 = end2 * 33u + uint(as_type<uchar>(s1[(14u + in[0]) % n].m3[1].x));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m3[2].z));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<ushort>(s1[i].m0));
    end3 = end3 * 33u + as_type<uint>(s1[(g + i + 5u) % n].m2[2]);
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m3[1].y));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m3[3].x));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<ushort>(s1[i].m1.x));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[((sum >> 5u)) % n].m3[0].x));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m3[1].z));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m3[3].y));
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a1, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_5_s0 {
    uchar3 m0[3];
    ushort3 m1;
    uchar m2;
};
struct together_5_atoms { atomic_uint a0; ushort beside0; atomic_uint a1; ushort beside1; atomic_uint a2; ushort beside2; };
static void together_5_wait() { threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }
kernel void together_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_5_s0 s0[16];
    threadgroup packed_char3 s1[16];
    threadgroup atomic_uint count;
    threadgroup uint list[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device together_5_atoms &box = *(device together_5_atoms *)(room + g * 16384u + 0u);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    s0[i].m0[0].x = as_type<uchar>(uchar(203u + i * 1u + g));
    s0[i].m0[0].y = as_type<uchar>(uchar(3u + i * 7u + g));
    s0[i].m0[0].z = as_type<uchar>(uchar(37u + i * 1u + g));
    s0[i].m0[1].x = as_type<uchar>(uchar(144u + i * 7u + g));
    s0[i].m0[1].y = as_type<uchar>(uchar(65u + i * 3u + g));
    s0[i].m0[1].z = as_type<uchar>(uchar(20u + i * 8u + g));
    s0[i].m0[2].x = as_type<uchar>(uchar(166u + i * 5u + g));
    s0[i].m0[2].y = as_type<uchar>(uchar(231u + i * 1u + g));
    s0[i].m0[2].z = as_type<uchar>(uchar(9u + i * 1u + g));
    s0[i].m1.x = as_type<ushort>(ushort(34400u + i * 3u + g));
    s0[i].m1.y = as_type<ushort>(ushort(2805u + i * 5u + g));
    s0[i].m1.z = as_type<ushort>(ushort(51170u + i * 2u + g));
    s0[i].m2 = as_type<uchar>(uchar(110u + i * 2u + g));
    s1[i][0] = as_type<char>(uchar(127u + i * 3u + g));
    s1[i][1] = as_type<char>(uchar(190u + i * 5u + g));
    s1[i][2] = as_type<char>(uchar(175u + i * 4u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 695222u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a1, 469252u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a2, 408632u, memory_order_relaxed);
    together_5_wait();
    atomic_fetch_add_explicit(&box.a2, sum, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    packed_char3 taken22 = s1[((sum >> 0u)) % n];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s1[n - 1u - i] = taken22;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint keep26 = (sum) & 1u, kept26 = simd_sum(keep26);
    uint before26 = simd_prefix_exclusive_sum(keep26);
    uint from26 = simd_is_first() ? atomic_fetch_add_explicit(&count, kept26, memory_order_relaxed) : 0u;
    from26 = simd_broadcast_first(from26);
    if (keep26 != 0u) { list[min(from26 + before26, 15u)] = sum; }
    together_5_wait();
    uint total31 = 0, all31 = atomic_load_explicit(&count, memory_order_relaxed);
    for (uint k = 0; k < min(all31, 16u); k++) { total31 += list[k] * 5u + 1u; }
    sum ^= total31;
    counts = counts * 33u + all31;
    together_5_wait();
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    together_5_wait();
    ((threadgroup uchar *)&s1[i])[0] = uchar(sum);
    together_5_wait();
    sum ^= atomic_load_explicit(&box.a0, memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<uchar>(s0[(29u + in[0]) % n].m0[0].x));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m0[1].z));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[(in[(i + 5u) & 7u]) % n].m1.y));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i][2]));
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[0].y));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[2].x));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[((sum >> 1u)) % n].m1.z));
    uint end2 = 2u;
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m0[0].z));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[(in[(i + 5u) & 7u]) % n].m0[2].y));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[(g + i + 22u) % n].m2));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m0[1].x));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m0[2].z));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i][0]));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m0[1].y));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m1.x));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i][1]));
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a1, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a2, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_6_s1 {
    packed_uchar4 m0[3];
    int m1;
    char2 m2;
    packed_int3 m3;
};
kernel void together_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup float4 s0[16];
    threadgroup together_6_s1 s1[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device atomic_uint *atoms = (device atomic_uint *)(room + g * 16384u + 0u);
    s0[(i + 5u) % n].x = as_type<float>(uint(3927395406u + i * 6u + g));
    s0[(i + 5u) % n].y = as_type<float>(uint(3370289514u + i * 6u + g));
    s0[(i + 5u) % n].z = as_type<float>(uint(2461488688u + i * 2u + g));
    s0[(i + 5u) % n].w = as_type<float>(uint(1940525319u + i * 5u + g));
    s1[n - 1u - i].m0[0][0] = as_type<uchar>(uchar(233u + i * 6u + g));
    s1[n - 1u - i].m0[0][1] = as_type<uchar>(uchar(237u + i * 7u + g));
    s1[n - 1u - i].m0[0][2] = as_type<uchar>(uchar(208u + i * 2u + g));
    s1[n - 1u - i].m0[0][3] = as_type<uchar>(uchar(236u + i * 1u + g));
    s1[n - 1u - i].m0[1][0] = as_type<uchar>(uchar(34u + i * 1u + g));
    s1[n - 1u - i].m0[1][1] = as_type<uchar>(uchar(134u + i * 8u + g));
    s1[n - 1u - i].m0[1][2] = as_type<uchar>(uchar(147u + i * 5u + g));
    s1[n - 1u - i].m0[1][3] = as_type<uchar>(uchar(200u + i * 4u + g));
    s1[n - 1u - i].m0[2][0] = as_type<uchar>(uchar(179u + i * 6u + g));
    s1[n - 1u - i].m0[2][1] = as_type<uchar>(uchar(92u + i * 6u + g));
    s1[n - 1u - i].m0[2][2] = as_type<uchar>(uchar(103u + i * 5u + g));
    s1[n - 1u - i].m0[2][3] = as_type<uchar>(uchar(118u + i * 6u + g));
    s1[n - 1u - i].m1 = as_type<int>(uint(2285474064u + i * 3u + g));
    s1[n - 1u - i].m2.x = as_type<char>(uchar(7u + i * 3u + g));
    s1[n - 1u - i].m2.y = as_type<char>(uchar(64u + i * 4u + g));
    s1[n - 1u - i].m3[0] = as_type<int>(uint(2417102497u + i * 3u + g));
    s1[n - 1u - i].m3[1] = as_type<int>(uint(3894703239u + i * 2u + g));
    s1[n - 1u - i].m3[2] = as_type<int>(uint(792852429u + i * 7u + g));
    if (i == n - 1u) atomic_store_explicit(&atoms[0], 984818u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&atoms[1], 763321u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 31u + as_type<uint>(s0[(7u + in[4]) % n].y);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint was28 = atomic_load_explicit(&atoms[0], memory_order_relaxed);
    bool done28 = false;
    for (uint k = 0; k < 65536u && !done28; k++) { done28 = atomic_compare_exchange_weak_explicit(&atoms[0], &was28, was28 + (i * 12u) * 3u, memory_order_relaxed, memory_order_relaxed); }
    if (!done28) gave_up = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    atomic_fetch_xor_explicit(&atoms[1], i * 32u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s1[i].m2.y = as_type<char>(uchar((sum >> 1u)));
    s1[i].m0[2][3] = as_type<uchar>(uchar((sum >> 3u)));
    s1[i].m0[1][2] = as_type<uchar>(uchar(sum));
    s1[i].m1 = as_type<int>(uint((sum >> 1u)));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    atomic_fetch_add_explicit(&atoms[1], i * 30u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[(in[(i + 0u) & 7u]) % n].x);
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m0[0][1]));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m0[1][2]));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m0[2][3]));
    end0 = end0 * 33u + as_type<uint>(s1[i].m3[1]);
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[(in[(i + 5u) & 7u]) % n].y);
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m0[0][2]));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m0[1][3]));
    end1 = end1 * 33u + as_type<uint>(s1[i].m1);
    end1 = end1 * 33u + as_type<uint>(s1[i].m3[2]);
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[i].z);
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m0[0][3]));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[(sum) % n].m0[2][0]));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m2.x));
    uint end3 = 3u;
    end3 = end3 * 33u + as_type<uint>(s0[i].w);
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m0[1][0]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m0[2][1]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m2.y));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s1[((sum >> 6u)) % n].m0[0][0]));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m0[1][1]));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m0[2][2]));
    end4 = end4 * 33u + as_type<uint>(s1[i].m3[0]);
    sum = sum * 3u + atomic_load_explicit(&atoms[0], memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&atoms[1], memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_7_atoms { atomic_uint a0; ushort beside0; atomic_uint a1; ushort beside1; atomic_uint a2; ushort beside2; };
kernel void together_7(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup half2 *s0 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_7_atoms box;
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    s0[n - 1u - i].x = as_type<half>(ushort(9716u + i * 1u + g));
    s0[n - 1u - i].y = as_type<half>(ushort(65208u + i * 3u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 853596u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a1, 272874u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a2, 385630u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_max_explicit(&box.a1, (sum >> 4u), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum ^= atomic_load_explicit(&box.a1, memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum ^= atomic_load_explicit(&box.a1, memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((threadgroup uchar *)&s0[n - 1u - i])[1] = uchar(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].x));
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<ushort>(s0[(g + i + 10u) % n].y));
    uint end2 = 2u;
    uint end3 = 3u;
    uint end4 = 4u;
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a1, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a2, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_8_atoms { atomic_uint a0; ushort beside0; atomic_uint a1; ushort beside1; atomic_uint a2; ushort beside2; };
kernel void together_8(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup short3 s0[16];
    threadgroup short s1[16];
    threadgroup packed_char4 s2[16];
    threadgroup together_8_atoms box;
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    s0[n - 1u - i].x = as_type<short>(ushort(54716u + i * 2u + g));
    s0[n - 1u - i].y = as_type<short>(ushort(65216u + i * 5u + g));
    s0[n - 1u - i].z = as_type<short>(ushort(44862u + i * 5u + g));
    s1[n - 1u - i] = as_type<short>(ushort(52764u + i * 1u + g));
    s2[i][0] = as_type<char>(uchar(173u + i * 2u + g));
    s2[i][1] = as_type<char>(uchar(221u + i * 7u + g));
    s2[i][2] = as_type<char>(uchar(31u + i * 8u + g));
    s2[i][3] = as_type<char>(uchar(75u + i * 8u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 949043u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a1, 412177u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a2, 121799u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 2u; r++) {
    s0[i].y = as_type<short>(ushort(sum + r));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = sum * 5u + uint(as_type<ushort>(s0[(i + r + 1u) % n].y));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_max_explicit(&box.a2, g + i + 34u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((threadgroup uchar *)&s2[(i + 29u) % n])[3] = uchar(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 2u; r++) {
    s0[i].z = as_type<short>(ushort(sum + r));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = sum * 5u + uint(as_type<ushort>(s0[(i + r + 1u) % n].z));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint was30 = atomic_load_explicit(&box.a1, memory_order_relaxed);
    bool done30 = false;
    for (uint k = 0; k < 65536u && !done30; k++) { done30 = atomic_compare_exchange_weak_explicit(&box.a1, &was30, was30 + (sum) * 3u, memory_order_relaxed, memory_order_relaxed); }
    if (!done30) gave_up = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_min_explicit(&box.a2, (sum >> 4u), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_min_explicit(&box.a1, in[(i + 3u) & 7u], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<ushort>(s0[(g + i + 36u) % n].x));
    end0 = end0 * 33u + uint(as_type<uchar>(s2[i][1]));
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].y));
    end1 = end1 * 33u + uint(as_type<uchar>(s2[i][2]));
    uint end2 = 2u;
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].z));
    end2 = end2 * 33u + uint(as_type<uchar>(s2[i][3]));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<ushort>(s1[(27u + in[2]) % n]));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s2[((sum >> 4u)) % n][0]));
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a1, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a2, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_9_s0_inner {
    uchar4 m0[4];
    ushort2 m1;
    uchar m2;
    half m3[4];
    packed_char4 m4[4];
};
struct together_9_s0 {
    char m0[3];
    ushort m1;
    packed_half2 m2;
    together_9_s0_inner m3;
};
static void together_9_wait() { threadgroup_barrier(mem_flags::mem_threadgroup); }
kernel void together_9(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup packed_int2 *s1 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_9_s0 s0[16];
    threadgroup atomic_uint atoms[2];
    threadgroup atomic_uint count;
    threadgroup uint list[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    s0[i].m0[0] = as_type<char>(uchar(76u + i * 6u + g));
    s0[i].m0[1] = as_type<char>(uchar(63u + i * 5u + g));
    s0[i].m0[2] = as_type<char>(uchar(135u + i * 1u + g));
    s0[i].m1 = as_type<ushort>(ushort(23708u + i * 1u + g));
    s0[i].m2[0] = as_type<half>(ushort(5132u + i * 3u + g));
    s0[i].m2[1] = as_type<half>(ushort(60670u + i * 7u + g));
    s0[i].m3.m0[0].x = as_type<uchar>(uchar(95u + i * 4u + g));
    s0[i].m3.m0[0].y = as_type<uchar>(uchar(24u + i * 6u + g));
    s0[i].m3.m0[0].z = as_type<uchar>(uchar(70u + i * 1u + g));
    s0[i].m3.m0[0].w = as_type<uchar>(uchar(131u + i * 6u + g));
    s0[i].m3.m0[1].x = as_type<uchar>(uchar(245u + i * 2u + g));
    s0[i].m3.m0[1].y = as_type<uchar>(uchar(90u + i * 3u + g));
    s0[i].m3.m0[1].z = as_type<uchar>(uchar(155u + i * 5u + g));
    s0[i].m3.m0[1].w = as_type<uchar>(uchar(103u + i * 2u + g));
    s0[i].m3.m0[2].x = as_type<uchar>(uchar(173u + i * 8u + g));
    s0[i].m3.m0[2].y = as_type<uchar>(uchar(144u + i * 7u + g));
    s0[i].m3.m0[2].z = as_type<uchar>(uchar(137u + i * 7u + g));
    s0[i].m3.m0[2].w = as_type<uchar>(uchar(77u + i * 4u + g));
    s0[i].m3.m0[3].x = as_type<uchar>(uchar(161u + i * 5u + g));
    s0[i].m3.m0[3].y = as_type<uchar>(uchar(140u + i * 3u + g));
    s0[i].m3.m0[3].z = as_type<uchar>(uchar(13u + i * 2u + g));
    s0[i].m3.m0[3].w = as_type<uchar>(uchar(44u + i * 4u + g));
    s0[i].m3.m1.x = as_type<ushort>(ushort(14091u + i * 7u + g));
    s0[i].m3.m1.y = as_type<ushort>(ushort(17989u + i * 1u + g));
    s0[i].m3.m2 = as_type<uchar>(uchar(64u + i * 5u + g));
    s0[i].m3.m3[0] = as_type<half>(ushort(61920u + i * 5u + g));
    s0[i].m3.m3[1] = as_type<half>(ushort(31013u + i * 3u + g));
    s0[i].m3.m3[2] = as_type<half>(ushort(26429u + i * 2u + g));
    s0[i].m3.m3[3] = as_type<half>(ushort(48818u + i * 6u + g));
    s0[i].m3.m4[0][0] = as_type<char>(uchar(17u + i * 6u + g));
    s0[i].m3.m4[0][1] = as_type<char>(uchar(139u + i * 1u + g));
    s0[i].m3.m4[0][2] = as_type<char>(uchar(158u + i * 5u + g));
    s0[i].m3.m4[0][3] = as_type<char>(uchar(114u + i * 3u + g));
    s0[i].m3.m4[1][0] = as_type<char>(uchar(39u + i * 2u + g));
    s0[i].m3.m4[1][1] = as_type<char>(uchar(233u + i * 3u + g));
    s0[i].m3.m4[1][2] = as_type<char>(uchar(173u + i * 4u + g));
    s0[i].m3.m4[1][3] = as_type<char>(uchar(123u + i * 6u + g));
    s0[i].m3.m4[2][0] = as_type<char>(uchar(93u + i * 5u + g));
    s0[i].m3.m4[2][1] = as_type<char>(uchar(40u + i * 3u + g));
    s0[i].m3.m4[2][2] = as_type<char>(uchar(217u + i * 7u + g));
    s0[i].m3.m4[2][3] = as_type<char>(uchar(213u + i * 8u + g));
    s0[i].m3.m4[3][0] = as_type<char>(uchar(103u + i * 2u + g));
    s0[i].m3.m4[3][1] = as_type<char>(uchar(250u + i * 3u + g));
    s0[i].m3.m4[3][2] = as_type<char>(uchar(69u + i * 5u + g));
    s0[i].m3.m4[3][3] = as_type<char>(uchar(170u + i * 1u + g));
    s1[i][0] = as_type<int>(uint(3950000543u + i * 3u + g));
    s1[i][1] = as_type<int>(uint(1629967345u + i * 2u + g));
    if (i == n - 1u) atomic_store_explicit(&atoms[0], 481850u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&atoms[1], 31841u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint keep50 = ((sum >> 7u)) & 1u, kept50 = simd_sum(keep50);
    uint before50 = simd_prefix_exclusive_sum(keep50);
    uint from50 = simd_is_first() ? atomic_fetch_add_explicit(&count, kept50, memory_order_relaxed) : 0u;
    from50 = simd_broadcast_first(from50);
    if (keep50 != 0u) { list[min(from50 + before50, 15u)] = in[(i + 5u) & 7u]; }
    together_9_wait();
    uint total55 = 0, all55 = atomic_load_explicit(&count, memory_order_relaxed);
    for (uint k = 0; k < min(all55, 16u); k++) { total55 += list[k] * 5u + 1u; }
    sum ^= total55;
    counts = counts * 33u + all55;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = sum * 31u + uint(as_type<uchar>(s0[(i * 34u) % n].m3.m4[0][3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&atoms[1], (sum >> 3u), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum ^= atomic_load_explicit(&atoms[0], memory_order_relaxed) * 7u;
    together_9_wait();
    sum = sum * 31u + as_type<uint>(s1[((sum >> 5u)) % n][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint keep71 = (in[(i + 7u) & 7u]) & 1u, kept71 = simd_sum(keep71);
    uint before71 = simd_prefix_exclusive_sum(keep71);
    uint from71 = simd_is_first() ? atomic_fetch_add_explicit(&count, kept71, memory_order_relaxed) : 0u;
    from71 = simd_broadcast_first(from71);
    if (keep71 != 0u) { list[min(from71 + before71, 15u)] = (sum >> 5u); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total76 = 0, all76 = atomic_load_explicit(&count, memory_order_relaxed);
    for (uint k = 0; k < min(all76, 16u); k++) { total76 += list[k] * 5u + 1u; }
    sum ^= total76;
    counts = counts * 33u + all76;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    together_9_wait();
    s0[n - 1u - i].m3.m0[0].y = as_type<uchar>(uchar((sum >> 3u)));
    s0[n - 1u - i].m3.m4[2][0] = as_type<char>(uchar(sum));
    s0[n - 1u - i].m0[1] = as_type<char>(uchar(sum));
    together_9_wait();
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m0[0]));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m2[1]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[((sum >> 6u)) % n].m3.m0[1].x));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m3.m0[2].y));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[((sum >> 3u)) % n].m3.m0[3].z));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m3.m3[0]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m3.m4[0][1]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m3.m4[1][2]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m3.m4[2][3]));
    end0 = end0 * 33u + as_type<uint>(s1[i][0]);
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[1]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m3.m0[0].x));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m3.m0[1].y));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m3.m0[2].z));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m3.m0[3].w));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[(12u + in[2]) % n].m3.m3[1]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m3.m4[0][2]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[((sum >> 1u)) % n].m3.m4[1][3]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m3.m4[3][0]));
    end1 = end1 * 33u + as_type<uint>(s1[(g + i + 35u) % n][1]);
    uint end2 = 2u;
    end2 = end2 * 33u + uint(as_type<uchar>(s0[(sum) % n].m0[2]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m3.m0[0].y));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m3.m0[1].z));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m3.m0[2].w));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m3.m1.x));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m3.m3[2]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m3.m4[0][3]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m3.m4[2][0]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m3.m4[3][1]));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m1));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m3.m0[0].z));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m3.m0[1].w));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m3.m0[3].x));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m3.m1.y));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[(g + i + 16u) % n].m3.m3[3]));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m3.m4[1][0]));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m3.m4[2][1]));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[(i * 20u) % n].m3.m4[3][2]));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m2[0]));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[((sum >> 4u)) % n].m3.m0[0].w));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m3.m0[2].x));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[(17u + in[1]) % n].m3.m0[3].y));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[((sum >> 2u)) % n].m3.m2));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m3.m4[0][0]));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m3.m4[1][1]));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m3.m4[2][2]));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m3.m4[3][3]));
    sum = sum * 3u + atomic_load_explicit(&atoms[0], memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&atoms[1], memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_10_s0 {
    int m0[3];
    packed_short4 m1;
    packed_short2 m2;
    packed_half4 m3[2];
};
struct together_10_atoms { atomic_uint a0; ushort beside0; };
kernel void together_10(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup together_10_s0 *s0 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device uchar4 *s1 = (device uchar4 *)(room + g * 16384u + 0u);
    device together_10_atoms &box = *(device together_10_atoms *)(room + g * 16384u + 128u);
    s0[n - 1u - i].m0[0] = as_type<int>(uint(1680698326u + i * 4u + g));
    s0[n - 1u - i].m0[1] = as_type<int>(uint(354634168u + i * 2u + g));
    s0[n - 1u - i].m0[2] = as_type<int>(uint(657476703u + i * 1u + g));
    s0[n - 1u - i].m1[0] = as_type<short>(ushort(1983u + i * 7u + g));
    s0[n - 1u - i].m1[1] = as_type<short>(ushort(25075u + i * 7u + g));
    s0[n - 1u - i].m1[2] = as_type<short>(ushort(44722u + i * 3u + g));
    s0[n - 1u - i].m1[3] = as_type<short>(ushort(38732u + i * 3u + g));
    s0[n - 1u - i].m2[0] = as_type<short>(ushort(44085u + i * 2u + g));
    s0[n - 1u - i].m2[1] = as_type<short>(ushort(60782u + i * 4u + g));
    s0[n - 1u - i].m3[0][0] = as_type<half>(ushort(55700u + i * 7u + g));
    s0[n - 1u - i].m3[0][1] = as_type<half>(ushort(9137u + i * 5u + g));
    s0[n - 1u - i].m3[0][2] = as_type<half>(ushort(13265u + i * 7u + g));
    s0[n - 1u - i].m3[0][3] = as_type<half>(ushort(23387u + i * 3u + g));
    s0[n - 1u - i].m3[1][0] = as_type<half>(ushort(14752u + i * 5u + g));
    s0[n - 1u - i].m3[1][1] = as_type<half>(ushort(46486u + i * 3u + g));
    s0[n - 1u - i].m3[1][2] = as_type<half>(ushort(22788u + i * 8u + g));
    s0[n - 1u - i].m3[1][3] = as_type<half>(ushort(35085u + i * 5u + g));
    s1[(i + 3u) % n].x = as_type<uchar>(uchar(53u + i * 8u + g));
    s1[(i + 3u) % n].y = as_type<uchar>(uchar(5u + i * 5u + g));
    s1[(i + 3u) % n].z = as_type<uchar>(uchar(204u + i * 2u + g));
    s1[(i + 3u) % n].w = as_type<uchar>(uchar(157u + i * 6u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 791411u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s0[(i + 2u) % n].m0[2] ^= int(g + i + 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    ((threadgroup uchar *)&s0[i])[32] = uchar(8u + in[6]);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum ^= atomic_load_explicit(&box.a0, memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    ((threadgroup uchar *)&s0[(i + 27u) % n])[0] = uchar(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    atomic_fetch_or_explicit(&box.a0, sum, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s1[i].w = as_type<uchar>(uchar(sum));
    s1[i].y = as_type<uchar>(uchar(in[(i + 7u) & 7u]));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[i].m0[0]);
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m1[2]));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[(g + i + 33u) % n].m3[0][1]));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m3[1][2]));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].w));
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[i].m0[1]);
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].m1[3]));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].m3[0][2]));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].m3[1][3]));
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[(i * 3u) % n].m0[2]);
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m2[0]));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m3[0][3]));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[(g + i + 31u) % n].x));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m1[0]));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[(i * 28u) % n].m2[1]));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[(sum) % n].m3[1][0]));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[(37u + in[1]) % n].y));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m1[1]));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m3[0][0]));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m3[1][1]));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].z));
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_11_s1 {
    uchar m0[4];
    half m1;
    packed_int3 m2;
    char4 m3[4];
};
kernel void together_11(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_11_s1 s1[7];
    threadgroup int2 s2[7];
    threadgroup atomic_uint count;
    threadgroup uint list[7];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device int3 *s0 = (device int3 *)(room + g * 16384u + 0u);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    s0[n - 1u - i].x = as_type<int>(uint(1436592918u + i * 1u + g));
    s0[n - 1u - i].y = as_type<int>(uint(3962512353u + i * 3u + g));
    s0[n - 1u - i].z = as_type<int>(uint(3907806615u + i * 6u + g));
    s1[i].m0[0] = as_type<uchar>(uchar(37u + i * 3u + g));
    s1[i].m0[1] = as_type<uchar>(uchar(150u + i * 2u + g));
    s1[i].m0[2] = as_type<uchar>(uchar(103u + i * 6u + g));
    s1[i].m0[3] = as_type<uchar>(uchar(221u + i * 7u + g));
    s1[i].m1 = as_type<half>(ushort(53836u + i * 6u + g));
    s1[i].m2[0] = as_type<int>(uint(4276288862u + i * 6u + g));
    s1[i].m2[1] = as_type<int>(uint(3658752435u + i * 5u + g));
    s1[i].m2[2] = as_type<int>(uint(2614937591u + i * 6u + g));
    s1[i].m3[0].x = as_type<char>(uchar(9u + i * 2u + g));
    s1[i].m3[0].y = as_type<char>(uchar(196u + i * 4u + g));
    s1[i].m3[0].z = as_type<char>(uchar(209u + i * 5u + g));
    s1[i].m3[0].w = as_type<char>(uchar(193u + i * 7u + g));
    s1[i].m3[1].x = as_type<char>(uchar(140u + i * 5u + g));
    s1[i].m3[1].y = as_type<char>(uchar(146u + i * 2u + g));
    s1[i].m3[1].z = as_type<char>(uchar(19u + i * 3u + g));
    s1[i].m3[1].w = as_type<char>(uchar(231u + i * 5u + g));
    s1[i].m3[2].x = as_type<char>(uchar(105u + i * 2u + g));
    s1[i].m3[2].y = as_type<char>(uchar(32u + i * 5u + g));
    s1[i].m3[2].z = as_type<char>(uchar(141u + i * 5u + g));
    s1[i].m3[2].w = as_type<char>(uchar(60u + i * 4u + g));
    s1[i].m3[3].x = as_type<char>(uchar(25u + i * 5u + g));
    s1[i].m3[3].y = as_type<char>(uchar(184u + i * 8u + g));
    s1[i].m3[3].z = as_type<char>(uchar(12u + i * 5u + g));
    s1[i].m3[3].w = as_type<char>(uchar(201u + i * 4u + g));
    s2[i].x = as_type<int>(uint(2365293137u + i * 6u + g));
    s2[i].y = as_type<int>(uint(1458851713u + i * 5u + g));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s0[(i + 15u) % n].x = as_type<int>(uint((sum >> 2u)));
    s0[(i + 15u) % n].z = as_type<int>(uint(i * 12u));
    s0[(i + 15u) % n].y = as_type<int>(uint(g + i + 8u));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint keep34 = ((sum >> 3u)) & 1u, kept34 = simd_sum(keep34);
    uint before34 = simd_prefix_exclusive_sum(keep34);
    uint from34 = simd_is_first() ? atomic_fetch_add_explicit(&count, kept34, memory_order_relaxed) : 0u;
    from34 = simd_broadcast_first(from34);
    if (keep34 != 0u) { list[min(from34 + before34, 6u)] = g + i + 18u; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint total39 = 0, all39 = atomic_load_explicit(&count, memory_order_relaxed);
    for (uint k = 0; k < min(all39, 7u); k++) { total39 += list[k] * 5u + 1u; }
    sum ^= total39;
    counts = counts * 33u + all39;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    together_11_s1 taken47 = s1[(in[(i + 5u) & 7u]) % n];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s1[i] = taken47;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 31u + uint(as_type<uchar>(s1[(i * 17u) % n].m3[2].y));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 31u + as_type<uint>(s0[(g + i + 34u) % n].x);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 31u + as_type<uint>(s2[(g + i + 29u) % n].y);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s1[(i + 17u) % n].m3[1].x = as_type<char>(uchar(g + i + 13u));
    s1[(i + 17u) % n].m3[3].x = as_type<char>(uchar(sum));
    s1[(i + 17u) % n].m0[2] = as_type<uchar>(uchar((sum >> 7u)));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[(i * 37u) % n].x);
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m0[2]));
    end0 = end0 * 33u + as_type<uint>(s1[i].m2[2]);
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m3[1].x));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[i].m3[2].y));
    end0 = end0 * 33u + uint(as_type<uchar>(s1[(in[(i + 0u) & 7u]) % n].m3[3].z));
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[i].y);
    end1 = end1 * 33u + uint(as_type<uchar>(s1[((sum >> 3u)) % n].m0[3]));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m3[0].x));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m3[1].y));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m3[2].z));
    end1 = end1 * 33u + uint(as_type<uchar>(s1[i].m3[3].w));
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[i].z);
    end2 = end2 * 33u + uint(as_type<ushort>(s1[i].m1));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m3[0].y));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m3[1].z));
    end2 = end2 * 33u + uint(as_type<uchar>(s1[i].m3[2].w));
    end2 = end2 * 33u + as_type<uint>(s2[i].x);
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m0[0]));
    end3 = end3 * 33u + as_type<uint>(s1[i].m2[0]);
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m3[0].z));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m3[1].w));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i].m3[3].x));
    end3 = end3 * 33u + as_type<uint>(s2[i].y);
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m0[1]));
    end4 = end4 * 33u + as_type<uint>(s1[i].m2[1]);
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m3[0].w));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m3[2].x));
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i].m3[3].y));
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

static void together_12_wait() { threadgroup_barrier(mem_flags::mem_threadgroup); }
kernel void together_12(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup float2 *s0 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint atoms[1];
    threadgroup atomic_uint count;
    threadgroup uint list[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    s0[i].x = as_type<float>(uint(1098671207u + i * 1u + g));
    s0[i].y = as_type<float>(uint(1316150036u + i * 7u + g));
    if (i == n - 1u) atomic_store_explicit(&atoms[0], 15687u, memory_order_relaxed);
    together_12_wait();
    sum = sum * 31u + as_type<uint>(s0[(sum) % n].x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s0[(i + 25u) % n].y = as_type<float>(uint(i * 33u));
    s0[(i + 25u) % n].x = as_type<float>(uint(sum));
    together_12_wait();
    uint keep9 = (g + i + 15u) & 1u, kept9 = simd_sum(keep9);
    uint before9 = simd_prefix_exclusive_sum(keep9);
    uint from9 = simd_is_first() ? atomic_fetch_add_explicit(&count, kept9, memory_order_relaxed) : 0u;
    from9 = simd_broadcast_first(from9);
    if (keep9 != 0u) { list[min(from9 + before9, 15u)] = 5u + in[7]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total14 = 0, all14 = atomic_load_explicit(&count, memory_order_relaxed);
    for (uint k = 0; k < min(all14, 16u); k++) { total14 += list[k] * 5u + 1u; }
    sum ^= total14;
    counts = counts * 33u + all14;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 3u; r++) {
    s0[i].x = as_type<float>(uint(sum + r));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = sum * 5u + as_type<uint>(s0[(i + r + 1u) % n].x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    together_12_wait();
    sum ^= atomic_load_explicit(&atoms[0], memory_order_relaxed) * 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[i].x);
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[i].y);
    uint end2 = 2u;
    uint end3 = 3u;
    uint end4 = 4u;
    sum = sum * 3u + atomic_load_explicit(&atoms[0], memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_13_s2 {
    float m0;
    packed_half3 m1[2];
    short m2[2];
};
kernel void together_13(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup char *s1 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup int3 s0[16];
    threadgroup atomic_uint count;
    threadgroup uint list[16];
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device together_13_s2 *s2 = (device together_13_s2 *)(room + g * 16384u + 0u);
    if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    s0[i].x = as_type<int>(uint(284183369u + i * 1u + g));
    s0[i].y = as_type<int>(uint(38492761u + i * 1u + g));
    s0[i].z = as_type<int>(uint(2310463237u + i * 6u + g));
    s1[i] = as_type<char>(uchar(156u + i * 1u + g));
    s2[i].m0 = as_type<float>(uint(2014161850u + i * 4u + g));
    s2[i].m1[0][0] = as_type<half>(ushort(17449u + i * 5u + g));
    s2[i].m1[0][1] = as_type<half>(ushort(38122u + i * 5u + g));
    s2[i].m1[0][2] = as_type<half>(ushort(58247u + i * 4u + g));
    s2[i].m1[1][0] = as_type<half>(ushort(11971u + i * 4u + g));
    s2[i].m1[1][1] = as_type<half>(ushort(25654u + i * 1u + g));
    s2[i].m1[1][2] = as_type<half>(ushort(15636u + i * 8u + g));
    s2[i].m2[0] = as_type<short>(ushort(2316u + i * 6u + g));
    s2[i].m2[1] = as_type<short>(ushort(21409u + i * 7u + g));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 31u + uint(as_type<ushort>(s2[(g + i + 12u) % n].m1[0][2]));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s0[i].y = as_type<int>(uint(sum));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint r = 0; r < 2u; r++) {
    s0[i].x = as_type<int>(uint(sum + r));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = sum * 5u + as_type<uint>(s0[(i + r + 1u) % n].x);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint end0 = 0u;
    end0 = end0 * 33u + as_type<uint>(s0[i].x);
    end0 = end0 * 33u + uint(as_type<ushort>(s2[(g + i + 8u) % n].m1[0][0]));
    end0 = end0 * 33u + uint(as_type<ushort>(s2[i].m1[1][2]));
    uint end1 = 1u;
    end1 = end1 * 33u + as_type<uint>(s0[i].y);
    end1 = end1 * 33u + uint(as_type<ushort>(s2[(sum) % n].m1[0][1]));
    end1 = end1 * 33u + uint(as_type<ushort>(s2[i].m2[0]));
    uint end2 = 2u;
    end2 = end2 * 33u + as_type<uint>(s0[(i * 13u) % n].z);
    end2 = end2 * 33u + uint(as_type<ushort>(s2[i].m1[0][2]));
    end2 = end2 * 33u + uint(as_type<ushort>(s2[i].m2[1]));
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i]));
    end3 = end3 * 33u + uint(as_type<ushort>(s2[i].m1[1][0]));
    uint end4 = 4u;
    end4 = end4 * 33u + as_type<uint>(s2[i].m0);
    end4 = end4 * 33u + uint(as_type<ushort>(s2[i].m1[1][1]));
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_14_s0 {
    char3 m0[2];
    uchar m1[3];
    packed_half4 m2;
    packed_int2 m3;
    int3 m4;
};
struct together_14_atoms { atomic_uint a0; ushort beside0; };
static void together_14_wait() { threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }
kernel void together_14(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_14_atoms box;
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    device together_14_s0 *s0 = (device together_14_s0 *)(room + g * 16384u + 0u);
    device short2 *s1 = (device short2 *)(room + g * 16384u + 768u);
    s0[(i + 3u) % n].m0[0].x = as_type<char>(uchar(60u + i * 6u + g));
    s0[(i + 3u) % n].m0[0].y = as_type<char>(uchar(165u + i * 6u + g));
    s0[(i + 3u) % n].m0[0].z = as_type<char>(uchar(43u + i * 5u + g));
    s0[(i + 3u) % n].m0[1].x = as_type<char>(uchar(219u + i * 8u + g));
    s0[(i + 3u) % n].m0[1].y = as_type<char>(uchar(79u + i * 2u + g));
    s0[(i + 3u) % n].m0[1].z = as_type<char>(uchar(109u + i * 3u + g));
    s0[(i + 3u) % n].m1[0] = as_type<uchar>(uchar(140u + i * 6u + g));
    s0[(i + 3u) % n].m1[1] = as_type<uchar>(uchar(226u + i * 8u + g));
    s0[(i + 3u) % n].m1[2] = as_type<uchar>(uchar(234u + i * 2u + g));
    s0[(i + 3u) % n].m2[0] = as_type<half>(ushort(55364u + i * 3u + g));
    s0[(i + 3u) % n].m2[1] = as_type<half>(ushort(44860u + i * 6u + g));
    s0[(i + 3u) % n].m2[2] = as_type<half>(ushort(4534u + i * 3u + g));
    s0[(i + 3u) % n].m2[3] = as_type<half>(ushort(31429u + i * 1u + g));
    s0[(i + 3u) % n].m3[0] = as_type<int>(uint(4231090515u + i * 1u + g));
    s0[(i + 3u) % n].m3[1] = as_type<int>(uint(3118775488u + i * 4u + g));
    s0[(i + 3u) % n].m4.x = as_type<int>(uint(2789461608u + i * 6u + g));
    s0[(i + 3u) % n].m4.y = as_type<int>(uint(3158414787u + i * 6u + g));
    s0[(i + 3u) % n].m4.z = as_type<int>(uint(2180752446u + i * 6u + g));
    s1[(i + 28u) % n].x = as_type<short>(ushort(22418u + i * 2u + g));
    s1[(i + 28u) % n].y = as_type<short>(ushort(12100u + i * 7u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 34215u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum ^= atomic_load_explicit(&box.a0, memory_order_relaxed) * 7u;
    together_14_wait();
    s1[n - 1u - i].x ^= short(in[(i + 0u) & 7u]);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum ^= atomic_load_explicit(&box.a0, memory_order_relaxed) * 7u;
    together_14_wait();
    s0[(i + 12u) % n].m0[1].z = as_type<char>(uchar(i * 37u));
    s0[(i + 12u) % n].m1[1] = as_type<uchar>(uchar(29u + in[6]));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint r = 0; r < 4u; r++) {
    s0[i].m2[2] = as_type<half>(ushort(sum + r));
    together_14_wait();
    sum = sum * 5u + uint(as_type<ushort>(s0[(i + r + 1u) % n].m2[2]));
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    together_14_wait();
    s0[i].m0[1].z = as_type<char>(uchar((sum >> 5u)));
    together_14_wait();
    together_14_s0 taken40 = s0[(14u + in[3]) % n];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    s0[n - 1u - i] = taken40;
    together_14_wait();
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m0[0].x));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[(in[(i + 7u) & 7u]) % n].m0[1].z));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m2[1]));
    end0 = end0 * 33u + as_type<uint>(s0[i].m4.x);
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[0].y));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[(i * 32u) % n].m1[0]));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].m2[2]));
    end1 = end1 * 33u + as_type<uint>(s0[i].m4.y);
    uint end2 = 2u;
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m0[0].z));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m1[1]));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m2[3]));
    end2 = end2 * 33u + as_type<uint>(s0[(in[(i + 4u) & 7u]) % n].m4.z);
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m0[1].x));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[(i * 37u) % n].m1[2]));
    end3 = end3 * 33u + as_type<uint>(s0[(in[(i + 6u) & 7u]) % n].m3[0]);
    end3 = end3 * 33u + uint(as_type<ushort>(s1[i].x));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m0[1].y));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m2[0]));
    end4 = end4 * 33u + as_type<uint>(s0[(sum) % n].m3[1]);
    end4 = end4 * 33u + uint(as_type<ushort>(s1[i].y));
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}

struct together_15_s0_inner {
    packed_uchar4 m0[3];
    packed_short2 m1[3];
    ushort3 m2[3];
    ushort m3;
};
struct together_15_s0 {
    packed_uchar4 m0[3];
    short4 m1;
    together_15_s0_inner m2;
    uint4 m3;
};
struct together_15_atoms { atomic_uint a0; ushort beside0; atomic_uint a1; ushort beside1; };
kernel void together_15(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    device uchar *room [[buffer(2)]],
    threadgroup packed_char2 *s1 [[threadgroup(0)]],
    uint i [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint2 size [[threads_per_threadgroup]]) {
    threadgroup together_15_s0 s0[16];
    threadgroup together_15_atoms box;
    uint n = size.x * size.y, g = group.y * groups.x + group.x;
    uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;
    s0[i].m0[0][0] = as_type<uchar>(uchar(113u + i * 6u + g));
    s0[i].m0[0][1] = as_type<uchar>(uchar(49u + i * 3u + g));
    s0[i].m0[0][2] = as_type<uchar>(uchar(34u + i * 8u + g));
    s0[i].m0[0][3] = as_type<uchar>(uchar(238u + i * 1u + g));
    s0[i].m0[1][0] = as_type<uchar>(uchar(244u + i * 6u + g));
    s0[i].m0[1][1] = as_type<uchar>(uchar(145u + i * 6u + g));
    s0[i].m0[1][2] = as_type<uchar>(uchar(248u + i * 3u + g));
    s0[i].m0[1][3] = as_type<uchar>(uchar(145u + i * 8u + g));
    s0[i].m0[2][0] = as_type<uchar>(uchar(122u + i * 1u + g));
    s0[i].m0[2][1] = as_type<uchar>(uchar(147u + i * 4u + g));
    s0[i].m0[2][2] = as_type<uchar>(uchar(226u + i * 1u + g));
    s0[i].m0[2][3] = as_type<uchar>(uchar(113u + i * 3u + g));
    s0[i].m1.x = as_type<short>(ushort(33393u + i * 4u + g));
    s0[i].m1.y = as_type<short>(ushort(64721u + i * 7u + g));
    s0[i].m1.z = as_type<short>(ushort(65116u + i * 8u + g));
    s0[i].m1.w = as_type<short>(ushort(8083u + i * 6u + g));
    s0[i].m2.m0[0][0] = as_type<uchar>(uchar(67u + i * 3u + g));
    s0[i].m2.m0[0][1] = as_type<uchar>(uchar(253u + i * 3u + g));
    s0[i].m2.m0[0][2] = as_type<uchar>(uchar(84u + i * 3u + g));
    s0[i].m2.m0[0][3] = as_type<uchar>(uchar(46u + i * 5u + g));
    s0[i].m2.m0[1][0] = as_type<uchar>(uchar(59u + i * 7u + g));
    s0[i].m2.m0[1][1] = as_type<uchar>(uchar(119u + i * 8u + g));
    s0[i].m2.m0[1][2] = as_type<uchar>(uchar(130u + i * 5u + g));
    s0[i].m2.m0[1][3] = as_type<uchar>(uchar(43u + i * 5u + g));
    s0[i].m2.m0[2][0] = as_type<uchar>(uchar(151u + i * 4u + g));
    s0[i].m2.m0[2][1] = as_type<uchar>(uchar(72u + i * 3u + g));
    s0[i].m2.m0[2][2] = as_type<uchar>(uchar(174u + i * 1u + g));
    s0[i].m2.m0[2][3] = as_type<uchar>(uchar(208u + i * 6u + g));
    s0[i].m2.m1[0][0] = as_type<short>(ushort(7802u + i * 7u + g));
    s0[i].m2.m1[0][1] = as_type<short>(ushort(24904u + i * 3u + g));
    s0[i].m2.m1[1][0] = as_type<short>(ushort(40509u + i * 8u + g));
    s0[i].m2.m1[1][1] = as_type<short>(ushort(29452u + i * 8u + g));
    s0[i].m2.m1[2][0] = as_type<short>(ushort(23839u + i * 4u + g));
    s0[i].m2.m1[2][1] = as_type<short>(ushort(3540u + i * 2u + g));
    s0[i].m2.m2[0].x = as_type<ushort>(ushort(47317u + i * 2u + g));
    s0[i].m2.m2[0].y = as_type<ushort>(ushort(6376u + i * 7u + g));
    s0[i].m2.m2[0].z = as_type<ushort>(ushort(8998u + i * 8u + g));
    s0[i].m2.m2[1].x = as_type<ushort>(ushort(26028u + i * 3u + g));
    s0[i].m2.m2[1].y = as_type<ushort>(ushort(31131u + i * 8u + g));
    s0[i].m2.m2[1].z = as_type<ushort>(ushort(34207u + i * 1u + g));
    s0[i].m2.m2[2].x = as_type<ushort>(ushort(38479u + i * 4u + g));
    s0[i].m2.m2[2].y = as_type<ushort>(ushort(62053u + i * 8u + g));
    s0[i].m2.m2[2].z = as_type<ushort>(ushort(32000u + i * 7u + g));
    s0[i].m2.m3 = as_type<ushort>(ushort(19053u + i * 6u + g));
    s0[i].m3.x = as_type<uint>(uint(3332349347u + i * 3u + g));
    s0[i].m3.y = as_type<uint>(uint(3615920494u + i * 5u + g));
    s0[i].m3.z = as_type<uint>(uint(774832881u + i * 1u + g));
    s0[i].m3.w = as_type<uint>(uint(2389860502u + i * 1u + g));
    s1[i][0] = as_type<char>(uchar(249u + i * 4u + g));
    s1[i][1] = as_type<char>(uchar(114u + i * 6u + g));
    if (i == n - 1u) atomic_store_explicit(&box.a0, 463048u, memory_order_relaxed);
    if (i == n - 1u) atomic_store_explicit(&box.a1, 351584u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((threadgroup uchar *)&s0[n - 1u - i])[39] = uchar((sum >> 7u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_sub_explicit(&box.a0, g + i + 35u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((threadgroup uchar *)&s1[i])[1] = uchar(g + i + 9u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint end0 = 0u;
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m0[0][0]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m0[1][1]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m0[2][2]));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[(i * 12u) % n].m1.w));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m2.m0[1][0]));
    end0 = end0 * 33u + uint(as_type<uchar>(s0[i].m2.m0[2][1]));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m2.m1[1][0]));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m2.m2[0].y));
    end0 = end0 * 33u + uint(as_type<ushort>(s0[i].m2.m2[2].x));
    end0 = end0 * 33u + as_type<uint>(s0[i].m3.y);
    uint end1 = 1u;
    end1 = end1 * 33u + uint(as_type<uchar>(s0[(g + i + 10u) % n].m0[0][1]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[1][2]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m0[2][3]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m2.m0[0][0]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m2.m0[1][1]));
    end1 = end1 * 33u + uint(as_type<uchar>(s0[i].m2.m0[2][2]));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].m2.m1[1][1]));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[(in[(i + 5u) & 7u]) % n].m2.m2[0].z));
    end1 = end1 * 33u + uint(as_type<ushort>(s0[i].m2.m2[2].y));
    end1 = end1 * 33u + as_type<uint>(s0[(sum) % n].m3.z);
    uint end2 = 2u;
    end2 = end2 * 33u + uint(as_type<uchar>(s0[(i * 4u) % n].m0[0][2]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m0[1][3]));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m1.x));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m2.m0[0][1]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m2.m0[1][2]));
    end2 = end2 * 33u + uint(as_type<uchar>(s0[i].m2.m0[2][3]));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[(g + i + 39u) % n].m2.m1[2][0]));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[i].m2.m2[1].x));
    end2 = end2 * 33u + uint(as_type<ushort>(s0[(g + i + 26u) % n].m2.m2[2].z));
    end2 = end2 * 33u + as_type<uint>(s0[i].m3.w);
    uint end3 = 3u;
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m0[0][3]));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m0[2][0]));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m1.y));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m2.m0[0][2]));
    end3 = end3 * 33u + uint(as_type<uchar>(s0[i].m2.m0[1][3]));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m2.m1[0][0]));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m2.m1[2][1]));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m2.m2[1].y));
    end3 = end3 * 33u + uint(as_type<ushort>(s0[i].m2.m3));
    end3 = end3 * 33u + uint(as_type<uchar>(s1[i][0]));
    uint end4 = 4u;
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m0[1][0]));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m0[2][1]));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m1.z));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m2.m0[0][3]));
    end4 = end4 * 33u + uint(as_type<uchar>(s0[i].m2.m0[2][0]));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m2.m1[0][1]));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[(in[(i + 0u) & 7u]) % n].m2.m2[0].x));
    end4 = end4 * 33u + uint(as_type<ushort>(s0[i].m2.m2[1].z));
    end4 = end4 * 33u + as_type<uint>(s0[i].m3.x);
    end4 = end4 * 33u + uint(as_type<uchar>(s1[i][1]));
    sum = sum * 3u + atomic_load_explicit(&box.a0, memory_order_relaxed);
    sum = sum * 3u + atomic_load_explicit(&box.a1, memory_order_relaxed);
    out[at * 8u + 0u] = end0;
    out[at * 8u + 1u] = end1;
    out[at * 8u + 2u] = end2;
    out[at * 8u + 3u] = end3;
    out[at * 8u + 4u] = end4;
    out[at * 8u + 5u] = sum;
    out[at * 8u + 6u] = counts;
    out[at * 8u + 7u] = gave_up;
}
