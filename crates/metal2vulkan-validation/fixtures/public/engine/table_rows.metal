// Owned fixture: kernels that read four words side by side from the last of their constant tables,
// after tables whose lengths add up to no multiple of four words. Each table's words count up from
// a start of its own, so a word read from a neighbouring element or a neighbouring table shows
// which. A driver that lays a thread's own tables end to end and fetches a row of four words at
// once answers wrongly where the last table starts between two rows.
//
// `table_rows_165`: a table of 165 words before it. `table_rows_1221`: six tables, 1,221 words.
// `table_rows_bytes`: a table of 7 bytes. `table_pairs_165`: 165 words before a table of `float2`,
// of which two are read. Every kernel also reads one element of each table before the last, which
// keeps them. Loop-free.
#include <metal_stdlib>
using namespace metal;

#define T4(b) (b), (b) + 1u, (b) + 2u, (b) + 3u
#define T16(b) T4(b), T4((b) + 4u), T4((b) + 8u), T4((b) + 12u)
#define T32(b) T16(b), T16((b) + 16u)
#define T64(b) T32(b), T32((b) + 32u)
#define T128(b) T64(b), T64((b) + 64u)
#define T165(b) T128(b), T32((b) + 128u), T4((b) + 160u), (b) + 164u
#define T36(b) T32(b), T4((b) + 32u)
#define F2(b) float2((b), (b) + 0.5f), float2((b) + 1.0f, (b) + 1.5f)
#define F8(b) F2(b), F2((b) + 2.0f), F2((b) + 4.0f), F2((b) + 6.0f)

constant uint a_lead[165] = { T165(0xa0000000u) };
constant uint a_last[36] = { T36(0xb0000000u) };

kernel void table_rows_165(device uint *out [[buffer(0)]],
                           const device uint *rows [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    uint n = rows[i];
    out[5u * i + 4u] = a_lead[20u * n + 4u];
    out[5u * i] = a_last[4u * n];
    out[5u * i + 1u] = a_last[4u * n + 1u];
    out[5u * i + 2u] = a_last[4u * n + 2u];
    out[5u * i + 3u] = a_last[4u * n + 3u];
}

constant uint b_lead0[128] = { T128(0xc0000000u) };
constant uint b_lead1[192] = { T128(0xc1000000u), T64(0xc1000080u) };
constant uint b_lead2[256] = { T128(0xc2000000u), T128(0xc2000080u) };
constant uint b_lead3[320] = { T128(0xc3000000u), T128(0xc3000080u), T64(0xc3000100u) };
constant uint b_lead4[165] = { T165(0xc4000000u) };
constant uint b_lead5[160] = { T128(0xc5000000u), T32(0xc5000080u) };
constant uint b_last[36] = { T36(0xd0000000u) };

kernel void table_rows_1221(device uint *out [[buffer(0)]],
                            const device uint *rows [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    uint n = rows[i];
    out[5u * i + 4u] = b_lead0[n] ^ b_lead1[2u * n] ^ b_lead2[4u * n] ^ b_lead3[8u * n]
        ^ b_lead4[16u * n] ^ b_lead5[n + 1u];
    out[5u * i] = b_last[4u * n];
    out[5u * i + 1u] = b_last[4u * n + 1u];
    out[5u * i + 2u] = b_last[4u * n + 2u];
    out[5u * i + 3u] = b_last[4u * n + 3u];
}

constant uchar c_lead[7] = { 11, 22, 33, 44, 55, 66, 77 };
constant uint c_last[36] = { T36(0xe0000000u) };

kernel void table_rows_bytes(device uint *out [[buffer(0)]],
                             const device uint *rows [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    uint n = rows[i];
    out[5u * i + 4u] = c_lead[n % 7u];
    out[5u * i] = c_last[4u * n];
    out[5u * i + 1u] = c_last[4u * n + 1u];
    out[5u * i + 2u] = c_last[4u * n + 2u];
    out[5u * i + 3u] = c_last[4u * n + 3u];
}

constant uint d_lead[165] = { T165(0xf0000000u) };
constant float2 d_last[18] = { F8(0.0f), F8(8.0f), F2(16.0f) };

kernel void table_pairs_165(device uint *out [[buffer(0)]],
                            const device uint *rows [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    uint n = rows[i];
    out[5u * i + 4u] = d_lead[20u * n + 3u];
    float2 first = d_last[2u * n];
    float2 second = d_last[2u * n + 1u];
    out[5u * i] = as_type<uint>(first.x);
    out[5u * i + 1u] = as_type<uint>(first.y);
    out[5u * i + 2u] = as_type<uint>(second.x);
    out[5u * i + 3u] = as_type<uint>(second.y);
}
