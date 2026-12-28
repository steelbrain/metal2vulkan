// metal-std: metal4.0
//
// Owned fixture: kernels whose threads part and meet around SIMD-group functions, drawn by lot by
// scripts/drawn-programs/simd_flow.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint ballot(simd_vote vote) {
    return uint(ulong(simd_vote::vote_t(vote)));
}

kernel void parts_0(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 1u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    d = d * 5u + simd_prefix_inclusive_sum((c * 16u + a));
    for (uint k0 = 0; k0 < 2; k0++) {
        a = a * 43u + (d + 24u);
        if (((a * 31u + a) >> 1u & 1u) != 0) {
            break;
        }
        a = a * 5u + simd_or((a & d));
    }
    d = d * 5u + simd_prefix_inclusive_sum((lane * 29u + a));
    d = d * 5u + simd_prefix_exclusive_product((c & d) | 1u);
    if (lane < 3u) {
        switch ((a * 17u + b) & 3u) {
            case 0: {
                d = d * 85u + (lane * 10u + d);
                b = b * 5u + uint(simd_all(((b + 1u) & 6u) != 0));
                break;
            }
            case 1: {
                b = b * 5u + simd_prefix_inclusive_sum((lane * 13u + c));
                b = b * 5u + simd_prefix_inclusive_sum((d ^ a >> 16u));
                break;
            }
            default: {
                c = c * 5u + ballot(simd_ballot(((c & a) & 4u) != 0));
                c = c * 5u + simd_min(b);
                break;
            }
        }
        c = c * 5u + simd_product(a | 1u);
        b = b * 5u + uint(simd_sum(float((c + 3u) & 1023u)));
    } else {
        a = a * 5u + simd_sum((d * 16u + c));
        if (lane < 7u) {
            b = b * 5u + ballot(simd_ballot((a & 4u) != 0));
        }
    }
    a = a * 5u + uint(simd_all(((lane * 17u + d) & 6u) != 0));
    if (((a + 5u) >> 0u & 1u) != 0) {
        c = c * 5u + simd_and((c & b) | 0xffff0000u);
    } else {
        for (uint k1 = 0; k1 < 2; k1++) {
            b = b * 77u + d;
            if (lane < 10u) {
                b = b * 5u + quad_broadcast_first((d + 1u));
            }
            c = c * 5u + quad_prefix_exclusive_sum((c * 27u + a));
            switch (b & 1u) {
                case 0: {
                    c = c * 5u + simd_broadcast_first((b ^ b >> 9u));
                    break;
                }
                default: {
                    a = a * 5u + uint(simd_sum(ushort((d & b))));
                    d = d * 5u + simd_max(b);
                    break;
                }
            }
        }
    }
    a = a * 5u + ballot(simd_ballot(((c ^ c >> 29u) & 4u) != 0));
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_1_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if (((b + 15u) >> 1u & 1u) != 0) {
        if (((c * 23u + c) & 31u) < 4u) {
            c = c * 5u + ballot(simd_ballot(((a ^ a >> 1u) & 4u) != 0));
            d = d * 5u + uint(simd_min(int((a ^ a >> 30u))));
            b = b * 5u + uint(simd_max(half((d + 9u) & 1023u)));
        } else {
            c = c * 33u + (d & a);
            c = c * 5u + quad_max((c + 11u));
        }
        a = a * 5u + simd_product((b & c) | 1u);
    } else {
        switch ((lane * 1u + a) & 1u) {
            case 0: {
                a = a * 5u + simd_prefix_inclusive_sum((d + 28u));
                b = b * 5u + quad_xor((a + 6u));
                break;
            }
            default: {
                b = b * 73u + (c + 29u);
                d = d * 71u + (c ^ b >> 6u);
                break;
            }
        }
        d = d * 5u + quad_max(a);
    }
    c = c * 5u + simd_shuffle((d * 1u + d), ushort(lane ^ 1u));
}

static void parts_1_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    switch ((a + 9u) & 1u) {
        case 0: {
            b = b * 5u + simd_min(a);
            d = d * 85u + d;
            break;
        }
        default: {
            c = c * 5u + uint(simd_sum(float((b ^ d >> 13u) & 1023u)));
            break;
        }
    }
    b = b * 5u + simd_broadcast_first((b & a));
}

kernel void parts_1(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    a = a * 5u + quad_xor((a * 3u + a));
    parts_1_f0(a, b, c, d, lane);
    b = b * 21u + (a + 19u);
    a = a * 5u + simd_product((d & d) | 1u);
    if (lane < 22u) {
        if (((c + 21u) >> 0u & 1u) != 0) {
            if ((lane + 28u) % 4u == 0) {
                d = d * 5u + simd_broadcast((a & a), 31);
            } else {
                c = c * 53u + (lane * 23u + d);
                c = c * 5u + simd_prefix_inclusive_sum(b);
                d = d * 5u + quad_max((a + 28u));
            }
            if (lane < 30u) {
                c = c * 39u + d;
            } else {
                a = a * 5u + simd_sum((a * 17u + b));
                c = c * 5u + simd_and((b + 7u) | 0xffff0000u);
                d = d * 5u + quad_max((lane * 27u + c));
            }
            b = b * 5u + simd_prefix_exclusive_product(c | 1u);
        } else {
            b = b * 13u + (a ^ a >> 18u);
        }
    } else {
        c = c * 5u + quad_shuffle((d & c), ushort(lane & 3) ^ 1);
        if (((lane * 11u + c) >> 4u & 1u) != 0) {
            if ((d & 31u) < 21u) {
                d = d * 5u + ((d + 23u) + uint(simd_is_first()));
                d = d * 5u + uint(simd_all(((c * 22u + a) & 6u) != 0));
            } else {
                c = c * 83u + (lane * 21u + d);
                c = c * 25u + (d * 21u + b);
                d = d * 73u + (a ^ c >> 30u);
            }
            d = d * 5u + simd_or((b ^ d >> 27u));
            d = d * 11u + (c & a);
        } else {
            for (uint k0 = 0; k0 < 2 && ((lane + 20u) % 4u == 0); k0++) {
                c = c * 5u + ballot(simd_ballot((c & 4u) != 0));
                b = b * 5u + uint(simd_all(((c & c) & 6u) != 0));
            }
            c = c * 5u + simd_prefix_exclusive_product((d & c) | 1u);
            b = b * 5u + quad_max((a * 11u + d));
        }
        d = d * 5u + simd_prefix_inclusive_sum((d ^ b >> 20u));
    }
    for (uint k1 = 0; k1 < 3 && ((lane + 23u) % 3u == 0); k1++) {
        if ((d >> 1u & 1u) != 0) {
            continue;
        }
        for (uint k2 = 0; k2 < 3; k2++) {
            if (lane < 16u) {
                break;
            }
            if (((c & c) & 31u) < 30u) {
                continue;
            }
            b = b * 5u + quad_max((lane * 6u + b));
        }
    }
    parts_1_f1(a, b, c, d, lane);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_2_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    c = c * 5u + simd_prefix_exclusive_sum((c & a));
    switch ((lane * 15u + a) & 1u) {
        case 0: {
            c = c * 41u + (b ^ b >> 16u);
            break;
        }
        default: {
            b = b * 5u + uint(simd_sum(float(d & 1023u)));
            break;
        }
    }
    a = a * 61u + (lane * 13u + a);
    d = d * 55u + (d ^ d >> 9u);
}

static void parts_2_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 71u + a;
    switch ((c & c) & 3u) {
        case 0: {
            c = c * 5u + quad_broadcast_first((b & b));
            a = a * 5u + ((lane * 9u + d) + uint(simd_is_first()));
            break;
        }
        case 1: {
            b = b * 5u + simd_prefix_inclusive_sum((lane * 15u + c));
            b = b * 5u + simd_prefix_exclusive_sum(a);
            break;
        }
        case 2: {
            d = d * 5u + simd_prefix_inclusive_sum((a + 16u));
            c = c * 5u + uint(simd_sum(ushort((d + 4u))));
            break;
        }
        default: {
            b = b * 5u + uint(simd_any(((lane * 21u + c) & 31u) == 7u));
            b = b * 5u + simd_and((a ^ d >> 30u) | 0xffff0000u);
            break;
        }
    }
    d = d * 5u + quad_sum((a + 31u));
}

kernel void parts_2(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    if (((d & b) >> 3u & 1u) != 0) {
        b = b * 5u + simd_min(a);
        if ((lane + 16u) % 6u == 0) {
            if ((a & 31u) < 22u) {
                c = c * 5u + simd_broadcast((a ^ c >> 3u), 13);
                c = c * 51u + (c + 24u);
            }
        }
        b = b * 5u + uint(simd_sum(ushort((a + 27u))));
    } else {
        for (uint k0 = 0; k0 < 2 && ((lane + 7u) % 3u == 0); k0++) {
            a = a * 5u + simd_min((d & c));
            if (((c ^ c >> 12u) >> 2u & 1u) != 0) {
                c = c * 45u + (lane * 30u + b);
                d = d * 5u + simd_broadcast_first((a * 9u + d));
                d = d * 5u + simd_prefix_exclusive_product(a | 1u);
            } else {
                c = c * 5u + uint(simd_all(((lane * 31u + c) & 6u) != 0));
            }
            switch ((b ^ a >> 5u) & 3u) {
                case 0: {
                    a = a * 5u + quad_max((b * 6u + a));
                    break;
                }
                case 1: {
                    a = a * 13u + (lane * 3u + b);
                    c = c * 5u + quad_prefix_exclusive_sum((b & d));
                    break;
                }
                case 2: {
                    d = d * 5u + ballot(simd_ballot(((b + 28u) & 4u) != 0));
                    c = c * 5u + uint(simd_any((b & 31u) == 7u));
                    break;
                }
                default: {
                    d = d * 5u + simd_min((d & a));
                    a = a * 5u + simd_prefix_exclusive_sum((a ^ b >> 31u));
                    break;
                }
            }
        }
        switch ((c * 17u + c) & 3u) {
            case 0: {
                d = d * 5u + simd_prefix_exclusive_product((c + 10u) | 1u);
                a = a * 5u + simd_broadcast_first((lane * 24u + a));
                break;
            }
            case 1: {
                d = d * 37u + a;
                d = d * 5u + quad_shuffle((lane * 21u + c), ushort(lane & 3) ^ 1);
                break;
            }
            case 2: {
                a = a * 5u + simd_or((c + 14u));
                break;
            }
            default: {
                c = c * 5u + ((c & d) + uint(simd_is_first()));
                b = b * 5u + simd_prefix_exclusive_product((d * 25u + c) | 1u);
                break;
            }
        }
    }
    if (((d + 3u) & 31u) < 31u) {
        a = a * 55u + (a * 5u + c);
    }
    b = b * 71u + a;
    a = a * 37u + (lane * 27u + a);
    a = a * 5u + quad_broadcast_first((d + 26u));
    d = d * 5u + simd_shuffle_rotate_up((d & d), 1);
    c = c * 5u + quad_broadcast_first((lane * 14u + b));
    switch ((b * 28u + c) & 1u) {
        case 0: {
            if (((lane * 18u + c) >> 3u & 1u) != 0) {
                d = d * 5u + simd_and((c + 23u) | 0xffff0000u);
            } else {
                c = c * 5u + uint(simd_sum(float((a * 31u + b) & 1023u)));
                c = c * 5u + ((c * 7u + d) + uint(simd_is_first()));
                d = d * 5u + simd_prefix_exclusive_sum((b & b));
            }
            break;
        }
        default: {
            switch ((b & b) & 3u) {
                case 0: {
                    c = c * 5u + simd_product((a + 29u) | 1u);
                    b = b * 67u + (b & a);
                    break;
                }
                case 1: {
                    c = c * 5u + quad_xor(c);
                    c = c * 37u + (lane * 22u + b);
                    break;
                }
                default: {
                    a = a * 35u + (a + 12u);
                    a = a * 5u + uint(simd_max(half(a & 1023u)));
                    break;
                }
            }
            switch (a & 1u) {
                case 0: {
                    c = c * 5u + simd_sum((b ^ a >> 22u));
                    b = b * 5u + ((lane * 30u + a) + uint(simd_is_first()));
                    break;
                }
                default: {
                    d = d * 5u + uint(simd_max(half((a * 19u + d) & 1023u)));
                    a = a * 5u + simd_or((b & a));
                    break;
                }
            }
            break;
        }
    }
    c = c * 63u + (c & c);
    parts_2_f0(a, b, c, d, lane);
    parts_2_f1(a, b, c, d, lane);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

kernel void parts_3(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    d = d * 5u + quad_max((a * 1u + c));
    d = d * 5u + simd_or((d + 18u));
    a = a * 5u + quad_broadcast((a * 6u + b), 2);
    switch ((b * 8u + a) & 3u) {
        case 0: {
            d = d * 9u + d;
            break;
        }
        case 1: {
            d = d * 25u + (a ^ c >> 15u);
            break;
        }
        default: {
            switch ((c * 17u + d) & 3u) {
                case 0: {
                    c = c * 5u + simd_and((d ^ b >> 16u) | 0xffff0000u);
                    break;
                }
                case 1: {
                    c = c * 5u + uint(simd_sum(float((a + 11u) & 1023u)));
                    break;
                }
                case 2: {
                    c = c * 5u + simd_product((d + 5u) | 1u);
                    b = b * 5u + simd_prefix_exclusive_sum((b + 23u));
                    break;
                }
                default: {
                    a = a * 7u + (lane * 26u + a);
                    break;
                }
            }
            break;
        }
    }
    if (((d & b) >> 1u & 1u) != 0) {
        if (((lane * 7u + b) & 31u) < 12u) {
            c = c * 5u + simd_max((b & c));
        } else {
            for (uint k0 = 0; k0 < 2 && (((a * 25u + c) >> 2u & 1u) != 0); k0++) {
                a = a * 5u + uint(simd_min(int((lane * 31u + b))));
                b = b * 5u + quad_xor((lane * 4u + b));
            }
            switch (b & 3u) {
                case 0: {
                    b = b * 5u + uint(simd_sum(float((d & d) & 1023u)));
                    break;
                }
                case 1: {
                    d = d * 5u + uint(simd_min(int((c ^ d >> 13u))));
                    break;
                }
                case 2: {
                    d = d * 5u + simd_xor(a);
                    break;
                }
                default: {
                    a = a * 5u + quad_broadcast_first((lane * 22u + a));
                    b = b * 5u + quad_broadcast_first((b & b));
                    break;
                }
            }
            switch ((c ^ b >> 8u) & 3u) {
                case 0: {
                    b = b * 5u + quad_prefix_exclusive_sum((a & d));
                    break;
                }
                case 1: {
                    c = c * 53u + (a * 3u + d);
                    d = d * 5u + simd_sum(c);
                    break;
                }
                case 2: {
                    c = c * 5u + uint(simd_any(((c & a) & 31u) == 7u));
                    a = a * 5u + uint(simd_min(int((a & a))));
                    break;
                }
                default: {
                    d = d * 5u + quad_prefix_exclusive_sum(a);
                    a = a * 5u + simd_or((d & c));
                    break;
                }
            }
        }
    } else {
        d = d * 5u + quad_xor((a & d));
    }
    b = b * 5u + quad_xor(c);
    if ((lane + 29u) % 3u == 0) {
        c = c * 5u + simd_product((lane * 18u + b) | 1u);
        for (uint k1 = 0; k1 < 2; k1++) {
            b = b * 5u + simd_min((a ^ c >> 11u));
            b = b * 75u + (lane * 14u + a);
            if (((d + 29u) & 31u) < 4u) {
                continue;
            }
        }
    } else {
        if ((lane + 6u) % 2u == 0) {
            b = b * 7u + a;
            switch ((b ^ b >> 15u) & 1u) {
                case 0: {
                    a = a * 5u + simd_xor((lane * 13u + c));
                    c = c * 5u + simd_sum((c * 20u + d));
                    break;
                }
                default: {
                    d = d * 5u + simd_xor(d);
                    break;
                }
            }
            for (uint k2 = 0; k2 < 3; k2++) {
                c = c * 5u + simd_prefix_exclusive_product((d ^ b >> 27u) | 1u);
                a = a * 5u + quad_max(c);
                c = c * 5u + simd_prefix_exclusive_product((d * 23u + b) | 1u);
                if ((d >> 2u & 1u) != 0) {
                    c = c * 47u + a;
                    break;
                }
            }
        }
        a = a * 19u + b;
        b = b * 5u + quad_sum(d);
    }
    if (((c * 13u + c) >> 4u & 1u) != 0) {
        if (lane < 8u) {
            c = c * 5u + simd_sum((lane * 24u + b));
            b = b * 5u + simd_sum((lane * 6u + d));
        } else {
            switch ((d & c) & 1u) {
                case 0: {
                    a = a * 5u + simd_prefix_inclusive_sum((c ^ d >> 1u));
                    b = b * 5u + simd_min((b ^ c >> 14u));
                    break;
                }
                default: {
                    b = b * 5u + simd_sum(c);
                    break;
                }
            }
            if ((lane + 18u) % 2u == 0) {
                c = c * 41u + (a + 16u);
                d = d * 5u + quad_prefix_exclusive_sum((c + 6u));
            }
        }
    } else {
        if (((a + 19u) >> 4u & 1u) != 0) {
            a = a * 5u + quad_max(b);
        } else {
            c = c * 5u + simd_min((b ^ a >> 24u));
            for (uint k3 = 0; k3 < 2; k3++) {
                if (((lane * 2u + a) & 31u) < 3u) {
                    continue;
                }
                d = d * 5u + simd_max((lane * 28u + d));
                if (((d + 30u) >> 4u & 1u) != 0) {
                    c = c * 51u + (d ^ c >> 18u);
                    break;
                }
                c = c * 5u + simd_and(d | 0xffff0000u);
            }
        }
        b = b * 5u + simd_and((lane * 15u + b) | 0xffff0000u);
    }
    if (lane < 3u) {
        switch (c & 1u) {
            case 0: {
                a = a * 27u + b;
                c = c * 5u + uint(simd_sum(ushort((c & c))));
                break;
            }
            default: {
                b = b * 5u + simd_min((a & c));
                break;
            }
        }
    } else {
        a = a * 5u + simd_xor((c ^ a >> 8u));
        b = b * 5u + simd_max((c + 5u));
    }
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_4_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    a = a * 5u + simd_shuffle_rotate_down((d & d), 7);
    for (uint k0 = 0; k0 < 3 && (((c & b) >> 2u & 1u) != 0); k0++) {
        if (((a ^ b >> 15u) >> 3u & 1u) != 0) {
            break;
        }
        if ((lane + 5u) % 4u == 0) {
            continue;
        }
        if ((lane + 12u) % 3u == 0) {
            continue;
        }
        if (lane < 6u) {
            c = c * 5u + quad_xor((a ^ a >> 18u));
        }
    }
    if (((c * 11u + d) & 31u) < 27u) {
        a = a * 5u + uint(simd_sum(ushort((b ^ b >> 2u))));
    } else {
        if (lane < 11u) {
            c = c * 5u + ((lane * 13u + b) + uint(simd_is_first()));
            c = c * 5u + uint(simd_all(((b & b) & 6u) != 0));
            a = a * 55u + (d ^ a >> 26u);
        }
        d = d * 5u + uint(simd_sum(ushort((b * 5u + c))));
    }
}

[[gnu::noinline]] static void parts_4_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + simd_or((a + 13u));
    b = b * 5u + quad_broadcast((lane * 30u + c), 1);
}

static void parts_4_f2(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    a = a * 5u + simd_max(c);
    b = b * 5u + ballot(simd_ballot(((d & d) & 4u) != 0));
    b = b * 5u + simd_prefix_inclusive_sum((b ^ a >> 8u));
}

kernel void parts_4(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    switch ((d & d) & 3u) {
        case 0: {
            switch (c & 3u) {
                case 0: {
                    a = a * 5u + simd_or((b + 25u));
                    break;
                }
                case 1: {
                    b = b * 15u + (c + 20u);
                    break;
                }
                default: {
                    a = a * 5u + simd_xor((lane * 19u + c));
                    d = d * 5u + simd_prefix_exclusive_sum((a ^ a >> 28u));
                    break;
                }
            }
            break;
        }
        case 1: {
            switch ((c ^ c >> 20u) & 3u) {
                case 0: {
                    c = c * 5u + simd_max(c);
                    break;
                }
                case 1: {
                    c = c * 35u + (b ^ c >> 8u);
                    c = c * 5u + simd_or(d);
                    break;
                }
                case 2: {
                    b = b * 39u + (d & d);
                    break;
                }
                default: {
                    b = b * 5u + uint(simd_sum(ushort((d ^ c >> 20u))));
                    b = b * 5u + quad_xor((c * 13u + b));
                    break;
                }
            }
            break;
        }
        default: {
            a = a * 69u + b;
            break;
        }
    }
    for (uint k1 = 0; k1 < 3; k1++) {
        for (uint k2 = 0; k2 < 3 && ((lane + 2u) % 4u == 0); k2++) {
            switch ((c ^ a >> 15u) & 1u) {
                case 0: {
                    c = c * 5u + quad_max((d ^ a >> 31u));
                    break;
                }
                default: {
                    b = b * 69u + (lane * 15u + b);
                    c = c * 5u + simd_and((d ^ d >> 4u) | 0xffff0000u);
                    break;
                }
            }
            d = d * 5u + ballot(simd_ballot(((lane * 18u + c) & 4u) != 0));
            b = b * 5u + simd_prefix_exclusive_sum((lane * 10u + c));
        }
        if (lane < 27u) {
            break;
        }
    }
    parts_4_f0(a, b, c, d, lane);
    b = b * 5u + simd_shuffle_rotate_down((b + 6u), 7);
    if (((lane * 20u + b) & 31u) < 20u) {
        if (lane < 19u) {
            b = b * 5u + simd_broadcast_first((b + 19u));
        } else {
            if ((a & 31u) < 15u) {
                c = c * 5u + simd_min((lane * 24u + b));
                d = d * 5u + uint(simd_sum(ushort(a)));
                c = c * 5u + simd_prefix_inclusive_sum((d * 5u + c));
            } else {
                b = b * 5u + simd_product((b + 3u) | 1u);
                a = a * 5u + simd_min((d + 2u));
            }
            c = c * 5u + quad_prefix_exclusive_sum((d + 28u));
            if (((lane * 5u + a) >> 4u & 1u) != 0) {
                a = a * 49u + (b + 14u);
                a = a * 5u + (ballot(simd_active_threads_mask()) ^ (b * 1u + c));
            } else {
                d = d * 5u + simd_prefix_inclusive_sum((lane * 18u + a));
                c = c * 5u + ballot(simd_ballot(((lane * 16u + b) & 4u) != 0));
            }
        }
    } else {
        if ((a >> 1u & 1u) != 0) {
            switch ((d ^ b >> 3u) & 3u) {
                case 0: {
                    a = a * 5u + simd_prefix_exclusive_sum((lane * 13u + d));
                    break;
                }
                case 1: {
                    c = c * 5u + quad_sum((d ^ d >> 8u));
                    b = b * 5u + ((d & a) + uint(simd_is_first()));
                    break;
                }
                default: {
                    d = d * 5u + quad_sum((lane * 17u + b));
                    b = b * 5u + uint(simd_max(half((lane * 25u + d) & 1023u)));
                    break;
                }
            }
        } else {
            if (((c & c) >> 2u & 1u) != 0) {
                c = c * 5u + simd_prefix_exclusive_sum((d * 15u + a));
                d = d * 39u + b;
                a = a * 15u + (c * 19u + a);
            }
        }
        for (uint k3 = 0; k3 < 2; k3++) {
            a = a * 9u + (b & b);
            if (((c & b) & 31u) < 8u) {
                break;
            }
            if ((lane + 20u) % 5u == 0) {
                continue;
            }
            if (((d ^ d >> 12u) & 31u) < 30u) {
                continue;
            }
        }
        if (((b + 9u) >> 4u & 1u) != 0) {
            c = c * 29u + (lane * 9u + d);
            d = d * 5u + simd_prefix_exclusive_sum((d * 26u + a));
        } else {
            c = c * 5u + uint(simd_min(int((c & d))));
            d = d * 5u + uint(simd_all(((lane * 12u + b) & 6u) != 0));
        }
    }
    a = a * 41u + (d + 14u);
    if (lane < 20u) {
        switch ((a + 26u) & 3u) {
            case 0: {
                a = a * 39u + (a ^ c >> 15u);
                a = a * 5u + (ballot(simd_active_threads_mask()) ^ (a * 23u + d));
                break;
            }
            case 1: {
                a = a * 5u + uint(simd_all(((d + 26u) & 6u) != 0));
                break;
            }
            case 2: {
                d = d * 5u + simd_max(a);
                c = c * 5u + simd_broadcast_first(a);
                break;
            }
            default: {
                c = c * 5u + quad_prefix_exclusive_sum((c + 28u));
                b = b * 5u + uint(simd_max(half((lane * 21u + b) & 1023u)));
                break;
            }
        }
        d = d * 5u + uint(simd_sum(float(c & 1023u)));
    }
    parts_4_f1(a, b, c, d, lane);
    parts_4_f2(a, b, c, d, lane);
    if (lane < 21u) {
        c = c * 5u + uint(simd_min(int((lane * 15u + a))));
    } else {
        b = b * 5u + quad_xor(a);
    }
    b = b * 45u + b;
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_5_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    c = c * 5u + simd_broadcast_first((b & d));
    if (lane < 25u) {
        if ((lane + 2u) % 6u == 0) {
            d = d * 5u + quad_xor((c * 2u + d));
        }
        c = c * 79u + (b * 18u + d);
        d = d * 41u + (lane * 10u + b);
    }
    b = b * 33u + (c & b);
    d = d * 5u + quad_prefix_exclusive_sum(b);
}

[[gnu::noinline]] static void parts_5_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    a = a * 3u + (a * 4u + c);
    c = c * 61u + (c & c);
    if (((lane * 10u + a) >> 1u & 1u) != 0) {
        for (uint k0 = 0; k0 < 2; k0++) {
            if (((a + 9u) & 31u) < 30u) {
                c = c * 85u + (a * 23u + b);
                break;
            }
            c = c * 5u + simd_prefix_exclusive_product(d | 1u);
            if ((lane + 13u) % 3u == 0) {
                break;
            }
            if ((c & 31u) < 13u) {
                break;
            }
        }
        if ((lane + 8u) % 2u == 0) {
            b = b * 5u + uint(simd_sum(float((a + 1u) & 1023u)));
            c = c * 5u + quad_sum((a ^ d >> 23u));
        } else {
            c = c * 5u + simd_prefix_exclusive_product((c * 22u + c) | 1u);
        }
    } else {
        b = b * 5u + ((c * 30u + a) + uint(simd_is_first()));
        if (((c & a) >> 4u & 1u) != 0) {
            d = d * 5u + uint(simd_all(((b ^ d >> 28u) & 6u) != 0));
        } else {
            d = d * 5u + uint(simd_min(int((b * 22u + d))));
        }
    }
    a = a * 5u + quad_broadcast_first((d ^ b >> 21u));
}

kernel void parts_5(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    parts_5_f0(a, b, c, d, lane);
    b = b * 75u + (d + 31u);
    c = c * 5u + simd_prefix_inclusive_sum((d + 3u));
    if (lane < 31u) {
        if ((lane + 6u) % 2u == 0) {
            a = a * 83u + (d * 2u + d);
        }
        c = c * 5u + simd_prefix_exclusive_sum(d);
    } else {
        if (lane < 23u) {
            c = c * 5u + simd_shuffle((d & d), ushort(lane ^ 1u));
            a = a * 5u + simd_or((c ^ b >> 8u));
            if (lane < 19u) {
                a = a * 37u + (a ^ a >> 1u);
                c = c * 5u + simd_sum((lane * 20u + b));
                a = a * 5u + simd_sum((lane * 12u + b));
            } else {
                b = b * 5u + simd_shuffle_rotate_down(b, 1);
            }
        }
        switch ((b * 27u + a) & 1u) {
            case 0: {
                d = d * 5u + uint(simd_any((d & 31u) == 7u));
                a = a * 5u + simd_max((c & d));
                break;
            }
            default: {
                b = b * 5u + uint(simd_sum(float((d & b) & 1023u)));
                d = d * 5u + quad_broadcast_first((lane * 30u + c));
                break;
            }
        }
        if (((c & b) & 31u) < 26u) {
            b = b * 37u + (a * 23u + c);
            a = a * 5u + simd_product((d * 6u + a) | 1u);
        } else {
            a = a * 5u + quad_shuffle(d, ushort(lane & 3) ^ 2);
        }
    }
    c = c * 5u + quad_broadcast_first((c ^ d >> 4u));
    d = d * 5u + simd_prefix_exclusive_sum((lane * 27u + a));
    if ((lane + 31u) % 4u == 0) {
        a = a * 5u + simd_prefix_exclusive_sum((lane * 5u + c));
        if (lane < 21u) {
            for (uint k1 = 0; k1 < 3; k1++) {
                d = d * 59u + (c + 5u);
                c = c * 5u + simd_max((d * 30u + c));
            }
            a = a * 5u + (b + 31u);
        } else {
            c = c * 5u + simd_prefix_exclusive_product((lane * 13u + b) | 1u);
        }
    }
    if ((lane + 24u) % 2u == 0) {
        a = a * 83u + (d ^ a >> 10u);
    } else {
        a = a * 77u + (lane * 23u + c);
        for (uint k2 = 0; k2 < 2 && ((lane + 14u) % 6u == 0); k2++) {
            d = d * 85u + (lane * 17u + b);
            if (((d & c) >> 2u & 1u) != 0) {
                c = c * 25u + (d + 30u);
                continue;
            }
        }
        switch ((b & a) & 3u) {
            case 0: {
                c = c * 5u + simd_or(d);
                a = a * 5u + uint(simd_min(int((d ^ c >> 4u))));
                break;
            }
            case 1: {
                a = a * 5u + simd_product((b + 8u) | 1u);
                break;
            }
            case 2: {
                b = b * 5u + quad_xor((a * 9u + a));
                break;
            }
            default: {
                d = d * 5u + quad_prefix_exclusive_sum((b & b));
                b = b * 5u + uint(simd_sum(ushort((c & d))));
                break;
            }
        }
    }
    parts_5_f1(a, b, c, d, lane);
    c = c * 5u + simd_broadcast((d ^ b >> 14u), 0);
    c = c * 5u + uint(simd_sum(float((d + 9u) & 1023u)));
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_6_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    c = c * 5u + simd_min((lane * 17u + c));
    c = c * 5u + simd_product(c | 1u);
    switch (d & 1u) {
        case 0: {
            c = c * 89u + (lane * 6u + d);
            b = b * 5u + simd_broadcast((lane * 10u + b), 13);
            break;
        }
        default: {
            b = b * 5u + uint(simd_sum(ushort(c)));
            break;
        }
    }
    for (uint k0 = 0; k0 < 2; k0++) {
        if (lane < 31u) {
            a = a * 39u + (d ^ d >> 7u);
            continue;
        }
        c = c * 5u + uint(simd_min(int((c * 23u + d))));
        d = d * 5u + simd_prefix_exclusive_sum((lane * 2u + b));
        if (((d ^ c >> 4u) & 31u) < 20u) {
            a = a * 89u + (d * 8u + a);
            break;
        }
    }
}

static void parts_6_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if (lane < 10u) {
        b = b * 5u + quad_sum(d);
    }
    b = b * 5u + simd_prefix_exclusive_sum((c & a));
    switch ((b + 13u) & 3u) {
        case 0: {
            a = a * 5u + simd_and((lane * 20u + b) | 0xffff0000u);
            b = b * 5u + simd_prefix_exclusive_product(c | 1u);
            break;
        }
        case 1: {
            b = b * 5u + uint(simd_all(((lane * 10u + d) & 6u) != 0));
            break;
        }
        case 2: {
            b = b * 5u + uint(simd_sum(float((c * 29u + c) & 1023u)));
            a = a * 79u + d;
            break;
        }
        default: {
            d = d * 31u + (b * 23u + b);
            b = b * 5u + simd_max((c + 24u));
            break;
        }
    }
}

static void parts_6_f2(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if ((b & 31u) < 28u) {
        for (uint k1 = 0; k1 < 2; k1++) {
            if ((lane + 19u) % 4u == 0) {
                break;
            }
            c = c * 55u + (d + 1u);
            a = a * 5u + simd_or((b & c));
        }
        a = a * 5u + simd_or((lane * 9u + a));
        switch ((d * 30u + b) & 3u) {
            case 0: {
                d = d * 5u + quad_prefix_exclusive_sum((d ^ c >> 17u));
                break;
            }
            case 1: {
                c = c * 5u + simd_prefix_exclusive_sum(b);
                break;
            }
            default: {
                b = b * 5u + simd_prefix_exclusive_product((b + 12u) | 1u);
                break;
            }
        }
    }
    switch ((d + 26u) & 1u) {
        case 0: {
            a = a * 5u + quad_max((a & b));
            break;
        }
        default: {
            a = a * 5u + uint(simd_sum(float((c + 24u) & 1023u)));
            d = d * 5u + simd_min(c);
            break;
        }
    }
    if (lane < 10u) {
        d = d * 5u + simd_max(a);
        b = b * 47u + b;
    } else {
        b = b * 5u + simd_prefix_exclusive_product((d & d) | 1u);
        d = d * 5u + simd_xor((a ^ a >> 31u));
    }
    if (((lane * 13u + b) & 31u) < 8u) {
        c = c * 17u + (c * 16u + c);
        d = d * 5u + simd_min((b + 13u));
    }
}

kernel void parts_6(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 1u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    d = d * 5u + simd_broadcast((lane * 31u + d), 13);
    parts_6_f0(a, b, c, d, lane);
    b = b * 5u + simd_shuffle_rotate_up((a * 21u + d), 1);
    switch ((c & c) & 3u) {
        case 0: {
            if ((lane + 23u) % 3u == 0) {
                a = a * 5u + uint(simd_min(int((c + 25u))));
                a = a * 5u + quad_broadcast((lane * 21u + b), 3);
            } else {
                b = b * 5u + (d + uint(simd_is_first()));
                b = b * 5u + uint(simd_max(half((c ^ c >> 13u) & 1023u)));
                c = c * 5u + simd_and((d & b) | 0xffff0000u);
            }
            b = b * 5u + ballot(simd_ballot(((c * 25u + a) & 4u) != 0));
            break;
        }
        case 1: {
            d = d * 5u + quad_max((lane * 27u + c));
            break;
        }
        case 2: {
            if (lane < 28u) {
                c = c * 75u + (a ^ b >> 23u);
                a = a * 5u + uint(simd_any(((d * 27u + a) & 31u) == 7u));
            } else {
                b = b * 5u + ((d + 22u) + uint(simd_is_first()));
            }
            if (((lane * 13u + d) & 31u) < 19u) {
                a = a * 5u + uint(simd_sum(float((b + 25u) & 1023u)));
            } else {
                b = b * 5u + simd_and((c ^ b >> 2u) | 0xffff0000u);
            }
            break;
        }
        default: {
            b = b * 5u + ((b + 29u) + uint(simd_is_first()));
            if ((d & 31u) < 8u) {
                b = b * 5u + simd_shuffle((b & b), ushort(lane ^ 3u));
            }
            break;
        }
    }
    if (lane < 22u) {
        switch ((b & b) & 1u) {
            case 0: {
                d = d * 5u + uint(simd_sum(ushort((lane * 15u + c))));
                d = d * 5u + simd_or((a & a));
                break;
            }
            default: {
                b = b * 5u + simd_prefix_exclusive_sum((c * 5u + c));
                c = c * 5u + uint(simd_min(int((b + 20u))));
                break;
            }
        }
        c = c * 5u + (ballot(simd_active_threads_mask()) ^ (b + 17u));
    } else {
        d = d * 5u + (c + 20u);
        for (uint k2 = 0; k2 < 3 && ((a & 31u) < 31u); k2++) {
            for (uint k3 = 0; k3 < 3; k3++) {
                if (((d + 31u) >> 4u & 1u) != 0) {
                    d = d * 25u + (b + 2u);
                    continue;
                }
                if (lane < 23u) {
                    continue;
                }
                c = c * 5u + simd_prefix_inclusive_sum((lane * 17u + b));
            }
            switch (b & 3u) {
                case 0: {
                    b = b * 61u + (c & a);
                    break;
                }
                case 1: {
                    b = b * 5u + uint(simd_sum(ushort((lane * 26u + b))));
                    break;
                }
                case 2: {
                    d = d * 5u + simd_broadcast_first(b);
                    a = a * 5u + uint(simd_min(int((lane * 27u + c))));
                    break;
                }
                default: {
                    b = b * 5u + ((lane * 24u + b) + uint(simd_is_first()));
                    b = b * 5u + (a + uint(simd_is_first()));
                    break;
                }
            }
        }
        b = b * 5u + c;
    }
    parts_6_f1(a, b, c, d, lane);
    d = d * 5u + quad_max((a ^ b >> 7u));
    parts_6_f2(a, b, c, d, lane);
    if (((d + 17u) & 31u) < 29u) {
        b = b * 5u + simd_sum((d * 10u + c));
    } else {
        if (lane < 7u) {
            for (uint k4 = 0; k4 < 3; k4++) {
                d = d * 5u + simd_prefix_exclusive_sum((d ^ a >> 4u));
                if (((b + 8u) & 31u) < 9u) {
                    b = b * 13u + (a + 13u);
                    break;
                }
                c = c * 5u + simd_sum((b * 20u + c));
                if (lane < 23u) {
                    d = d * 59u + (b + 29u);
                    break;
                }
            }
            c = c * 61u + c;
            b = b * 37u + (lane * 18u + c);
        }
        a = a * 5u + quad_prefix_exclusive_sum((b ^ c >> 17u));
        d = d * 5u + simd_or((b ^ d >> 11u));
    }
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_7_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    c = c * 77u + (d + 16u);
    c = c * 27u + (d & d);
    d = d * 83u + (b ^ d >> 16u);
    switch ((a & d) & 3u) {
        case 0: {
            b = b * 13u + (a ^ d >> 5u);
            c = c * 5u + quad_max((c & a));
            break;
        }
        case 1: {
            c = c * 5u + quad_sum((c + 28u));
            break;
        }
        case 2: {
            d = d * 5u + simd_shuffle((d ^ d >> 13u), ushort(lane ^ 16u));
            break;
        }
        default: {
            b = b * 5u + simd_xor((lane * 21u + c));
            break;
        }
    }
}

kernel void parts_7(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    d = d * 17u + d;
    parts_7_f0(a, b, c, d, lane);
    for (uint k0 = 0; k0 < 2 && (lane < 18u); k0++) {
        if ((b & 31u) < 20u) {
            break;
        }
        a = a * 5u + simd_prefix_exclusive_sum((d & c));
        a = a * 5u + quad_xor(a);
    }
    c = c * 87u + (lane * 11u + b);
    a = a * 5u + uint(simd_any(((b ^ d >> 3u) & 31u) == 7u));
    b = b * 5u + quad_broadcast((a * 5u + a), 0);
    switch ((a & c) & 3u) {
        case 0: {
            b = b * 5u + quad_sum((d ^ a >> 2u));
            if (lane < 9u) {
                b = b * 5u + simd_or(a);
                a = a * 5u + quad_xor(b);
            }
            break;
        }
        case 1: {
            d = d * 5u + quad_xor((a + 10u));
            break;
        }
        default: {
            a = a * 5u + uint(simd_max(half((b & c) & 1023u)));
            break;
        }
    }
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_8_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    c = c * 65u + (a & b);
    switch ((lane * 30u + b) & 1u) {
        case 0: {
            c = c * 35u + (lane * 21u + a);
            d = d * 5u + ballot(simd_ballot(((c * 14u + c) & 4u) != 0));
            break;
        }
        default: {
            c = c * 5u + uint(simd_any(((lane * 9u + b) & 31u) == 7u));
            c = c * 5u + (ballot(simd_active_threads_mask()) ^ (a * 17u + c));
            break;
        }
    }
}

kernel void parts_8(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    a = a * 5u + quad_shuffle((lane * 16u + a), ushort(lane & 3) ^ 2);
    b = b * 5u + simd_prefix_inclusive_sum((b & d));
    b = b * 5u + simd_prefix_exclusive_product((lane * 23u + b) | 1u);
    a = a * 5u + simd_xor((lane * 3u + a));
    for (uint k0 = 0; k0 < 3; k0++) {
        for (uint k1 = 0; k1 < 3 && (lane < 26u); k1++) {
            d = d * 27u + (lane * 31u + b);
            b = b * 5u + quad_broadcast((lane * 1u + c), 0);
        }
        d = d * 5u + quad_xor((a + 24u));
        b = b * 5u + simd_shuffle(b, ushort(lane ^ 16u));
        if ((lane + 26u) % 5u == 0) {
            if ((lane + 13u) % 2u == 0) {
                c = c * 57u + (d * 2u + c);
                d = d * 5u + uint(simd_sum(float(b & 1023u)));
            }
            b = b * 5u + simd_max((d ^ d >> 19u));
        } else {
            for (uint k2 = 0; k2 < 3 && (lane < 15u); k2++) {
                c = c * 55u + (lane * 23u + d);
                a = a * 5u + uint(simd_max(half((d ^ d >> 1u) & 1023u)));
                if ((lane + 6u) % 2u == 0) {
                    a = a * 57u + (b * 17u + a);
                    continue;
                }
                c = c * 5u + (ballot(simd_active_threads_mask()) ^ (d ^ d >> 20u));
            }
        }
    }
    parts_8_f0(a, b, c, d, lane);
    c = c * 5u + simd_or(b);
    d = d * 5u + quad_broadcast(c, 3);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_9_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    d = d * 5u + uint(simd_sum(ushort((c * 29u + d))));
    a = a * 5u + simd_prefix_exclusive_product((d & c) | 1u);
}

kernel void parts_9(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    for (uint k0 = 0; k0 < 2 && (lane < 24u); k0++) {
        if (lane < 26u) {
            continue;
        }
        a = a * 5u + simd_shuffle_rotate_down((d * 2u + c), 7);
    }
    c = c * 5u + quad_broadcast_first((b * 27u + c));
    b = b * 5u + ((a ^ c >> 2u) + uint(simd_is_first()));
    a = a * 5u + uint(simd_all(((a ^ c >> 31u) & 6u) != 0));
    a = a * 5u + uint(simd_all((c & 6u) != 0));
    b = b * 29u + (d ^ b >> 5u);
    b = b * 5u + ((lane * 8u + c) + uint(simd_is_first()));
    d = d * 5u + quad_broadcast((d ^ d >> 16u), 2);
    d = d * 45u + (c * 22u + a);
    parts_9_f0(a, b, c, d, lane);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_10_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if (((lane * 30u + a) & 31u) < 7u) {
        switch ((lane * 3u + a) & 3u) {
            case 0: {
                a = a * 5u + uint(simd_any(((c * 22u + d) & 31u) == 7u));
                break;
            }
            case 1: {
                b = b * 5u + ballot(simd_ballot(((d & d) & 4u) != 0));
                b = b * 5u + uint(simd_sum(float((lane * 9u + a) & 1023u)));
                break;
            }
            default: {
                c = c * 9u + (b ^ a >> 1u);
                break;
            }
        }
    } else {
        d = d * 11u + (lane * 4u + d);
        d = d * 87u + (b & b);
    }
    if (((c & b) & 31u) < 19u) {
        a = a * 5u + quad_xor((b + 24u));
        for (uint k0 = 0; k0 < 3; k0++) {
            d = d * 5u + quad_xor((a + 29u));
            b = b * 57u + (c & a);
            if ((lane + 23u) % 2u == 0) {
                d = d * 67u + (lane * 30u + c);
                break;
            }
        }
        b = b * 17u + (a ^ d >> 28u);
    } else {
        d = d * 5u + quad_prefix_exclusive_sum((d + 8u));
    }
}

static void parts_10_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + quad_shuffle(c, ushort(lane & 3) ^ 3);
    if (((lane * 22u + c) & 31u) < 30u) {
        if ((lane + 12u) % 3u == 0) {
            a = a * 5u + ballot(simd_ballot(((d ^ d >> 25u) & 4u) != 0));
        } else {
            c = c * 63u + (c + 30u);
            b = b * 5u + quad_max((lane * 5u + d));
            b = b * 5u + ballot(simd_ballot(((c & c) & 4u) != 0));
        }
        c = c * 87u + (b ^ d >> 18u);
    }
}

kernel void parts_10(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    parts_10_f0(a, b, c, d, lane);
    for (uint k1 = 0; k1 < 3 && (lane < 18u); k1++) {
        if (((b * 10u + a) & 31u) < 7u) {
            break;
        }
        a = a * 5u + quad_prefix_exclusive_sum((b * 29u + d));
        if (lane < 6u) {
            c = c * 5u + uint(simd_sum(float((c ^ d >> 5u) & 1023u)));
            a = a * 5u + simd_min((lane * 7u + b));
            a = a * 13u + (d & c);
        }
        d = d * 5u + uint(simd_sum(ushort((a + 6u))));
    }
    d = d * 5u + simd_broadcast(b, 1);
    c = c * 5u + simd_shuffle((b * 21u + c), ushort(lane ^ 1u));
    switch ((b + 11u) & 1u) {
        case 0: {
            c = c * 65u + (lane * 1u + c);
            break;
        }
        default: {
            if ((lane + 26u) % 2u == 0) {
                c = c * 5u + ((b * 13u + d) + uint(simd_is_first()));
            } else {
                c = c * 13u + (b ^ a >> 24u);
            }
            c = c * 5u + quad_max((c ^ b >> 18u));
            break;
        }
    }
    if (((b + 31u) >> 1u & 1u) != 0) {
        c = c * 5u + uint(simd_sum(float((d + 19u) & 1023u)));
        for (uint k2 = 0; k2 < 3 && (((lane * 16u + c) & 31u) < 29u); k2++) {
            b = b * 5u + quad_prefix_exclusive_sum((lane * 31u + c));
            if ((lane + 7u) % 3u == 0) {
                b = b * 5u + ballot(simd_ballot(((a * 23u + a) & 4u) != 0));
                c = c * 5u + uint(simd_min(int((c + 20u))));
            } else {
                b = b * 5u + simd_prefix_inclusive_sum((a * 7u + d));
                d = d * 47u + (d + 13u);
            }
            switch ((lane * 24u + d) & 1u) {
                case 0: {
                    c = c * 5u + uint(simd_sum(float((lane * 13u + d) & 1023u)));
                    break;
                }
                default: {
                    d = d * 5u + simd_and((lane * 13u + c) | 0xffff0000u);
                    break;
                }
            }
            if ((a >> 3u & 1u) != 0) {
                break;
            }
        }
    }
    d = d * 5u + ((d + 25u) + uint(simd_is_first()));
    parts_10_f1(a, b, c, d, lane);
    a = a * 5u + simd_broadcast(c, 0);
    a = a * 5u + uint(simd_any(((d ^ b >> 8u) & 31u) == 7u));
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_11_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    switch ((c * 26u + d) & 3u) {
        case 0: {
            a = a * 5u + ((d & b) + uint(simd_is_first()));
            break;
        }
        case 1: {
            b = b * 5u + quad_prefix_exclusive_sum((d & d));
            break;
        }
        case 2: {
            c = c * 5u + simd_product((c & a) | 1u);
            b = b * 5u + simd_min((b + 25u));
            break;
        }
        default: {
            d = d * 5u + ballot(simd_ballot((b & 4u) != 0));
            break;
        }
    }
    d = d * 87u + (lane * 26u + b);
    if ((lane + 24u) % 6u == 0) {
        if (((b ^ c >> 4u) >> 1u & 1u) != 0) {
            c = c * 5u + quad_prefix_exclusive_sum((c & a));
            b = b * 5u + simd_broadcast(a, 6);
        } else {
            a = a * 5u + simd_prefix_inclusive_sum((b & d));
        }
    }
    b = b * 5u + simd_max((lane * 4u + c));
}

kernel void parts_11(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    b = b * 5u + simd_broadcast((d + 14u), 6);
    switch ((a ^ a >> 3u) & 1u) {
        case 0: {
            a = a * 5u + simd_prefix_exclusive_sum((b + 15u));
            d = d * 59u + (lane * 5u + b);
            break;
        }
        default: {
            a = a * 5u + ((lane * 18u + a) + uint(simd_is_first()));
            switch ((c & a) & 3u) {
                case 0: {
                    d = d * 75u + (d ^ a >> 5u);
                    break;
                }
                case 1: {
                    d = d * 5u + quad_broadcast((d + 11u), 3);
                    break;
                }
                case 2: {
                    d = d * 5u + (c & b);
                    break;
                }
                default: {
                    d = d * 73u + (a * 3u + b);
                    c = c * 5u + simd_and((a * 16u + b) | 0xffff0000u);
                    break;
                }
            }
            break;
        }
    }
    switch ((lane * 21u + a) & 3u) {
        case 0: {
            c = c * 5u + quad_xor((b * 13u + c));
            for (uint k0 = 0; k0 < 3; k0++) {
                b = b * 5u + simd_product((a & a) | 1u);
                c = c * 5u + simd_product((a + 1u) | 1u);
                if ((lane + 10u) % 2u == 0) {
                    break;
                }
            }
            break;
        }
        case 1: {
            a = a * 5u + uint(simd_sum(float((b + 1u) & 1023u)));
            d = d * 5u + quad_prefix_exclusive_sum((d + 26u));
            break;
        }
        case 2: {
            if (((d & a) & 31u) < 27u) {
                c = c * 27u + (c * 18u + b);
            }
            break;
        }
        default: {
            a = a * 5u + simd_broadcast((lane * 28u + b), 0);
            break;
        }
    }
    for (uint k1 = 0; k1 < 2; k1++) {
        d = d * 5u + quad_xor((lane * 8u + b));
        d = d * 5u + quad_max((b * 27u + c));
    }
    if (((a & b) >> 1u & 1u) != 0) {
        d = d * 5u + uint(simd_min(int((d * 17u + d))));
        b = b * 59u + (lane * 18u + d);
        switch (d & 3u) {
            case 0: {
                d = d * 5u + simd_prefix_exclusive_sum((c + 28u));
                a = a * 5u + uint(simd_sum(float((b + 28u) & 1023u)));
                break;
            }
            case 1: {
                c = c * 5u + uint(simd_all(((c * 30u + a) & 6u) != 0));
                break;
            }
            default: {
                b = b * 5u + simd_and((a + 30u) | 0xffff0000u);
                c = c * 5u + simd_broadcast_first((lane * 14u + c));
                break;
            }
        }
    } else {
        if (((c + 19u) & 31u) < 22u) {
            if (lane < 1u) {
                b = b * 5u + uint(simd_all(((c * 7u + a) & 6u) != 0));
                a = a * 5u + simd_and((a + 31u) | 0xffff0000u);
            } else {
                a = a * 5u + simd_or((b * 25u + d));
            }
        }
        d = d * 29u + (d * 25u + b);
    }
    c = c * 5u + ((a * 7u + c) + uint(simd_is_first()));
    switch ((d + 5u) & 1u) {
        case 0: {
            if ((a & 31u) < 10u) {
                b = b * 5u + quad_max((b & c));
                a = a * 5u + simd_xor((d + 17u));
            } else {
                d = d * 5u + simd_and((a + 3u) | 0xffff0000u);
                d = d * 5u + simd_broadcast_first((b * 23u + a));
            }
            switch ((b * 8u + b) & 3u) {
                case 0: {
                    c = c * 5u + simd_prefix_inclusive_sum((c * 18u + c));
                    break;
                }
                case 1: {
                    d = d * 5u + simd_or((d * 1u + b));
                    break;
                }
                case 2: {
                    d = d * 5u + quad_prefix_exclusive_sum((lane * 8u + d));
                    break;
                }
                default: {
                    a = a * 49u + (a + 6u);
                    a = a * 5u + (ballot(simd_active_threads_mask()) ^ b);
                    break;
                }
            }
            break;
        }
        default: {
            if ((lane + 10u) % 3u == 0) {
                c = c * 67u + (lane * 14u + a);
            }
            c = c * 5u + quad_max((a ^ d >> 5u));
            break;
        }
    }
    if (((a ^ c >> 7u) & 31u) < 17u) {
        if (((d * 3u + a) >> 2u & 1u) != 0) {
            switch ((c ^ c >> 26u) & 3u) {
                case 0: {
                    b = b * 65u + (d & c);
                    break;
                }
                case 1: {
                    a = a * 5u + ((d ^ d >> 4u) + uint(simd_is_first()));
                    break;
                }
                default: {
                    a = a * 5u + simd_sum((d + 21u));
                    break;
                }
            }
        } else {
            switch ((b & b) & 3u) {
                case 0: {
                    c = c * 5u + simd_prefix_inclusive_sum((d ^ c >> 19u));
                    c = c * 87u + (b * 8u + d);
                    break;
                }
                case 1: {
                    a = a * 5u + uint(simd_max(half((a ^ c >> 28u) & 1023u)));
                    b = b * 5u + simd_min((b & a));
                    break;
                }
                default: {
                    b = b * 5u + simd_and((lane * 19u + a) | 0xffff0000u);
                    b = b * 5u + quad_prefix_exclusive_sum((c * 20u + b));
                    break;
                }
            }
            d = d * 27u + (a ^ a >> 13u);
            a = a * 5u + quad_prefix_exclusive_sum((a + 2u));
        }
    } else {
        d = d * 5u + simd_prefix_inclusive_sum((d ^ a >> 24u));
        if (((a & d) >> 4u & 1u) != 0) {
            switch ((c * 13u + b) & 3u) {
                case 0: {
                    b = b * 21u + (a * 20u + d);
                    c = c * 5u + quad_sum((b * 16u + b));
                    break;
                }
                case 1: {
                    b = b * 5u + simd_prefix_exclusive_product((c * 26u + a) | 1u);
                    c = c * 45u + (b ^ a >> 24u);
                    break;
                }
                default: {
                    b = b * 23u + (b ^ b >> 8u);
                    break;
                }
            }
            for (uint k2 = 0; k2 < 2 && (((b & c) >> 1u & 1u) != 0); k2++) {
                if ((lane + 22u) % 5u == 0) {
                    break;
                }
                b = b * 5u + quad_sum((a ^ c >> 4u));
                if (((b * 25u + d) & 31u) < 27u) {
                    break;
                }
                a = a * 5u + simd_product((a * 21u + d) | 1u);
            }
        } else {
            for (uint k3 = 0; k3 < 2; k3++) {
                if (((lane * 28u + c) >> 1u & 1u) != 0) {
                    break;
                }
                if (((lane * 2u + c) >> 4u & 1u) != 0) {
                    a = a * 47u + (a * 12u + c);
                    break;
                }
                if (((a & d) & 31u) < 31u) {
                    break;
                }
            }
            a = a * 5u + simd_prefix_exclusive_product((c & a) | 1u);
            d = d * 5u + quad_max((d & c));
        }
        switch ((d & b) & 3u) {
            case 0: {
                d = d * 5u + simd_prefix_exclusive_product((a + 23u) | 1u);
                break;
            }
            case 1: {
                b = b * 5u + uint(simd_all(((a + 14u) & 6u) != 0));
                c = c * 33u + d;
                break;
            }
            default: {
                b = b * 65u + (c + 4u);
                d = d * 5u + simd_min(d);
                break;
            }
        }
    }
    a = a * 5u + simd_sum((b * 28u + b));
    for (uint k4 = 0; k4 < 2 && (lane < 24u); k4++) {
        d = d * 5u + simd_broadcast((lane * 25u + d), 0);
        switch ((a & d) & 3u) {
            case 0: {
                b = b * 17u + (d & a);
                break;
            }
            case 1: {
                d = d * 5u + simd_product(d | 1u);
                c = c * 5u + (c + uint(simd_is_first()));
                break;
            }
            case 2: {
                d = d * 5u + simd_max((d & b));
                d = d * 5u + uint(simd_min(int(d)));
                break;
            }
            default: {
                d = d * 65u + (a * 3u + c);
                d = d * 5u + uint(simd_all(((d * 9u + a) & 6u) != 0));
                break;
            }
        }
        b = b * 5u + uint(simd_min(int((b * 16u + a))));
        for (uint k5 = 0; k5 < 2 && (((d ^ d >> 1u) >> 0u & 1u) != 0); k5++) {
            c = c * 5u + quad_prefix_exclusive_sum((b * 17u + b));
            switch ((a + 23u) & 3u) {
                case 0: {
                    a = a * 5u + ((a ^ c >> 19u) + uint(simd_is_first()));
                    break;
                }
                case 1: {
                    d = d * 83u + (d + 30u);
                    d = d * 5u + simd_min(c);
                    break;
                }
                default: {
                    a = a * 5u + quad_xor((c + 8u));
                    d = d * 5u + simd_sum((c & d));
                    break;
                }
            }
            d = d * 5u + simd_product((b & a) | 1u);
        }
    }
    parts_11_f0(a, b, c, d, lane);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_12_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + quad_shuffle((b ^ b >> 20u), ushort(lane & 3) ^ 2);
    b = b * 5u + quad_shuffle((c & a), ushort(lane & 3) ^ 3);
    c = c * 5u + simd_shuffle_rotate_up((b ^ d >> 4u), 9);
}

kernel void parts_12(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 1u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    b = b * 5u + simd_sum((a & a));
    for (uint k0 = 0; k0 < 2; k0++) {
        if (((c * 20u + c) & 31u) < 29u) {
            break;
        }
        b = b * 5u + simd_product((a & b) | 1u);
        switch ((c & a) & 1u) {
            case 0: {
                d = d * 67u + (a + 14u);
                b = b * 5u + uint(simd_any(((b + 12u) & 31u) == 7u));
                break;
            }
            default: {
                b = b * 5u + uint(simd_min(int((c & b))));
                break;
            }
        }
    }
    switch ((b ^ b >> 14u) & 3u) {
        case 0: {
            a = a * 29u + (b * 11u + a);
            if (((lane * 23u + a) & 31u) < 16u) {
                c = c * 3u + (b ^ b >> 21u);
                c = c * 39u + (d + 26u);
            }
            break;
        }
        case 1: {
            for (uint k1 = 0; k1 < 2 && ((lane + 10u) % 2u == 0); k1++) {
                b = b * 5u + uint(simd_min(int((d & d))));
                c = c * 5u + simd_prefix_exclusive_sum((b ^ b >> 28u));
            }
            break;
        }
        case 2: {
            d = d * 5u + quad_xor((c * 17u + d));
            a = a * 5u + uint(simd_min(int((b * 20u + d))));
            break;
        }
        default: {
            a = a * 5u + simd_prefix_exclusive_product((d * 20u + c) | 1u);
            if (((c + 3u) >> 3u & 1u) != 0) {
                a = a * 5u + simd_product((c ^ b >> 6u) | 1u);
            }
            break;
        }
    }
    parts_12_f0(a, b, c, d, lane);
    switch ((c * 18u + d) & 3u) {
        case 0: {
            if (((c ^ b >> 9u) & 31u) < 15u) {
                a = a * 5u + simd_prefix_exclusive_sum((d * 3u + d));
                b = b * 5u + simd_prefix_exclusive_sum((c ^ c >> 7u));
            } else {
                b = b * 5u + simd_and((a ^ d >> 7u) | 0xffff0000u);
            }
            break;
        }
        case 1: {
            if (((a ^ d >> 31u) >> 0u & 1u) != 0) {
                b = b * 5u + simd_prefix_exclusive_sum(a);
                d = d * 5u + quad_sum((a * 22u + a));
                c = c * 5u + uint(simd_any((b & 31u) == 7u));
            }
            break;
        }
        default: {
            if (lane < 16u) {
                c = c * 5u + uint(simd_sum(float((lane * 22u + d) & 1023u)));
                d = d * 73u + (d + 16u);
            }
            for (uint k2 = 0; k2 < 2 && (((a * 14u + b) >> 4u & 1u) != 0); k2++) {
                if (((lane * 31u + d) >> 4u & 1u) != 0) {
                    a = a * 87u + (b + 11u);
                    continue;
                }
                a = a * 5u + simd_prefix_inclusive_sum((a ^ b >> 12u));
            }
            break;
        }
    }
    if (((c + 24u) & 31u) < 19u) {
        d = d * 15u + (a + 7u);
        d = d * 89u + (d ^ b >> 18u);
        c = c * 5u + uint(simd_sum(ushort((lane * 26u + d))));
    } else {
        for (uint k3 = 0; k3 < 2; k3++) {
            a = a * 77u + (a ^ d >> 29u);
            for (uint k4 = 0; k4 < 2; k4++) {
                if (((c & a) >> 0u & 1u) != 0) {
                    b = b * 77u + (d ^ a >> 14u);
                    continue;
                }
                d = d * 5u + simd_product((d * 25u + c) | 1u);
                if ((a & 31u) < 15u) {
                    a = a * 87u + (c + 3u);
                    break;
                }
            }
            b = b * 5u + quad_xor((lane * 11u + d));
        }
    }
    if (((lane * 6u + a) >> 2u & 1u) != 0) {
        b = b * 79u + d;
    } else {
        for (uint k5 = 0; k5 < 3; k5++) {
            if ((lane + 21u) % 6u == 0) {
                a = a * 5u + uint(simd_max(half((lane * 10u + c) & 1023u)));
            } else {
                a = a * 5u + simd_min((lane * 31u + d));
                d = d * 5u + uint(simd_sum(float((c ^ c >> 8u) & 1023u)));
                b = b * 81u + (b * 13u + d);
            }
            if (lane < 24u) {
                b = b * 5u + ballot(simd_ballot(((lane * 2u + b) & 4u) != 0));
                c = c * 5u + uint(simd_max(half((a + 28u) & 1023u)));
            } else {
                b = b * 5u + simd_product((a * 9u + a) | 1u);
                b = b * 5u + simd_product((d & a) | 1u);
            }
        }
        b = b * 5u + simd_min((lane * 24u + a));
        if (((lane * 15u + b) >> 4u & 1u) != 0) {
            a = a * 51u + (a ^ a >> 7u);
            c = c * 5u + uint(simd_max(half((c + 10u) & 1023u)));
            b = b * 5u + simd_broadcast_first((b * 24u + a));
        } else {
            switch (c & 1u) {
                case 0: {
                    c = c * 5u + uint(simd_all(((c & b) & 6u) != 0));
                    b = b * 5u + simd_prefix_exclusive_sum(b);
                    break;
                }
                default: {
                    d = d * 5u + ballot(simd_ballot(((c ^ c >> 30u) & 4u) != 0));
                    b = b * 5u + simd_prefix_inclusive_sum((a & a));
                    break;
                }
            }
            if (((d ^ c >> 22u) >> 1u & 1u) != 0) {
                c = c * 5u + simd_min((d + 18u));
                a = a * 5u + uint(simd_all(((d & d) & 6u) != 0));
                d = d * 35u + (c & a);
            }
            d = d * 5u + simd_and((b & b) | 0xffff0000u);
        }
    }
    d = d * 5u + quad_shuffle(c, ushort(lane & 3) ^ 1);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

kernel void parts_13(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    b = b * 5u + simd_product(a | 1u);
    a = a * 5u + quad_broadcast((c & b), 3);
    b = b * 5u + uint(simd_sum(ushort((a + 5u))));
    b = b * 5u + (a & c);
    if ((c & 31u) < 18u) {
        switch ((c * 16u + d) & 3u) {
            case 0: {
                c = c * 29u + (a + 26u);
                d = d * 51u + (a & c);
                break;
            }
            case 1: {
                c = c * 13u + (d & c);
                break;
            }
            default: {
                b = b * 5u + ((b * 13u + c) + uint(simd_is_first()));
                break;
            }
        }
        b = b * 5u + simd_prefix_exclusive_sum((a + 28u));
    }
    a = a * 55u + (a ^ b >> 15u);
    if ((b & 31u) < 7u) {
        b = b * 5u + simd_prefix_exclusive_sum((d ^ d >> 15u));
    } else {
        if (((lane * 17u + a) >> 4u & 1u) != 0) {
            b = b * 5u + uint(simd_any(((c + 1u) & 31u) == 7u));
        }
        for (uint k0 = 0; k0 < 2; k0++) {
            b = b * 5u + simd_min((c ^ a >> 14u));
            c = c * 5u + simd_max(d);
            if (((a + 7u) >> 2u & 1u) != 0) {
                c = c * 51u + (d & d);
                break;
            }
            d = d * 5u + simd_broadcast_first(b);
        }
    }
    a = a * 5u + simd_shuffle_rotate_down((lane * 16u + a), 7);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

kernel void parts_14(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    c = c * 5u + simd_prefix_exclusive_product((d * 17u + b) | 1u);
    if (((lane * 25u + c) >> 4u & 1u) != 0) {
        b = b * 5u + quad_prefix_exclusive_sum((c + 27u));
        a = a * 9u + (lane * 24u + c);
        d = d * 5u + simd_product((d * 16u + b) | 1u);
    } else {
        b = b * 29u + (c + 2u);
    }
    a = a * 5u + quad_sum((b * 1u + b));
    if (((b & c) >> 2u & 1u) != 0) {
        for (uint k0 = 0; k0 < 2 && (lane < 7u); k0++) {
            b = b * 5u + simd_min((c * 2u + d));
            d = d * 5u + simd_min((d ^ a >> 11u));
            d = d * 5u + quad_broadcast_first((b + 1u));
            if (((a + 17u) >> 3u & 1u) != 0) {
                a = a * 69u + (b & b);
                d = d * 5u + simd_broadcast_first(b);
                c = c * 5u + simd_max((lane * 6u + a));
            } else {
                b = b * 21u + (d ^ c >> 31u);
                b = b * 5u + quad_sum((b ^ d >> 3u));
                d = d * 57u + (lane * 18u + c);
            }
        }
        c = c * 5u + simd_or((a ^ c >> 23u));
    } else {
        for (uint k1 = 0; k1 < 3; k1++) {
            d = d * 85u + (a & a);
            if (lane < 24u) {
                c = c * 5u + simd_prefix_inclusive_sum((b * 24u + c));
                d = d * 47u + (lane * 4u + a);
                b = b * 5u + simd_prefix_inclusive_sum(a);
            } else {
                c = c * 15u + d;
                c = c * 9u + (b * 8u + d);
                c = c * 5u + uint(simd_max(half((lane * 14u + a) & 1023u)));
            }
            a = a * 5u + simd_prefix_inclusive_sum((lane * 22u + c));
            c = c * 5u + simd_broadcast((lane * 31u + c), 13);
        }
        switch ((b * 8u + b) & 1u) {
            case 0: {
                c = c * 5u + simd_product((c ^ b >> 22u) | 1u);
                b = b * 5u + simd_sum((b + 2u));
                break;
            }
            default: {
                b = b * 5u + simd_prefix_exclusive_sum((d + 14u));
                break;
            }
        }
    }
    c = c * 5u + simd_shuffle_rotate_up(c, 1);
    a = a * 5u + d;
    c = c * 29u + (a + 25u);
    b = b * 75u + (a ^ b >> 30u);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

kernel void parts_15(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    a = a * 5u + uint(simd_sum(ushort((c + 24u))));
    for (uint k0 = 0; k0 < 2; k0++) {
        if (((c * 12u + c) >> 1u & 1u) != 0) {
            break;
        }
        d = d * 5u + (ballot(simd_active_threads_mask()) ^ c);
    }
    for (uint k1 = 0; k1 < 3 && ((lane + 1u) % 6u == 0); k1++) {
        a = a * 5u + simd_xor((d ^ c >> 21u));
        c = c * 5u + simd_prefix_inclusive_sum((d + 29u));
    }
    d = d * 35u + d;
    d = d * 5u + quad_sum((d ^ a >> 6u));
    if ((lane + 22u) % 3u == 0) {
        d = d * 13u + (lane * 4u + b);
        b = b * 5u + simd_or((lane * 9u + c));
        if (((a ^ d >> 4u) >> 4u & 1u) != 0) {
            if (lane < 9u) {
                c = c * 5u + quad_max((d * 4u + d));
                d = d * 7u + (a * 27u + b);
            } else {
                a = a * 5u + ballot(simd_ballot((c & 4u) != 0));
                d = d * 5u + simd_max((lane * 10u + b));
            }
            d = d * 5u + simd_prefix_exclusive_sum((d * 16u + c));
        } else {
            switch ((a * 25u + b) & 3u) {
                case 0: {
                    c = c * 5u + ((b + 24u) + uint(simd_is_first()));
                    break;
                }
                case 1: {
                    a = a * 5u + quad_prefix_exclusive_sum((d ^ a >> 30u));
                    break;
                }
                case 2: {
                    c = c * 5u + uint(simd_max(half((d ^ b >> 14u) & 1023u)));
                    break;
                }
                default: {
                    b = b * 5u + simd_min(a);
                    break;
                }
            }
            b = b * 5u + simd_or((d & a));
            c = c * 5u + quad_sum(a);
        }
    } else {
        b = b * 83u + (d & b);
    }
    a = a * 5u + simd_prefix_exclusive_product((c + 8u) | 1u);
    a = a * 81u + (a & a);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_16_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + simd_prefix_inclusive_sum((d + 31u));
    c = c * 5u + quad_broadcast(c, 2);
}

static void parts_16_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + simd_or((d ^ d >> 29u));
    c = c * 5u + simd_and((c * 26u + d) | 0xffff0000u);
}

kernel void parts_16(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    d = d * 65u + (d ^ c >> 10u);
    parts_16_f0(a, b, c, d, lane);
    a = a * 5u + simd_min((a + 10u));
    if (lane < 25u) {
        if (((c & c) >> 0u & 1u) != 0) {
            d = d * 5u + uint(simd_max(half((a + 8u) & 1023u)));
        }
        if (((a + 3u) & 31u) < 11u) {
            if (lane < 2u) {
                b = b * 43u + (d * 13u + b);
            } else {
                c = c * 5u + simd_prefix_inclusive_sum((d * 31u + a));
                d = d * 5u + (ballot(simd_active_threads_mask()) ^ (c * 15u + a));
            }
            c = c * 5u + simd_prefix_inclusive_sum(a);
            a = a * 5u + simd_xor((b * 24u + c));
        } else {
            a = a * 5u + simd_prefix_exclusive_product((c * 30u + a) | 1u);
            d = d * 45u + (b + 30u);
        }
    } else {
        switch ((c + 20u) & 3u) {
            case 0: {
                d = d * 5u + simd_max((b & b));
                c = c * 5u + simd_xor((a + 23u));
                break;
            }
            case 1: {
                c = c * 5u + simd_broadcast(a, 31);
                b = b * 5u + quad_broadcast_first(a);
                break;
            }
            default: {
                d = d * 5u + simd_prefix_exclusive_product((c + 28u) | 1u);
                break;
            }
        }
        d = d * 63u + c;
        a = a * 5u + quad_max((b & c));
    }
    switch (b & 3u) {
        case 0: {
            b = b * 5u + simd_xor((b ^ a >> 1u));
            switch ((b * 11u + d) & 3u) {
                case 0: {
                    d = d * 11u + (c ^ a >> 15u);
                    b = b * 73u + c;
                    break;
                }
                case 1: {
                    c = c * 81u + d;
                    break;
                }
                case 2: {
                    b = b * 33u + (lane * 9u + a);
                    d = d * 5u + simd_prefix_exclusive_product((b * 2u + d) | 1u);
                    break;
                }
                default: {
                    c = c * 5u + uint(simd_any(((d * 24u + a) & 31u) == 7u));
                    b = b * 5u + (c + uint(simd_is_first()));
                    break;
                }
            }
            break;
        }
        case 1: {
            switch ((c * 12u + c) & 1u) {
                case 0: {
                    b = b * 5u + quad_prefix_exclusive_sum(b);
                    break;
                }
                default: {
                    b = b * 5u + simd_or((a & b));
                    break;
                }
            }
            if ((lane + 25u) % 5u == 0) {
                d = d * 5u + uint(simd_sum(ushort((c + 20u))));
                d = d * 5u + simd_and((a + 15u) | 0xffff0000u);
            } else {
                c = c * 5u + (ballot(simd_active_threads_mask()) ^ (lane * 13u + b));
                a = a * 5u + simd_sum((lane * 25u + b));
            }
            break;
        }
        case 2: {
            a = a * 5u + uint(simd_min(int(d)));
            if (((c ^ d >> 30u) & 31u) < 21u) {
                b = b * 5u + simd_broadcast_first((lane * 24u + a));
                b = b * 5u + simd_and((c * 23u + d) | 0xffff0000u);
            } else {
                a = a * 5u + quad_broadcast((c ^ d >> 2u), 1);
                c = c * 5u + (ballot(simd_active_threads_mask()) ^ (c & b));
                b = b * 5u + simd_broadcast(c, 6);
            }
            break;
        }
        default: {
            for (uint k0 = 0; k0 < 2 && ((lane + 14u) % 4u == 0); k0++) {
                a = a * 5u + simd_prefix_exclusive_sum((lane * 25u + a));
                b = b * 5u + simd_xor((a ^ d >> 22u));
            }
            b = b * 51u + c;
            break;
        }
    }
    if (((a * 3u + c) & 31u) < 6u) {
        a = a * 5u + simd_prefix_exclusive_sum((d ^ c >> 22u));
        b = b * 5u + uint(simd_any(((lane * 17u + b) & 31u) == 7u));
        d = d * 5u + simd_or((d + 8u));
    }
    a = a * 5u + simd_prefix_inclusive_sum((lane * 23u + b));
    d = d * 5u + quad_broadcast_first((c * 5u + a));
    parts_16_f1(a, b, c, d, lane);
    c = c * 73u + b;
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_17_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    d = d * 5u + uint(simd_min(int((a ^ b >> 17u))));
    a = a * 57u + (lane * 10u + a);
    switch ((b + 24u) & 1u) {
        case 0: {
            a = a * 5u + simd_prefix_inclusive_sum((lane * 6u + b));
            break;
        }
        default: {
            b = b * 25u + b;
            d = d * 5u + (ballot(simd_active_threads_mask()) ^ b);
            break;
        }
    }
}

static void parts_17_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if ((lane + 9u) % 2u == 0) {
        c = c * 5u + simd_sum((c ^ d >> 5u));
        for (uint k0 = 0; k0 < 2; k0++) {
            c = c * 5u + simd_prefix_exclusive_sum((a * 6u + c));
            if (((a & c) >> 1u & 1u) != 0) {
                break;
            }
            if (lane < 5u) {
                b = b * 87u + (b * 13u + b);
                break;
            }
            d = d * 5u + simd_max((b + 16u));
        }
        d = d * 53u + (d + 15u);
    } else {
        d = d * 5u + uint(simd_sum(float((b & b) & 1023u)));
    }
    for (uint k1 = 0; k1 < 2; k1++) {
        if (((b ^ a >> 1u) & 31u) < 8u) {
            b = b * 5u + uint(simd_sum(float((d + 21u) & 1023u)));
            d = d * 5u + uint(simd_max(half(a & 1023u)));
            b = b * 5u + simd_prefix_exclusive_sum((lane * 12u + d));
        }
        if (((lane * 6u + d) & 31u) < 29u) {
            c = c * 5u + (d + uint(simd_is_first()));
            d = d * 5u + simd_xor((c * 6u + b));
            a = a * 13u + (b * 6u + d);
        } else {
            a = a * 5u + uint(simd_sum(ushort((d * 20u + b))));
        }
        if ((lane + 25u) % 2u == 0) {
            b = b * 5u + simd_min((d ^ c >> 3u));
            d = d * 5u + quad_prefix_exclusive_sum(c);
        } else {
            d = d * 5u + quad_sum((d ^ b >> 24u));
            b = b * 5u + simd_min((lane * 26u + d));
        }
    }
    b = b * 5u + simd_min((d & b));
}

kernel void parts_17(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    b = b * 33u + (c & d);
    d = d * 5u + simd_prefix_exclusive_sum((b & b));
    d = d * 5u + ballot(simd_ballot(((a + 26u) & 4u) != 0));
    c = c * 5u + (ballot(simd_active_threads_mask()) ^ a);
    if ((lane + 6u) % 3u == 0) {
        if (lane < 13u) {
            c = c * 67u + (d ^ d >> 13u);
        }
        a = a * 55u + (lane * 26u + c);
    } else {
        if ((lane + 3u) % 6u == 0) {
            if (lane < 18u) {
                b = b * 79u + (lane * 22u + b);
                d = d * 5u + quad_shuffle(b, ushort(lane & 3) ^ 1);
            } else {
                b = b * 5u + (lane * 30u + a);
                b = b * 5u + simd_xor(d);
            }
        } else {
            if (((c + 24u) & 31u) < 4u) {
                d = d * 5u + simd_broadcast_first((c ^ c >> 14u));
                a = a * 69u + (d ^ b >> 21u);
                c = c * 5u + simd_broadcast_first((c ^ b >> 31u));
            }
            if (((c * 31u + c) & 31u) < 13u) {
                d = d * 5u + simd_sum((b * 11u + b));
                b = b * 5u + simd_broadcast((b ^ d >> 3u), 13);
                d = d * 5u + simd_prefix_exclusive_product((b + 8u) | 1u);
            }
            switch ((a & c) & 3u) {
                case 0: {
                    a = a * 53u + b;
                    d = d * 5u + ((lane * 28u + a) + uint(simd_is_first()));
                    break;
                }
                case 1: {
                    b = b * 5u + simd_prefix_inclusive_sum((d * 3u + d));
                    c = c * 5u + simd_product((b * 24u + a) | 1u);
                    break;
                }
                case 2: {
                    b = b * 5u + quad_max((lane * 18u + c));
                    b = b * 5u + simd_prefix_exclusive_product(b | 1u);
                    break;
                }
                default: {
                    c = c * 5u + simd_or(b);
                    break;
                }
            }
        }
        for (uint k2 = 0; k2 < 2; k2++) {
            a = a * 5u + simd_prefix_exclusive_sum((lane * 15u + c));
            b = b * 5u + ((c * 29u + b) + uint(simd_is_first()));
            for (uint k3 = 0; k3 < 3 && (((b * 9u + d) >> 4u & 1u) != 0); k3++) {
                c = c * 5u + uint(simd_all(((a ^ a >> 12u) & 6u) != 0));
                a = a * 5u + ((b + 26u) + uint(simd_is_first()));
                a = a * 5u + quad_xor((d ^ c >> 9u));
                c = c * 5u + simd_prefix_inclusive_sum((c & b));
            }
            switch ((c * 17u + b) & 3u) {
                case 0: {
                    b = b * 5u + uint(simd_all(((b & c) & 6u) != 0));
                    break;
                }
                case 1: {
                    a = a * 67u + (a ^ a >> 14u);
                    d = d * 5u + simd_prefix_exclusive_sum((d * 18u + c));
                    break;
                }
                case 2: {
                    c = c * 5u + simd_max((a + 31u));
                    b = b * 57u + (a + 11u);
                    break;
                }
                default: {
                    c = c * 5u + uint(simd_all(((c + 8u) & 6u) != 0));
                    break;
                }
            }
        }
    }
    for (uint k4 = 0; k4 < 3; k4++) {
        for (uint k5 = 0; k5 < 3; k5++) {
            if (lane < 26u) {
                break;
            }
            if (((a ^ a >> 17u) >> 1u & 1u) != 0) {
                b = b * 5u + simd_prefix_inclusive_sum((b ^ c >> 8u));
                c = c * 67u + (lane * 25u + a);
            } else {
                c = c * 5u + (ballot(simd_active_threads_mask()) ^ c);
                d = d * 5u + simd_or((lane * 14u + c));
                c = c * 5u + simd_xor((a * 10u + d));
            }
            if (((d & c) & 31u) < 8u) {
                break;
            }
            a = a * 5u + simd_sum((b * 16u + c));
        }
        c = c * 5u + quad_prefix_exclusive_sum((a + 10u));
    }
    parts_17_f0(a, b, c, d, lane);
    switch ((lane * 20u + c) & 3u) {
        case 0: {
            a = a * 5u + simd_xor((c * 16u + d));
            if (((lane * 25u + d) & 31u) < 9u) {
                c = c * 5u + quad_xor(b);
                d = d * 5u + simd_product((c & c) | 1u);
            } else {
                a = a * 5u + simd_prefix_inclusive_sum((c + 9u));
                d = d * 5u + simd_prefix_exclusive_sum((b * 30u + a));
            }
            break;
        }
        case 1: {
            b = b * 5u + simd_broadcast_first((lane * 22u + b));
            switch ((b + 21u) & 3u) {
                case 0: {
                    d = d * 5u + uint(simd_sum(ushort((a * 7u + d))));
                    break;
                }
                case 1: {
                    d = d * 5u + simd_or((b * 8u + b));
                    break;
                }
                case 2: {
                    b = b * 5u + simd_shuffle((a * 20u + a), ushort(lane ^ 3u));
                    break;
                }
                default: {
                    d = d * 85u + (d ^ c >> 7u);
                    break;
                }
            }
            break;
        }
        default: {
            for (uint k6 = 0; k6 < 3 && (lane < 15u); k6++) {
                a = a * 21u + (lane * 9u + c);
                if ((lane + 6u) % 5u == 0) {
                    d = d * 49u + b;
                    break;
                }
                if (lane < 12u) {
                    b = b * 71u + (b * 7u + b);
                    break;
                }
            }
            a = a * 5u + uint(simd_min(int(d)));
            break;
        }
    }
    parts_17_f1(a, b, c, d, lane);
    switch ((a + 15u) & 1u) {
        case 0: {
            d = d * 5u + simd_product(b | 1u);
            break;
        }
        default: {
            if ((a >> 2u & 1u) != 0) {
                c = c * 5u + simd_or((d * 23u + b));
            } else {
                a = a * 19u + (a * 18u + d);
                b = b * 5u + uint(simd_all(((c ^ c >> 2u) & 6u) != 0));
            }
            break;
        }
    }
    a = a * 5u + simd_and((lane * 5u + d) | 0xffff0000u);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

[[gnu::noinline]] static void parts_18_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + simd_shuffle_rotate_down((lane * 20u + a), 1);
    a = a * 19u + (b * 2u + d);
}

[[gnu::noinline]] static void parts_18_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if (((d ^ d >> 26u) >> 3u & 1u) != 0) {
        switch ((b & b) & 3u) {
            case 0: {
                d = d * 21u + (c + 15u);
                d = d * 5u + simd_broadcast((b + 11u), 1);
                break;
            }
            case 1: {
                b = b * 5u + ((c + 26u) + uint(simd_is_first()));
                break;
            }
            default: {
                b = b * 5u + uint(simd_all(((b * 27u + d) & 6u) != 0));
                break;
            }
        }
        a = a * 5u + simd_broadcast_first((c ^ b >> 31u));
        c = c * 5u + simd_shuffle_rotate_up((b + 27u), 9);
    } else {
        c = c * 5u + simd_shuffle((c + 11u), ushort(lane ^ 1u));
        switch ((lane * 10u + d) & 3u) {
            case 0: {
                a = a * 5u + quad_broadcast((a & a), 0);
                break;
            }
            case 1: {
                d = d * 5u + uint(simd_any(((a ^ b >> 31u) & 31u) == 7u));
                break;
            }
            default: {
                c = c * 5u + quad_sum((lane * 30u + d));
                a = a * 5u + simd_broadcast_first((d & a));
                break;
            }
        }
        d = d * 5u + uint(simd_any(((lane * 26u + d) & 31u) == 7u));
    }
    c = c * 5u + simd_shuffle((c + 13u), ushort(lane ^ 5u));
}

kernel void parts_18(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 1u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    b = b * 5u + quad_broadcast((b & b), 3);
    parts_18_f0(a, b, c, d, lane);
    parts_18_f1(a, b, c, d, lane);
    d = d * 5u + quad_xor((a ^ d >> 26u));
    if (((b ^ a >> 25u) >> 0u & 1u) != 0) {
        for (uint k0 = 0; k0 < 2; k0++) {
            a = a * 5u + ((b ^ c >> 26u) + uint(simd_is_first()));
            for (uint k1 = 0; k1 < 3 && (((c * 10u + a) & 31u) < 18u); k1++) {
                a = a * 17u + (d ^ c >> 30u);
                c = c * 5u + simd_sum((d & d));
            }
            if (lane < 13u) {
                d = d * 11u + (a ^ c >> 16u);
                break;
            }
        }
    } else {
        switch ((d ^ b >> 25u) & 1u) {
            case 0: {
                b = b * 5u + simd_prefix_inclusive_sum((a * 26u + b));
                break;
            }
            default: {
                b = b * 33u + b;
                b = b * 75u + (d ^ b >> 16u);
                break;
            }
        }
        c = c * 5u + simd_max((c ^ d >> 2u));
        for (uint k2 = 0; k2 < 3 && ((d & 31u) < 30u); k2++) {
            d = d * 5u + uint(simd_any(((a ^ a >> 28u) & 31u) == 7u));
            a = a * 5u + (ballot(simd_active_threads_mask()) ^ (lane * 29u + d));
            if ((lane + 15u) % 3u == 0) {
                c = c * 37u + d;
                continue;
            }
            c = c * 5u + simd_prefix_exclusive_product((d ^ c >> 7u) | 1u);
        }
    }
    b = b * 5u + uint(simd_max(half((d + 25u) & 1023u)));
    switch ((a ^ c >> 13u) & 1u) {
        case 0: {
            c = c * 45u + (b * 26u + c);
            break;
        }
        default: {
            d = d * 79u + (lane * 15u + c);
            if ((a & 31u) < 25u) {
                c = c * 51u + (d * 11u + b);
                d = d * 5u + uint(simd_sum(float((a + 26u) & 1023u)));
            } else {
                d = d * 5u + simd_product((c * 7u + a) | 1u);
                c = c * 17u + (lane * 6u + c);
            }
            break;
        }
    }
    if ((a & 31u) < 4u) {
        if (lane < 25u) {
            if (lane < 31u) {
                c = c * 65u + (a + 21u);
                c = c * 5u + simd_product(a | 1u);
                a = a * 5u + simd_and((lane * 21u + c) | 0xffff0000u);
            }
        }
        if (((c & c) >> 2u & 1u) != 0) {
            a = a * 5u + simd_sum(a);
        } else {
            d = d * 5u + simd_broadcast((b * 15u + b), 0);
            c = c * 5u + simd_shuffle_rotate_down((c ^ b >> 28u), 7);
        }
        if (lane < 6u) {
            a = a * 5u + simd_prefix_exclusive_product((d * 11u + a) | 1u);
        }
    } else {
        c = c * 5u + simd_prefix_exclusive_product((d + 29u) | 1u);
        b = b * 5u + simd_prefix_exclusive_sum((lane * 30u + c));
    }
    d = d * 5u + quad_broadcast_first((c ^ b >> 23u));
    b = b * 5u + quad_xor((lane * 28u + b));
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_19_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    a = a * 87u + (a * 4u + d);
    if (lane < 10u) {
        if (((d & d) & 31u) < 14u) {
            c = c * 25u + (b * 2u + a);
        }
    } else {
        for (uint k0 = 0; k0 < 2; k0++) {
            d = d * 5u + simd_product((c & b) | 1u);
            d = d * 69u + b;
            if ((lane + 14u) % 2u == 0) {
                break;
            }
        }
        switch (d & 3u) {
            case 0: {
                d = d * 5u + (ballot(simd_active_threads_mask()) ^ (d & c));
                break;
            }
            case 1: {
                a = a * 5u + uint(simd_all(((a ^ b >> 30u) & 6u) != 0));
                c = c * 5u + ballot(simd_ballot(((c + 22u) & 4u) != 0));
                break;
            }
            default: {
                d = d * 5u + simd_prefix_inclusive_sum((b ^ a >> 4u));
                break;
            }
        }
        c = c * 5u + simd_shuffle((b ^ b >> 26u), ushort(lane ^ 1u));
    }
    a = a * 5u + ((a + 17u) + uint(simd_is_first()));
}

static void parts_19_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    d = d * 5u + simd_broadcast_first((b ^ d >> 22u));
    switch ((b ^ a >> 6u) & 3u) {
        case 0: {
            b = b * 5u + simd_product((c * 17u + a) | 1u);
            break;
        }
        case 1: {
            b = b * 5u + simd_prefix_inclusive_sum((c ^ a >> 23u));
            break;
        }
        default: {
            c = c * 5u + uint(simd_any(((lane * 15u + d) & 31u) == 7u));
            a = a * 85u + (c + 30u);
            break;
        }
    }
    c = c * 65u + b;
}

kernel void parts_19(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    c = c * 5u + simd_xor((a + 8u));
    if (((d & a) & 31u) < 7u) {
        for (uint k1 = 0; k1 < 2 && (((lane * 26u + a) & 31u) < 17u); k1++) {
            d = d * 5u + simd_product((d ^ a >> 19u) | 1u);
            if ((lane + 11u) % 3u == 0) {
                c = c * 71u + (c ^ a >> 15u);
                break;
            }
        }
        d = d * 5u + simd_shuffle((lane * 25u + c), ushort(lane ^ 5u));
    } else {
        a = a * 5u + simd_prefix_inclusive_sum(c);
        a = a * 5u + simd_broadcast((lane * 18u + c), 31);
        c = c * 5u + quad_broadcast_first((a + 12u));
    }
    parts_19_f0(a, b, c, d, lane);
    if (lane < 22u) {
        b = b * 5u + simd_product((b + 8u) | 1u);
        for (uint k2 = 0; k2 < 3; k2++) {
            if (lane < 25u) {
                a = a * 5u + ballot(simd_ballot(((c + 3u) & 4u) != 0));
            } else {
                c = c * 5u + uint(simd_all(((lane * 17u + b) & 6u) != 0));
                d = d * 5u + simd_broadcast((lane * 18u + d), 13);
            }
            a = a * 5u + simd_min((a ^ b >> 27u));
        }
    }
    d = d * 5u + quad_broadcast((lane * 12u + d), 0);
    a = a * 5u + simd_min((d + 19u));
    b = b * 5u + quad_prefix_exclusive_sum((c & b));
    parts_19_f1(a, b, c, d, lane);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

kernel void parts_20(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    d = d * 19u + (b ^ b >> 27u);
    a = a * 5u + simd_shuffle((a + 8u), ushort(lane ^ 2u));
    for (uint k0 = 0; k0 < 2; k0++) {
        if (((d + 20u) & 31u) < 30u) {
            d = d * 61u + (lane * 25u + c);
            break;
        }
        if (((a ^ d >> 2u) & 31u) < 28u) {
            a = a * 77u + (d + 22u);
            continue;
        }
    }
    b = b * 7u + (c ^ c >> 28u);
    d = d * 5u + simd_min(c);
    c = c * 5u + simd_min((d * 29u + c));
    a = a * 43u + (lane * 4u + b);
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_21_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    switch ((d & d) & 3u) {
        case 0: {
            c = c * 5u + quad_xor((a ^ a >> 26u));
            a = a * 5u + simd_prefix_exclusive_sum((d * 16u + d));
            break;
        }
        case 1: {
            d = d * 5u + uint(simd_any(((b * 4u + a) & 31u) == 7u));
            break;
        }
        default: {
            c = c * 5u + uint(simd_all(((a * 18u + c) & 6u) != 0));
            c = c * 5u + quad_xor((a + 2u));
            break;
        }
    }
    a = a * 5u + simd_broadcast((lane * 22u + d), 1);
    a = a * 5u + simd_shuffle((a & a), ushort(lane ^ 3u));
}

kernel void parts_21(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    if (((lane * 31u + d) >> 2u & 1u) != 0) {
        b = b * 59u + c;
    } else {
        d = d * 5u + uint(simd_any(((d + 1u) & 31u) == 7u));
    }
    switch (c & 1u) {
        case 0: {
            b = b * 5u + (ballot(simd_active_threads_mask()) ^ (lane * 20u + c));
            b = b * 71u + c;
            break;
        }
        default: {
            if (((a ^ a >> 27u) >> 4u & 1u) != 0) {
                a = a * 5u + quad_prefix_exclusive_sum((d * 25u + d));
                d = d * 41u + (a ^ a >> 6u);
                b = b * 5u + quad_sum(b);
            } else {
                a = a * 43u + (c ^ b >> 3u);
            }
            break;
        }
    }
    a = a * 5u + simd_or((a * 18u + a));
    c = c * 5u + ((c + 5u) + uint(simd_is_first()));
    parts_21_f0(a, b, c, d, lane);
    b = b * 5u + uint(simd_sum(float(a & 1023u)));
    b = b * 5u + (a & c);
    if (((d * 28u + d) & 31u) < 20u) {
        b = b * 5u + simd_prefix_inclusive_sum((a & b));
        b = b * 5u + (ballot(simd_active_threads_mask()) ^ (lane * 31u + b));
    } else {
        a = a * 5u + simd_prefix_exclusive_product((c + 15u) | 1u);
        b = b * 45u + (a ^ c >> 4u);
        if ((b & 31u) < 11u) {
            a = a * 5u + simd_product((lane * 27u + c) | 1u);
        }
    }
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

kernel void parts_22(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    c = c * 5u + simd_prefix_exclusive_sum((a & d));
    if (((a ^ c >> 17u) & 31u) < 2u) {
        c = c * 5u + simd_product((lane * 10u + a) | 1u);
    }
    if (((a & c) >> 1u & 1u) != 0) {
        if (lane < 26u) {
            if (((lane * 7u + a) >> 4u & 1u) != 0) {
                d = d * 5u + uint(simd_any(((d * 28u + a) & 31u) == 7u));
                b = b * 5u + quad_broadcast_first(c);
            } else {
                b = b * 5u + simd_prefix_inclusive_sum((b & b));
            }
            c = c * 41u + (c ^ d >> 4u);
            b = b * 5u + ((lane * 30u + c) + uint(simd_is_first()));
        } else {
            a = a * 5u + uint(simd_sum(ushort((d + 18u))));
            b = b * 5u + simd_prefix_inclusive_sum(c);
            b = b * 37u + d;
        }
    } else {
        d = d * 5u + simd_shuffle(d, ushort(lane ^ 16u));
        for (uint k0 = 0; k0 < 2 && (((b + 27u) >> 0u & 1u) != 0); k0++) {
            if (((b + 25u) & 31u) < 9u) {
                d = d * 5u + uint(simd_any(((b * 3u + a) & 31u) == 7u));
            } else {
                c = c * 5u + uint(simd_min(int((lane * 19u + b))));
                a = a * 5u + simd_sum((a ^ c >> 10u));
                d = d * 5u + quad_sum((b * 22u + d));
            }
            if (((d ^ b >> 12u) >> 2u & 1u) != 0) {
                b = b * 43u + (d & c);
                continue;
            }
        }
    }
    b = b * 5u + quad_broadcast((d + 13u), 0);
    a = a * 5u + quad_broadcast(c, 3);
    d = d * 5u + simd_xor((b & c));
    b = b * 5u + simd_broadcast((a ^ c >> 24u), 1);
    b = b * 89u + c;
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}

static void parts_23_f0(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    b = b * 5u + quad_max((b * 13u + a));
    switch ((a ^ a >> 5u) & 3u) {
        case 0: {
            a = a * 5u + simd_sum((a + 8u));
            c = c * 5u + simd_max((a ^ a >> 18u));
            break;
        }
        case 1: {
            b = b * 87u + (c * 9u + b);
            break;
        }
        default: {
            b = b * 5u + uint(simd_max(half((b * 6u + c) & 1023u)));
            b = b * 5u + simd_or((d + 5u));
            break;
        }
    }
    if (lane < 30u) {
        a = a * 5u + quad_broadcast((lane * 24u + b), 0);
        if ((a >> 4u & 1u) != 0) {
            b = b * 5u + simd_min((d + 20u));
            a = a * 35u + (a + 5u);
        } else {
            c = c * 5u + ((b * 12u + a) + uint(simd_is_first()));
            b = b * 5u + ((b & c) + uint(simd_is_first()));
            b = b * 5u + uint(simd_all(((d ^ b >> 4u) & 6u) != 0));
        }
        if (lane < 10u) {
            c = c * 23u + (b + 7u);
        } else {
            c = c * 5u + quad_broadcast_first(d);
            c = c * 5u + uint(simd_all(((b ^ a >> 28u) & 6u) != 0));
        }
    }
}

static void parts_23_f1(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    d = d * 5u + quad_broadcast((a & c), 1);
    b = b * 5u + uint(simd_sum(ushort((a ^ c >> 9u))));
    a = a * 5u + quad_broadcast((b + 21u), 1);
}

[[gnu::noinline]] static void parts_23_f2(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    if ((c >> 2u & 1u) != 0) {
        c = c * 5u + simd_prefix_exclusive_sum(d);
        if (((b + 14u) & 31u) < 14u) {
            b = b * 43u + (b * 18u + c);
            d = d * 5u + quad_xor((a * 24u + b));
            c = c * 5u + simd_sum((c + 27u));
        }
    }
    if (((d & a) >> 4u & 1u) != 0) {
        for (uint k0 = 0; k0 < 2 && (((c ^ d >> 12u) & 31u) < 25u); k0++) {
            a = a * 5u + quad_xor(a);
            if ((c & 31u) < 4u) {
                continue;
            }
            b = b * 25u + c;
            c = c * 9u + (b + 5u);
        }
        b = b * 5u + quad_max(c);
        a = a * 5u + simd_prefix_inclusive_sum((a + 16u));
    }
    for (uint k1 = 0; k1 < 2 && (((lane * 4u + a) & 31u) < 10u); k1++) {
        if (((c & c) >> 4u & 1u) != 0) {
            break;
        }
        b = b * 5u + uint(simd_max(half((b ^ d >> 22u) & 1023u)));
        c = c * 5u + uint(simd_any(((c * 25u + d) & 31u) == 7u));
    }
}

static void parts_23_f3(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint lane) {
    a = a * 5u + simd_broadcast((b + 15u), 13);
    if (((lane * 1u + d) >> 0u & 1u) != 0) {
        a = a * 5u + simd_max((b + 28u));
        b = b * 5u + uint(simd_sum(ushort((b ^ b >> 29u))));
        a = a * 5u + quad_max((d + 30u));
    } else {
        switch ((d ^ b >> 24u) & 1u) {
            case 0: {
                b = b * 5u + simd_prefix_inclusive_sum((a & d));
                c = c * 5u + ballot(simd_ballot(((lane * 31u + c) & 4u) != 0));
                break;
            }
            default: {
                d = d * 5u + simd_prefix_exclusive_product((a * 10u + d) | 1u);
                break;
            }
        }
        if (lane < 28u) {
            c = c * 5u + simd_product((lane * 22u + a) | 1u);
        }
        a = a * 5u + simd_xor((c * 4u + a));
    }
}

kernel void parts_23(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    uint number = group * 2u + simd, key = number * 32u + lane;
    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;
    parts_23_f0(a, b, c, d, lane);
    if ((d & 31u) < 5u) {
        if (((b & b) >> 1u & 1u) != 0) {
            for (uint k2 = 0; k2 < 2; k2++) {
                a = a * 37u + b;
                if (lane < 11u) {
                    break;
                }
                a = a * 5u + ((c + 10u) + uint(simd_is_first()));
                b = b * 5u + simd_prefix_exclusive_product((b ^ a >> 31u) | 1u);
            }
        }
    }
    c = c * 69u + (b ^ c >> 29u);
    a = a * 15u + (a ^ d >> 30u);
    parts_23_f1(a, b, c, d, lane);
    b = b * 5u + simd_broadcast((lane * 12u + b), 1);
    switch ((lane * 11u + d) & 3u) {
        case 0: {
            d = d * 5u + quad_max((d * 24u + c));
            break;
        }
        case 1: {
            d = d * 5u + quad_broadcast_first((c * 23u + c));
            break;
        }
        case 2: {
            a = a * 5u + uint(simd_sum(ushort((lane * 16u + d))));
            b = b * 5u + simd_prefix_exclusive_product((c + 28u) | 1u);
            break;
        }
        default: {
            if (((a & b) & 31u) < 25u) {
                c = c * 5u + (ballot(simd_active_threads_mask()) ^ (c + 23u));
                a = a * 5u + simd_broadcast_first((d & c));
                a = a * 5u + uint(simd_sum(ushort((b * 1u + a))));
            } else {
                c = c * 57u + (a + 14u);
            }
            d = d * 5u + uint(simd_min(int((b * 2u + b))));
            break;
        }
    }
    parts_23_f2(a, b, c, d, lane);
    parts_23_f3(a, b, c, d, lane);
    c = c * 5u + ballot(simd_ballot(((b & d) & 4u) != 0));
    if (((d ^ b >> 12u) >> 1u & 1u) != 0) {
        switch ((lane * 25u + a) & 3u) {
            case 0: {
                d = d * 25u + (a * 18u + c);
                a = a * 5u + uint(simd_sum(ushort((a ^ c >> 28u))));
                break;
            }
            case 1: {
                c = c * 5u + uint(simd_sum(ushort((lane * 15u + a))));
                break;
            }
            default: {
                c = c * 63u + (lane * 18u + d);
                d = d * 83u + (a * 20u + c);
                break;
            }
        }
        switch ((a + 5u) & 1u) {
            case 0: {
                a = a * 5u + ((a + 29u) + uint(simd_is_first()));
                d = d * 53u + (a * 21u + a);
                break;
            }
            default: {
                a = a * 5u + quad_xor((a + 31u));
                b = b * 5u + simd_sum((a + 27u));
                break;
            }
        }
    } else {
        d = d * 5u + simd_xor((lane * 17u + d));
        c = c * 5u + simd_sum((c + 30u));
        if (((a + 12u) >> 3u & 1u) != 0) {
            c = c * 5u + quad_sum((a + 9u));
        }
    }
    out[key * 4u + 0u] = a;
    out[key * 4u + 1u] = b;
    out[key * 4u + 2u] = c;
    out[key * 4u + 3u] = d;
}
