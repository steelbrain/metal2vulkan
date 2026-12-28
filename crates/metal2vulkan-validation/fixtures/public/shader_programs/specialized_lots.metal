// metal-std: metal4.0
//
// Owned fixture: kernels over function constants, drawn by lot by
// scripts/drawn-programs/specialized_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant half3 c0_3 [[function_constant(3)]];
constant long2 c0_1 [[function_constant(1)]];
constant ushort c0_0_given [[function_constant(0)]];
constant ushort c0_0 = is_function_constant_defined(c0_0_given) ? c0_0_given : ushort(30076u);
constant bool c0_4 [[function_constant(4)]];
constant uint c0_2 [[function_constant(2)]];
constant char d0_0 = char(((2206632489u & 1u) != 0 ? (2147483648u / (uint(c0_2) | 1u)) : uint(int(c0_3.x))));
constant bool d0_1 = ((((uint(ulong(c0_1.y) ^ ulong(c0_1.y) >> 32) & 1u) != 0 ? uint(c0_2) : uint(d0_0)) >> ((uint(c0_2) | uint(c0_4)) & 31u)) & 31u) < 13u;
constant uint special_0_table[8] = {1422224538u, 2576358404u, 3455599620u, 2728898079u, 3998399926u, 302595366u, 3728367029u, 1945614990u};
kernel void special_0(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0), function_constant(c0_4)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 49425u, told[4] = {};
    s = (s ^ 44u) * (uint(c0_0) | 1u);
    told[0] ^= s;
    s = (s ^ 84u) * (uint(int(c0_3[0])) | 1u);
    told[1] ^= s;
    s = s * 91u + uint(d0_0);
    told[2] ^= s;
    s = s * 51u + special_0_table[(uint(c0_4) + s) & 7u];
    told[3] ^= s;
    switch (c0_0) {
    case int(7u):
        for (uint k = 0; k < (uint(d0_1) & 7u); k++) {
            s = s * 5u + k;
        }
        break;
    case int(30076u):
        for (uint k = 0; k < (uint(ulong(c0_1.x) ^ ulong(c0_1.x) >> 32) & 7u); k++) {
            s = s * 59u + k;
        }
        break;
    case int(44125u):
        s = (s ^ 80u) * (uint(c0_2) | 1u);
    default:
        s = s * 89u + uint(d0_0);
        break;
    }
    told[0] ^= s;
    switch (c0_2) {
    case 5u:
        s = s * 75u + uint(c0_0);
        break;
    case 3511140301u:
        for (uint k = 0; k < (uint(ulong(c0_1.x) ^ ulong(c0_1.x) >> 32) & 7u); k++) {
            s = s * 77u + k;
        }
        break;
    default:
        s = (s >> (uint(ulong(c0_1.x) ^ ulong(c0_1.x) >> 32) & 31u)) + s * 15u;
        break;
    }
    told[1] ^= s;
    if (c0_4) {
        s = s * 77u + image.read(uint2(s & 15u, s >> 4 & 3u)).x;
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint c1_4 [[function_constant(20)]];
constant long c1_2_given [[function_constant(18)]];
constant long c1_2 = is_function_constant_defined(c1_2_given) ? c1_2_given : long(9654962790102141914ul);
constant bool c1_6 [[function_constant(22)]];
constant bool c1_3 [[function_constant(19)]];
constant short3 c1_0 [[function_constant(16)]];
constant long2 c1_5_given [[function_constant(21)]];
constant long2 c1_5 = is_function_constant_defined(c1_5_given) ? c1_5_given : long2(long(805098368395514601ul), long(1341830617230571916ul));
constant ulong c1_1 [[function_constant(17)]];
constant float d1_0 = float(int(((2147483648u | uint(c1_3)) & (3u | 2147483648u)) & 511u) - 256);
constant ulong d1_1 = ulong((uint(int(d1_0)) | (uint(c1_3) * uint(c1_4))));
constant half d1_2 = half(int(uint(ulong(c1_2) ^ ulong(c1_2) >> 32) & 511u) - 256);
constant bool d1_3 = (255u & 31u) < 29u;
constant uint special_1_table[8] = {322680002u, 2728945332u, 3402407624u, 2118540057u, 662196348u, 3414428118u, 744069209u, 3333792198u};
kernel void special_1(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 64549u, told[4] = {};
    switch (c1_4) {
    case 2u:
        for (uint k = 0; k < (uint(int(d1_2)) & 7u); k++) {
            s = s * 41u + k;
        }
        break;
    case 97463087u:
        for (uint k = 0; k < (uint(ulong(d1_1) ^ ulong(d1_1) >> 32) & 7u); k++) {
            s = s * 93u + k;
        }
        break;
    case 576036284u:
        for (uint k = 0; k < (uint(c1_3) & 7u); k++) {
            s = s * 89u + k;
        }
        break;
    default:
        for (uint k = 0; k < (uint(ulong(d1_1) ^ ulong(d1_1) >> 32) & 7u); k++) {
            s = s * 53u + k;
        }
        break;
    }
    told[0] ^= s;
    s = s * 55u + ((uint(c1_0[1]) & 1u) != 0 ? s >> 7u : 73u);
    told[1] ^= s;
    s = s * 31u + uint(c1_4);
    told[2] ^= s;
    switch (c1_4) {
    case 4u:
        s = (s ^ 64u) * (uint(c1_4) | 1u);
        break;
    case 97463087u:
        s = s * 83u + ((uint(d1_3) & 1u) != 0 ? s >> 7u : 93u);
        break;
    case 576036284u:
        s = (s >> (uint(c1_3) & 31u)) + s * 65u;
        break;
    case 1564868557u:
        s = s * 55u + ((uint(int(d1_0)) & 1u) != 0 ? s >> 7u : 43u);
    default:
        for (uint k = 0; k < (uint(d1_3) & 7u); k++) {
            s = s * 11u + k;
        }
        break;
    }
    told[3] ^= s;
    {
        uint held[4] = {s, s * 3u, s >> 5u, i};
        held[(s >> 9u) & 3u] ^= 41u;
        s = s * 41u + held[uint(d1_3) & 3u];
    }
    told[0] ^= s;
    s = s * 91u + ((uint(c1_0.z) & 1u) != 0 ? s >> 7u : 94u);
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint3 c2_1 [[function_constant(33)]];
constant short c2_3_given [[function_constant(35)]];
constant short c2_3 = is_function_constant_defined(c2_3_given) ? c2_3_given : short(17251u);
constant ushort4 c2_0 [[function_constant(32)]];
constant bool c2_6 [[function_constant(38)]];
constant uint c2_4 [[function_constant(36)]];
constant ushort c2_2 [[function_constant(34)]];
constant float3 c2_5_given [[function_constant(37)]];
constant float3 c2_5 = is_function_constant_defined(c2_5_given) ? c2_5_given : float3(-237139.0f, 239291.0f, -94640.0f);
constant int d2_0 = int(((uint(c2_4) ^ 31u) * (uint(c2_2) & uint(c2_6))));
constant ulong d2_1 = ulong(uint(int(c2_5.y)));
constant ushort d2_2 = ushort(((0u & 1u) != 0 ? (uint(c2_1.y) >> (3u & 31u)) : (uint(c2_0.w) & uint(d2_0))));
constant ushort2 d2_3 = ushort2(ushort(uint(c2_0.x)), ushort(((3u << (uint(c2_3) & 31u)) < (uint(c2_0.z) | uint(ulong(d2_1) ^ ulong(d2_1) >> 32)) ? (3u << (uint(c2_3) & 31u)) : (uint(c2_0.z) | uint(ulong(d2_1) ^ ulong(d2_1) >> 32)))));
constant bool d2_4 = (((3392026129u < uint(c2_6) ? 3392026129u : uint(c2_6)) - (uint(c2_1.z) ^ uint(c2_6))) & 31u) < 22u;
constant uint special_2_table[8] = {3145305755u, 2487415650u, 4060787461u, 698085933u, 3343474169u, 1892712122u, 1721233950u, 2926585069u};
static uint special_2_f0(uint s, uint i) {
    if ((uint(d2_4) & 1u) != 0) {
        s = s * 51u + uint(c2_6);
    } else {
        for (uint k = 0; k < (uint(c2_3) & 7u); k++) {
            s = s * 31u + k;
        }
    }
    return s;
}
kernel void special_2(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0), function_constant(d2_4)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 4473u, told[4] = {};
    for (uint k = 0; k < (uint(int(c2_5.y)) & 7u); k++) {
        s = s * 25u + k;
    }
    told[0] ^= s;
    s = s * 31u + uint(d2_2);
    told[1] ^= s;
    s = s * 31u + uint(c2_6);
    told[2] ^= s;
    s = special_2_f0(s, i);
    told[3] ^= s;
    if (d2_4) {
        s = s * 29u + image.read(uint2(s & 15u, s >> 4 & 3u)).x;
    }
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant int3 c3_7_given [[function_constant(55)]];
constant int3 c3_7 = is_function_constant_defined(c3_7_given) ? c3_7_given : int3(int(3363051129u), int(1310117920u), int(3552152007u));
constant char c3_5_given [[function_constant(53)]];
constant char c3_5 = is_function_constant_defined(c3_5_given) ? c3_5_given : char(117u);
constant uint c3_2 [[function_constant(50)]];
constant uint3 c3_1_given [[function_constant(49)]];
constant uint3 c3_1 = is_function_constant_defined(c3_1_given) ? c3_1_given : uint3(uint(2696065043u), uint(3061785974u), uint(3427506905u));
constant float c3_0 [[function_constant(48)]];
constant int2 c3_3 [[function_constant(51)]];
constant uint c3_4 [[function_constant(52)]];
constant int c3_6 [[function_constant(54)]];
constant bool c3_8 [[function_constant(56)]];
constant half2 d3_0 = half2(half(int(((255u & 31u) | (uint(c3_8) | uint(c3_2))) & 511u) - 256), half(int(((uint(c3_6) < uint(c3_4) ? uint(c3_6) : uint(c3_4)) | (255u < uint(int(c3_0)) ? 255u : uint(int(c3_0)))) & 511u) - 256));
constant bool d3_1 = (((uint(int(c3_0)) & uint(c3_3[0])) & ((uint(c3_5) & 1u) != 0 ? uint(c3_5) : uint(int(d3_0.x)))) & 31u) < 4u;
constant uint special_3_table[8] = {3653415119u, 3701549135u, 3640542008u, 1218707318u, 3828024871u, 2568725454u, 3834518349u, 1827268402u};
kernel void special_3(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    constant uint *more [[buffer(2), function_constant(c3_8)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 44279u, told[4] = {};
    s = s * 27u + uint(int(d3_0[(uint(c3_1.y) ^ i) & 1u]));
    told[0] ^= s;
    s = s * 31u + uint(c3_8);
    told[1] ^= s;
    switch (c3_6) {
    case int(0u):
        for (uint k = 0; k < (uint(c3_6) & 7u); k++) {
            s = s * 41u + k;
        }
        break;
    case int(8u):
        s = (s ^ 38u) * (uint(d3_1) | 1u);
    case int(475708805u):
        s = (s ^ 73u) * (uint(c3_8) | 1u);
        break;
    default:
        s = (s ^ 74u) * (uint(c3_8) | 1u);
        break;
    }
    told[2] ^= s;
    for (uint k = 0; k < (uint(c3_6) & 7u); k++) {
        s = s * 67u + k;
    }
    told[3] ^= s;
    if (c3_8) {
        s = s * 73u + more[s & 7u];
    }
    told[0] ^= s;
    s = s * 97u + uint(d3_1);
    told[1] ^= s;
    if (c3_8) {
        s = s * 49u + more[s & 7u];
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint c4_0 [[function_constant(64)]];
constant uint2 c4_3_given [[function_constant(67)]];
constant uint2 c4_3 = is_function_constant_defined(c4_3_given) ? c4_3_given : uint2(uint(732363928u), uint(2652262313u));
constant uint c4_4 [[function_constant(68)]];
constant uchar3 c4_2 [[function_constant(66)]];
constant bool c4_6 [[function_constant(70)]];
constant short c4_1 [[function_constant(65)]];
constant short4 c4_5 [[function_constant(69)]];
constant ulong4 d4_0 = ulong4(ulong(((2147483648u & uint(c4_6)) >> ((uint(c4_3[1]) ^ 3u) & 31u))), ulong(((uint(c4_6) << (uint(c4_4) & 31u)) * (uint(c4_3.y) < uint(c4_4) ? uint(c4_3.y) : uint(c4_4)))), ulong(((uint(c4_3.x) << (uint(c4_3.x) & 31u)) * (2147483648u < uint(c4_0) ? 2147483648u : uint(c4_0)))), ulong(((31u < uint(c4_5.x) ? 31u : uint(c4_5.x)) - (uint(c4_4) + uint(c4_1)))));
constant bool d4_1 = (((uint(c4_0) ^ 3u) / ((1u - uint(c4_1)) | 1u)) & 31u) < 12u;
constant float d4_2 = float(int(((0u < uint(d4_1) ? 0u : uint(d4_1)) < (uint(c4_6) + uint(d4_1)) ? (0u < uint(d4_1) ? 0u : uint(d4_1)) : (uint(c4_6) + uint(d4_1))) & 511u) - 256);
constant short d4_3 = short(((uint(c4_6) * uint(c4_6)) & (2147483648u < uint(c4_1) ? 2147483648u : uint(c4_1))));
constant bool d4_4 = ((uint(c4_4) << ((uint(c4_1) >> (uint(c4_4) & 31u)) & 31u)) & 31u) < 14u;
constant uint special_4_table[8] = {2581297955u, 1158592426u, 4090248713u, 2761386201u, 3791648979u, 1973661208u, 3346716872u, 1813675484u};
static uint special_4_f0(uint s, uint i) {
    switch (c4_4) {
    case 0u:
        for (uint k = 0; k < (uint(c4_5[3]) & 7u); k++) {
            s = s * 85u + k;
        }
        break;
    case 4240649176u:
        s = s * 87u + uint(c4_4);
    default:
        s = (s ^ 32u) * (uint(c4_4) | 1u);
        break;
    }
    s = s * 31u + uint(d4_0[0] ^ d4_0[0] >> 32);
    s = s * 31u + uint(d4_0[1] ^ d4_0[1] >> 32);
    s = s * 31u + uint(d4_0[2] ^ d4_0[2] >> 32);
    s = s * 31u + uint(d4_0[3] ^ d4_0[3] >> 32);
    return s;
}
kernel void special_4(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 61181u, told[4] = {};
    switch (d4_3) {
    case int(0u):
        for (uint k = 0; k < (uint(d4_4) & 7u); k++) {
            s = s * 17u + k;
        }
        break;
    case int(7u):
        s = (s ^ 72u) * (uint(c4_4) | 1u);
        break;
    default:
        s = (s ^ 13u) * (uint(ulong(d4_0.y) ^ ulong(d4_0.y) >> 32) | 1u);
        break;
    }
    told[0] ^= s;
    s = s * 93u + special_4_table[(uint(c4_1) + s) & 7u];
    told[1] ^= s;
    switch (c4_1) {
    case int(4294937109u):
        s = s * 33u + ((uint(c4_1) & 1u) != 0 ? s >> 7u : 81u);
        break;
    case int(0u):
        for (uint k = 0; k < (uint(int(d4_2)) & 7u); k++) {
            s = s * 45u + k;
        }
    case int(6u):
        s = s * 65u + ((uint(c4_3.x) & 1u) != 0 ? s >> 7u : 43u);
        break;
    default:
        for (uint k = 0; k < (uint(ulong(d4_0.y) ^ ulong(d4_0.y) >> 32) & 7u); k++) {
            s = s * 53u + k;
        }
        break;
    }
    told[2] ^= s;
    s = (s >> (uint(c4_3.x) & 31u)) + s * 87u;
    told[3] ^= s;
    s = special_4_f0(s, i);
    told[0] ^= s;
    if ((uint(d4_4) & 1u) != 0) {
        s = s * 33u + ((uint(c4_4) & 1u) != 0 ? s >> 7u : 9u);
    } else {
        s = s * 23u + uint(c4_0);
    }
    told[1] ^= s;
    s = s * 31u + uint(d4_1);
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint4 c5_3 [[function_constant(83)]];
constant uint c5_2 [[function_constant(82)]];
constant uint c5_0_given [[function_constant(80)]];
constant uint c5_0 = is_function_constant_defined(c5_0_given) ? c5_0_given : uint(4001468648u);
constant bool c5_4_given [[function_constant(84)]];
constant bool c5_4 = is_function_constant_defined(c5_4_given) ? c5_4_given : false;
constant uint c5_1 [[function_constant(81)]];
constant long4 d5_0 = long4(long(((1u >> (uint(c5_3.x) & 31u)) & (2147483648u * uint(c5_3.y)))), long(((uint(c5_2) << (uint(c5_2) & 31u)) < (1u < uint(c5_3.z) ? 1u : uint(c5_3.z)) ? (uint(c5_2) << (uint(c5_2) & 31u)) : (1u < uint(c5_3.z) ? 1u : uint(c5_3.z)))), long(uint(c5_4)), long((uint(c5_2) >> (((uint(c5_3.y) & 1u) != 0 ? uint(c5_3.x) : uint(c5_2)) & 31u))));
constant uchar4 d5_1 = uchar4(uchar((3u & 31u)), uchar((((uint(c5_0) & 1u) != 0 ? uint(c5_2) : uint(c5_3[3])) ^ uint(c5_3.w))), uchar(((255u / (uint(c5_2) | 1u)) & (uint(c5_3.z) * uint(c5_1)))), uchar(((0u >> (uint(c5_1) & 31u)) < (uint(c5_3[3]) < uint(ulong(d5_0.z) ^ ulong(d5_0.z) >> 32) ? uint(c5_3[3]) : uint(ulong(d5_0.z) ^ ulong(d5_0.z) >> 32)) ? (0u >> (uint(c5_1) & 31u)) : (uint(c5_3[3]) < uint(ulong(d5_0.z) ^ ulong(d5_0.z) >> 32) ? uint(c5_3[3]) : uint(ulong(d5_0.z) ^ ulong(d5_0.z) >> 32)))));
constant float d5_2 = float(int(((uint(c5_4) + uint(c5_3.x)) / (uint(c5_0) | 1u)) & 511u) - 256);
constant ushort d5_3 = ushort(((uint(c5_3.y) < uint(c5_0) ? uint(c5_3.y) : uint(c5_0)) & uint(d5_1.z)));
constant bool d5_4 = (((uint(c5_4) < uint(d5_1.z) ? uint(c5_4) : uint(d5_1.z)) - uint(c5_1)) & 31u) < 6u;
constant uint special_5_table[8] = {1128754218u, 904441377u, 2063395145u, 4191383086u, 1354884234u, 3976219692u, 572318542u, 3210357774u};
kernel void special_5(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 1883u, told[4] = {};
    if ((uint(d5_3) & 1u) != 0) {
        s = (s ^ 15u) * (uint(c5_2) | 1u);
    } else {
        for (uint k = 0; k < (uint(d5_3) & 7u); k++) {
            s = s * 27u + k;
        }
    }
    told[0] ^= s;
    s = s * 65u + special_5_table[(uint(ulong(d5_0[2]) ^ ulong(d5_0[2]) >> 32) + s) & 7u];
    told[1] ^= s;
    s = s * 31u + uint(c5_0);
    told[2] ^= s;
    for (uint k = 0; k < (uint(d5_3) & 7u); k++) {
        s = s * 31u + k;
    }
    told[3] ^= s;
    s = s * 31u + uint(d5_3);
    told[0] ^= s;
    s = (s >> (uint(c5_3[1]) & 31u)) + s * 33u;
    told[1] ^= s;
    s = s * 79u + special_5_table[(uint(ulong(d5_0.z) ^ ulong(d5_0.z) >> 32) + s) & 7u];
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant ulong2 c6_0 [[function_constant(96)]];
constant bool2 c6_3 [[function_constant(99)]];
constant bool c6_4 [[function_constant(100)]];
constant bool c6_2 [[function_constant(98)]];
constant bool c6_1_given [[function_constant(97)]];
constant bool c6_1 = is_function_constant_defined(c6_1_given) ? c6_1_given : true;
constant uint3 d6_0 = uint3(uint(((uint(c6_2) / (uint(c6_1) | 1u)) / ((uint(c6_2) + uint(c6_4)) | 1u))), uint(((uint(ulong(c6_0.y) ^ ulong(c6_0.y) >> 32) | uint(c6_1)) & (2773779427u + uint(c6_4)))), uint((((uint(c6_3[0]) & 1u) != 0 ? 31u : uint(c6_3[0])) >> (uint(c6_3.x) & 31u))));
constant uint d6_1 = uint(uint(c6_4));
constant uint3 d6_2 = uint3(uint(((uint(d6_1) & 1u) != 0 ? (uint(c6_4) << (255u & 31u)) : uint(ulong(c6_0.x) ^ ulong(c6_0.x) >> 32))), uint((uint(ulong(c6_0.x) ^ ulong(c6_0.x) >> 32) < (1u + 3u) ? uint(ulong(c6_0.x) ^ ulong(c6_0.x) >> 32) : (1u + 3u))), uint(0u));
constant int2 d6_3 = int2(int(uint(c6_2)), int(((uint(ulong(c6_0.y) ^ ulong(c6_0.y) >> 32) / (uint(d6_0.y) | 1u)) * (uint(d6_1) | uint(c6_2)))));
constant bool d6_4 = (((uint(c6_4) & 1u) != 0 ? (uint(d6_1) | uint(d6_0.y)) : (uint(d6_2[2]) * 255u)) & 31u) < 16u;
constant uint special_6_table[8] = {653853959u, 691982719u, 1090419374u, 1353828267u, 2031801348u, 331840957u, 1356534020u, 2942514027u};
static uint special_6_f0(uint s, uint i) {
    s = s * 7u + uint(d6_0[2]);
    s = (s >> (uint(ulong(c6_0.x) ^ ulong(c6_0.x) >> 32) & 31u)) + s * 43u;
    switch (d6_1) {
    case 0u:
        s = (s >> (uint(c6_4) & 31u)) + s * 67u;
    default:
        s = (s >> (uint(c6_2) & 31u)) + s * 75u;
        break;
    }
    return s;
}
kernel void special_6(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 31431u, told[4] = {};
    s = s * 31u + uint(c6_0[0] ^ c6_0[0] >> 32);
    s = s * 31u + uint(c6_0[1] ^ c6_0[1] >> 32);
    told[0] ^= s;
    s = (s ^ 64u) * (uint(d6_0.z) | 1u);
    told[1] ^= s;
    s = special_6_f0(s, i);
    told[2] ^= s;
    s = s * 67u + uint(d6_3[(uint(d6_3.y) ^ i) & 1u]);
    told[3] ^= s;
    {
        uint held[4] = {s, s * 3u, s >> 5u, i};
        held[(s >> 9u) & 3u] ^= 11u;
        s = s * 11u + held[uint(c6_4) & 3u];
    }
    told[0] ^= s;
    for (uint k = 0; k < (uint(c6_2) & 7u); k++) {
        s = s * 19u + k;
    }
    told[1] ^= s;
    for (uint k = 0; k < (uint(ulong(c6_0.x) ^ ulong(c6_0.x) >> 32) & 7u); k++) {
        s = s * 9u + k;
    }
    told[2] ^= s;
    s = s * 31u + uint(d6_4);
    told[3] ^= s;
    s = s * 85u + uint(c6_2);
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool c7_4 [[function_constant(116)]];
constant bool4 c7_3 [[function_constant(115)]];
constant char2 c7_2_given [[function_constant(114)]];
constant char2 c7_2 = is_function_constant_defined(c7_2_given) ? c7_2_given : char2(char(88u), char(4294967284u));
constant bool c7_0 [[function_constant(112)]];
constant float2 c7_1_given [[function_constant(113)]];
constant float2 c7_1 = is_function_constant_defined(c7_1_given) ? c7_1_given : float2(-510763.0f, -163492.0f);
constant float4 d7_0 = float4(float(int(((31u < 1u ? 31u : 1u) | (3117715362u << (uint(c7_3.z) & 31u))) & 511u) - 256), float(int(255u & 511u) - 256), float(int((2147483648u & 3u) & 511u) - 256), float(int(565384971u & 511u) - 256));
constant bool d7_1 = (((uint(int(c7_1.y)) & 1u) != 0 ? (uint(c7_0) < uint(int(c7_1[1])) ? uint(c7_0) : uint(int(c7_1[1]))) : (uint(c7_3.z) / (uint(c7_2.x) | 1u))) & 31u) < 19u;
constant uint special_7_table[8] = {1899920820u, 3587602136u, 232034915u, 3101011265u, 1664559958u, 1904334711u, 781628634u, 1932590859u};
kernel void special_7(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 25543u, told[4] = {};
    if ((uint(d7_1) & 1u) != 0) {
        s = s * 43u + uint(c7_4);
    } else {
        s = (s ^ 85u) * (uint(d7_1) | 1u);
    }
    told[0] ^= s;
    if ((uint(c7_0) & 1u) != 0) {
        s = (s >> (uint(int(c7_1.x)) & 31u)) + s * 19u;
    } else {
        s = (s ^ 61u) * (uint(int(c7_1.y)) | 1u);
    }
    told[1] ^= s;
    s = s * 9u + uint(c7_4);
    told[2] ^= s;
    s = s * 3u + uint(c7_2.y);
    told[3] ^= s;
    s = s * 43u + uint(int(d7_0[(uint(int(d7_0.w)) ^ i) & 3u]));
    told[0] ^= s;
    s = s * 21u + uint(c7_3.x);
    told[1] ^= s;
    s = s * 31u + uint(int(c7_1[0]));
    s = s * 31u + uint(int(c7_1[1]));
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool c8_3 [[function_constant(131)]];
constant uint2 c8_2 [[function_constant(130)]];
constant bool c8_0_given [[function_constant(128)]];
constant bool c8_0 = is_function_constant_defined(c8_0_given) ? c8_0_given : false;
constant int4 c8_1 [[function_constant(129)]];
constant uchar d8_0 = uchar(((uint(c8_0) - 1u) | (uint(c8_1.y) + uint(c8_0))));
constant char d8_1 = char(((1u ^ uint(d8_0)) & (31u + 2147483648u)));
constant float2 d8_2 = float2(float(int(3680873808u & 511u) - 256), float(int((uint(d8_0) - (31u ^ uint(d8_0))) & 511u) - 256));
constant bool d8_3 = ((uint(c8_1.w) & uint(int(d8_2[0]))) & 31u) < 15u;
constant uint special_8_table[8] = {3210429671u, 2174608096u, 257980077u, 3701760236u, 534917227u, 4083835484u, 3458279098u, 1569483078u};
static uint special_8_f0(uint s, uint i) {
    switch (d8_1) {
    case int(5u):
        s = (s ^ 61u) * (uint(int(d8_2[1])) | 1u);
        break;
    case int(8u):
        for (uint k = 0; k < (uint(d8_1) & 7u); k++) {
            s = s * 11u + k;
        }
    case int(30u):
        for (uint k = 0; k < (uint(d8_1) & 7u); k++) {
            s = s * 47u + k;
        }
        break;
    default:
        for (uint k = 0; k < (uint(c8_2.x) & 7u); k++) {
            s = s * 13u + k;
        }
        break;
    }
    return s;
}
kernel void special_8(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 9863u, told[4] = {};
    s = s * 31u + uint(d8_3);
    told[0] ^= s;
    s = special_8_f0(s, i);
    told[1] ^= s;
    s = s * 83u + uint(c8_1[(uint(c8_3) ^ i) & 3u]);
    told[2] ^= s;
    s = s * 31u + uint(c8_3);
    told[3] ^= s;
    for (uint k = 0; k < (uint(d8_3) & 7u); k++) {
        s = s * 37u + k;
    }
    told[0] ^= s;
    s = s * 25u + uint(int(d8_2[(uint(d8_3) ^ i) & 1u]));
    told[1] ^= s;
    {
        uint held[4] = {s, s * 3u, s >> 5u, i};
        held[(s >> 9u) & 3u] ^= 67u;
        s = s * 67u + held[uint(d8_3) & 3u];
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint c9_7 [[function_constant(151)]];
constant float2 c9_1 [[function_constant(145)]];
constant uint4 c9_0 [[function_constant(144)]];
constant ushort3 c9_3 [[function_constant(147)]];
constant bool c9_8_given [[function_constant(152)]];
constant bool c9_8 = is_function_constant_defined(c9_8_given) ? c9_8_given : true;
constant uchar c9_6 [[function_constant(150)]];
constant int c9_5_given [[function_constant(149)]];
constant int c9_5 = is_function_constant_defined(c9_5_given) ? c9_5_given : int(1313901698u);
constant int3 c9_2 [[function_constant(146)]];
constant int c9_4 [[function_constant(148)]];
constant float d9_0 = float(int(((uint(c9_3.x) << (uint(c9_7) & 31u)) - (1u < uint(int(c9_1[0])) ? 1u : uint(int(c9_1[0])))) & 511u) - 256);
constant bool d9_1 = (((uint(int(d9_0)) / (uint(c9_5) | 1u)) << ((uint(c9_5) & 255u) & 31u)) & 31u) < 21u;
constant uint special_9_table[8] = {1813673502u, 3295018106u, 4052122241u, 2909246621u, 1592374487u, 406822798u, 363655510u, 1633957472u};
kernel void special_9(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    constant uint *more [[buffer(2), function_constant(c9_8)]],
    texture2d<ushort> image [[texture(0), function_constant(d9_1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 31389u, told[4] = {};
    s = s * 31u + uint(c9_4);
    told[0] ^= s;
    s = s * 31u + uint(c9_5);
    told[1] ^= s;
    s = s * 31u + uint(c9_5);
    told[2] ^= s;
    if (c9_8) {
        s = s * 33u + more[s & 7u];
    }
    told[3] ^= s;
    s = s * 11u + uint(int(c9_1[(uint(int(c9_1.y)) ^ i) & 1u]));
    told[0] ^= s;
    s = s * 31u + uint(c9_7);
    told[1] ^= s;
    if (d9_1) {
        s = s * 47u + image.read(uint2(s & 15u, s >> 4 & 3u)).x;
    }
    told[2] ^= s;
    s = s * 31u + uint(c9_4);
    told[3] ^= s;
    s = s * 83u + uint(int(c9_1[(uint(int(d9_0)) ^ i) & 1u]));
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool4 c10_1_given [[function_constant(161)]];
constant bool4 c10_1 = is_function_constant_defined(c10_1_given) ? c10_1_given : bool4(false, true, false, true);
constant uint c10_2_given [[function_constant(162)]];
constant uint c10_2 = is_function_constant_defined(c10_2_given) ? c10_2_given : uint(2783209590u);
constant int c10_4 [[function_constant(164)]];
constant long c10_0 [[function_constant(160)]];
constant short3 c10_3 [[function_constant(163)]];
constant bool c10_5 [[function_constant(165)]];
constant int2 d10_0 = int2(int(((255u << (uint(c10_5) & 31u)) * (2041042363u + uint(c10_1[1])))), int((((uint(ulong(c10_0) ^ ulong(c10_0) >> 32) & 1u) != 0 ? uint(c10_4) : uint(c10_3.y)) >> ((255u | 1u) & 31u))));
constant uint4 d10_1 = uint4(uint(((1u & 1u) != 0 ? (uint(d10_0[0]) < uint(ulong(c10_0) ^ ulong(c10_0) >> 32) ? uint(d10_0[0]) : uint(ulong(c10_0) ^ ulong(c10_0) >> 32)) : 3u)), uint(((uint(c10_2) >> (2147483648u & 31u)) * (3439685818u << (uint(c10_5) & 31u)))), uint(((uint(ulong(c10_0) ^ ulong(c10_0) >> 32) & 1u) != 0 ? (uint(c10_5) ^ uint(c10_5)) : uint(ulong(c10_0) ^ ulong(c10_0) >> 32))), uint(((uint(c10_4) < uint(c10_3.x) ? uint(c10_4) : uint(c10_3.x)) - (0u << (uint(c10_3[1]) & 31u)))));
constant long d10_2 = long(((uint(c10_3.z) < uint(c10_5) ? uint(c10_3.z) : uint(c10_5)) >> (uint(d10_1.y) & 31u)));
constant bool d10_3 = (((uint(c10_1.x) & uint(c10_4)) < (2147483648u - uint(d10_1.w)) ? (uint(c10_1.x) & uint(c10_4)) : (2147483648u - uint(d10_1.w))) & 31u) < 17u;
constant uint special_10_table[8] = {2416031332u, 146143224u, 80498396u, 156325659u, 1335453724u, 2309032077u, 2926533279u, 73181566u};
kernel void special_10(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 57273u, told[4] = {};
    s = s * 93u + ((uint(ulong(c10_0) ^ ulong(c10_0) >> 32) & 1u) != 0 ? s >> 7u : 7u);
    told[0] ^= s;
    s = s * 31u + uint(d10_1[0]);
    s = s * 31u + uint(d10_1[1]);
    s = s * 31u + uint(d10_1[2]);
    s = s * 31u + uint(d10_1[3]);
    told[1] ^= s;
    {
        uint held[4] = {s, s * 3u, s >> 5u, i};
        held[(s >> 9u) & 3u] ^= 31u;
        s = s * 31u + held[uint(ulong(c10_0) ^ ulong(c10_0) >> 32) & 3u];
    }
    told[2] ^= s;
    s = s * 31u + uint(d10_0[0]);
    s = s * 31u + uint(d10_0[1]);
    told[3] ^= s;
    s = s * 31u + uint(c10_4);
    told[0] ^= s;
    switch (c10_2) {
    case 3u:
        s = s * 53u + uint(d10_3);
        break;
    case 2147483647u:
        s = (s ^ 10u) * (uint(d10_0.y) | 1u);
        break;
    default:
        for (uint k = 0; k < (uint(d10_0.x) & 7u); k++) {
            s = s * 71u + k;
        }
        break;
    }
    told[1] ^= s;
    s = s * 97u + uint(d10_0[(uint(ulong(d10_2) ^ ulong(d10_2) >> 32) ^ i) & 1u]);
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint c11_2_given [[function_constant(178)]];
constant uint c11_2 = is_function_constant_defined(c11_2_given) ? c11_2_given : uint(2665556686u);
constant uint c11_1_given [[function_constant(177)]];
constant uint c11_1 = is_function_constant_defined(c11_1_given) ? c11_1_given : uint(4141804223u);
constant uint c11_3 [[function_constant(179)]];
constant bool c11_6 [[function_constant(182)]];
constant char c11_4 [[function_constant(180)]];
constant half4 c11_0_given [[function_constant(176)]];
constant half4 c11_0 = is_function_constant_defined(c11_0_given) ? c11_0_given : half4(-217.0h, -95.0h, -425.0h, -18.0h);
constant bool2 c11_5 [[function_constant(181)]];
constant uchar d11_0 = uchar(((uint(c11_4) < uint(c11_3) ? uint(c11_4) : uint(c11_3)) ^ (uint(c11_5.y) & 1u)));
constant int d11_1 = int(((uint(c11_4) | uint(c11_5[1])) / (uint(c11_5[0]) | 1u)));
constant bool d11_2 = ((uint(int(c11_0.x)) - (uint(c11_5.x) >> (uint(c11_1) & 31u))) & 31u) < 29u;
constant uint special_11_table[8] = {3784099768u, 4175576117u, 754103108u, 3154132190u, 2771744961u, 2558118295u, 3787593989u, 2548642393u};
kernel void special_11(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    constant uint *more [[buffer(2), function_constant(d11_2)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 59859u, told[4] = {};
    switch (c11_4) {
    case int(8u):
        s = (s >> (uint(d11_2) & 31u)) + s * 53u;
        break;
    case int(106u):
        for (uint k = 0; k < (uint(c11_2) & 7u); k++) {
            s = s * 83u + k;
        }
    default:
        s = s * 15u + ((uint(c11_2) & 1u) != 0 ? s >> 7u : 59u);
        break;
    }
    told[0] ^= s;
    for (uint k = 0; k < (uint(d11_0) & 7u); k++) {
        s = s * 7u + k;
    }
    told[1] ^= s;
    s = s * 31u + uint(c11_1);
    told[2] ^= s;
    s = s * 31u + uint(c11_2);
    told[3] ^= s;
    if (d11_2) {
        s = s * 7u + more[s & 7u];
    }
    told[0] ^= s;
    switch (c11_3) {
    case 6u:
        for (uint k = 0; k < (uint(d11_2) & 7u); k++) {
            s = s * 47u + k;
        }
    case 2147483647u:
        for (uint k = 0; k < (uint(c11_5.x) & 7u); k++) {
            s = s * 83u + k;
        }
    default:
        for (uint k = 0; k < (uint(d11_2) & 7u); k++) {
            s = s * 59u + k;
        }
        break;
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool c12_3 [[function_constant(195)]];
constant int c12_1 [[function_constant(193)]];
constant int4 c12_0 [[function_constant(192)]];
constant uchar4 c12_2 [[function_constant(194)]];
constant uint2 d12_0 = uint2(uint((((uint(c12_1) & 1u) != 0 ? 31u : 2864178280u) & (uint(c12_0.z) ^ uint(c12_1)))), uint(((uint(c12_3) ^ 2147483648u) >> ((uint(c12_3) + uint(c12_0[1])) & 31u))));
constant bool3 d12_1 = bool3((((uint(c12_2.z) | uint(c12_2.y)) + ((uint(c12_0.w) & 1u) != 0 ? uint(c12_3) : 3239234394u)) & 31u) < 12u, (2521282591u & 31u) < 12u, (((uint(c12_1) & 1u) != 0 ? (uint(c12_3) ^ uint(c12_1)) : (uint(c12_3) / (uint(c12_1) | 1u))) & 31u) < 12u);
constant bool d12_2 = (((3u | uint(c12_0.z)) + (uint(d12_1.y) >> (uint(c12_2.y) & 31u))) & 31u) < 4u;
constant uint special_12_table[8] = {2503271630u, 1361387035u, 1312010424u, 3012554300u, 44704218u, 3059594990u, 2234754227u, 140336968u};
static uint special_12_f0(uint s, uint i) {
    s = s * 31u + uint(c12_2[0]);
    s = s * 31u + uint(c12_2[1]);
    s = s * 31u + uint(c12_2[2]);
    s = s * 31u + uint(c12_2[3]);
    s = (s >> (uint(c12_2.x) & 31u)) + s * 55u;
    switch (c12_1) {
    case int(2147483648u):
        s = s * 89u + uint(c12_2.x);
    case int(4294967295u):
        for (uint k = 0; k < (uint(c12_1) & 7u); k++) {
            s = s * 39u + k;
        }
    default:
        s = s * 57u + ((uint(d12_0.y) & 1u) != 0 ? s >> 7u : 39u);
        break;
    }
    return s;
}
kernel void special_12(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 1249u, told[4] = {};
    s = s * 31u + uint(c12_1);
    told[0] ^= s;
    s = s * 39u + uint(d12_2);
    told[1] ^= s;
    s = s * 51u + uint(c12_3);
    told[2] ^= s;
    s = special_12_f0(s, i);
    told[3] ^= s;
    s = s * 31u + uint(c12_0[0]);
    s = s * 31u + uint(c12_0[1]);
    s = s * 31u + uint(c12_0[2]);
    s = s * 31u + uint(c12_0[3]);
    told[0] ^= s;
    s = s * 31u + uint(c12_2[0]);
    s = s * 31u + uint(c12_2[1]);
    s = s * 31u + uint(c12_2[2]);
    s = s * 31u + uint(c12_2[3]);
    told[1] ^= s;
    s = (s ^ 16u) * (uint(d12_2) | 1u);
    told[2] ^= s;
    s = s * 31u + uint(d12_1[0]);
    s = s * 31u + uint(d12_1[1]);
    s = s * 31u + uint(d12_1[2]);
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool c13_6 [[function_constant(214)]];
constant char2 c13_4 [[function_constant(212)]];
constant uint c13_1_given [[function_constant(209)]];
constant uint c13_1 = is_function_constant_defined(c13_1_given) ? c13_1_given : uint(3583856408u);
constant uint c13_5 [[function_constant(213)]];
constant uint3 c13_0 [[function_constant(208)]];
constant bool4 c13_2 [[function_constant(210)]];
constant float c13_3_given [[function_constant(211)]];
constant float c13_3 = is_function_constant_defined(c13_3_given) ? c13_3_given : 182940.0f;
constant uint3 d13_0 = uint3(uint(((uint(c13_5) & uint(int(c13_3))) - (2147483648u >> (uint(c13_1) & 31u)))), uint(((uint(c13_4.x) * uint(c13_5)) / ((255u >> (uint(int(c13_3)) & 31u)) | 1u))), uint((((1597412520u & 1u) != 0 ? 2147483648u : 3u) - (1u * 1795446325u))));
constant char2 d13_1 = char2(char(((uint(c13_4[1]) < 1u ? uint(c13_4[1]) : 1u) * (uint(c13_0.x) & uint(c13_2.x)))), char(((uint(c13_5) | uint(c13_4.y)) | (uint(int(c13_3)) + uint(c13_1)))));
constant int d13_2 = int(((uint(d13_0.x) < uint(c13_5) ? uint(d13_0.x) : uint(c13_5)) >> ((2147483648u + 31u) & 31u)));
constant int d13_3 = int(((3u >> (uint(c13_4.x) & 31u)) < (uint(c13_6) / (uint(c13_2[3]) | 1u)) ? (3u >> (uint(c13_4.x) & 31u)) : (uint(c13_6) / (uint(c13_2[3]) | 1u))));
constant bool d13_4 = (((uint(c13_6) / (uint(d13_3) | 1u)) >> (((uint(c13_4[0]) & 1u) != 0 ? 579269917u : uint(d13_0[0])) & 31u)) & 31u) < 28u;
constant uint special_13_table[8] = {2078480832u, 904277178u, 2275535850u, 849010933u, 1016697316u, 2867187823u, 2172741437u, 3894619932u};
static uint special_13_f0(uint s, uint i) {
    switch (d13_3) {
    case int(0u):
        s = s * 97u + ((uint(c13_1) & 1u) != 0 ? s >> 7u : 45u);
        break;
    default:
        s = s * 61u + uint(d13_4);
        break;
    }
    return s;
}
kernel void special_13(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    constant uint *more [[buffer(2), function_constant(d13_4)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 18457u, told[4] = {};
    if (d13_4) {
        s = s * 7u + more[s & 7u];
    }
    told[0] ^= s;
    s = s * 31u + uint(d13_1[0]);
    s = s * 31u + uint(d13_1[1]);
    told[1] ^= s;
    s = special_13_f0(s, i);
    told[2] ^= s;
    switch (d13_2) {
    case int(1u):
        s = s * 25u + ((uint(int(c13_3)) & 1u) != 0 ? s >> 7u : 38u);
    case int(5u):
        s = s * 45u + ((uint(d13_4) & 1u) != 0 ? s >> 7u : 42u);
    default:
        s = (s ^ 41u) * (uint(c13_6) | 1u);
        break;
    }
    told[3] ^= s;
    s = s * 31u + uint(c13_0[0]);
    s = s * 31u + uint(c13_0[1]);
    s = s * 31u + uint(c13_0[2]);
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant int2 c14_6 [[function_constant(230)]];
constant uchar3 c14_3 [[function_constant(227)]];
constant uchar4 c14_4 [[function_constant(228)]];
constant float c14_1 [[function_constant(225)]];
constant bool c14_7 [[function_constant(231)]];
constant float4 c14_0 [[function_constant(224)]];
constant uint c14_2 [[function_constant(226)]];
constant uint c14_5_given [[function_constant(229)]];
constant uint c14_5 = is_function_constant_defined(c14_5_given) ? c14_5_given : uint(684350361u);
constant ushort d14_0 = ushort(((436501472u - 1u) < uint(int(c14_0.w)) ? (436501472u - 1u) : uint(int(c14_0.w))));
constant uint d14_1 = uint((uint(int(c14_0.w)) >> (uint(int(c14_1)) & 31u)));
constant uchar d14_2 = uchar(((0u - uint(c14_3.y)) + (uint(d14_0) >> (uint(int(c14_1)) & 31u))));
constant float3 d14_3 = float3(float(int(((uint(d14_1) << (31u & 31u)) ^ uint(int(c14_0[1]))) & 511u) - 256), float(int(uint(int(c14_1)) & 511u) - 256), float(int((2147483648u ^ uint(c14_6.x)) & 511u) - 256));
constant bool d14_4 = (((255u / (uint(d14_0) | 1u)) << ((uint(int(c14_0.z)) >> (uint(int(d14_3.y)) & 31u)) & 31u)) & 31u) < 11u;
constant uint special_14_table[8] = {2887509605u, 454177497u, 316145636u, 40463738u, 1463896896u, 3903952162u, 1997576100u, 2188003723u};
kernel void special_14(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 45587u, told[4] = {};
    switch (c14_2) {
    case 7u:
        s = s * 95u + uint(d14_2);
    case 215801105u:
        s = s * 3u + uint(int(c14_1));
        break;
    default:
        s = s * 87u + ((uint(int(c14_0.x)) & 1u) != 0 ? s >> 7u : 96u);
        break;
    }
    told[0] ^= s;
    s = s * 31u + uint(int(c14_1));
    told[1] ^= s;
    s = s * 95u + uint(c14_6[(uint(c14_2) ^ i) & 1u]);
    told[2] ^= s;
    s = s * 49u + uint(d14_4);
    told[3] ^= s;
    s = (s ^ 20u) * (uint(d14_4) | 1u);
    told[0] ^= s;
    s = s * 31u + uint(d14_1);
    told[1] ^= s;
    s = s * 41u + ((uint(d14_4) & 1u) != 0 ? s >> 7u : 38u);
    told[2] ^= s;
    s = s * 89u + uint(int(c14_0[(uint(c14_4.x) ^ i) & 3u]));
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uint3 c15_2_given [[function_constant(242)]];
constant uint3 c15_2 = is_function_constant_defined(c15_2_given) ? c15_2_given : uint3(uint(1258223522u), uint(665383439u), uint(72543356u));
constant bool c15_1_given [[function_constant(241)]];
constant bool c15_1 = is_function_constant_defined(c15_1_given) ? c15_1_given : true;
constant bool3 c15_4_given [[function_constant(244)]];
constant bool3 c15_4 = is_function_constant_defined(c15_4_given) ? c15_4_given : bool3(true, true, false);
constant float c15_5 [[function_constant(245)]];
constant bool c15_7 [[function_constant(247)]];
constant half4 c15_3 [[function_constant(243)]];
constant uint c15_6 [[function_constant(246)]];
constant bool c15_0_given [[function_constant(240)]];
constant bool c15_0 = is_function_constant_defined(c15_0_given) ? c15_0_given : false;
constant uint d15_0 = uint((3u >> ((uint(c15_6) + uint(c15_7)) & 31u)));
constant bool d15_1 = (((uint(int(c15_5)) / (uint(c15_1) | 1u)) | uint(int(c15_3.y))) & 31u) < 26u;
constant uint special_15_table[8] = {350466826u, 282681101u, 2426821025u, 1909355385u, 3560449104u, 1445836u, 1324916096u, 644299477u};
static uint special_15_f0(uint s, uint i) {
    s = s * 31u + uint(c15_4[0]);
    s = s * 31u + uint(c15_4[1]);
    s = s * 31u + uint(c15_4[2]);
    return s;
}
kernel void special_15(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 56261u, told[4] = {};
    for (uint k = 0; k < (uint(c15_0) & 7u); k++) {
        s = s * 65u + k;
    }
    told[0] ^= s;
    s = s * 63u + uint(int(c15_3[(uint(c15_6) ^ i) & 3u]));
    told[1] ^= s;
    s = s * 87u + ((uint(c15_0) & 1u) != 0 ? s >> 7u : 25u);
    told[2] ^= s;
    switch (d15_0) {
    case 0u:
        s = s * 21u + ((uint(c15_2.y) & 1u) != 0 ? s >> 7u : 36u);
        break;
    case 7u:
        s = (s >> (uint(d15_1) & 31u)) + s * 21u;
        break;
    default:
        s = s * 11u + ((uint(c15_1) & 1u) != 0 ? s >> 7u : 9u);
        break;
    }
    told[3] ^= s;
    s = s * 31u + uint(c15_2[0]);
    s = s * 31u + uint(c15_2[1]);
    s = s * 31u + uint(c15_2[2]);
    told[0] ^= s;
    s = special_15_f0(s, i);
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant float c16_0 [[function_constant(256)]];
constant long c16_5_given [[function_constant(261)]];
constant long c16_5 = is_function_constant_defined(c16_5_given) ? c16_5_given : long(11549804809948462109ul);
constant bool c16_1_given [[function_constant(257)]];
constant bool c16_1 = is_function_constant_defined(c16_1_given) ? c16_1_given : false;
constant long c16_4_given [[function_constant(260)]];
constant long c16_4 = is_function_constant_defined(c16_4_given) ? c16_4_given : long(4462908653681587612ul);
constant uint2 c16_6 [[function_constant(262)]];
constant int4 c16_2_given [[function_constant(258)]];
constant int4 c16_2 = is_function_constant_defined(c16_2_given) ? c16_2_given : int4(int(3744682685u), int(514514748u), int(1579314107u), int(2644113466u));
constant bool c16_7 [[function_constant(263)]];
constant uint3 c16_3 [[function_constant(259)]];
constant bool d16_0 = (((0u >> (uint(ulong(c16_4) ^ ulong(c16_4) >> 32) & 31u)) ^ uint(c16_6.y)) & 31u) < 2u;
constant long3 d16_1 = long3(long(uint(ulong(c16_5) ^ ulong(c16_5) >> 32)), long(((uint(c16_7) < uint(ulong(c16_5) ^ ulong(c16_5) >> 32) ? uint(c16_7) : uint(ulong(c16_5) ^ ulong(c16_5) >> 32)) - (31u | 255u))), long(uint(c16_3.z)));
constant bool3 d16_2 = bool3(((((uint(int(c16_0)) & 1u) != 0 ? uint(ulong(c16_5) ^ ulong(c16_5) >> 32) : uint(c16_6.x)) ^ ((3u & 1u) != 0 ? uint(c16_3.z) : uint(ulong(c16_4) ^ ulong(c16_4) >> 32))) & 31u) < 12u, (((uint(ulong(d16_1.y) ^ ulong(d16_1.y) >> 32) & 2147483648u) + (0u >> (1u & 31u))) & 31u) < 12u, (((1u & 1u) != 0 ? (uint(d16_0) / (uint(c16_6.y) | 1u)) : (uint(c16_7) | uint(ulong(d16_1[0]) ^ ulong(d16_1[0]) >> 32))) & 31u) < 12u);
constant short d16_3 = short(((uint(ulong(c16_5) ^ ulong(c16_5) >> 32) >> (uint(d16_0) & 31u)) - ((2147483648u & 1u) != 0 ? uint(c16_1) : uint(c16_2.z))));
constant bool d16_4 = (((uint(d16_0) >> (uint(c16_1) & 31u)) >> ((3u < uint(c16_3.y) ? 3u : uint(c16_3.y)) & 31u)) & 31u) < 6u;
constant uint special_16_table[8] = {3432042845u, 3008947956u, 1086027411u, 208469061u, 2118722786u, 2126354256u, 1919266290u, 2986816241u};
kernel void special_16(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 62565u, told[4] = {};
    s = (s ^ 46u) * (uint(c16_2.x) | 1u);
    told[0] ^= s;
    s = s * 55u + ((uint(d16_4) & 1u) != 0 ? s >> 7u : 38u);
    told[1] ^= s;
    s = s * 63u + ((uint(ulong(c16_4) ^ ulong(c16_4) >> 32) & 1u) != 0 ? s >> 7u : 45u);
    told[2] ^= s;
    s = s * 31u + uint(c16_6[0]);
    s = s * 31u + uint(c16_6[1]);
    told[3] ^= s;
    s = s * 57u + uint(c16_6[(uint(d16_3) ^ i) & 1u]);
    told[0] ^= s;
    for (uint k = 0; k < (uint(c16_3[2]) & 7u); k++) {
        s = s * 29u + k;
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant uchar2 c17_1_given [[function_constant(273)]];
constant uchar2 c17_1 = is_function_constant_defined(c17_1_given) ? c17_1_given : uchar2(uchar(210u), uchar(5u));
constant bool c17_6 [[function_constant(278)]];
constant short c17_0 [[function_constant(272)]];
constant half c17_2 [[function_constant(274)]];
constant float c17_3 [[function_constant(275)]];
constant ulong c17_5 [[function_constant(277)]];
constant float c17_4 [[function_constant(276)]];
constant float d17_0 = float(int(((uint(int(c17_2)) < uint(int(c17_4)) ? uint(int(c17_2)) : uint(int(c17_4))) / (((255u & 1u) != 0 ? 2147483648u : 31u) | 1u)) & 511u) - 256);
constant bool d17_1 = (uint(c17_6) & 31u) < 5u;
constant uint special_17_table[8] = {1607884045u, 2933938766u, 320502339u, 2780201148u, 3343541403u, 4005838452u, 572899959u, 2595938792u};
static uint special_17_f0(uint s, uint i) {
    s = s * 31u + uint(int(c17_4));
    s = (s ^ 98u) * (uint(int(c17_4)) | 1u);
    return s;
}
kernel void special_17(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 25371u, told[4] = {};
    switch (c17_0) {
    case int(1u):
        for (uint k = 0; k < (uint(ulong(c17_5) ^ ulong(c17_5) >> 32) & 7u); k++) {
            s = s * 23u + k;
        }
        break;
    case int(8u):
        s = s * 73u + uint(int(d17_0));
        break;
    case int(26954u):
        s = s * 53u + ((uint(int(c17_4)) & 1u) != 0 ? s >> 7u : 7u);
    case int(32205u):
        s = (s ^ 83u) * (uint(c17_1[0]) | 1u);
    default:
        for (uint k = 0; k < (uint(c17_0) & 7u); k++) {
            s = s * 77u + k;
        }
        break;
    }
    told[0] ^= s;
    s = s * 49u + uint(c17_1.x);
    told[1] ^= s;
    s = special_17_f0(s, i);
    told[2] ^= s;
    {
        uint held[4] = {s, s * 3u, s >> 5u, i};
        held[(s >> 9u) & 3u] ^= 35u;
        s = s * 35u + held[uint(ulong(c17_5) ^ ulong(c17_5) >> 32) & 3u];
    }
    told[3] ^= s;
    s = (s ^ 47u) * (uint(d17_1) | 1u);
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool c18_2_given [[function_constant(290)]];
constant bool c18_2 = is_function_constant_defined(c18_2_given) ? c18_2_given : false;
constant bool2 c18_4 [[function_constant(292)]];
constant int3 c18_1_given [[function_constant(289)]];
constant int3 c18_1 = is_function_constant_defined(c18_1_given) ? c18_1_given : int3(int(1158907528u), int(3363168313u), int(1272461802u));
constant ulong c18_3 [[function_constant(291)]];
constant short4 c18_0 [[function_constant(288)]];
constant bool c18_5 [[function_constant(293)]];
constant ushort2 d18_0 = ushort2(ushort(((uint(c18_4.y) << (0u & 31u)) | (3u + uint(c18_1[0])))), ushort((3u | (uint(ulong(c18_3) ^ ulong(c18_3) >> 32) * uint(c18_2)))));
constant bool d18_1 = (((31u - uint(c18_0[0])) - ((uint(c18_5) & 1u) != 0 ? uint(c18_0[2]) : uint(c18_0.z))) & 31u) < 7u;
constant uint special_18_table[8] = {3073087756u, 909470992u, 4061799699u, 3330002935u, 3588122887u, 1863535625u, 1636838905u, 2449675671u};
kernel void special_18(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    constant uint *more [[buffer(2), function_constant(c18_2)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 60637u, told[4] = {};
    for (uint k = 0; k < (uint(d18_1) & 7u); k++) {
        s = s * 15u + k;
    }
    told[0] ^= s;
    if ((uint(d18_1) & 1u) != 0) {
        s = (s ^ 84u) * (uint(c18_5) | 1u);
    } else {
        for (uint k = 0; k < (uint(ulong(c18_3) ^ ulong(c18_3) >> 32) & 7u); k++) {
            s = s * 83u + k;
        }
    }
    told[1] ^= s;
    s = s * 43u + ((uint(c18_5) & 1u) != 0 ? s >> 7u : 72u);
    told[2] ^= s;
    s = s * 31u + uint(c18_2);
    told[3] ^= s;
    {
        uint held[4] = {s, s * 3u, s >> 5u, i};
        held[(s >> 9u) & 3u] ^= 35u;
        s = s * 35u + held[uint(c18_1.y) & 3u];
    }
    told[0] ^= s;
    if (c18_2) {
        s = s * 39u + more[s & 7u];
    }
    told[1] ^= s;
    if ((uint(ulong(c18_3) ^ ulong(c18_3) >> 32) & 1u) != 0) {
        for (uint k = 0; k < (uint(c18_4[1]) & 7u); k++) {
            s = s * 53u + k;
        }
    } else {
        for (uint k = 0; k < (uint(d18_0.x) & 7u); k++) {
            s = s * 67u + k;
        }
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant ulong c19_0 [[function_constant(304)]];
constant ushort4 c19_2 [[function_constant(306)]];
constant bool c19_4 [[function_constant(308)]];
constant float c19_1_given [[function_constant(305)]];
constant float c19_1 = is_function_constant_defined(c19_1_given) ? c19_1_given : 114098.0f;
constant float c19_3 [[function_constant(307)]];
constant long3 d19_0 = long3(long(uint(c19_4)), long(((uint(c19_2.y) & 1u) != 0 ? (uint(c19_4) + uint(c19_2.z)) : (uint(int(c19_1)) << (uint(int(c19_1)) & 31u)))), long(uint(c19_2.y)));
constant bool d19_1 = (((uint(c19_2.w) & uint(int(c19_3))) >> ((uint(ulong(c19_0) ^ ulong(c19_0) >> 32) ^ uint(ulong(d19_0.y) ^ ulong(d19_0.y) >> 32)) & 31u)) & 31u) < 19u;
constant uint special_19_table[8] = {3738850108u, 1055693470u, 394456852u, 1235942558u, 396518930u, 858578753u, 4171738905u, 358210993u};
static uint special_19_f0(uint s, uint i) {
    s = s * 7u + uint(d19_1);
    for (uint k = 0; k < (uint(ulong(d19_0.y) ^ ulong(d19_0.y) >> 32) & 7u); k++) {
        s = s * 79u + k;
    }
    s = s * 63u + uint(c19_4);
    return s;
}
kernel void special_19(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 5357u, told[4] = {};
    for (uint k = 0; k < (uint(d19_1) & 7u); k++) {
        s = s * 27u + k;
    }
    told[0] ^= s;
    s = s * 21u + special_19_table[(uint(c19_2.x) + s) & 7u];
    told[1] ^= s;
    s = s * 79u + uint(c19_2[(uint(c19_2.w) ^ i) & 3u]);
    told[2] ^= s;
    s = (s ^ 80u) * (uint(int(c19_3)) | 1u);
    told[3] ^= s;
    s = s * 71u + special_19_table[(uint(int(c19_3)) + s) & 7u];
    told[0] ^= s;
    s = special_19_f0(s, i);
    told[1] ^= s;
    if ((uint(d19_1) & 1u) != 0) {
        s = (s ^ 48u) * (uint(d19_1) | 1u);
    } else {
        for (uint k = 0; k < (uint(ulong(d19_0.z) ^ ulong(d19_0.z) >> 32) & 7u); k++) {
            s = s * 41u + k;
        }
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant long c20_0_given [[function_constant(320)]];
constant long c20_0 = is_function_constant_defined(c20_0_given) ? c20_0_given : long(16013590363388373453ul);
constant uchar c20_1 [[function_constant(321)]];
constant bool c20_3 [[function_constant(323)]];
constant float3 c20_2 [[function_constant(322)]];
constant uint d20_0 = uint(((uint(c20_1) & uint(c20_1)) < (uint(c20_1) / (uint(c20_1) | 1u)) ? (uint(c20_1) & uint(c20_1)) : (uint(c20_1) / (uint(c20_1) | 1u))));
constant uint2 d20_1 = uint2(uint(uint(c20_1)), uint(255u));
constant char d20_2 = char(((1921903962u | uint(c20_3)) & (uint(ulong(c20_0) ^ ulong(c20_0) >> 32) >> (uint(c20_3) & 31u))));
constant bool d20_3 = (((uint(int(c20_2.y)) ^ uint(d20_1[1])) - (uint(d20_0) << (uint(int(c20_2.z)) & 31u))) & 31u) < 27u;
constant uint special_20_table[8] = {870295527u, 1678103323u, 906260533u, 2591180707u, 3231340594u, 451799557u, 1578513458u, 3674603073u};
static uint special_20_f0(uint s, uint i) {
    for (uint k = 0; k < (uint(int(c20_2.x)) & 7u); k++) {
        s = s * 35u + k;
    }
    if ((uint(d20_3) & 1u) != 0) {
        for (uint k = 0; k < (uint(d20_0) & 7u); k++) {
            s = s * 21u + k;
        }
    } else {
        s = s * 29u + uint(d20_1.y);
    }
    s = s * 97u + uint(d20_1[1]);
    return s;
}
static uint special_20_f1(uint s, uint i) {
    s = s * 67u + ((uint(int(c20_2.y)) & 1u) != 0 ? s >> 7u : 57u);
    return s;
}
kernel void special_20(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 57503u, told[4] = {};
    s = special_20_f0(s, i);
    told[0] ^= s;
    s = s * 31u + uint(int(c20_2[0]));
    s = s * 31u + uint(int(c20_2[1]));
    s = s * 31u + uint(int(c20_2[2]));
    told[1] ^= s;
    s = special_20_f1(s, i);
    told[2] ^= s;
    switch (c20_1) {
    case int(0u):
        for (uint k = 0; k < (uint(c20_1) & 7u); k++) {
            s = s * 17u + k;
        }
    case int(2u):
        s = s * 69u + uint(d20_2);
        break;
    case int(88u):
        s = (s ^ 20u) * (uint(int(c20_2.y)) | 1u);
    case int(127u):
        for (uint k = 0; k < (uint(ulong(c20_0) ^ ulong(c20_0) >> 32) & 7u); k++) {
            s = s * 75u + k;
        }
        break;
    default:
        for (uint k = 0; k < (uint(ulong(c20_0) ^ ulong(c20_0) >> 32) & 7u); k++) {
            s = s * 63u + k;
        }
        break;
    }
    told[3] ^= s;
    for (uint k = 0; k < (uint(d20_3) & 7u); k++) {
        s = s * 21u + k;
    }
    told[0] ^= s;
    s = s * 31u + uint(d20_0);
    told[1] ^= s;
    switch (c20_1) {
    case int(0u):
        s = s * 81u + uint(int(c20_2.z));
    case int(4u):
        s = (s ^ 41u) * (uint(int(c20_2[2])) | 1u);
    case int(88u):
        s = s * 53u + ((uint(d20_1.y) & 1u) != 0 ? s >> 7u : 11u);
        break;
    default:
        s = s * 63u + ((uint(c20_3) & 1u) != 0 ? s >> 7u : 59u);
        break;
    }
    told[2] ^= s;
    switch (d20_2) {
    case int(6u):
        s = (s >> (uint(d20_0) & 31u)) + s * 83u;
    case int(90u):
        s = s * 65u + ((uint(ulong(c20_0) ^ ulong(c20_0) >> 32) & 1u) != 0 ? s >> 7u : 16u);
        break;
    default:
        for (uint k = 0; k < (uint(d20_0) & 7u); k++) {
            s = s * 77u + k;
        }
        break;
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant float3 c21_3_given [[function_constant(339)]];
constant float3 c21_3 = is_function_constant_defined(c21_3_given) ? c21_3_given : float3(-215639.0f, -441843.0f, 267426.0f);
constant bool c21_6 [[function_constant(342)]];
constant short c21_2 [[function_constant(338)]];
constant uint c21_0 [[function_constant(336)]];
constant uint2 c21_5 [[function_constant(341)]];
constant bool c21_1 [[function_constant(337)]];
constant int c21_4 [[function_constant(340)]];
constant int d21_0 = int(((uint(int(c21_3.x)) / (uint(c21_1) | 1u)) << ((uint(c21_4) << (3u & 31u)) & 31u)));
constant char4 d21_1 = char4(char(((uint(int(c21_3.z)) < uint(c21_6) ? uint(int(c21_3.z)) : uint(c21_6)) << ((2147483648u < uint(c21_1) ? 2147483648u : uint(c21_1)) & 31u))), char(((uint(c21_0) * 1877222371u) >> (uint(c21_0) & 31u))), char(uint(c21_2)), char((uint(int(c21_3[1])) | (0u >> (uint(c21_5.x) & 31u)))));
constant int d21_2 = int(((uint(c21_1) + 3u) + (uint(c21_1) / (uint(c21_4) | 1u))));
constant uchar d21_3 = uchar(((3u << (uint(c21_0) & 31u)) < uint(c21_5.x) ? (3u << (uint(c21_0) & 31u)) : uint(c21_5.x)));
constant bool d21_4 = (((2147483648u - uint(c21_0)) < (uint(d21_1.w) < uint(d21_1.w) ? uint(d21_1.w) : uint(d21_1.w)) ? (2147483648u - uint(c21_0)) : (uint(d21_1.w) < uint(d21_1.w) ? uint(d21_1.w) : uint(d21_1.w))) & 31u) < 4u;
constant uint special_21_table[8] = {2426639769u, 1288660345u, 3349541788u, 1020341836u, 3231647749u, 3821577044u, 2718766557u, 2757967273u};
static uint special_21_f0(uint s, uint i) {
    s = s * 31u + uint(c21_4);
    return s;
}
kernel void special_21(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 31973u, told[4] = {};
    s = special_21_f0(s, i);
    told[0] ^= s;
    s = s * 9u + uint(d21_1[(uint(c21_1) ^ i) & 3u]);
    told[1] ^= s;
    for (uint k = 0; k < (uint(d21_2) & 7u); k++) {
        s = s * 67u + k;
    }
    told[2] ^= s;
    s = s * 91u + special_21_table[(uint(c21_6) + s) & 7u];
    told[3] ^= s;
    s = s * 13u + special_21_table[(uint(c21_5.x) + s) & 7u];
    told[0] ^= s;
    for (uint k = 0; k < (uint(d21_1[1]) & 7u); k++) {
        s = s * 81u + k;
    }
    told[1] ^= s;
    s = s * 31u + uint(int(c21_3[0]));
    s = s * 31u + uint(int(c21_3[1]));
    s = s * 31u + uint(int(c21_3[2]));
    told[2] ^= s;
    s = s * 31u + uint(d21_1[0]);
    s = s * 31u + uint(d21_1[1]);
    s = s * 31u + uint(d21_1[2]);
    s = s * 31u + uint(d21_1[3]);
    told[3] ^= s;
    if ((uint(int(c21_3.z)) & 1u) != 0) {
        s = (s >> (uint(c21_5.y) & 31u)) + s * 11u;
    } else {
        s = (s ^ 2u) * (uint(d21_0) | 1u);
    }
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant half c22_1 [[function_constant(353)]];
constant int c22_6_given [[function_constant(358)]];
constant int c22_6 = is_function_constant_defined(c22_6_given) ? c22_6_given : int(2754825629u);
constant uchar c22_4_given [[function_constant(356)]];
constant uchar c22_4 = is_function_constant_defined(c22_4_given) ? c22_4_given : uchar(230u);
constant uchar c22_3_given [[function_constant(355)]];
constant uchar c22_3 = is_function_constant_defined(c22_3_given) ? c22_3_given : uchar(45u);
constant bool c22_7 [[function_constant(359)]];
constant uint4 c22_5 [[function_constant(357)]];
constant long2 c22_0 [[function_constant(352)]];
constant int4 c22_2 [[function_constant(354)]];
constant int d22_0 = int((uint(c22_7) >> ((uint(ulong(c22_0.x) ^ ulong(c22_0.x) >> 32) & uint(c22_2.x)) & 31u)));
constant bool d22_1 = (((uint(c22_6) + uint(c22_7)) / (uint(ulong(c22_0.y) ^ ulong(c22_0.y) >> 32) | 1u)) & 31u) < 22u;
constant uint special_22_table[8] = {674910192u, 182251225u, 1683019186u, 1943574352u, 561497033u, 2142740265u, 899899299u, 3080183190u};
static uint special_22_f0(uint s, uint i) {
    switch (c22_3) {
    case int(6u):
        s = (s >> (uint(d22_0) & 31u)) + s * 13u;
        break;
    case int(7u):
        s = s * 21u + ((uint(int(c22_1)) & 1u) != 0 ? s >> 7u : 59u);
    case int(38u):
        for (uint k = 0; k < (uint(c22_4) & 7u); k++) {
            s = s * 85u + k;
        }
    case int(45u):
        for (uint k = 0; k < (uint(d22_1) & 7u); k++) {
            s = s * 81u + k;
        }
    default:
        s = s * 83u + ((uint(d22_1) & 1u) != 0 ? s >> 7u : 63u);
        break;
    }
    s = (s >> (uint(c22_2.x) & 31u)) + s * 9u;
    return s;
}
kernel void special_22(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0), function_constant(d22_1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 12873u, told[4] = {};
    s = special_22_f0(s, i);
    told[0] ^= s;
    for (uint k = 0; k < (uint(c22_5[1]) & 7u); k++) {
        s = s * 7u + k;
    }
    told[1] ^= s;
    s = s * 77u + uint(c22_7);
    told[2] ^= s;
    if (d22_1) {
        s = s * 5u + image.read(uint2(s & 15u, s >> 4 & 3u)).x;
    }
    told[3] ^= s;
    if (d22_1) {
        s = s * 33u + image.read(uint2(s & 15u, s >> 4 & 3u)).x;
    }
    told[0] ^= s;
    s = s * 51u + uint(c22_2[(uint(c22_4) ^ i) & 3u]);
    told[1] ^= s;
    s = (s ^ 71u) * (uint(d22_0) | 1u);
    told[2] ^= s;
    switch (d22_0) {
    case int(0u):
        s = (s >> (uint(c22_7) & 31u)) + s * 63u;
        break;
    case int(1u):
        s = (s ^ 81u) * (uint(d22_0) | 1u);
        break;
    case int(2u):
        for (uint k = 0; k < (uint(c22_3) & 7u); k++) {
            s = s * 93u + k;
        }
        break;
    default:
        for (uint k = 0; k < (uint(c22_3) & 7u); k++) {
            s = s * 83u + k;
        }
        break;
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

constant bool3 c23_2 [[function_constant(370)]];
constant int c23_0 [[function_constant(368)]];
constant bool c23_3 [[function_constant(371)]];
constant int c23_1 [[function_constant(369)]];
constant bool d23_0 = (2147483648u & 31u) < 17u;
constant char d23_1 = char(2147483648u);
constant bool d23_2 = (0u & 31u) < 21u;
constant uint special_23_table[8] = {934969914u, 924540256u, 2731482847u, 2979972152u, 2638337033u, 1275760042u, 3646690319u, 1626345501u};
static uint special_23_f0(uint s, uint i) {
    s = s * 31u + uint(d23_2);
    s = (s >> (uint(d23_0) & 31u)) + s * 83u;
    return s;
}
kernel void special_23(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    constant uint *more [[buffer(2), function_constant(c23_3)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 57957u, told[4] = {};
    if (c23_3) {
        s = s * 45u + more[s & 7u];
    }
    told[0] ^= s;
    switch (c23_0) {
    case int(3670188128u):
        for (uint k = 0; k < (uint(d23_0) & 7u); k++) {
            s = s * 33u + k;
        }
        break;
    case int(0u):
        s = (s ^ 2u) * (uint(d23_2) | 1u);
    case int(7u):
        s = s * 7u + uint(d23_0);
    case int(8u):
        for (uint k = 0; k < (uint(c23_0) & 7u); k++) {
            s = s * 89u + k;
        }
    default:
        s = s * 71u + uint(d23_2);
        break;
    }
    told[1] ^= s;
    s = (s >> (uint(c23_3) & 31u)) + s * 77u;
    told[2] ^= s;
    s = s * 31u + uint(d23_0);
    told[3] ^= s;
    s = s * 31u + uint(c23_3);
    told[0] ^= s;
    s = s * 19u + ((uint(d23_0) & 1u) != 0 ? s >> 7u : 52u);
    told[1] ^= s;
    switch (d23_1) {
    case int(0u):
        s = s * 93u + uint(c23_2.x);
    case int(8u):
        s = s * 71u + uint(d23_2);
        break;
    default:
        s = s * 25u + ((uint(c23_2.z) & 1u) != 0 ? s >> 7u : 81u);
        break;
    }
    told[2] ^= s;
    for (uint k = 0; k < (uint(d23_0) & 7u); k++) {
        s = s * 11u + k;
    }
    told[3] ^= s;
    s = special_23_f0(s, i);
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}
