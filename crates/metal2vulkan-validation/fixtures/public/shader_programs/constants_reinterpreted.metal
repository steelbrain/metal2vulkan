// metal-optimize: off
// Owned fixture: constants read as other types of their size, which Metal's compiler leaves as
// constant expressions in code it does not optimize.
// - `cr_words`: eight threads; each writes 16 words of slot 0, the constant's plus its index.
// - `cr_worked`: the same constants in expressions, 8 words each.
// - `cr_chosen`: the same constants where a vector is indexed or chosen by the thread's index.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void cr_words(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    device uint *o = out + 16 * i;
    o[0] = as_type<uint>(uchar4(1, 2, 3, 255)) + i;
    o[1] = as_type<uint>(ushort2(0x1234, 0xfedc)) + i;
    o[2] = as_type<uint>(half2(1.0h, -2.5h)) + i;
    o[3] = as_type<uint>(0.75f) + i;
    ulong whole = as_type<ulong>(uint2(7, 9)) + i;
    o[4] = uint(whole);
    o[5] = uint(whole >> 32);
    ulong bytes = as_type<ulong>(ushort4(1, 2, 3, 0x8000)) ^ i;
    o[6] = uint(bytes);
    o[7] = uint(bytes >> 32);
    uint2 parts = as_type<uint2>(0x0123456789abcdeful) + i;
    o[8] = parts.x;
    o[9] = parts.y;
    ushort2 halves = as_type<ushort2>(0xcafe1234u) + ushort(i);
    o[10] = halves.x;
    o[11] = halves.y;
    uchar4 lanes = as_type<uchar4>(1.0f) + uchar(i);
    o[12] = lanes.z;
    o[13] = lanes.w;
    o[14] = as_type<uint>(as_type<float>(0x40490fdbu) * 2.0f) + i;
    o[15] = as_type<ushort>(uchar2(5, 6)) + i;
}

kernel void cr_worked(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    device uint *o = out + 8 * i;
    o[0] = as_type<uint>(uchar4(1, 2, 3, 255)) + 7u;
    o[1] = (as_type<uint>(uchar4(1, 2, 3, 255)) * 7u) >> 3;
    o[2] = as_type<uint>(uchar4(1, 2, 3, 255)) > 4u ? i : 9u;
    o[3] = int(as_type<short>(uchar2(1, 0xf2)));
    o[4] = uint3(as_type<uint2>(0x0123456789abcdeful), 1)[i % 3];
    o[5] = (as_type<uint2>(0x0123456789abcdeful) ^ uint2(5, 6)).y + i;
    o[6] = all(as_type<uint2>(0x0123456789abcdeful) == uint2(0x89abcdef, i));
    o[7] = as_type<int>(ushort2(3, 0x8000)) < int(i) ? 1 : 2;
}

kernel void cr_chosen(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    device uint *o = out + 4 * i;
    o[0] = as_type<uchar4>(0x04030201u)[i & 3];
    o[1] = as_type<ushort4>(0x0004000300020001ul)[i & 3];
    o[2] = as_type<uint>(select(as_type<uchar4>(0x11223344u), uchar4(uchar(i)), i > 3));
    o[3] = as_type<uint>(i & 1 ? as_type<short2>(0x7fff8000u) : short2(short(i)));
}
