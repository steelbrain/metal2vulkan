// metal-std: macos-metal2.0
// metal-macos-min: 10.13
// Owned fixture: `extract_bits`, `insert_bits` and `reverse_bits` as Metal 1.2 and 2.0 compile
// them, to calls of runtime routines (`___metal_extract_bits_int32`) where later versions call
// `air.extract_bits.s.i32`: one lane count of each of the six integer types. Thread `i` reads two
// words of four lanes and a pair that picks the field, always inside the type's width, and writes
// the three answers of each type, widened to `uint4`. Written for this repository; no third-party
// source. Loop-free.
#include <metal_stdlib>
using namespace metal;

static uint4 wide(int v) { return uint4(uint(v), 0, 0, 0); }
static uint4 wide(short2 v) { return uint4(uint2(int2(v)), 0, 0); }
static uint4 wide(char3 v) { return uint4(uint3(int3(v)), 0); }
static uint4 wide(uint4 v) { return v; }
static uint4 wide(ushort v) { return uint4(uint(v), 0, 0, 0); }
static uint4 wide(uchar2 v) { return uint4(uint2(v), 0, 0); }

// The answers of `x` and `y` of one type, `width` bits a lane: a field of `pick.y % (width + 1 -
// offset)` bits from bit `offset = pick.x % (width + 1)`, so the empty and the whole field too.
template <typename T>
static void answers(T x, T y, uint2 pick, uint width, device uint4 *o) {
    uint offset = pick.x % (width + 1);
    uint bits = pick.y % (width + 1 - offset);
    o[0] = wide(extract_bits(x, offset, bits));
    o[1] = wide(insert_bits(x, y, offset, bits));
    o[2] = wide(reverse_bits(x));
}

kernel void bits_routines(device const uint4 *a [[buffer(0)]],
                          device const uint2 *picks [[buffer(1)]],
                          device uint4 *o [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    uint4 x = a[2 * i], y = a[2 * i + 1];
    uint2 pick = picks[i];
    device uint4 *at = o + 18 * i;
    answers(int(x.x), int(y.x), pick, 32, at);
    answers(short2(x.xy), short2(y.xy), pick, 16, at + 3);
    answers(char3(x.xyz), char3(y.xyz), pick, 8, at + 6);
    answers(x, y, pick, 32, at + 9);
    answers(ushort(x.x), ushort(y.x), pick, 16, at + 12);
    answers(uchar2(x.xy), uchar2(y.xy), pick, 8, at + 15);
}
