// Owned fixture: sums, differences and steps of 64-bit numbers a program holds at their type's ends
// itself: Metal's compiler writes them as saturating calls, as a minimum or a maximum beside a sum or a
// difference, and as a comparison and a choice where the step is one. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void unsigned_steps(constant ulong4 *in [[buffer(0)]], device ulong4 *out [[buffer(1)]],
                           uint at [[thread_position_in_grid]]) {
    ulong4 x = in[2 * at], y = in[2 * at + 1];
    out += 16 * at;
    ulong4 sum = x + y;
    out[0] = select(sum, ulong4(~0ul), sum < x);
    out[1] = max(x, y) - y;
    out[2] = x - min(x, y);
    out[3] = ulong4(x.x > 100 ? x.x - 100 : 0, x.y > 0x100000000ul ? x.y - 0x100000000ul : 0,
                    x.z + y.z < x.z ? ~0ul : x.z + y.z, y.w > x.w ? 0 : x.w - y.w);
    // One more and one less, a lane at a time and four at once.
    out[4] = ulong4(x.x == ~0ul ? ~0ul : x.x + 1, x.y != ~0ul ? x.y + 1 : x.y, x.z == 0 ? 0 : x.z - 1,
                    x.w > 0 ? x.w - 1 : 0);
    out[5] = select(x + 1, ulong4(~0ul), x == ~0ul);
    out[6] = select(x - 1, ulong4(0), x == 0);
    out[7] = x - ulong4(x != 0);
    // A choice of another number is no saturation.
    out[8] = ulong4(x.x + y.x < x.x ? ~1ul : x.x + y.x, x.y == y.y ? ~0ul : x.y + 1,
                    x.z == ~0ul ? 7 : x.z + 1, x.w == 0 ? 7 : x.w - 1);
    // A minimum or a maximum with a constant.
    out[9] = ulong4(max(x.x, 100ul) - 100, x.y - min(x.y, 100ul), min(x.z, ~100ul) + 100,
                    100 - min(x.w, 100ul));
    out[10] = addsat(x, y);
    out[11] = subsat(x, y);
    // A constant of each lane's own and a comparison with it, or with the number beside it.
    const ulong4 c(1, 2, 300, 0x10000000000ul);
    out[12] = select(x + c, ulong4(~0ul), x > ~c);
    out[13] = select(ulong4(0), x - c, x > c);
    out[14] = select(x - c, ulong4(0), x < c);
    out[15] = ulong4(x.x > ~100ul ? ~0ul : x.x + 100, x.y < ~99ul ? x.y + 100 : ~0ul,
                     x.z + y.z < x.z || x.z + y.z < y.z ? ~0ul : x.z + y.z, x.w < 3 ? 0 : x.w - 2);
}

kernel void signed_steps(constant long4 *in [[buffer(0)]], device long4 *out [[buffer(1)]],
                         uint at [[thread_position_in_grid]]) {
    constexpr long least = numeric_limits<long>::min(), most = numeric_limits<long>::max();
    long4 x = in[2 * at], y = in[2 * at + 1];
    out += 7 * at;
    out[0] = select(as_type<long4>(as_type<ulong4>(x) + 1), long4(most), x == most);
    out[1] = select(as_type<long4>(as_type<ulong4>(x) - 1), long4(least), x == least);
    out[2] = long4(min(x.x, most - 100) + 100, max(x.y, least + 100) - 100,
                   x.z > most - 100 ? most : x.z + 100, x.w < least + 100 ? least : x.w - 100);
    out[3] = addsat(x, y);
    out[4] = subsat(x, y);
    const long4 c(1, 2, 300, 0x10000000000);
    out[5] = select(as_type<long4>(as_type<ulong4>(x) + as_type<ulong4>(c)), long4(most), x > most - c);
    out[6] = long4(x.x >= most - 100 ? most : x.x + 100, x.y < most - 100 ? x.y + 100 : most,
                   x.z <= most - 100 ? x.z + 100 : most,
                   x.w > most - (y.w & 255) ? most : x.w + (y.w & 255));
}
