// Owned fixture: a draw whose vertex function reads a buffer at each of Metal's 31 indices. The three
// vertices cover the target, and the fragment function returns the 31 words folded in order, each
// time 3 times the sum so far plus the next word, so a word read from another's buffer moves it.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct EverySlotOut {
    float4 position [[position]];
    uint sum [[flat]];
};

vertex EverySlotOut ies_vertex(
    constant uint &b0 [[buffer(0)]],
    constant uint &b1 [[buffer(1)]],
    constant uint &b2 [[buffer(2)]],
    constant uint &b3 [[buffer(3)]],
    constant uint &b4 [[buffer(4)]],
    constant uint &b5 [[buffer(5)]],
    constant uint &b6 [[buffer(6)]],
    constant uint &b7 [[buffer(7)]],
    constant uint &b8 [[buffer(8)]],
    constant uint &b9 [[buffer(9)]],
    constant uint &b10 [[buffer(10)]],
    constant uint &b11 [[buffer(11)]],
    constant uint &b12 [[buffer(12)]],
    constant uint &b13 [[buffer(13)]],
    constant uint &b14 [[buffer(14)]],
    constant uint &b15 [[buffer(15)]],
    constant uint &b16 [[buffer(16)]],
    constant uint &b17 [[buffer(17)]],
    constant uint &b18 [[buffer(18)]],
    constant uint &b19 [[buffer(19)]],
    constant uint &b20 [[buffer(20)]],
    constant uint &b21 [[buffer(21)]],
    constant uint &b22 [[buffer(22)]],
    constant uint &b23 [[buffer(23)]],
    constant uint &b24 [[buffer(24)]],
    constant uint &b25 [[buffer(25)]],
    constant uint &b26 [[buffer(26)]],
    constant uint &b27 [[buffer(27)]],
    constant uint &b28 [[buffer(28)]],
    constant uint &b29 [[buffer(29)]],
    constant uint &b30 [[buffer(30)]],
    uint vid [[vertex_id]]) {
    uint sum = 0;
    sum = 3 * sum + b0;
    sum = 3 * sum + b1;
    sum = 3 * sum + b2;
    sum = 3 * sum + b3;
    sum = 3 * sum + b4;
    sum = 3 * sum + b5;
    sum = 3 * sum + b6;
    sum = 3 * sum + b7;
    sum = 3 * sum + b8;
    sum = 3 * sum + b9;
    sum = 3 * sum + b10;
    sum = 3 * sum + b11;
    sum = 3 * sum + b12;
    sum = 3 * sum + b13;
    sum = 3 * sum + b14;
    sum = 3 * sum + b15;
    sum = 3 * sum + b16;
    sum = 3 * sum + b17;
    sum = 3 * sum + b18;
    sum = 3 * sum + b19;
    sum = 3 * sum + b20;
    sum = 3 * sum + b21;
    sum = 3 * sum + b22;
    sum = 3 * sum + b23;
    sum = 3 * sum + b24;
    sum = 3 * sum + b25;
    sum = 3 * sum + b26;
    sum = 3 * sum + b27;
    sum = 3 * sum + b28;
    sum = 3 * sum + b29;
    sum = 3 * sum + b30;
    EverySlotOut out;
    out.position = float4(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0, 0.0, 1.0);
    out.sum = sum;
    return out;
}

fragment uint4 ies_fragment(EverySlotOut in [[stage_in]]) {
    return uint4(in.sum, in.sum >> 8, 7, 1);
}
