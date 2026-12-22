// metal-std: macos-metal2.1
// metal-macos-min: 10.14
// Owned fixture: `simd_vote` and `quad_vote`'s `all()` and `any()` of a mask that is no ballot of
// the calling group: a mask with bits past the group's threads, with the absent threads' bits
// clear, of one thread. Each thread asks both of eight masks in both groups, first with every
// thread of its group running, then in a branch only the threads whose flag is set take. Bits 0 to
// 7 of a word are the simdgroup's `all()` of each mask, 8 to 15 its `any()`, 16 to 23 the quad's
// `all()`, 24 to 31 its `any()`. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The answers to mask `k`, its low word first.
static uint ask(uint2 mask, uint k) {
    simd_vote simd(simd_vote::vote_t(mask.x) | simd_vote::vote_t(mask.y) << 32);
    quad_vote quad(quad_vote::vote_t(mask.x));
    return uint(simd.all()) << k | uint(simd.any()) << (8 + k) | uint(quad.all()) << (16 + k) |
           uint(quad.any()) << (24 + k);
}

static uint votes(device const uint2 *masks) {
    return ask(masks[0], 0) | ask(masks[1], 1) | ask(masks[2], 2) | ask(masks[3], 3) |
           ask(masks[4], 4) | ask(masks[5], 5) | ask(masks[6], 6) | ask(masks[7], 7);
}

kernel void simd_votes(device const uint2 *masks [[buffer(0)]],
                       device const uint *flags [[buffer(1)]],
                       device uint2 *o [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    uint2 r = uint2(votes(masks), 0);
    if (flags[i] != 0) {
        r.y = votes(masks);
    }
    o[i] = r;
}
