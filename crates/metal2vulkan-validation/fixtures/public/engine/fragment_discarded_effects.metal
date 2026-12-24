// Owned fixture: what a fragment function that called `discard_fragment` still does to memory.
// `keep` holds a word for each pixel of a 4 by 4 tile, and a pixel whose word is 0 is discarded,
// so a quad holds kept and discarded pixels side by side. Metal drops every store, atomic and
// texture write a fragment makes after its discard, and keeps those it made before.
//
// - fde_store: one store after the discard.
// - fde_before: a store before the discard, another after it.
// - fde_atomic: two atomic adds after the discard, their words shared by the pixels of a column.
// - fde_loop: the stores of a loop of `count` steps after the discard.
// - fde_copy: a struct copied from one buffer to another after the discard, through a function.
// - fde_texture: a texture write after the discard.
// - fde_nested: a discard inside a called function, in one arm of a branch, then a store both arms
//   reach.
//
// Each returns the pixel's index and 1 to a `RGBA32Uint` target of 16 texels a row. Every loop is
// bounded by `count`, which a run sets.
#include <metal_stdlib>
using namespace metal;

struct FdeVaryings {
    float4 position [[position]];
};

vertex FdeVaryings fde_vertex(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    FdeVaryings out;
    out.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return out;
}

static uint fde_pixel(FdeVaryings in) {
    uint2 p = uint2(in.position.xy);
    return p.y * 16u + p.x;
}

static bool fde_kept(FdeVaryings in, constant uint *keep) {
    uint2 p = uint2(in.position.xy) & 3u;
    return keep[p.y * 4u + p.x] != 0u;
}

fragment uint4 fde_store(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                         device uint *out [[buffer(1)]]) {
    uint at = fde_pixel(in);
    if (!fde_kept(in, keep)) {
        discard_fragment();
    }
    out[at] = at * 3u + 1u;
    return uint4(at, 1u, 1u, 1u);
}

fragment uint4 fde_before(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                          device uint2 *out [[buffer(1)]]) {
    uint at = fde_pixel(in);
    out[at].x = at + 100u;
    if (!fde_kept(in, keep)) {
        discard_fragment();
    }
    out[at].y = at + 200u;
    return uint4(at, 1u, 1u, 1u);
}

fragment uint4 fde_atomic(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                          device atomic_uint *sums [[buffer(1)]]) {
    uint at = fde_pixel(in);
    if (!fde_kept(in, keep)) {
        discard_fragment();
    }
    atomic_fetch_add_explicit(&sums[at & 15u], at + 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&sums[16u + (at & 15u)], 1u, memory_order_relaxed);
    return uint4(at, 1u, 1u, 1u);
}

fragment uint4 fde_loop(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                        device uint *out [[buffer(1)]], constant uint &count [[buffer(2)]]) {
    uint at = fde_pixel(in);
    if (!fde_kept(in, keep)) {
        discard_fragment();
    }
    for (uint i = 0u; i < min(count, 4u); i++) {
        out[at * 4u + i] = at + i * 1000u;
    }
    return uint4(at, 1u, 1u, 1u);
}

struct FdePair {
    uint4 a;
    uint4 b;
};

static void fde_copy_pair(device const FdePair *from, device FdePair *to) {
    *to = *from;
}

fragment uint4 fde_copy(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                        device FdePair *out [[buffer(1)]],
                        device const FdePair *pairs [[buffer(2)]]) {
    uint at = fde_pixel(in);
    if (!fde_kept(in, keep)) {
        discard_fragment();
    }
    fde_copy_pair(&pairs[at & 3u], &out[at]);
    return uint4(at, 1u, 1u, 1u);
}

fragment uint4 fde_texture(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                           texture2d<uint, access::write> out [[texture(0)]]) {
    uint at = fde_pixel(in);
    if (!fde_kept(in, keep)) {
        discard_fragment();
    }
    out.write(uint4(at, at + 1u, at + 2u, at + 3u), uint2(in.position.xy));
    return uint4(at, 1u, 1u, 1u);
}

__attribute__((noinline)) static uint fde_drop(uint kept) {
    if (kept == 0u) {
        discard_fragment();
    }
    return kept + 5u;
}

fragment uint4 fde_nested(FdeVaryings in [[stage_in]], constant uint *keep [[buffer(0)]],
                          device uint *out [[buffer(1)]]) {
    uint at = fde_pixel(in);
    uint value = 9u;
    if ((at & 1u) != 0u) {
        value = fde_drop(uint(fde_kept(in, keep)));
    }
    out[at] = value + at * 16u;
    return uint4(at, value, 1u, 1u);
}
