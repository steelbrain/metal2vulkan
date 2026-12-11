// Owned fixture: a struct that holds a texture, chosen at run time between two such structs
// (`cond ? a : b`), in two shapes. Loop-free.
// - stp_members: the two structs are members of a constant argument buffer (`set.second`,
//   `set.first`).
// - stp_helpers: the two structs are what a helper the compiler keeps out of line returns, one call
//   per side, each from one member's texture and scale.
// Thread t takes the second struct for an odd t and the first for an even t, reads texel
// (t >> 1, 0) of the chosen struct's texture, and writes its red channel times the struct's scale
// (doubled by the helper in stp_helpers) plus the texture's width.
#include <metal_stdlib>
using namespace metal;

struct Pack {
    texture2d<float> image;
    float scale;
};

struct PackSet {
    Pack first;
    Pack second;
};

__attribute__((noinline)) static Pack stp_make(texture2d<float> image, float scale) {
    return Pack{image, scale * 2.0f};
}

kernel void stp_members(constant PackSet &set [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    Pack p = (t & 1u) ? set.second : set.first;
    out[t] = p.image.read(uint2(t >> 1, 0u)).x * p.scale + float(p.image.get_width());
}

kernel void stp_helpers(constant PackSet &set [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    Pack p = (t & 1u) ? stp_make(set.second.image, set.second.scale)
                      : stp_make(set.first.image, set.first.scale);
    out[t] = p.image.read(uint2(t >> 1, 0u)).x * p.scale + float(p.image.get_width());
}
