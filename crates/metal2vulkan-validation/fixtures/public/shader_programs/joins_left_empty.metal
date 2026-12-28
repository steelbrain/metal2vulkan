// A kernel of four kinds, whose join a path reaches with values it has no use for left out: the
// kinds with a colour join at its packing, the one with a hash comes by it, and all four join at
// the store.
#include <metal_stdlib>
using namespace metal;

struct Pattern {
    uint pitch;
    uint kind;
};

static uint3 color(uint kind, uint2 at) {
    if (kind == 0) {
        return uint3(at.x * 3, at.y * 5, at.x ^ at.y) & 255;
    }
    return uint3(10, 20, 30);
}

static uint texel(uint kind, uint2 at) {
    if (kind == 3) {
        return (at.x * 0x9e3779b1u ^ at.y) * 0x85ebca77u;
    }
    uint3 c = color(kind, at);
    return c.r | c.g << 8 | c.b << 16 | 0xff000000u;
}

kernel void pattern(device uint *texels [[buffer(0)]], constant Pattern &of [[buffer(1)]],
                    uint2 at [[thread_position_in_grid]]) {
    texels[at.y * of.pitch + at.x] = texel(of.kind, at);
}

// The same in a loop, whose first trip alone finds a value no trip before it left.
kernel void rows(device uint *texels [[buffer(0)]], constant Pattern &of [[buffer(1)]],
                 uint2 at [[thread_position_in_grid]]) {
    uint2 last = at;
    uint sum = 0;
    for (uint r = 0; r < 4; r++) {
        uint kind = (of.kind + r * at.y) & 3;
        sum = sum * 5 + texel(kind, last);
        if (kind == 2) {
            continue;
        }
        last = last.yx + kind;
    }
    texels[at.y * of.pitch + at.x] = sum;
}

// A store in each trip, its place joined there too: a trip leaves values of its own empty.
kernel void trips(device uint *texels [[buffer(0)]], constant Pattern &of [[buffer(1)]],
                  uint2 at [[thread_position_in_grid]]) {
    uint2 p = at & 31;
    for (uint r = 0; r < 4; r++) {
        texels[((31 - p.y) * 32 + 31 - p.x) * 4 + r] = texel(of.kind, p);
        p = (p.yx + r) & 31;
    }
}
