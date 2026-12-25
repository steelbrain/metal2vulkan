// Owned MSL: kernels that take a texture's texels as the words they are.
//
// `txw_fill` puts `word 0 of buffer 0 + 7 * i` in texel `i` of a texture buffer. `txw_change` stores texel `i` of a texture buffer to word `i` of buffer 1, and puts
// `3 * texel + i + word 0 of buffer 0` in its place. `txw_read` stores the first two channels of
// each texel of a 2D texture of unsigned integers to buffer 1, eight texels a row. Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void txw_fill(texture_buffer<uint, access::write> t [[texture(0)]],
                     const device uint *base [[buffer(0)]],
                     uint i [[thread_position_in_grid]]) {
    t.write(uint4(base[0] + 7 * i, 0, 0, 1), i);
}

kernel void txw_change(texture_buffer<uint, access::read_write> t [[texture(0)]],
                       const device uint *base [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    uint held = t.read(i).x;
    out[i] = held;
    t.write(uint4(held * 3 + i + base[0], 0, 0, 1), i);
}

kernel void txw_read(texture2d<uint, access::read> t [[texture(0)]],
                     device uint2 *out [[buffer(1)]],
                     uint2 at [[thread_position_in_grid]]) {
    out[at.y * 8 + at.x] = t.read(at).xy;
}
