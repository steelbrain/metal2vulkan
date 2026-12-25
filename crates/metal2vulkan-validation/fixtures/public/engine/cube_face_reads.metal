// Owned MSL: kernels that read a cube or a cube array by face, cube and level, colour and depth.
//
// Thread `i` reads at the operands of the `i`th 32 bytes of buffer 0, (x, y, face, level) and
// (cube, 0, 0, 0), and stores the texel to the `i`th 16 bytes of buffer 1, a depth in the first of
// its four words and zeros in the rest. Every read is one Metal defines or one outside the
// texture. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct CfrAt {
    uint4 place;
    uint4 cube;
};

kernel void cfr_float(texturecube<float, access::read> t [[texture(0)]],
                      const device CfrAt *at [[buffer(0)]],
                      device float4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    uint4 p = at[i].place;
    out[i] = t.read(p.xy, p.z, p.w);
}

kernel void cfr_uint(texturecube<uint, access::read> t [[texture(0)]],
                     const device CfrAt *at [[buffer(0)]],
                     device uint4 *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    uint4 p = at[i].place;
    out[i] = t.read(p.xy, p.z, p.w);
}

kernel void cfr_int_array(texturecube_array<int, access::read> t [[texture(0)]],
                          const device CfrAt *at [[buffer(0)]],
                          device int4 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    uint4 p = at[i].place;
    out[i] = t.read(p.xy, p.z, at[i].cube.x, p.w);
}

kernel void cfr_depth(depthcube<float, access::read> t [[texture(0)]],
                      const device CfrAt *at [[buffer(0)]],
                      device float4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    uint4 p = at[i].place;
    out[i] = float4(t.read(p.xy, p.z, p.w), 0.0f, 0.0f, 0.0f);
}

kernel void cfr_depth_array(depthcube_array<float, access::read> t [[texture(0)]],
                            const device CfrAt *at [[buffer(0)]],
                            device float4 *out [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    uint4 p = at[i].place;
    out[i] = float4(t.read(p.xy, p.z, at[i].cube.x, p.w), 0.0f, 0.0f, 0.0f);
}
