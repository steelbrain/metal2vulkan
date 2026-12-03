// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: Metal 4.1's `sparse_read(sampler s, coord, offset, lod)` (MSL 4.1 §6.13), a read
// through a sampler whose `{T, i8}` status word the function observes through
// `sparse_color<T>::resident()`. Thread i reads a texture2d<float> at p[i] (x, y, then the level)
// through four constexpr samplers, clamp_to_edge, clamp_to_zero, clamp_to_border (opaque white)
// and repeat, and stores each read's colour's words, then the four residencies (1 for resident).
// The case model binds ordinary (non-sparse) textures only, so the reading is what Metal reports
// for them. Loop-free.
#include <metal_stdlib>
using namespace metal;

constexpr sampler edge(address::clamp_to_edge);
constexpr sampler zero(address::clamp_to_zero);
constexpr sampler white(address::clamp_to_border, border_color::opaque_white);
constexpr sampler wrap(address::repeat);

kernel void a2_sparse_read_through(texture2d<float, access::read> t [[texture(0)]],
                                   device const int4 *p [[buffer(0)]],
                                   device uint4 *out [[buffer(1)]],
                                   uint i [[thread_position_in_grid]])
{
    int2 c = p[i].xy;
    uint lod = uint(p[i].z);
    sparse_color<float4> e = t.sparse_read(edge, c, int2(0), lod);
    sparse_color<float4> z = t.sparse_read(zero, c, int2(0), lod);
    sparse_color<float4> w = t.sparse_read(white, c, int2(0), lod);
    sparse_color<float4> r = t.sparse_read(wrap, c, int2(0), lod);
    out[5 * i + 0] = as_type<uint4>(e.value());
    out[5 * i + 1] = as_type<uint4>(z.value());
    out[5 * i + 2] = as_type<uint4>(w.value());
    out[5 * i + 3] = as_type<uint4>(r.value());
    out[5 * i + 4] = uint4(e.resident() ? 1u : 0u, z.resident() ? 1u : 0u,
                           w.resident() ? 1u : 0u, r.resident() ? 1u : 0u);
}
