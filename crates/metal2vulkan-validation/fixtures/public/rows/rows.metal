// Owned fixture: plain 2D textures a texture over a buffer may be the rows of
// (`LoweringInputs::texture_rows`), and the uses that keep a texture its image's.
//
// Rows-capable, each slot read, written or size-queried as a plain 2D texture:
//  * rows_copy: a `read` texture copied to a `write` texture at thread g, and both sizes stored;
//  * rows_read_write: a `read_write` texture of `uint`, each texel incremented in place;
//  * rows_sampled_read: a `sample` texture of `half` read at a level the buffer names, stored;
//  * rows_size: a `sample` texture whose width and height alone are stored.
// Through an argument buffer (its heap):
//  * rows_heap_copy: a 2D texture read and written through its handles;
//  * rows_heap_array_write: the same read beside a write of a 2D array texture through its
//    handle, which only the image serves.
// Image only, each slot sampled, gathered, compared, updated by an atomic, or written at a level:
//  * rows_never_sample, rows_never_gather, rows_never_compare, rows_never_atomic,
//    rows_never_level, rows_never_dynamic_level;
//  * rows_never_shapes: a 1D, 2D array, 3D, cube, multisampled and depth texture, each read.
// Out of bounds, thread i at the coordinate (and level) of p[i]:
//  * rows_oob_read: a `read` texture read at p[i].xy, stored;
//  * rows_oob_sampled_read: a `sample` texture read at p[i].xy and level p[i].z, stored;
//  * rows_oob_write: (1, 2, 3, 4) written to a `write` texture at p[i].xy;
//  * rows_oob_size: a `sample` texture's width and height at level p[i].x, stored.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void rows_copy(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      device uint4 *size [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    dst.write(src.read(gid), gid);
    if (gid.x == 0 && gid.y == 0) {
        size[0] = uint4(src.get_width(), src.get_height(), dst.get_width(), dst.get_height());
    }
}

kernel void rows_read_write(texture2d<uint, access::read_write> t [[texture(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    t.write(t.read(gid) + uint4(1), gid);
}

kernel void rows_sampled_read(texture2d<half> t [[texture(0)]],
                              constant uint &level [[buffer(0)]],
                              device half4 *out [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    out[gid.y * 64 + gid.x] = t.read(gid, level);
}

kernel void rows_size(texture2d<float> t [[texture(0)]], device uint2 *out [[buffer(0)]]) {
    out[0] = uint2(t.get_width(), t.get_height());
}

struct Pair {
    texture2d<float> source;
    texture2d<float, access::write> target;
};

kernel void rows_heap_copy(constant Pair &res [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    res.target.write(res.source.read(gid), gid);
}

struct Layers {
    texture2d<float> source;
    texture2d_array<float, access::write> target;
};

kernel void rows_heap_array_write(constant Layers &res [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    res.target.write(res.source.read(gid), gid, 1);
}

kernel void rows_never_sample(texture2d<float> t [[texture(0)]],
                              sampler s [[sampler(0)]],
                              device float4 *out [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    float2 uv = (float2(gid) + 0.5) / 64.0;
    out[gid.y * 64 + gid.x] = t.sample(s, uv) + t.read(gid);
}

kernel void rows_never_gather(texture2d<float> t [[texture(0)]],
                              sampler s [[sampler(0)]],
                              device float4 *out [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    float2 uv = (float2(gid) + 0.5) / 64.0;
    out[gid.y * 64 + gid.x] = t.gather(s, uv) + t.read(gid);
}

kernel void rows_never_compare(depth2d<float> t [[texture(0)]],
                               sampler s [[sampler(0)]],
                               device float *out [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    float2 uv = (float2(gid) + 0.5) / 64.0;
    out[gid.y * 64 + gid.x] = t.sample_compare(s, uv, 0.5) + t.read(gid);
}

kernel void rows_never_atomic(texture2d<uint, access::read_write> t [[texture(0)]],
                              device uint *out [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    out[gid.y * 64 + gid.x] = t.atomic_fetch_add(gid, 1u).x + t.read(gid).x;
}

kernel void rows_never_level(texture2d<float, access::write> t [[texture(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    t.write(float4(1.0), gid, 1);
}

kernel void rows_never_dynamic_level(texture2d<float, access::write> t [[texture(0)]],
                                     constant uint &level [[buffer(0)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    t.write(float4(1.0), gid, level);
}

kernel void rows_never_shapes(texture1d<float, access::read> line [[texture(0)]],
                              texture2d_array<float, access::read> layers [[texture(1)]],
                              texture3d<float, access::read> volume [[texture(2)]],
                              texturecube<float, access::read> cube [[texture(3)]],
                              texture2d_ms<float, access::read> ms [[texture(4)]],
                              depth2d<float, access::read> depth [[texture(5)]],
                              device float4 *out [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    out[gid.y * 64 + gid.x] = line.read(gid.x) + layers.read(gid, 1) + volume.read(uint3(gid, 1)) +
                              cube.read(gid, 2) + ms.read(gid, 1) + float4(depth.read(gid));
}

kernel void rows_oob_read(texture2d<float, access::read> t [[texture(0)]],
                          device const uint4 *p [[buffer(0)]],
                          device float4 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = t.read(p[i].xy);
}

kernel void rows_oob_sampled_read(texture2d<float> t [[texture(0)]],
                                  device const uint4 *p [[buffer(0)]],
                                  device float4 *out [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
    out[i] = t.read(p[i].xy, p[i].z);
}

kernel void rows_oob_write(texture2d<float, access::write> t [[texture(0)]],
                           device const uint4 *p [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
    t.write(float4(1.0, 2.0, 3.0, 4.0), p[i].xy);
}

kernel void rows_oob_size(texture2d<float> t [[texture(0)]],
                          device const uint4 *p [[buffer(0)]],
                          device uint2 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = uint2(t.get_width(p[i].x), t.get_height(p[i].x));
}
