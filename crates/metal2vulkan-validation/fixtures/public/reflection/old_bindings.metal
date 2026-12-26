// Owned fixture: one library's bindings of each kind, whose metadata Apple's compiler writes
// otherwise for a library of an older macOS. `old_bindings_N` are the same source for macOS N.
// Read by the conformance suite's reflection cases. Written for this repository.
#include <metal_stdlib>
using namespace metal;

struct Mixed {
    float4 a;
    packed_float3 b;
    ushort c[3];
    float2x2 m;
};

// Buffers of each address space and access, a plain array, and threadgroup memory.
kernel void ob_buffers(device uint *words [[buffer(0)]], const device Mixed *held [[buffer(1)]],
                       constant Mixed &one [[buffer(2)]], constant uchar *bytes [[buffer(5)]],
                       device atomic_uint *counts [[buffer(6)]],
                       constant float (&table [[buffer(7)]])[6],
                       device Mixed *unread [[buffer(9)]],
                       threadgroup half4 *shared [[threadgroup(0)]],
                       uint i [[thread_position_in_grid]]) {
    shared[i & 1] = half4(held[i].a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&counts[0], bytes[i], memory_order_relaxed);
    words[i] = uint(shared[i & 1].x + table[i % 6] + one.m[0][1]) + one.c[2];
}

// The width of a SIMD-group beside one buffer.
kernel void ob_width(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                     uint width [[thread_execution_width]]) {
    out[i] = width;
}

// Textures of each shape, and samplers.
kernel void ob_textures(texture1d<float> line [[texture(0)]],
                        texture2d<half, access::read> flat [[texture(1)]],
                        texture2d_array<int> layers [[texture(2)]],
                        texture3d<uint> solid [[texture(3)]], texturecube<float> cube [[texture(4)]],
                        depth2d<float> depth [[texture(5)]],
                        texture2d_ms<float> samples [[texture(6)]],
                        texture2d<uint, access::write> written [[texture(8)]],
                        sampler near [[sampler(0)]], sampler compared [[sampler(3)]],
                        uint2 at [[thread_position_in_grid]]) {
    float all = line.read(at.x).x + flat.read(at).y + float(layers.read(at, 1).z) +
                float(solid.read(uint3(at, 0)).w) + samples.read(at, 1).x;
    all += cube.sample(near, float3(1, float2(at)), level(0)).x;
    all += depth.sample_compare(compared, float2(at), 0.5f, level(0));
    written.write(uint4(uint(all)), at);
}

struct VertexIn {
    float4 position [[attribute(0)]];
    ushort2 pair [[attribute(1)]];
    float unread [[attribute(4)]];
};
struct VertexOut {
    float4 position [[position]];
    float2 uv;
    float3 shade [[center_no_perspective]];
    uint flat_word [[flat]];
};

vertex VertexOut ob_vertex(VertexIn in [[stage_in]], constant float4x4 &turn [[buffer(3)]],
                           uint id [[vertex_id]]) {
    VertexOut out;
    out.position = turn * in.position;
    out.uv = float2(in.pair);
    out.shade = in.position.xyz;
    out.flat_word = id;
    return out;
}

struct Colors {
    float4 first [[color(0)]];
    uint second [[color(2)]];
};

fragment Colors ob_fragment(VertexOut in [[stage_in]], texture2d<float> image [[texture(0)]],
                            sampler smooth [[sampler(1)]], constant float4 &tint [[buffer(1)]]) {
    Colors out;
    out.first = image.sample(smooth, in.uv) + float4(in.shade, 1) * tint;
    out.second = in.flat_word;
    return out;
}

#if __METAL_VERSION__ >= 120
constant bool on [[function_constant(0)]];
constant uint count [[function_constant(3)]];
constant bool off = !on;

// Bindings a constant gates, and a constant the body reads.
kernel void ob_gated(device uint *out [[buffer(0)]],
                     constant float *shown [[buffer(1), function_constant(on)]],
                     device float *hidden [[buffer(2), function_constant(off)]],
                     texture2d<float> image [[texture(1), function_constant(on)]],
                     uint i [[thread_position_in_grid]]) {
    out[i] = count;
    if (on) out[i] += uint(shown[i] + image.read(uint2(i, 0)).x);
    if (off) hidden[i] = 1;
}

struct StagedIn {
    float4 first [[attribute(0)]];
    uint second [[attribute(1)]];
};

// A kernel's stage input.
kernel void ob_staged(StagedIn in [[stage_in]], device float4 *out [[buffer(0)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = in.first + float(in.second);
}

struct GatedIn {
    float4 position [[attribute(0)]];
    float4 gated [[attribute(1), function_constant(on)]];
};

// An attribute a constant gates.
vertex float4 ob_gated_vertex(GatedIn in [[stage_in]]) {
    float4 position = in.position;
    if (on) position += in.gated;
    return position;
}
#endif

#if __METAL_VERSION__ >= 200
struct Two {
    device uint *out [[id(0)]];
    constant float *in [[id(1)]];
};

// An argument buffer of two buffers.
kernel void ob_two(constant Two &two [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    two.out[i] = uint(two.in[i]);
}

struct Inner {
    device float *list [[id(0)]];
    texture2d<float> picture [[id(1)]];
};
struct Table {
    device Mixed *mixed [[id(0)]];
    constant uchar *bytes [[id(1)]];
    texture2d<float> image [[id(2)]];
    array<texture2d<half>, 3> many [[id(3)]];
    sampler near [[id(6)]];
    float scale [[id(7)]];
    device void *raw [[id(8)]];
    constant Inner *deep [[id(9)]];
    texture2d<uint, access::write> written [[id(12)]];
    int2 pairs [[id(14)]][2];
    constant void *fixed [[id(16)]];
};

// An argument buffer of a member of each kind, and one a function may write.
kernel void ob_table(constant Table &table [[buffer(0)]], device Two &two [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    float4 sum = table.image.sample(table.near, float2(i), level(0)) * table.scale;
    sum += float4(table.many[i % 3].read(uint2(i, 0)));
    sum += table.deep->list[i] + table.deep->picture.read(uint2(i, 1));
    sum += float(table.bytes[i]) + float(table.pairs[1].y);
    ((device float *)table.raw)[i] = sum.x;
    table.mixed[i].a = sum;
    table.written.write(uint4(sum), uint2(i, 0));
    two.out[i] = i;
}

// Bindings of a fragment function in raster order groups.
fragment float4 ob_ordered(float4 at [[position]], device float4 *sums [[buffer(0), raster_order_group(0)]],
                           texture2d<float, access::read_write> image [[texture(0), raster_order_group(1)]]) {
    sums[0] += at;
    image.write(image.read(uint2(at.xy)) + 1, uint2(at.xy));
    return sums[1];
}
#endif
