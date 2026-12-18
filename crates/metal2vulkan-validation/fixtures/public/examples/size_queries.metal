// Owned fixture: functions that ask texture 0 its width, height, depth, array length, level count
// or sample count and read none of its texels, for the runtime lane's test of a slot a function
// only queries, bound to the attachment its pass renders, and the translator's test that such a
// slot's interface entry has no access. Written from scratch for this repository;
// `scripts/regen-air-fixtures/regen-air-fixtures.sh --dir examples size_queries` compiles it. No
// translator sweep reads this directory.
#include <metal_stdlib>
using namespace metal;

struct SizeVaryings {
    float4 position [[position]];
    float4 color [[flat]];
};

constant float2 size_corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };

// A texture's width, height and level count as a colour, each in steps of 1/255, alpha 1.
static float4 size_color(texture2d<float> t) {
    return float4(float(t.get_width()), float(t.get_height()), float(t.get_num_mip_levels()),
                  255.0) / 255.0;
}

// The triangle over the target, its colour texture 0's sizes.
vertex SizeVaryings size_vertex(texture2d<float> t [[texture(0)]], uint id [[vertex_id]]) {
    SizeVaryings out;
    out.position = float4(size_corners[id], 0.0, 1.0);
    out.color = size_color(t);
    return out;
}

// The triangle over the target, its colour transparent black.
vertex SizeVaryings corner_vertex(uint id [[vertex_id]]) {
    SizeVaryings out;
    out.position = float4(size_corners[id], 0.0, 1.0);
    out.color = float4(0.0);
    return out;
}

// The vertex colour.
fragment float4 seen_fragment(SizeVaryings in [[stage_in]]) {
    return in.color;
}

// Texture 0's sizes.
fragment float4 size_fragment(texture2d<float> t [[texture(0)]]) {
    return size_color(t);
}

struct SizePayload {
    uint width;
};

// One mesh threadgroup, its payload texture 0's width.
[[object]] void size_object(object_data SizePayload &payload [[payload]],
                            mesh_grid_properties grid,
                            uint index [[thread_index_in_threadgroup]],
                            texture2d<float> t [[texture(0)]]) {
    if (index == 0) {
        payload.width = t.get_width();
        grid.set_threadgroups_per_grid(uint3(1, 1, 1));
    }
}

using SizeTriangle = metal::mesh<SizeVaryings, void, 3, 1, topology::triangle>;

// One triangle over the target, from thread 0: its colour the payload's width, texture 0's height
// and level count.
[[mesh]] void size_mesh(SizeTriangle out, const object_data SizePayload &payload [[payload]],
                        uint index [[thread_index_in_threadgroup]],
                        texture2d<float> t [[texture(0)]]) {
    if (index == 0) {
        out.set_primitive_count(1);
        float4 color = float4(float(payload.width), float(t.get_height()),
                              float(t.get_num_mip_levels()), 255.0) / 255.0;
        for (uint i = 0; i < 3; i++) {
            SizeVaryings v;
            v.position = float4(size_corners[i], 0.0, 1.0);
            v.color = color;
            out.set_vertex(i, v);
            out.set_index(i, i);
        }
    }
}

// A 2D texture's width, height and level count.
kernel void query_2d(texture2d<float> t [[texture(0)]], device uint4 *out [[buffer(0)]]) {
    out[0] = uint4(t.get_width(), t.get_height(), t.get_num_mip_levels(), 0);
}

// A 3D texture's depth.
kernel void query_3d(texture3d<float> t [[texture(0)]], device uint *out [[buffer(0)]]) {
    out[0] = t.get_depth();
}

// A 2D array texture's array length.
kernel void query_array(texture2d_array<float> t [[texture(0)]], device uint *out [[buffer(0)]]) {
    out[0] = t.get_array_size();
}

// A 2D multisample texture's sample count.
kernel void query_samples(texture2d_ms<float> t [[texture(0)]], device uint *out [[buffer(0)]]) {
    out[0] = t.get_num_samples();
}

// A read-write 2D texture's width and level count.
kernel void query_read_write(texture2d<float, access::read_write> t [[texture(0)]],
                             device uint *out [[buffer(0)]]) {
    out[0] = t.get_width() + t.get_num_mip_levels();
}
