// Owned fixture: a layer a mesh or a vertex function chooses, the last texel of a long texture
// buffer, thirty varyings, private and threadgroup memory of object and mesh functions, and a
// vertex function of fourteen buffers. Read by the conformance suite's `device_counts` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
};

struct Layer {
    uint layer [[render_target_array_index]];
};

static float4 corner(uint at) {
    return float4(at == 1 ? 3.0f : -1.0f, at == 2 ? -3.0f : 1.0f, 0.5f, 1.0f);
}

using LayerMesh = metal::mesh<Corner, Layer, 3, 1, topology::triangle>;

// A triangle over the whole of the layer the threadgroup's place in the grid names.
[[mesh]] void dc_layer_mesh(LayerMesh out, uint at [[threadgroup_position_in_grid]]) {
    out.set_primitive_count(1);
    out.set_primitive(0, {at});
    for (uint i = 0; i < 3; i++) {
        out.set_vertex(i, {corner(i)});
        out.set_index(i, uchar(i));
    }
}

struct Layered {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
};

// The same triangle, over the layer the instance names.
vertex Layered dc_layer_vertex(uint at [[vertex_id]], uint instance [[instance_id]]) {
    return {corner(at), instance};
}

fragment uint4 dc_layer(uint layer [[render_target_array_index]]) {
    return uint4(100 + layer, layer & 7, 1, 2);
}

// The texel each place names, written with the place's low byte plus its index.
kernel void dc_texels(texture_buffer<uint, access::write> texels [[texture(0)]],
                      device const uint *places [[buffer(0)]],
                      device uint *width [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    texels.write(uint4((places[at] + 7 * at) & 255), places[at]);
    if (at == 0) {
        *width = texels.get_width();
    }
}

// Thirty vectors, whose 120 components are four short of the most Metal passes.
struct Wide {
    float4 position [[position]];
    float4 v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19;
    float4 v20, v21, v22, v23, v24, v25, v26, v27, v28, v29;
};

vertex Wide dc_wide_vertex(uint at [[vertex_id]], constant float4 *held [[buffer(0)]]) {
    return {corner(at), held[0], held[1], held[2], held[3], held[4], held[5], held[6], held[7],
            held[8], held[9], held[10], held[11], held[12], held[13], held[14], held[15], held[16],
            held[17], held[18], held[19], held[20], held[21], held[22], held[23], held[24],
            held[25], held[26], held[27], held[28], held[29]};
}

// Each vector weighed by its place, so that one in another's place shows.
fragment float4 dc_wide(Wide in [[stage_in]]) {
    const float4 held[30] = {in.v0, in.v1, in.v2, in.v3, in.v4, in.v5, in.v6, in.v7, in.v8, in.v9,
                             in.v10, in.v11, in.v12, in.v13, in.v14, in.v15, in.v16, in.v17,
                             in.v18, in.v19, in.v20, in.v21, in.v22, in.v23, in.v24, in.v25,
                             in.v26, in.v27, in.v28, in.v29};
    float4 sum = 0.0f;
    for (uint at = 0; at < 30; at++) {
        sum += float(at + 1) * round(held[at]);
    }
    return sum;
}

struct Nothing {
    uint word;
};

// 20 KiB of a thread's own memory, written whole and read at places the seed names.
static uint private_words(uint seed, uint lane) {
    uint held[5120];
    for (uint at = 0; at < 5120; at++) {
        held[at] = (at * 2654435761u) ^ (seed + lane);
    }
    uint sum = 0;
    for (uint step = 0; step < 64; step++) {
        uint place = (seed * (step * 131 + 1) + sum) % 5120;
        sum = sum * 31 + held[place];
        held[place] = sum;
    }
    return sum;
}

[[object, max_total_threads_per_threadgroup(4)]]
void dc_private_object(object_data Nothing &payload [[payload]], mesh_grid_properties grid,
                       constant uint &seed [[buffer(0)]], device uint *out [[buffer(1)]],
                       uint lane [[thread_index_in_threadgroup]]) {
    out[lane] = private_words(seed, lane);
    if (lane == 0) {
        payload.word = 0;
        grid.set_threadgroups_per_grid(uint3(0));
    }
}

using None = metal::mesh<Corner, void, 3, 1, topology::triangle>;

[[mesh, max_total_threads_per_threadgroup(4)]]
void dc_private_mesh(None out_mesh, constant uint &seed [[buffer(0)]],
                     device uint *out [[buffer(1)]], uint lane [[thread_index_in_threadgroup]]) {
    out[lane] = private_words(seed, lane);
    out_mesh.set_primitive_count(0);
}

// 30 KiB of threadgroup memory: each of four threads writes a quarter, and reads the next one's.
[[mesh, max_total_threads_per_threadgroup(4)]]
void dc_shared_mesh(None out_mesh, constant uint &seed [[buffer(0)]],
                    device uint *out [[buffer(1)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint held[7680];
    for (uint at = 0; at < 1920; at++) {
        held[lane * 1920 + at] = seed * at + lane;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    for (uint at = 0; at < 1920; at++) {
        sum = sum * 31 + held[((lane + 1) & 3) * 1920 + at];
    }
    out[lane] = sum;
    out_mesh.set_primitive_count(0);
}

[[mesh]] void dc_no_mesh(None out) {
    out.set_primitive_count(0);
}

// The place of a triangle of fourteen buffers' sums, a word each.
vertex Layered dc_many_buffers(uint at [[vertex_id]], device const uint *b0 [[buffer(0)]],
                               device const uint *b1 [[buffer(1)]], device const uint *b2 [[buffer(2)]],
                               device const uint *b3 [[buffer(3)]], device const uint *b4 [[buffer(4)]],
                               device const uint *b5 [[buffer(5)]], device const uint *b6 [[buffer(6)]],
                               device const uint *b7 [[buffer(7)]], device const uint *b8 [[buffer(8)]],
                               device const uint *b9 [[buffer(9)]],
                               device const uint *b10 [[buffer(10)]],
                               device const uint *b11 [[buffer(11)]],
                               device const uint *b12 [[buffer(12)]],
                               device const uint *b13 [[buffer(13)]]) {
    uint sum = b0[at] + 2 * b1[at] + 3 * b2[at] + 4 * b3[at] + 5 * b4[at] + 6 * b5[at] +
               7 * b6[at] + 8 * b7[at] + 9 * b8[at] + 10 * b9[at] + 11 * b10[at] + 12 * b11[at] +
               13 * b12[at] + 14 * b13[at];
    return {corner(at), sum % 5};
}
