// Owned fixture: what an object function and a mesh function read of the resources an encoder binds
// at their own slots, for the conformance suite's `mesh-resources`. Each reads the same six things:
// the first word of its buffer 0 (whose offset the encoder moves after binding it), the word of its
// inline bytes at buffer 1, texel (1, 2) of its texture 0, and the level its texture 1, whose texels
// each hold their level's number, reads at level 3 through its sampler 0 and at levels 0 and 9
// through its sampler 1. The object function hands its words to the mesh function in the payload;
// the mesh function draws them over the left half of the target and its own over the right, and the
// fragment function writes them to an RGBA32Uint attachment. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct ResourcesVertex {
    float4 position [[position]];
};

struct ResourcesPrimitive {
    uint4 read [[flat]];
};

struct ResourcesPayload {
    uint4 read;
};

using ResourcesMesh =
    metal::mesh<ResourcesVertex, ResourcesPrimitive, 8, 4, topology::triangle>;

static uint4 resources_read(constant uint &moved, constant uint &inlined, texture2d<uint> texels,
                            texture2d<float> levels, sampler plain, sampler clamped) {
    float2 at = float2(0.5);
    uint open = uint(levels.sample(plain, at, level(3.0)).x);
    uint low = uint(levels.sample(clamped, at, level(0.0)).x);
    uint high = uint(levels.sample(clamped, at, level(9.0)).x);
    return uint4(moved, inlined, texels.read(uint2(1, 2)).x, open | low << 8 | high << 16);
}

[[object]] void mesh_resources_object(object_data ResourcesPayload &payload [[payload]],
                                      mesh_grid_properties grid,
                                      constant uint &moved [[buffer(0)]],
                                      constant uint &inlined [[buffer(1)]],
                                      texture2d<uint> texels [[texture(0)]],
                                      texture2d<float> levels [[texture(1)]],
                                      sampler plain [[sampler(0)]],
                                      sampler clamped [[sampler(1)]]) {
    payload.read = resources_read(moved, inlined, texels, levels, plain, clamped);
    grid.set_threadgroups_per_grid(uint3(1));
}

// Thread `tid` of 8 places a corner of the half `tid / 4` names, and an index of each triangle.
[[mesh]] void mesh_resources_mesh(ResourcesMesh out,
                                  const object_data ResourcesPayload &payload [[payload]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  constant uint &moved [[buffer(0)]],
                                  constant uint &inlined [[buffer(1)]],
                                  texture2d<uint> texels [[texture(0)]],
                                  texture2d<float> levels [[texture(1)]],
                                  sampler plain [[sampler(0)]],
                                  sampler clamped [[sampler(1)]]) {
    uint half_of = tid / 4;
    uint corner = tid % 4;
    ResourcesVertex v;
    v.position = float4(float(half_of) - 1.0 + float(corner & 1), corner < 2 ? -1.0 : 1.0, 0.5, 1.0);
    out.set_vertex(tid, v);
    if (tid < 4) {
        uint base = 4 * (tid / 2);
        uint odd = tid % 2;
        out.set_index(3 * tid, base + odd);
        out.set_index(3 * tid + 1, base + 1 + 2 * odd);
        out.set_index(3 * tid + 2, base + 2);
        ResourcesPrimitive p;
        p.read = tid < 2 ? payload.read
                         : resources_read(moved, inlined, texels, levels, plain, clamped);
        out.set_primitive(tid, p);
    }
    if (tid == 0) {
        out.set_primitive_count(4);
    }
}

struct ResourcesIn {
    ResourcesVertex v;
    ResourcesPrimitive p;
};

fragment uint4 mesh_resources_fragment(ResourcesIn in [[stage_in]]) {
    return in.p.read;
}
