// Owned fixture: a member a mesh function writes per primitive, read by a fragment function as an
// `interpolant`: at the pixel's center, at the centroid, at a sample and at an offset. One triangle
// covers the target and a smaller one after it its upper left part, each with values of its own, so
// every read of a pixel is its primitive's value.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct MpiVertex {
    float4 position [[position]];
};

struct MpiPrimitive {
    float4 tint [[user(tint)]];
};

using MpiMesh = metal::mesh<MpiVertex, MpiPrimitive, 6, 2, topology::triangle>;

[[mesh]] void mpi_mesh(MpiMesh out) {
    const float2 corners[6] = {float2(-1.0f, 1.0f),  float2(3.0f, 1.0f),  float2(-1.0f, -3.0f),
                               float2(-1.0f, 1.0f),  float2(0.1f, 1.0f),  float2(-1.0f, -0.1f)};
    out.set_primitive_count(2);
    for (uint i = 0u; i < 6u; ++i) {
        out.set_vertex(i, {float4(corners[i], 0.5f, 1.0f)});
        out.set_index(i, uchar(i));
    }
    out.set_primitive(0, {float4(0.1f, 2.5f, -3.0f, 1000.0f)});
    out.set_primitive(1, {float4(7.0f, -0.3f, 0.0f, 65537.0f)});
}

struct MpiIn {
    interpolant<float4, interpolation::perspective> tint [[user(tint)]];
};

fragment float4 mpi_center(MpiIn in [[stage_in]]) {
    return in.tint.interpolate_at_center();
}

// By the pixel's column: the centroid, sample `row`, and an offset of the pixel's own.
fragment float4 mpi_elsewhere(MpiIn in [[stage_in]], float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    switch (at.x % 3u) {
    case 0u:
        return in.tint.interpolate_at_centroid();
    case 1u:
        return in.tint.interpolate_at_sample(at.y);
    default:
        return in.tint.interpolate_at_offset(fract(position.yx * 0.375f));
    }
}
