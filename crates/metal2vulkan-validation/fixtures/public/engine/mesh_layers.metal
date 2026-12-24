// Owned fixture: a mesh function each of whose threadgroups draws one triangle over the whole
// target into a layer of its own, for the conformance suite's `draw-facts-mesh-layers`: threadgroup
// `g` of a grid of `n` writes `[[render_target_array_index]]` `n - 1 - g`. The fragment function
// writes the threadgroup's number from 1 and the layer it reads. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct LayeredVertex {
    float4 position [[position]];
};

struct LayeredPrimitive {
    uint group [[flat]];
    uint layer [[render_target_array_index]];
};

[[mesh]] void mesh_layers(
    metal::mesh<LayeredVertex, LayeredPrimitive, 3, 1, topology::triangle> out,
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]]) {
    LayeredVertex v;
    v.position = float4(tid == 1 ? 3.0 : -1.0, tid == 2 ? 3.0 : -1.0, 0.5, 1.0);
    out.set_vertex(tid, v);
    out.set_index(tid, tid);
    if (tid == 0) {
        LayeredPrimitive p;
        p.group = group;
        p.layer = groups - 1 - group;
        out.set_primitive(0, p);
        out.set_primitive_count(1);
    }
}

struct LayeredIn {
    uint group [[flat]];
};

fragment uint4 mesh_layers_fragment(LayeredIn in [[stage_in]],
                                    uint layer [[render_target_array_index]]) {
    return uint4(in.group + 1, layer, 0, 1);
}
