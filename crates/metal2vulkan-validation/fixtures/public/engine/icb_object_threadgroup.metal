// Owned fixture: a mesh render pipeline whose object function has threadgroup memory arguments 0
// and 1, for the lengths an executed indirect command's mesh draw runs it with. Words 2 and 3 of
// object buffer 0 say how many words of each its command gives. Its thread 0 writes every word of
// both, a[i] = 1 + i and b[i] = 1000 + 3 * i, then adds up a into word 0 of the buffer and b into
// word 1: a length that is not the command's puts one array over the other. It launches no mesh
// threadgroup. Each loop is bounded by 256 words.
#include <metal_stdlib>
using namespace metal;

struct Payload {
    uint unused;
};

struct ObjectTgVertex {
    float4 position [[position]];
};

using ObjectTgMesh = metal::mesh<ObjectTgVertex, void, 3, 1, topology::triangle>;

[[object]] void icb_object_threadgroup_object(object_data Payload &payload [[payload]],
                                              mesh_grid_properties grid,
                                              device uint *out [[buffer(0)]],
                                              threadgroup uint *a [[threadgroup(0)]],
                                              threadgroup uint *b [[threadgroup(1)]],
                                              uint index [[thread_index_in_threadgroup]]) {
    if (index == 0) {
        uint first = min(out[2], 256u), second = min(out[3], 256u);
        for (uint i = 0; i < first; i++) {
            a[i] = 1 + i;
        }
        for (uint i = 0; i < second; i++) {
            b[i] = 1000 + 3 * i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sums[2] = {0, 0};
        for (uint i = 0; i < first; i++) {
            sums[0] += a[i];
        }
        for (uint i = 0; i < second; i++) {
            sums[1] += b[i];
        }
        out[0] = sums[0];
        out[1] = sums[1];
    }
    grid.set_threadgroups_per_grid(uint3(0, 0, 0));
}

[[mesh]] void icb_object_threadgroup_mesh(ObjectTgMesh output) {
}

fragment uint4 icb_object_threadgroup_fragment() {
    return uint4(1);
}
