// Owned fixture: the same four lines drawn by a vertex function and by a mesh function of
// `topology::line`, whose pixels one line rule makes equal. Buffer 0 holds the lines' ends in clip
// space, two a line, and each function gives an end its line's number, from 1; the fragment
// function writes that number to an RGBA32Uint attachment. The mesh threadgroup has 8 threads, one
// an end. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct LineEnd {
    float4 position [[position]];
    uint4 line [[flat]];
};

static LineEnd line_end(constant float2 *ends, uint at) {
    LineEnd end;
    end.position = float4(ends[at], 0.5, 1.0);
    end.line = uint4(at / 2 + 1);
    return end;
}

vertex LineEnd mesh_lines_vertex(uint at [[vertex_id]], constant float2 *ends [[buffer(0)]]) {
    return line_end(ends, at);
}

using LinesMesh = metal::mesh<LineEnd, void, 8, 4, topology::line>;

[[mesh]] void mesh_lines_mesh(LinesMesh out,
                              uint tid [[thread_index_in_threadgroup]],
                              constant float2 *ends [[buffer(0)]]) {
    out.set_vertex(tid, line_end(ends, tid));
    out.set_index(tid, tid);
    if (tid == 0) {
        out.set_primitive_count(4);
    }
}

fragment uint4 mesh_lines_fragment(LineEnd in [[stage_in]]) {
    return in.line;
}
