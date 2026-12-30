// Owned fixture: what object and mesh functions read of the threadgroup their draw states and of
// their amplification: `[[dispatch_threads_per_threadgroup]]`, `[[dispatch_simdgroups_per_threadgroup]]`,
// `[[dispatch_quadgroups_per_threadgroup]]` and `[[amplification_count]]`, as arguments of 32 and of
// 16 bits and, but for the last, as program-scope variables. The first thread of each threadgroup
// writes one record: an object threadgroup at its linear index, a mesh threadgroup past the first
// 16. The object threadgroup 0 launches two mesh threadgroups, any other none, and no mesh has a
// primitive. Written for this repository; no third-party source. No translator sweep reads this
// directory. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct SizesVertex {
    float4 position [[position]];
};

using SizesMesh = metal::mesh<SizesVertex, void, 3, 1, topology::triangle>;

// The dispatch's threads along x, y and z and its simdgroups; then its quadgroups, the
// amplification count, and the threads of this threadgroup, its x along the low half of a word.
struct SizesRecord {
    uint4 dispatch;
    uint4 rest;
};

constant uint mesh_records = 16;

uint3 global_threads [[dispatch_threads_per_threadgroup]];
uint global_simdgroups [[dispatch_simdgroups_per_threadgroup]];
uint global_quadgroups [[dispatch_quadgroups_per_threadgroup]];

static SizesRecord record_of(uint3 threads, uint simdgroups, uint quadgroups, uint views, uint3 live) {
    return SizesRecord{uint4(threads, simdgroups),
                       uint4(quadgroups, views, live.x | (live.y << 16), live.z)};
}

static uint linear_index(uint3 group, uint3 groups) {
    return group.x + groups.x * (group.y + groups.y * group.z);
}

static uint3 launched_by(uint linear) {
    return uint3(linear == 0 ? 2 : 0, 1, 1);
}

[[object]] void sizes_object(mesh_grid_properties grid,
                             device SizesRecord* out [[buffer(0)]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint3 groups [[threadgroups_per_grid]],
                             uint3 live [[threads_per_threadgroup]],
                             uint3 threads [[dispatch_threads_per_threadgroup]],
                             uint simdgroups [[dispatch_simdgroups_per_threadgroup]],
                             uint quadgroups [[dispatch_quadgroups_per_threadgroup]],
                             uint views [[amplification_count]]) {
    if (thread_index == 0) {
        uint linear = linear_index(group, groups);
        out[linear] = record_of(threads, simdgroups, quadgroups, views, live);
        grid.set_threadgroups_per_grid(launched_by(linear));
    }
}

[[object]] void sizes_object_ushort(mesh_grid_properties grid,
                                    device SizesRecord* out [[buffer(0)]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint3 groups [[threadgroups_per_grid]],
                                    uint3 live [[threads_per_threadgroup]],
                                    ushort3 threads [[dispatch_threads_per_threadgroup]],
                                    ushort simdgroups [[dispatch_simdgroups_per_threadgroup]],
                                    ushort quadgroups [[dispatch_quadgroups_per_threadgroup]],
                                    ushort views [[amplification_count]]) {
    if (thread_index == 0) {
        uint linear = linear_index(group, groups);
        out[linear] = record_of(uint3(threads), simdgroups, quadgroups, views, live);
        grid.set_threadgroups_per_grid(launched_by(linear));
    }
}

[[object]] void sizes_object_global(mesh_grid_properties grid,
                                    device SizesRecord* out [[buffer(0)]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint3 groups [[threadgroups_per_grid]],
                                    uint3 live [[threads_per_threadgroup]]) {
    if (thread_index == 0) {
        uint linear = linear_index(group, groups);
        out[linear] = record_of(global_threads, global_simdgroups, global_quadgroups, 0, live);
        grid.set_threadgroups_per_grid(launched_by(linear));
    }
}

[[mesh]] void sizes_mesh(SizesMesh out_mesh,
                         device SizesRecord* out [[buffer(0)]],
                         uint thread_index [[thread_index_in_threadgroup]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 live [[threads_per_threadgroup]],
                         uint3 threads [[dispatch_threads_per_threadgroup]],
                         uint simdgroups [[dispatch_simdgroups_per_threadgroup]],
                         uint quadgroups [[dispatch_quadgroups_per_threadgroup]],
                         uint views [[amplification_count]]) {
    if (thread_index == 0) {
        out[mesh_records + group.x] = record_of(threads, simdgroups, quadgroups, views, live);
        out_mesh.set_primitive_count(0);
    }
}

[[mesh]] void sizes_mesh_ushort(SizesMesh out_mesh,
                                device SizesRecord* out [[buffer(0)]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint3 live [[threads_per_threadgroup]],
                                ushort3 threads [[dispatch_threads_per_threadgroup]],
                                ushort simdgroups [[dispatch_simdgroups_per_threadgroup]],
                                ushort quadgroups [[dispatch_quadgroups_per_threadgroup]],
                                ushort views [[amplification_count]]) {
    if (thread_index == 0) {
        out[mesh_records + group.x] =
            record_of(uint3(threads), simdgroups, quadgroups, views, live);
        out_mesh.set_primitive_count(0);
    }
}

[[mesh]] void sizes_mesh_global(SizesMesh out_mesh,
                                device SizesRecord* out [[buffer(0)]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint3 live [[threads_per_threadgroup]]) {
    if (thread_index == 0) {
        out[mesh_records + group.x] =
            record_of(global_threads, global_simdgroups, global_quadgroups, 0, live);
        out_mesh.set_primitive_count(0);
    }
}

fragment float4 sizes_fragment(SizesVertex in [[stage_in]]) {
    return in.position;
}
