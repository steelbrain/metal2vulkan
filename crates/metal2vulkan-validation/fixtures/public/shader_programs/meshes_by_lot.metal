// Owned fixture: object, mesh and vertex functions whose primitives each cover the centre of one texel of
// a row, for the conformance suite's cases of that name. Primitive `i` of mesh threadgroup `m`, which
// object threadgroup `o` launched, lies on texel `16 * o + 4 * m + i`; each hands on what its functions
// read and which it is. Every loop ends at 8, and each function reads places that its draw names.
#include <metal_stdlib>
using namespace metal;

// What one object threadgroup launches: a grid of mesh threadgroups, or as many as the kept threads need;
// in `first`, the first of the meshes and, from bit 16 on, the threads that are kept.
struct Launch {
    uint grid[3];
    uint first;
};

// The primitives of one mesh threadgroup: how many, which lie beside the target and which wind the other
// way, a bit each, and a word to hand on.
struct Cluster {
    uint count;
    uint aside;
    uint turned;
    uint word;
};

struct Kept {
    uint group;
    uint first;
    uint word;
    uint count;
    uint ids[8];
};

struct Corner {
    float4 position [[position]];
};

struct Dot {
    float4 position [[position]];
    float size [[point_size]];
};

struct Shown {
    uint4 words [[flat]];
    uint4 names [[flat]];
};

struct Drawn {
    float4 position [[position]];
    uint4 words [[flat]];
    uint4 names [[flat]];
};

struct Read {
    uint4 words [[flat]];
    uint4 names [[flat]];
};

struct Written {
    uint4 words [[color(0)]];
    uint4 names [[color(1)]];
    // One more of the target's codes.
    float4 drawn [[color(2)]];
};

static uint linear_place(uint3 at, uint3 size) {
    return at.x + size.x * (at.y + size.y * at.z);
}

// Corner `corner` of the triangle about texel `number` of a viewport of 64 texels by 1.
static float4 corner_of(uint number, uint corner) {
    float x = float(number) + 0.5 + 0.4 * (float(corner) - 1.0);
    return float4(x / 32.0 - 1.0, corner == 1 ? 0.8 : -0.8, 0.0, 1.0);
}

[[object]] void ml_object_grid(object_data Kept &kept [[payload]], mesh_grid_properties meshes,
                               device const Launch *launches [[buffer(0)]],
                               constant uint *word [[buffer(1)]],
                               uint3 at [[threadgroup_position_in_grid]],
                               uint3 grid [[threadgroups_per_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) {
        return;
    }
    kept.group = linear_place(at, grid);
    device const Launch &launch = launches[kept.group];
    kept.first = launch.first & 0xffff;
    kept.word = word[0];
    kept.count = 16;
    for (uint id = 0; id < 8; ++id) {
        kept.ids[id] = id;
    }
    meshes.set_threadgroups_per_grid(uint3(launch.grid[0], launch.grid[1], launch.grid[2]));
}

// Each thread says in threadgroup memory whether it is kept, and the first gathers those that are.
[[object]] void ml_object_kept(object_data Kept &kept [[payload]], mesh_grid_properties meshes,
                               device const Launch *launches [[buffer(0)]],
                               constant uint *word [[buffer(1)]],
                               threadgroup uint *held [[threadgroup(0)]],
                               uint3 at [[threadgroup_position_in_grid]],
                               uint3 grid [[threadgroups_per_grid]],
                               uint3 size [[threads_per_threadgroup]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint group = linear_place(at, grid);
    uint first = launches[group].first;
    held[tid] = first >> (16 + tid) & 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) {
        return;
    }
    uint count = 0;
    for (uint id = 0; id < min(size.x * size.y * size.z, 8u); ++id) {
        if (held[id]) {
            kept.ids[count++] = id;
        }
    }
    kept.group = group;
    kept.first = first & 0xffff;
    kept.word = word[0];
    kept.count = count;
    meshes.set_threadgroups_per_grid(uint3((count + 3) / 4, 1, 1));
}

using Triangles = metal::mesh<Corner, Shown, 12, 4, topology::triangle>;
using Points = metal::mesh<Dot, Shown, 4, 4, topology::point>;

static Shown shown(device const Cluster &cluster, uint group, uint mesh, uint primitive, uint id,
                   uint launched, uint word, uint3 grid) {
    return {uint4(launched, word, cluster.word, id),
            uint4(group, mesh, primitive, grid.x | grid.y << 4 | grid.z << 8)};
}

// How far primitive `primitive` lies from its texel: past the viewport's edge, or not at all.
static float4 aside(device const Cluster &cluster, uint primitive) {
    return float4(cluster.aside >> primitive & 1 ? 4.0 : 0.0, 0.0, 0.0, 0.0);
}

static void triangle(Triangles out, device const Cluster &cluster, Shown primitive, uint at,
                     uint number) {
    bool turned = cluster.turned >> at & 1;
    for (uint corner = 0; corner < 3; ++corner) {
        out.set_vertex(3 * at + corner, {corner_of(number, corner) + aside(cluster, at)});
        out.set_index(3 * at + corner, 3 * at + (turned ? 2 - corner : corner));
    }
    out.set_primitive(at, primitive);
}

[[mesh]] void ml_mesh_alone(Triangles out, device const Cluster *clusters [[buffer(0)]],
                            constant uint *word [[buffer(1)]],
                            uint3 at [[threadgroup_position_in_grid]],
                            uint3 grid [[threadgroups_per_grid]],
                            uint3 size [[threads_per_threadgroup]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint mesh = linear_place(at, grid);
    device const Cluster &cluster = clusters[mesh];
    uint count = min(cluster.count, 4u);
    if (tid == 0) {
        out.set_primitive_count(count);
    }
    for (uint i = tid; i < count; i += size.x * size.y * size.z) {
        Shown primitive = shown(cluster, 0, mesh, i, 0, 0, word[0], grid);
        triangle(out, cluster, primitive, i, 4 * mesh + i);
    }
}

[[mesh]] void ml_mesh_kept(Triangles out, const object_data Kept &kept [[payload]],
                           device const Cluster *clusters [[buffer(0)]],
                           constant uint *word [[buffer(1)]],
                           uint3 at [[threadgroup_position_in_grid]],
                           uint3 grid [[threadgroups_per_grid]],
                           uint3 size [[threads_per_threadgroup]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint mesh = linear_place(at, grid);
    device const Cluster &cluster = clusters[kept.first + mesh];
    uint count = min(min(cluster.count, 4u), kept.count - 4 * mesh);
    if (tid == 0) {
        out.set_primitive_count(count);
    }
    for (uint i = tid; i < count; i += size.x * size.y * size.z) {
        uint id = kept.ids[(4 * mesh + i) % 8];
        Shown primitive = shown(cluster, kept.group, mesh, i, id, kept.word, word[0], grid);
        triangle(out, cluster, primitive, i, 16 * kept.group + 4 * mesh + i);
    }
}

[[mesh]] void ml_mesh_points(Points out, const object_data Kept &kept [[payload]],
                             device const Cluster *clusters [[buffer(0)]],
                             constant uint *word [[buffer(1)]],
                             uint3 at [[threadgroup_position_in_grid]],
                             uint3 grid [[threadgroups_per_grid]],
                             uint3 size [[threads_per_threadgroup]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint mesh = linear_place(at, grid);
    device const Cluster &cluster = clusters[kept.first + mesh];
    uint count = min(min(cluster.count, 4u), kept.count - 4 * mesh);
    if (tid == 0) {
        out.set_primitive_count(count);
    }
    for (uint i = tid; i < count; i += size.x * size.y * size.z) {
        uint number = 16 * kept.group + 4 * mesh + i;
        float4 position = float4((float(number) + 0.5) / 32.0 - 1.0, 0.0, 0.0, 1.0);
        out.set_vertex(i, {position + aside(cluster, i), 1.0});
        out.set_index(i, i);
        uint id = kept.ids[(4 * mesh + i) % 8];
        out.set_primitive(i, shown(cluster, kept.group, mesh, i, id, kept.word, word[0], grid));
    }
}

vertex Drawn ml_vertex(uint vertex_id [[vertex_id]], constant uint *word [[buffer(1)]]) {
    uint number = vertex_id / 3;
    return {corner_of(number, vertex_id % 3), uint4(word[0], 1, 2, 3), uint4(number, 4, 5, 6)};
}

#define OF_EACH_NUMBER(number)                                                                     \
    fragment Written ml_fragment_##number(Read in [[stage_in]], constant uint *word [[buffer(1)]]) { \
        return {in.words, uint4(in.names.xyz, in.names.w | number << 12) ^ uint4(0, 0, 0, word[0]),  \
                float4(1.0 / 255.0)};                                                              \
    }

OF_EACH_NUMBER(1)
OF_EACH_NUMBER(2)
