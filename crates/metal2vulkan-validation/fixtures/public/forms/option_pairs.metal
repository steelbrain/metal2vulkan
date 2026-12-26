// Owned fixture: the functions of the conformance cases that draw one pass for each two options a
// program sets together (`option_pairs`). Each pass is two draws, a tag of 0 and a tag of 1, over
// rectangles whose edges lie on pixel edges. Every colour channel is 0 or 1, so no blend, resolve
// or conversion rounds. What a function takes and writes is chosen by function constants.
#include <metal_stdlib>
using namespace metal;

// Where a fragment takes the word its colours come from: 0 bytes the encoder set or a bound
// buffer, 1 an argument buffer's pointer and texture, 2 a bound texture.
constant uint source_kind [[function_constant(0)]];
constant bool writes_buffer [[function_constant(1)]];
constant bool writes_texture [[function_constant(2)]];
constant bool reads_sibling [[function_constant(3)]];
constant bool vertex_writes [[function_constant(4)]];
constant bool picks_layer [[function_constant(5)]];
constant bool corners_bound [[function_constant(6)]];
// What the corners stand for: 0 a list of triangles, 1 strips of them, 2 lines, 3 points.
constant uint corner_kind [[function_constant(7)]];
// Whether a kernel's texture, or a drawn one, is a volume, and the plane of it.
constant bool of_volume [[function_constant(8)]];
constant uint volume_plane [[function_constant(9)]];
constant bool of_flat = !of_volume;
constant bool is_strip = corner_kind == 1;
constant bool is_lines = corner_kind == 2;
constant bool is_points = corner_kind == 3;
constant bool from_word = source_kind == 0;
constant bool from_arguments = source_kind == 1;
constant bool from_texture = source_kind == 2;

struct PairDraw {
    float4 edges;
    float depth;
    uint tag;
    uint turned;
    uint spare;
};

struct PairOut {
    float4 position [[position]];
    uint tag [[flat]];
    uint layer [[render_target_array_index, function_constant(picks_layer)]];
    float size [[point_size, function_constant(is_points)]];
};

struct PairIn {
    float4 position [[position]];
    uint tag [[flat]];
};

// Corner `at` of the draw's rectangle, in pixels of an 8x8 target from its top left: a place in the
// unit square for triangles, an end and a row for lines, a column and a row for points. A row or a
// column past the rectangle lies past the target.
static float4 pair_position(constant PairDraw& draw, float2 at) {
    float2 low = draw.edges.xy;
    float2 high = draw.edges.zw;
    float2 pixel;
    if (is_points) {
        pixel = low + at + 0.5;
    } else if (is_lines) {
        pixel = float2(at.x == 0.0 ? low.x : high.x, low.y + at.y + 0.5);
    } else {
        pixel = mix(low, high, draw.turned != 0 ? float2(1.0 - at.x, at.y) : at);
    }
    if ((is_points && pixel.x > high.x) || ((is_points || is_lines) && pixel.y > high.y)) {
        pixel = float2(-32.0);
    }
    return float4(pixel.x / 4.0 - 1.0, 1.0 - pixel.y / 4.0, draw.depth, 1.0);
}

static PairOut pair_corner(constant PairDraw& draw, float2 at) {
    PairOut out;
    out.position = pair_position(draw, at);
    out.tag = draw.tag;
    if (picks_layer) {
        out.layer = draw.tag;
    }
    if (is_points) {
        out.size = 1.0;
    }
    return out;
}

// The corners a draw without a buffer of them takes: of a list, two triangles wound clockwise on
// the target; of strips, the whole square's, then its left half's and its right half's.
static float2 pair_unit(uint corner) {
    if (is_points) {
        return float2(corner % 8, corner / 8);
    }
    if (is_lines) {
        return float2(corner % 2, corner / 2);
    }
    if (is_strip) {
        const float2 strips[12] = {float2(0, 0),   float2(1, 0),   float2(0, 1),   float2(1, 1),
                                   float2(0, 0),   float2(0.5, 0), float2(0, 1),   float2(0.5, 1),
                                   float2(0.5, 0), float2(1, 0),   float2(0.5, 1), float2(1, 1)};
        return strips[corner % 12];
    }
    const float2 units[6] = {float2(0, 0), float2(1, 0), float2(0, 1),
                             float2(1, 0), float2(1, 1), float2(0, 1)};
    return units[corner % 6];
}

vertex PairOut pair_vertex(uint corner [[vertex_id]], uint instance [[instance_id]],
                           constant PairDraw* draws [[buffer(0)]],
                           device const float2* corners
                               [[buffer(1), function_constant(corners_bound)]],
                           device uint* written [[buffer(3), function_constant(vertex_writes)]]) {
    PairOut out = pair_corner(draws[instance], corners_bound ? corners[corner] : pair_unit(corner));
    if (vertex_writes) {
        written[out.tag * 8 + corner % 8] = 0x1000 + out.tag * 256 + corner % 8;
    }
    return out;
}

struct PairCorner {
    float2 unit [[attribute(0)]];
};

vertex PairOut pair_vertex_attributes(PairCorner in [[stage_in]], uint corner [[vertex_id]],
                                      uint instance [[instance_id]],
                                      constant PairDraw* draws [[buffer(0)]],
                                      device uint* written
                                          [[buffer(3), function_constant(vertex_writes)]]) {
    PairOut out = pair_corner(draws[instance], in.unit);
    if (vertex_writes) {
        written[out.tag * 8 + corner % 8] = 0x1000 + out.tag * 256 + corner % 8;
    }
    return out;
}

[[patch(quad, 4)]] vertex PairOut pair_patch(uint patch [[patch_id]],
                                             uint instance [[instance_id]],
                                             float2 at [[position_in_patch]],
                                             constant PairDraw* draws [[buffer(0)]],
                                             device const float2* corners [[buffer(1)]],
                                             device uint* written
                                                 [[buffer(3), function_constant(vertex_writes)]]) {
    device const float2* c = corners + patch * 4;
    PairOut out =
        pair_corner(draws[instance], mix(mix(c[0], c[1], at.x), mix(c[2], c[3], at.x), at.y));
    if (vertex_writes) {
        written[out.tag * 8] = 0x1000 + out.tag * 256;
    }
    return out;
}

struct PairPatch {
    patch_control_point<PairCorner> corners;
};

[[patch(quad, 4)]] vertex PairOut
pair_patch_attributes(PairPatch in [[stage_in]], uint instance [[instance_id]],
                      float2 at [[position_in_patch]], constant PairDraw* draws [[buffer(0)]],
                      device uint* written [[buffer(3), function_constant(vertex_writes)]]) {
    float2 top = mix(in.corners[0].unit, in.corners[1].unit, at.x);
    float2 bottom = mix(in.corners[2].unit, in.corners[3].unit, at.x);
    PairOut out = pair_corner(draws[instance], mix(top, bottom, at.y));
    if (vertex_writes) {
        written[out.tag * 8] = 0x1000 + out.tag * 256;
    }
    return out;
}

struct PairMeshVertex {
    float4 position [[position]];
};

struct PairMeshPoint {
    float4 position [[position]];
    float size [[point_size]];
};

struct PairMeshPrimitive {
    uint tag [[flat]];
    uint layer [[render_target_array_index, function_constant(picks_layer)]];
};

static PairMeshVertex pair_mesh_vertex(PairMeshVertex, float4 position) {
    return PairMeshVertex{position};
}

static PairMeshPoint pair_mesh_vertex(PairMeshPoint, float4 position) {
    return PairMeshPoint{position, 1.0};
}

#define PAIR_MESH(NAME, VERTEX, CORNERS, PRIMITIVES, TOPOLOGY)                                     \
    [[mesh]] void NAME(                                                                            \
        metal::mesh<VERTEX, PairMeshPrimitive, CORNERS, PRIMITIVES, TOPOLOGY> out,                 \
        constant PairDraw* draws [[buffer(0)]],                                                    \
        device const float2* corners [[buffer(1), function_constant(corners_bound)]],              \
        device uint* written [[buffer(3), function_constant(vertex_writes)]]) {                    \
        for (uint corner = 0; corner < CORNERS; ++corner) {                                        \
            float2 at = corners_bound ? corners[corner] : pair_unit(corner);                       \
            out.set_vertex(corner, pair_mesh_vertex(VERTEX(), pair_position(draws[0], at)));       \
            out.set_index(corner, corner);                                                         \
        }                                                                                          \
        for (uint at = 0; at < PRIMITIVES; ++at) {                                                 \
            PairMeshPrimitive primitive;                                                           \
            primitive.tag = draws[0].tag;                                                          \
            if (picks_layer) {                                                                     \
                primitive.layer = draws[0].tag;                                                    \
            }                                                                                      \
            out.set_primitive(at, primitive);                                                      \
        }                                                                                          \
        out.set_primitive_count(PRIMITIVES);                                                       \
        if (vertex_writes) {                                                                       \
            written[draws[0].tag * 8] = 0x1000 + draws[0].tag * 256;                               \
        }                                                                                          \
    }

PAIR_MESH(pair_mesh_triangles, PairMeshVertex, 6, 2, topology::triangle)
PAIR_MESH(pair_mesh_lines, PairMeshVertex, 16, 8, topology::line)
PAIR_MESH(pair_mesh_points, PairMeshPoint, 64, 64, topology::point)

struct PairArguments {
    device const uint* word [[id(0)]];
    texture2d<uint> words [[id(1)]];
};

// The word a fragment's channels are the bits of.
static uint pair_bits(uint2 at, uint tag, uint word) {
    return (at.x + at.y * 8 + tag * 64 + word) * 2654435761u;
}

static float4 pair_color(uint bits) {
    return float4((uint4(bits) >> uint4(31, 30, 29, 28)) & 1u);
}

// What each fragment function takes: its varyings, and what the function constants pick.
#define PAIR_INPUTS(SIBLING)                                                                       \
    PairIn in [[stage_in]], constant uint &word [[buffer(0), function_constant(from_word)]],       \
        constant PairArguments &arguments [[buffer(1), function_constant(from_arguments)]],        \
        device uint *written [[buffer(2), function_constant(writes_buffer)]],                      \
        texture2d<uint> words [[texture(0), function_constant(from_texture)]],                     \
        texture2d<uint, access::write> marks [[texture(1), function_constant(writes_texture)]],    \
        texture2d<SIBLING> sibling [[texture(2), function_constant(reads_sibling)]]

// The first lines of each: where it stands, the bits it colours by, and what it writes beside them.
#define PAIR_BEGIN                                                                                 \
    uint2 at = uint2(in.position.xy);                                                              \
    uint tag = in.tag;                                                                             \
    uint given = 0;                                                                                \
    if (from_word) {                                                                               \
        given = word;                                                                              \
    } else if (from_arguments) {                                                                   \
        given = *arguments.word + arguments.words.read(at).x;                                      \
    } else if (from_texture) {                                                                     \
        given = words.read(at).x;                                                                  \
    }                                                                                              \
    uint bits = pair_bits(at, tag, given);                                                         \
    if (writes_buffer) {                                                                           \
        written[16 + tag * 64 + at.y * 8 + at.x] = bits | 1;                                       \
    }                                                                                              \
    if (writes_texture) {                                                                          \
        marks.write(uint4(bits | 1), uint2(at.x, at.y + tag * 8));                                 \
    }

// Half of the pixels take the channels of what was read, one place on; the others their own.
static float4 pair_mixed(uint bits, float4 held) {
    return (bits >> 27 & 1u) != 0 ? held.gbra : pair_color(bits);
}

struct PairFloat {
    float4 color [[color(0)]];
};

struct PairFloatTwo {
    float4 color [[color(0)]];
    float4 second [[color(1)]];
};

struct PairFloatHole {
    float4 color [[color(1)]];
};

struct PairUint {
    uint4 color [[color(0)]];
};

struct PairUintTwo {
    uint4 color [[color(0)]];
    float4 second [[color(1)]];
};

struct PairUintHole {
    uint4 color [[color(1)]];
};

#define PAIR_FLOAT(NAME, OUT, PLACE, SECOND)                                                       \
    fragment OUT NAME(PAIR_INPUTS(float)) {                                                        \
        PAIR_BEGIN                                                                                 \
        OUT out;                                                                                   \
        out.color = reads_sibling ? pair_mixed(bits, sibling.read(at)) : pair_color(bits);         \
        SECOND return out;                                                                         \
    }                                                                                              \
    fragment OUT NAME##_fetch(PAIR_INPUTS(float), float4 held [[color(PLACE)]]) {                  \
        PAIR_BEGIN                                                                                 \
        OUT out;                                                                                   \
        out.color = pair_mixed(bits, held);                                                        \
        SECOND return out;                                                                         \
    }

#define PAIR_UINT(NAME, OUT, PLACE, SECOND)                                                        \
    fragment OUT NAME(PAIR_INPUTS(uint)) {                                                         \
        PAIR_BEGIN                                                                                 \
        OUT out;                                                                                   \
        out.color = uint4(reads_sibling ? bits ^ sibling.read(at).x : bits);                       \
        SECOND return out;                                                                         \
    }                                                                                              \
    fragment OUT NAME##_fetch(PAIR_INPUTS(uint), uint4 held [[color(PLACE)]]) {                    \
        PAIR_BEGIN                                                                                 \
        OUT out;                                                                                   \
        out.color = uint4(bits ^ (held.x >> 1));                                                   \
        SECOND return out;                                                                         \
    }

// The second attachment takes the first one's bits, four places on.
#define PAIR_SECOND out.second = pair_color(bits << 4);
#define PAIR_ALONE

PAIR_FLOAT(pair_float, PairFloat, 0, PAIR_ALONE)
PAIR_FLOAT(pair_float_two, PairFloatTwo, 0, PAIR_SECOND)
PAIR_FLOAT(pair_float_hole, PairFloatHole, 1, PAIR_ALONE)
PAIR_UINT(pair_uint, PairUint, 0, PAIR_ALONE)
PAIR_UINT(pair_uint_two, PairUintTwo, 0, PAIR_SECOND)
PAIR_UINT(pair_uint_hole, PairUintHole, 1, PAIR_ALONE)

// What stands before and after the pass: a kernel that fills a texture as a pass's fragments
// would, kernels that read one into words, and a draw that samples one.
kernel void pair_fill(texture2d<float, access::write> into
                          [[texture(0), function_constant(of_flat)]],
                      texture3d<float, access::write> volume
                          [[texture(0), function_constant(of_volume)]],
                      constant uint& word [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    float4 color = pair_color(pair_bits(at, 0, word));
    if (of_volume) {
        volume.write(color, uint3(at, volume_plane));
    } else {
        into.write(color, at);
    }
}

kernel void pair_fill_uint(texture2d<uint, access::write> into
                               [[texture(0), function_constant(of_flat)]],
                           texture3d<uint, access::write> volume
                               [[texture(0), function_constant(of_volume)]],
                           constant uint& word [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    uint4 color = uint4(pair_bits(at, 0, word));
    if (of_volume) {
        volume.write(color, uint3(at, volume_plane));
    } else {
        into.write(color, at);
    }
}

// Eight bits a channel: exact for channels of 0 and 1.
static uint pair_packed(float4 color) {
    uint4 bits = uint4(rint(color * 255.0));
    return bits.r | bits.g << 8 | bits.b << 16 | bits.a << 24;
}

kernel void pair_read(texture2d<float> from [[texture(0), function_constant(of_flat)]],
                      texture3d<float> volume [[texture(0), function_constant(of_volume)]],
                      device uint* into [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    into[at.y * 8 + at.x] =
        pair_packed(of_volume ? volume.read(uint3(at, volume_plane)) : from.read(at));
}

kernel void pair_read_uint(texture2d<uint> from [[texture(0), function_constant(of_flat)]],
                           texture3d<uint> volume [[texture(0), function_constant(of_volume)]],
                           device uint* into [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    into[at.y * 8 + at.x] = (of_volume ? volume.read(uint3(at, volume_plane)) : from.read(at)).x;
}

struct PairWhole {
    float4 position [[position]];
};

vertex PairWhole pair_whole(uint corner [[vertex_id]]) {
    PairWhole out;
    out.position = float4(corner == 1 ? 3.0 : -1.0, corner == 2 ? 3.0 : -1.0, 0.0, 1.0);
    return out;
}

// The middle of the volume's plane, of four.
static float3 pair_middle(float4 position) {
    return float3(position.xy / 8.0, (float(volume_plane) + 0.5) / 4.0);
}

fragment float4 pair_sampled(PairWhole in [[stage_in]],
                             texture2d<float> from [[texture(0), function_constant(of_flat)]],
                             texture3d<float> volume
                                 [[texture(0), function_constant(of_volume)]]) {
    constexpr sampler nearest(coord::normalized, filter::nearest, address::clamp_to_edge);
    float4 color = of_volume ? volume.sample(nearest, pair_middle(in.position))
                             : from.sample(nearest, in.position.xy / 8.0);
    return unpack_unorm4x8_to_float(pair_packed(color));
}

fragment float4 pair_sampled_uint(PairWhole in [[stage_in]],
                                  texture2d<uint> from [[texture(0), function_constant(of_flat)]],
                                  texture3d<uint> volume
                                      [[texture(0), function_constant(of_volume)]]) {
    constexpr sampler nearest(coord::normalized, filter::nearest, address::clamp_to_edge);
    uint4 color = of_volume ? volume.sample(nearest, pair_middle(in.position))
                            : from.sample(nearest, in.position.xy / 8.0);
    return unpack_unorm4x8_to_float(color.x);
}
