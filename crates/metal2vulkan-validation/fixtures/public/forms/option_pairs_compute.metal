// Owned fixture: the kernels of the conformance cases that make one dispatch for each two options a
// program sets together (`option_pairs`), and the draws that read what a dispatch wrote. A dispatch
// has a thread for each of 8x8 places; what it reads, what it writes and how it reaches both are
// chosen by function constants. Every colour channel is 0 or 1, so no conversion rounds.
#include <metal_stdlib>
using namespace metal;

// What a thread takes its word from: 0 bytes the encoder set, 1 a buffer, 2 a texture's texel, 3 a
// sample of one.
constant uint given_kind [[function_constant(0)]];
// What it writes: 0 a word, 1 a word by an atomic operation, 2 a texel, 3 a texel it reads first.
constant uint written_kind [[function_constant(1)]];
// How it reaches both: 0 at slots, 1 in an argument buffer, 2 in one a first one points to.
constant uint reach_kind [[function_constant(2)]];
constant bool passes_local [[function_constant(3)]];
constant bool of_volume [[function_constant(4)]];
constant uint volume_plane [[function_constant(5)]];
// Whether the words written are the arguments of four indirect draws a row.
constant bool as_arguments [[function_constant(6)]];

constant bool at_slots = reach_kind == 0;
constant bool in_table = reach_kind == 1;
constant bool past_table = reach_kind == 2;
constant bool takes_bytes = given_kind == 0;
constant bool slot_words = at_slots && given_kind == 1;
constant bool slot_texture = at_slots && given_kind >= 2;
constant bool slot_into = at_slots && written_kind < 2;
constant bool slot_flat = at_slots && written_kind == 2 && !of_volume;
constant bool slot_volume = at_slots && written_kind == 2 && of_volume;
constant bool slot_kept = at_slots && written_kind == 3 && !of_volume;
constant bool slot_kept_volume = at_slots && written_kind == 3 && of_volume;

template <typename T>
struct WorkTable {
    device uint* into [[id(0)]];
    device const uint* given [[id(1)]];
    texture2d<uint> texels [[id(2)]];
    texture2d<T, access::write> flat [[id(3)]];
    texture3d<T, access::write> volume [[id(4)]];
    texture2d<T, access::read_write> kept [[id(5)]];
    texture3d<T, access::read_write> kept_volume [[id(6)]];
};

template <typename T>
struct WorkTables {
    constant WorkTable<T>* table [[id(0)]];
};

static uint work_bits(uint2 at, uint tag, uint word) {
    return (at.x + at.y * 8 + tag * 64 + word) * 2654435761u;
}

static float4 work_color(uint bits) {
    return float4((uint4(bits) >> uint4(31, 30, 29, 28)) & 1u);
}

static uint4 work_texel(uint bits, uint4) {
    return uint4(bits);
}

static float4 work_texel(uint bits, float4) {
    return work_color(bits);
}

static uint4 work_kept(uint bits, uint4 held) {
    return uint4(held.x * 3 + bits);
}

static float4 work_kept(uint bits, float4 held) {
    return (bits >> 27 & 1u) != 0 ? held.gbra : work_color(bits);
}

static uint work_given(texture2d<uint> texels, uint2 at) {
    constexpr sampler nearest(coord::normalized, filter::nearest, address::clamp_to_edge);
    return given_kind == 2 ? texels.read(at).x
                           : texels.sample(nearest, (float2(at) + 0.5) / 8.0, level(0)).x;
}

// The word a thread writes: hashed, or one of the four of a draw of 1 to 16 vertices.
static uint work_word(uint2 at, uint given) {
    uint bits = work_bits(at, 0, given);
    if (!as_arguments) {
        return bits;
    }
    return at.x % 4 == 0 ? 1 + (bits >> 28) : at.x % 4 == 1 ? 1 : 0;
}

static void work_write(device uint* into, uint2 at, uint bits) {
    if (written_kind == 0) {
        into[at.y * 8 + at.x] = bits;
    } else {
        atomic_fetch_add_explicit((device atomic_uint*)into + at.y * 8 + at.x, bits,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_uint*)into + 64, 1, memory_order_relaxed);
    }
}

template <typename T>
static void work_store(WorkTable<T> table, uint2 at, uint bits) {
    using Texel = vec<T, 4>;
    uint3 deep = uint3(at, volume_plane);
    if (written_kind < 2) {
        work_write(table.into, at, bits);
    } else if (written_kind == 2) {
        if (of_volume) {
            table.volume.write(work_texel(bits, Texel()), deep);
        } else {
            table.flat.write(work_texel(bits, Texel()), at);
        }
    } else if (of_volume) {
        table.kept_volume.write(work_kept(bits, table.kept_volume.read(deep)), deep);
    } else {
        table.kept.write(work_kept(bits, table.kept.read(at)), at);
    }
}

#define WORK(NAME, T)                                                                              \
    kernel void NAME(                                                                              \
        uint2 at [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],           \
        uint2 group [[threads_per_threadgroup]],                                                   \
        constant uint& word [[buffer(0), function_constant(takes_bytes)]],                         \
        device const uint* given_words [[buffer(1), function_constant(slot_words)]],               \
        device uint* into [[buffer(2), function_constant(slot_into)]],                             \
        constant WorkTable<T>& table [[buffer(3), function_constant(in_table)]],                   \
        constant WorkTables<T>& tables [[buffer(3), function_constant(past_table)]],               \
        texture2d<uint> texels [[texture(0), function_constant(slot_texture)]],                    \
        texture2d<T, access::write> flat [[texture(1), function_constant(slot_flat)]],             \
        texture3d<T, access::write> volume [[texture(1), function_constant(slot_volume)]],         \
        texture2d<T, access::read_write> kept [[texture(1), function_constant(slot_kept)]],        \
        texture3d<T, access::read_write> kept_volume                                               \
            [[texture(1), function_constant(slot_kept_volume)]],                                   \
        threadgroup uint* passed [[threadgroup(0), function_constant(passes_local)]]) {            \
        using Texel = vec<T, 4>;                                                                   \
        uint given = 0;                                                                            \
        if (takes_bytes) {                                                                         \
            given = word;                                                                          \
        } else if (given_kind == 1) {                                                              \
            uint place = at.y * 8 + at.x;                                                          \
            given = at_slots   ? given_words[place]                                                \
                    : in_table ? table.given[place]                                                \
                               : tables.table->given[place];                                       \
        } else {                                                                                   \
            given = at_slots   ? work_given(texels, at)                                            \
                    : in_table ? work_given(table.texels, at)                                      \
                               : work_given(tables.table->texels, at);                             \
        }                                                                                          \
        if (passes_local) {                                                                        \
            passed[lane] = given;                                                                  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
            given = passed[group.x * group.y - 1 - lane];                                          \
        }                                                                                          \
        uint bits = work_word(at, given);                                                          \
        if (in_table) {                                                                            \
            work_store<T>(table, at, bits);                                                        \
        } else if (past_table) {                                                                   \
            work_store<T>(*tables.table, at, bits);                                                \
        } else if (written_kind < 2) {                                                             \
            work_write(into, at, bits);                                                            \
        } else if (slot_flat) {                                                                    \
            flat.write(work_texel(bits, Texel()), at);                                             \
        } else if (slot_volume) {                                                                  \
            volume.write(work_texel(bits, Texel()), uint3(at, volume_plane));                      \
        } else if (slot_kept) {                                                                    \
            kept.write(work_kept(bits, kept.read(at)), at);                                        \
        } else if (slot_kept_volume) {                                                             \
            uint3 deep = uint3(at, volume_plane);                                                  \
            kept_volume.write(work_kept(bits, kept_volume.read(deep)), deep);                      \
        }                                                                                          \
    }

WORK(work_float, float)
WORK(work_uint, uint)

// What stands before and after: the words of a buffer filled and copied, and draws that read them.
kernel void work_fill(device uint* into [[buffer(0)]], constant uint& word [[buffer(1)]],
                      uint2 at [[thread_position_in_grid]]) {
    into[at.y * 8 + at.x] = as_arguments ? word : work_bits(at, 0, word);
}

kernel void work_copy(device const uint* from [[buffer(0)]], device uint* into [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    into[at] = from[at];
}

struct WorkPoint {
    float4 position [[position]];
    float size [[point_size]];
    uint word [[flat]];
};

static WorkPoint work_point(uint place, uint word) {
    float2 pixel = float2(place % 8, place / 8 % 8) + 0.5;
    WorkPoint out;
    out.position = float4(pixel.x / 4.0 - 1.0, 1.0 - pixel.y / 4.0, 0.0, 1.0);
    out.size = 1.0;
    out.word = word;
    return out;
}

struct WorkVertex {
    uint word [[attribute(0)]];
};

// A point at its own place, of the word its vertex holds.
vertex WorkPoint work_vertices(WorkVertex in [[stage_in]], uint at [[vertex_id]]) {
    return work_point(at, in.word);
}

// A point at the place its index names, of the index.
vertex WorkPoint work_indices(uint at [[vertex_id]]) {
    return work_point(at, at);
}

fragment float4 work_shown(WorkPoint in [[stage_in]]) {
    return unpack_unorm4x8_to_float(in.word);
}

struct WorkWhole {
    float4 position [[position]];
};

vertex WorkWhole work_whole(uint corner [[vertex_id]]) {
    WorkWhole out;
    out.position = float4(corner == 1 ? 3.0 : -1.0, corner == 2 ? 3.0 : -1.0, 0.0, 1.0);
    return out;
}

fragment float4 work_words(WorkWhole in [[stage_in]], device const uint* words [[buffer(0)]]) {
    uint2 at = uint2(in.position.xy);
    return unpack_unorm4x8_to_float(words[at.y * 8 + at.x]);
}

// The words of one pixel each, stored from a fragment.
fragment void work_stored(WorkWhole in [[stage_in]], device uint* into [[buffer(0)]],
                          constant uint& word [[buffer(1)]]) {
    uint2 at = uint2(in.position.xy);
    into[at.y * 8 + at.x] = work_bits(at, 0, word);
}
