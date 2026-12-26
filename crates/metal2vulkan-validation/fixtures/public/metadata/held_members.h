#include <metal_stdlib>
using namespace metal;

struct Row { float4 row; uint tail[4]; };
struct Tints { float4 tint; texture2d<float> picture; device Row *deep; texture2d<float, access::write> drawn; };
struct Held {
    constant Row &one [[id(0)]];
    constant void *bytes [[id(1)]];
    constant uint *words [[id(2)]];
    device void *written_bytes [[id(3)]];
    device uint &one_written [[id(4)]];
    device Row &one_written_struct [[id(5)]];
    device Row *written_structs [[id(6)]];
    sampler near [[id(7)]];
    texture2d<float> picture [[id(8)]];
    float tint [[id(9)]];
    Tints tints [[id(10)]];
};

// The members of an argument buffer held by reference and by a pointer of no type.
kernel void held_by_kernel(device uint *out [[buffer(0)]],
                           constant Held &held [[buffer(1)]],
                           constant Held *several [[buffer(2)]],
                           const device uint &one_word [[buffer(3)]],
                           device uint &one_written_word [[buffer(4)]],
                           const device Row &one_row [[buffer(5)]],
                           const threadgroup uint *shared_words [[threadgroup(0)]],
                           uint at [[thread_index_in_threadgroup]]) {
    device uint *row = out + 8 * at;
    row[0] = held.one.tail[at];
    row[1] = ((constant uint *)held.bytes)[at] + held.words[at];
    row[2] = uint(held.picture.sample(held.near, float2(0.5), level(0)).x + held.tint);
    row[3] = uint(held.tints.tint.y + held.tints.picture.read(uint2(at, 0)).y);
    row[4] = several[0].one.tail[3 - at] + one_word + one_row.tail[at];
    row[5] = 5;
    row[6] = 6;
    // Nothing writes the threadgroup's words, so nothing reads them either: `one_word` is not 0.
    row[7] = one_word == 0 ? shared_words[at] : 7;
    ((device uint *)held.written_bytes)[at] = 0x100 + at;
    held.written_structs[1].tail[at] = 0x200 + at;
    held.tints.deep[1].tail[at] = 0x250 + at;
    held.tints.drawn.write(float4(at, 1, 2, 3), uint2(at, 1));
    if (at == 0) {
        held.one_written = 0x300;
        held.one_written_struct.tail[2] = 0x400;
        one_written_word = 0x500;
    }
}

struct Placed { float4 position [[position]]; float4 tint; };

vertex Placed held_by_vertex(uint vertex_index [[vertex_id]],
                             constant Held &held [[buffer(1)]],
                             constant Held *several [[buffer(2)]],
                             constant void *bytes [[buffer(3)]],
                             const device Row &one_row [[buffer(4)]]) {
    Placed placed;
    placed.position = float4(vertex_index == 1 ? 3.0 : -1.0, vertex_index == 2 ? 3.0 : -1.0, 0.5, 1.0);
    placed.tint = held.one.row + float4(((constant uint *)held.bytes)[1], held.words[1], held.tint, held.tints.tint.x) / 64.0
        + several[0].tints.picture.read(uint2(1, 0)) / 64.0 + one_row.row
        + held.picture.sample(held.near, float2(0.5), level(0)) / 64.0 + float4(((constant uint *)bytes)[2]) / 64.0;
    return placed;
}

fragment float4 held_by_fragment(Placed placed [[stage_in]],
                                 constant Held &held [[buffer(1)]],
                                 constant Held *several [[buffer(2)]],
                                 constant void *bytes [[buffer(3)]],
                                 const device Row &one_row [[buffer(4)]],
                                 device void *written_bytes [[buffer(5)]]) {
    uint2 place = uint2(placed.position.xy);
    ((device uint *)written_bytes)[place.y * 4 + place.x] = 0x600 + place.y * 4 + place.x;
    return placed.tint + held.one.row
        + float4(((constant uint *)held.bytes)[place.x], held.words[place.y], held.tint, held.tints.tint.z) / 64.0
        + several[0].tints.picture.read(place) / 64.0 + one_row.row
        + held.picture.sample(held.near, float2(0.5), level(0)) / 64.0 + float4(((constant uint *)bytes)[place.x]) / 64.0;
}

// The buffers a vertex function writes.
vertex void written_by_vertex(uint vertex_index [[vertex_id]],
                              device void *bytes [[buffer(0)]],
                              device Row *rows [[buffer(1)]],
                              device uint *words [[buffer(2)]],
                              device Row &one [[buffer(3)]],
                              constant Held &held [[buffer(4)]]) {
    ((device uint *)bytes)[vertex_index] = 0x700 + vertex_index;
    rows[1].tail[vertex_index] = 0x800 + vertex_index;
    words[vertex_index] = 0x900 + vertex_index;
    one.tail[vertex_index] = 0xa00 + vertex_index;
    held.written_structs[0].tail[vertex_index] = 0xb00 + vertex_index;
    ((device uint *)held.written_bytes)[4 + vertex_index] = 0xc00 + vertex_index;
}

// Arguments without names: each has its place in the pipeline all the same.
kernel void unnamed([[buffer(0)]] device uint *out,
                    [[buffer(1)]] constant uint *,
                    [[buffer(2)]] constant Row &,
                    [[buffer(3)]] device void *,
                    [[buffer(4)]] constant void *,
                    [[buffer(5)]] constant Held &,
                    [[texture(0)]] texture2d<float>,
                    [[texture(1)]] texture2d<float, access::read>,
                    [[texture(2)]] texture2d<float, access::write>,
                    [[sampler(0)]] sampler,
                    [[threadgroup(0)]] threadgroup uint *,
                    [[threads_per_grid]] uint3,
                    [[grid_origin]] uint3,
                    [[grid_size]] uint3,
                    uint3 at [[thread_position_in_grid]]) {
    out[at.x] = 0xd00 + at.x;
}

struct Alone { float4 position [[position]]; };
vertex Alone unnamed_vertex(uint vertex_index [[vertex_id]], [[instance_id]] uint, [[buffer(1)]] constant Row *) {
    Alone alone;
    alone.position = float4(vertex_index == 1 ? 3.0 : -1.0, vertex_index == 2 ? 3.0 : -1.0, 0.5, 1.0);
    return alone;
}

fragment float4 unnamed_fragment([[position]] float4, [[buffer(1)]] constant Row *, [[texture(0)]] texture2d<float>) {
    return float4(0.5, 0.25, 0.75, 1.0);
}
