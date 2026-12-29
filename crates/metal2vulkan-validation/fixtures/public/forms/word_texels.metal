// metal-std: metal3.1
//
// Owned fixture: `atomic_min` and `atomic_max` of `ulong` textures, a depth in a texel's high 32 bits
// and a number in its low ones, updated by many threads at once and read by later functions as the
// `uint2` the texture's format holds. Of a texture of its own slot, a level and slice of one through a
// view, an argument buffer's array of textures, one of them made for no atomic, and a texture buffer,
// at a slot and through an argument buffer.
// Read by the conformance suite's `word_texels` family and by the runtime's device tests. Written for
// this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A thread's texel of a square of `side`, and what it offers it: one of sixteen depths, so that the
// number decides between threads of the same.
struct Offer {
    uint2 at;
    ulong word;
};

static Offer offered(uint i, uint side) {
    uint mixed = i * 2654435761u;
    uint depth = (mixed >> 28) * 0x11111111u;
    return {uint2(mixed >> 7, mixed >> 16) % side, ulong(depth) << 32 | (i + 1)};
}

// Every thread offers its texel a depth and its own number.
kernel void wt_race(texture2d<ulong, access::read_write> kept [[texture(0)]],
                    constant uint &side [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Offer offer = offered(i, side);
    kept.atomic_max(offer.at, ulong4(offer.word));
}

// The same for the least.
kernel void wt_race_least(texture2d<ulong, access::read_write> kept [[texture(0)]],
                          constant uint &side [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Offer offer = offered(i, side);
    kept.atomic_min(offer.at, ulong4(offer.word));
}

// Slices of an array, the slice of each thread its own.
kernel void wt_race_slices(texture2d_array<ulong, access::read_write> kept [[texture(0)]],
                           constant uint &side [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Offer offer = offered(i, side);
    kept.atomic_max(offer.at, i % kept.get_array_size(), ulong4(offer.word));
}

// Each texel's two words, and those words of the texel as one.
kernel void wt_words(texture2d<uint, access::read> kept [[texture(0)]],
                     texture2d<ulong, access::read> whole [[texture(1)]],
                     device uint4 *out [[buffer(0)]], constant uint &side [[buffer(1)]],
                     uint2 at [[thread_position_in_grid]]) {
    ulong word = whole.read(at).x;
    out[at.y * side + at.x] = uint4(kept.read(at).xy, uint(word), uint(word >> 32));
}

struct Covered {
    float4 position [[position]];
};

vertex Covered wt_cover(uint v [[vertex_id]]) {
    return {float4(float(v & 1) * 4 - 1, float(v >> 1) * 4 - 1, 0, 1)};
}

fragment uint4 wt_seen(Covered in [[stage_in]], texture2d<uint, access::read> kept [[texture(0)]]) {
    uint2 at = uint2(in.position.xy);
    uint2 words = kept.read(at).xy;
    return uint4(words, at);
}

// One level of a texture, updated behind a barrier of the threadgroup and read by another of its
// threads behind the next, in one function.
kernel void wt_group(texture2d<ulong, access::read_write> kept [[texture(0)]],
                     device ulong *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]],
                     uint group [[threadgroup_position_in_grid]]) {
    kept.write(ulong4(ulong(lane) << 40 | 9), uint2(lane, group));
    threadgroup_barrier(mem_flags::mem_texture);
    ulong seen = kept.read(uint2((lane + 5) % 8, group)).x;
    threadgroup_barrier(mem_flags::mem_texture);
    kept.atomic_max(uint2(lane / 2, group), ulong4(ulong(i + 1) << 33 | lane));
    threadgroup_barrier(mem_flags::mem_texture);
    out[2 * i] = seen;
    out[2 * i + 1] = kept.read(uint2((lane + 3) % 8, group)).x;
}

struct Held {
    array<texture2d<ulong, access::read_write>, 4> each;
};

// The first two textures of an argument buffer updated, the others read alone, one of them made for no
// atomic, and the first read and stored again at its second level.
kernel void wt_held(constant Held &held [[buffer(0)]], constant uint &side [[buffer(1)]],
                    device ulong *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    Offer offer = offered(i, side);
    held.each[i % 2].atomic_max(offer.at, ulong4(offer.word));
    if (i < side * side) {
        uint2 at = uint2(i % side, i / side);
        ulong seen = held.each[2 + i % 2].read(at).x;
        if (all(at % 2 == 0)) {
            ulong low = held.each[0].read(at / 2, 1).x;
            held.each[0].write(ulong4(low + (ulong(i) << 32)), at / 2, 1);
            seen ^= low;
        }
        out[i] = seen;
    }
}

// A texture buffer's, written, read and updated in one function.
kernel void wt_line(texture_buffer<ulong, access::read_write> kept [[texture(0)]],
                    device ulong *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]],
                    uint group [[threadgroup_position_in_grid]]) {
    kept.write(ulong4(ulong(lane + 1) << 36 | 5), i);
    threadgroup_barrier(mem_flags::mem_texture);
    ulong seen = kept.read(group * 8 + (lane + 5) % 8).x;
    threadgroup_barrier(mem_flags::mem_texture);
    if (lane % 2 == 0) {
        kept.atomic_max(group * 8 + lane / 3, ulong4(ulong(i + 3) << 34 | lane));
    } else {
        kept.atomic_min(group * 8 + 7 - lane / 3, ulong4(ulong(i) << 30 | lane));
    }
    threadgroup_barrier(mem_flags::mem_texture);
    out[2 * i] = seen;
    out[2 * i + 1] = kept.read(group * 8 + (lane + 3) % 8).x;
}

struct HeldLine {
    texture_buffer<ulong, access::read_write> line;
};

// A texture buffer's of an argument buffer.
kernel void wt_held_line(constant HeldLine &held [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    held.line.atomic_max(i % 8, ulong4(ulong(i + 1) << 33 | i));
}
