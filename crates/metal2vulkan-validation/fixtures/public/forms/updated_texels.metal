// metal-std: metal3.1
//
// Owned fixture: texels of an argument buffer's texture that a threadgroup writes, reads, updates
// atomically and reads again behind `threadgroup_barrier(mem_flags::mem_texture)`, the level of each
// read and write a number the run finds or a constant. Read by the conformance suite's
// `updated_texels` family and by the runtime's device tests. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

struct Held {
    texture2d<uint, access::read_write> kept;
};

struct HeldSigned {
    texture2d<int, access::read_write> kept;
};

struct HeldLayers {
    texture2d_array<uint, access::read_write> kept;
};

// Threadgroups of 16 threads, each thread's own texel one of a texture 16 wide.
static uint2 at(uint i) {
    return uint2(i % 16, i / 16);
}

// The high half is the texel's before its updates, the low half what the updates set.
static uint begun(uint i) {
    return (i * 40503u + 17u) << 16;
}

static uint bits(uint i) {
    return 1u << (i / 5 % 16);
}

// `level` is 0; the texture has more.
#define THREAD device uint2 *out [[buffer(1)]], constant uint &level [[buffer(2)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]

// Every level a number the run finds; the five first texels of each threadgroup are updated by the
// threads five apart.
kernel void tu_or(constant Held &held [[buffer(0)]], THREAD) {
    held.kept.write(uint4(begun(i)), at(i), level);
    threadgroup_barrier(mem_flags::mem_texture);
    uint seen = held.kept.read(at(group * 16 + (lane + 8) % 16), level).x;
    threadgroup_barrier(mem_flags::mem_texture);
    held.kept.atomic_fetch_or(at(group * 16 + lane % 5), uint4(bits(i)));
    threadgroup_barrier(mem_flags::mem_texture);
    out[i] = uint2(seen, held.kept.read(at(i), level).x);
}

// The constant first level written and read before the updates, a level the run finds after them.
kernel void tu_or_first(constant Held &held [[buffer(0)]], THREAD) {
    held.kept.write(uint4(begun(i)), at(i));
    threadgroup_barrier(mem_flags::mem_texture);
    uint seen = held.kept.read(at(group * 16 + (lane + 8) % 16)).x;
    seen ^= held.kept.read(at(group * 16 + (lane + 3) % 16), level).x;
    threadgroup_barrier(mem_flags::mem_texture);
    held.kept.atomic_fetch_or(at(group * 16 + lane % 5), uint4(bits(i)));
    threadgroup_barrier(mem_flags::mem_texture);
    out[i] = uint2(seen, held.kept.read(at(i), level).x);
}

// The updates' order the other way round: read by a level the run finds, updated, read at the
// constant first level.
kernel void tu_add_signed(constant HeldSigned &held [[buffer(0)]], THREAD) {
    held.kept.write(int4(-int(i) * 1000), at(i), level);
    threadgroup_barrier(mem_flags::mem_texture);
    int seen = held.kept.read(at(group * 16 + (lane + 8) % 16), level).x;
    threadgroup_barrier(mem_flags::mem_texture);
    held.kept.atomic_fetch_add(at(group * 16 + lane % 5), int4(int(i) + 1));
    threadgroup_barrier(mem_flags::mem_texture);
    int now = held.kept.read(at(i)).x;
    out[i] = uint2(seen, now) + uint2(0, uint(held.kept.read(at(i), level).x - now));
}

// A layer of an array, stored again by its neighbour in place of an update: no atomic.
kernel void tu_store_layers(constant HeldLayers &held [[buffer(0)]], THREAD) {
    held.kept.write(uint4(begun(i)), at(i), 1, level);
    threadgroup_barrier(mem_flags::mem_texture);
    uint seen = held.kept.read(at(group * 16 + (lane + 8) % 16), 1, level).x;
    threadgroup_barrier(mem_flags::mem_texture);
    held.kept.write(uint4(bits(i) + 7), at(i ^ 1), 1);
    threadgroup_barrier(mem_flags::mem_texture);
    out[i] = uint2(seen, held.kept.read(at(i), 1, level).x);
}
