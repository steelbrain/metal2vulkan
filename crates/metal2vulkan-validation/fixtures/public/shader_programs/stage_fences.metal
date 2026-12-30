// metal-std: metal3.2
//
// Owned fixture: vertex and fragment functions with an `atomic_thread_fence` of the threadgroup's
// scope between what a thread writes and what it reads back, for each memory a fence names, plainly
// and in a loop of three rounds. A thread has four words of a buffer and writes each once, so a
// vertex shaded twice writes the same. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The two triangles that cover a target.
vertex float4 covers(uint v [[vertex_id]]) {
    return float4(float(v & 1u) * 2.0f - 1.0f, float(v >> 1u) * 2.0f - 1.0f, 0.0f, 1.0f);
}

// The number of a pixel of a target of eight a row.
static uint number(float4 pixel) { return uint(pixel.y) * 8u + uint(pixel.x); }

// Each word from the one before it, read back behind a fence.
static void rounds(device atomic_uint *words, uint first) {
    atomic_store_explicit(&words[0], first, memory_order_relaxed);
    for (uint round = 0u; round < 3u; round++) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
        uint held = atomic_load_explicit(&words[round], memory_order_relaxed);
        atomic_store_explicit(&words[round + 1u], held * 3u + round, memory_order_relaxed);
    }
}

vertex void vertex_buffer(device atomic_uint *out [[buffer(0)]], uint i [[vertex_id]]) {
    rounds(&out[i * 4u], i * 7u);
}

fragment void fragment_buffer(device atomic_uint *out [[buffer(0)]], float4 pixel [[position]]) {
    uint i = number(pixel);
    rounds(&out[i * 4u], i * 17u);
}

// Its texel.
fragment void fragment_texture(device uint *out [[buffer(0)]], float4 pixel [[position]],
                               texture2d<uint, access::read_write> t [[texture(0)]]) {
    uint i = number(pixel), sum = 0u;
    uint2 at = uint2(pixel.xy);
    for (uint round = 0u; round < 3u; round++) {
        t.write(uint4(i * 11u + round), at);
        atomic_thread_fence(mem_flags::mem_texture, memory_order_seq_cst, thread_scope_threadgroup);
        t.fence();
        sum = sum * 3u + t.read(at).x;
    }
    out[i * 4u] = sum;
}

// Both, at once.
fragment void fragment_both(device atomic_uint *out [[buffer(0)]], float4 pixel [[position]],
                            texture2d<uint, access::read_write> t [[texture(0)]]) {
    uint i = number(pixel);
    uint2 at = uint2(pixel.xy);
    t.write(uint4(i * 13u + 4u), at);
    atomic_store_explicit(&out[i * 4u], i, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_texture | mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_threadgroup);
    t.fence();
    uint held = atomic_load_explicit(&out[i * 4u], memory_order_relaxed);
    atomic_store_explicit(&out[i * 4u + 1u], held * 1000u + t.read(at).x, memory_order_relaxed);
}

// Memory neither function has any of without a tile's: what the thread holds itself stays.
vertex void vertex_threadgroup(device uint *out [[buffer(0)]], uint i [[vertex_id]]) {
    uint held = i * 5u + 2u;
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
    out[i * 4u] = held;
}

fragment void fragment_threadgroup(device uint *out [[buffer(0)]], float4 pixel [[position]]) {
    uint i = number(pixel), held = i * 3u + 1u;
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
    out[i * 4u] = held;
}
