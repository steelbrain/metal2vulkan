// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: overloads of the shading language that few programs call: signed bitwise atomics
// on a thread's own word, a cube array's fence, and matrices of `bfloat` in threadgroup memory.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Each thread's word goes through a subtraction, an `and`, an `or` and an exclusive `or`, each by
// both spellings; the thread keeps the word every one of them answers, and the last.
kernel void words_of_ones_own(device int *out [[buffer(0)]], const device int *in [[buffer(1)]],
                              uint t [[thread_position_in_grid]]) {
    device int *kept = out + 9 * t;
    thread atomic_int word;
    atomic_store(&word, in[t]);
    kept[0] = atomic_fetch_sub(&word, 1000);
    kept[1] = atomic_fetch_and(&word, -16);
    kept[2] = atomic_fetch_or(&word, 0x10203);
    kept[3] = atomic_fetch_xor(&word, -1);
    kept[4] = atomic_fetch_sub_explicit(&word, -77, memory_order_relaxed);
    kept[5] = atomic_fetch_and_explicit(&word, 0x7ffffff0, memory_order_relaxed);
    kept[6] = atomic_fetch_or_explicit(&word, int(0x80000000), memory_order_relaxed);
    kept[7] = atomic_fetch_xor_explicit(&word, 0x55555555, memory_order_relaxed);
    kept[8] = atomic_load(&word);
}

// Each thread writes the texel at its own place, reads it back behind the texture's fence, and
// writes once more.
kernel void a_texel_of_a_cube_behind_a_fence(
    texturecube_array<uint, access::read_write> image [[texture(0)]],
    device uint4 *out [[buffer(0)]], uint3 t [[thread_position_in_grid]]) {
    image.write(uint4(t, 7) + 100, t.xy, t.z % 6, t.z / 6);
    image.fence();
    uint4 held = image.read(t.xy, t.z % 6, t.z / 6);
    out[16 * t.z + 4 * t.y + t.x] = held;
    image.write(held * 3, t.xy, t.z % 6, t.z / 6);
}

// A SIMD group of 32 threads loads two matrices of threadgroup memory, one of them transposed, and
// stores them back at each other's place.
kernel void brain_matrices(device const bfloat *in [[buffer(0)]], device bfloat *out [[buffer(1)]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat held[128];
    threadgroup bfloat kept[128];
    for (uint at = lane; at < 128; at += 32) held[at] = in[at];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_bfloat8x8 a, b;
    simdgroup_load(a, held, 8);
    simdgroup_load(b, held + 64, 8, ulong2(0, 0), true);
    simdgroup_store(a, kept + 64, 8);
    simdgroup_store(b, kept, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint at = lane; at < 128; at += 32) out[at] = kept[at];
}
