// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: two kernels that run side by side, eight threads each: one reads a place it never
// writes, the other writes it in between. Thread i of the reading kernel reads place i, raises
// `asked[i]` behind a release fence, looks at `told[i]` a bounded number of times, and behind an
// acquire fence reads the place again. Thread i of the writing kernel looks at `asked[i]` as often,
// and where it saw it raised writes the place and raises `told[i]` behind a release fence. Both look
// with an atomic or of 0, so the place is the only memory a kernel reads and never writes. The
// place is a word of a `coherent(device)` buffer or a texel of a `memory_coherence_device` texture,
// declared `access::read_write` or, in the kernel `sbs_read_only_texels`, `access::read`.
// The reader writes 1 where its first reading was the earlier value, and 2 more where it saw
// `told[i]` and still read anything but the later one: 1, whether the two kernels met or not. The
// writer writes 4. No loop runs past TRIES turns.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint TRIES = 65536;
constant uint EARLIER = 1000;
constant uint LATER = 2000;

static bool seen(device atomic_uint *flag) {
    for (uint k = 0; k < TRIES; ++k)
        if (atomic_fetch_or_explicit(flag, 0, memory_order_relaxed) != 0) return true;
    return false;
}

static uint judged(uint first, bool told, uint second, uint i) {
    return (first == EARLIER + i ? 1 : 0) | (told && second != LATER + i ? 2 : 0);
}

kernel void sbs_read_words(coherent(device) device const uint *place [[buffer(0)]],
                           device atomic_uint *asked [[buffer(1)]],
                           device atomic_uint *told [[buffer(2)]], device uint *out [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    uint first = place[i];
    atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
    atomic_store_explicit(asked + i, 1, memory_order_relaxed);
    bool met = seen(told + i);
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    out[i] = judged(first, met, place[i], i);
}

kernel void sbs_write_words(coherent(device) device uint *place [[buffer(0)]],
                            device atomic_uint *asked [[buffer(1)]],
                            device atomic_uint *told [[buffer(2)]], device uint *out [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (seen(asked + i)) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
        place[i] = LATER + i;
        atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
        atomic_store_explicit(told + i, 1, memory_order_relaxed);
    }
    out[8 + i] = 4;
}

kernel void sbs_read_texels(texture2d<uint, access::read_write, memory_coherence_device> place [[texture(0)]],
                            device atomic_uint *asked [[buffer(1)]],
                            device atomic_uint *told [[buffer(2)]], device uint *out [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    uint first = place.read(uint2(i, 0)).x;
    atomic_thread_fence(mem_flags::mem_texture, memory_order_release, thread_scope_device);
    atomic_store_explicit(asked + i, 1, memory_order_relaxed);
    bool met = seen(told + i);
    atomic_thread_fence(mem_flags::mem_texture, memory_order_acquire, thread_scope_device);
    out[i] = judged(first, met, place.read(uint2(i, 0)).x, i);
}

kernel void sbs_read_only_texels(texture2d<uint, access::read, memory_coherence_device> place [[texture(0)]],
                            device atomic_uint *asked [[buffer(1)]],
                            device atomic_uint *told [[buffer(2)]], device uint *out [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    uint first = place.read(uint2(i, 0)).x;
    atomic_thread_fence(mem_flags::mem_texture, memory_order_release, thread_scope_device);
    atomic_store_explicit(asked + i, 1, memory_order_relaxed);
    bool met = seen(told + i);
    atomic_thread_fence(mem_flags::mem_texture, memory_order_acquire, thread_scope_device);
    out[i] = judged(first, met, place.read(uint2(i, 0)).x, i);
}

kernel void sbs_write_texels(texture2d<uint, access::write, memory_coherence_device> place [[texture(0)]],
                             device atomic_uint *asked [[buffer(1)]],
                             device atomic_uint *told [[buffer(2)]], device uint *out [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (seen(asked + i)) {
        atomic_thread_fence(mem_flags::mem_texture, memory_order_acquire, thread_scope_device);
        place.write(uint4(LATER + i), uint2(i, 0));
        atomic_thread_fence(mem_flags::mem_texture, memory_order_release, thread_scope_device);
        atomic_store_explicit(told + i, 1, memory_order_relaxed);
    }
    out[8 + i] = 4;
}
