// Owned fixture: buffer pointers at run-time displacements from where they are bound, and beside
// pointers loaded from an argument buffer. Read by the conformance suite's `shader_programs` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A move within one buffer, whose ends may lie before the bound byte and overlap: `args` is the
// length and the displacements of the destination and of the source.
kernel void bp_move(device uchar *p [[buffer(0)]], constant int *args [[buffer(1)]]) {
    __builtin_memmove(p + args[1], p + args[2], uint(args[0]));
}

// The same between two bindings of one buffer.
kernel void bp_move_between(device uchar *p [[buffer(0)]], constant int *args [[buffer(1)]],
                            device uchar *q [[buffer(2)]]) {
    __builtin_memmove(p + args[1], q + args[2], uint(args[0]));
}

// Three pointers stored, one as an integer, and two orders of them.
kernel void bp_store(device uchar *p [[buffer(0)]], constant int *args [[buffer(1)]],
                     device uchar *q [[buffer(2)]], device ulong *held [[buffer(3)]]) {
    device uchar *a = p + args[0];
    device uchar *b = p + args[1];
    *(device uchar *device *)(held) = p;
    *(device uchar *device *)(held + 1) = a;
    held[2] = (ulong)b;
    held[3] = a < b;
    held[4] = a < q;
}

// The stored pointers' distances from the first, the orders, and the byte behind the second.
kernel void bp_read(device ulong *held [[buffer(3)]], device long *out [[buffer(4)]]) {
    out[0] = long(held[1] - held[0]);
    out[1] = long(held[2] - held[0]);
    out[2] = long(held[3]);
    out[3] = long(held[4]);
    out[4] = **(device uchar *device *)(held + 1);
}

struct Ends {
    device float *source;
    device float *target;
    device uint *words;
};

// A pointer that is one of three bindings kept in an array, or an argument buffer's.
kernel void bp_table_or_loaded(device uint *first [[buffer(0)]], device uint *second [[buffer(1)]],
                               device uint *third [[buffer(2)]], constant Ends &ends [[buffer(3)]],
                               device uint *out [[buffer(4)]], constant uint *picks [[buffer(5)]],
                               uint i [[thread_position_in_grid]]) {
    device uint *table[3] = {first, second, third};
    device uint *p = picks[i] < 3 ? table[picks[i]] : ends.words;
    out[i] = p[i];
}

// A SIMD-group's 8 by 8 block loaded and stored through pointers an argument buffer holds.
kernel void bp_matrix(constant Ends &ends [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 a, b;
    simdgroup_load(a, ends.source, 16, ulong2(at.x * 8, at.y * 8));
    simdgroup_load(b, ends.source, 16, ulong2(8 - at.x * 8, 0), true);
    simdgroup_store(a * b, ends.target, 16, ulong2(at.x * 8, at.y * 8));
}

uint3 region_origin [[grid_origin]];
uint3 region_size [[grid_size]];

struct Fetched {
    float4 ten_bits [[attribute(0)]];
};

// The stage-in region a dispatch states, as program-scope variables, and the ten-bit fields of the
// packed attribute it fetches.
kernel void bp_ten_bits(Fetched in [[stage_in]], device uint4 *out [[buffer(1)]],
                        device uint3 *region [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = as_type<uint4>(in.ten_bits);
    if (i == 0) {
        region[0] = region_origin;
        region[1] = region_size;
    }
}
