// Owned fixture: SIMD-group and quad-group operations in the arms of a switch, where threads of
// several selector values take one arm: the default arm, an arm of two labels, an arm whose
// operation stands in a function it calls, one in a loop, and one an earlier arm falls into. The
// threads that take an arm run it together, so the operation counts each of them. Every value is a
// thread's index or a sum of indices.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Selector values 2 and 3 take the default arm.
kernel void sa_default(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint r;
    switch (t & 3u) {
        case 0u: r = t + 1u; break;
        case 1u: r = simd_max(t) + 1000u; break;
        default: r = simd_sum(t) + 2000u; break;
    }
    out[t] = r;
}

// Selector values 1, 4 and 6 take one arm by its labels, 0 and 7 the default arm.
kernel void sa_labels(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint r;
    switch (t & 7u) {
        case 1u:
        case 4u:
        case 6u: r = simd_sum(t) + 1000u; break;
        case 2u: r = simd_min(t) + 2000u; break;
        case 3u:
        case 5u: r = t * 3u; break;
        default: r = t * 5u; break;
    }
    out[t] = r;
}

// The quad's threads 2 and 3 take the default arm.
kernel void sa_quad(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint r;
    switch (t & 3u) {
        case 0u: r = t; break;
        case 1u: r = t + 500u; break;
        default: r = quad_sum(t) + 1000u; break;
    }
    out[t] = r;
}

__attribute__((noinline)) static uint sa_total(uint value, uint more) {
    return simd_sum(value) * 2u + more;
}

// The operation stands in a function the default arm calls.
kernel void sa_call(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint r;
    switch (t & 3u) {
        case 0u: r = t; break;
        case 2u: r = t + 500u; break;
        default: r = sa_total(t, 3000u); break;
    }
    out[t] = r;
}

// Four trips, a thread's arm another in each.
kernel void sa_loop(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint r = 0u;
    for (uint i = 0u; i < 4u; i++) {
        switch ((t + i) & 3u) {
            case 0u: r += t; break;
            case 1u: r = r * 3u + 1u; break;
            default: r += simd_sum(t + i) << i; break;
        }
    }
    out[t] = r;
}

// Selector value 0 falls into the arm of values 1 and 2.
kernel void sa_falls(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint r = t;
    switch (t & 3u) {
        case 0u: r = t * 7u + 1u; [[fallthrough]];
        case 1u:
        case 2u: r = simd_sum(r) + 1000u; break;
        default: r = t + 9u; break;
    }
    out[t] = r;
}
