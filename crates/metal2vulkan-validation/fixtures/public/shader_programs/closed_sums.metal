// Owned fixture: loops that only add up, in 64 bits. The compiler replaces each by its sum, which
// it computes without a loop: that of `i * i` below `n` holds the product of three factors over 2,
// taken in 65 bits. Metal's back end makes such a kernel where the bits it asks of the sum come
// from the low 64 of that product, as each kernel here does, and stops where they do not.
// Every loop is bounded by a count of at most 65,535, and each thread writes one word.

#include <metal_stdlib>
using namespace metal;

constant ulong MOST = 0xffff;

/// The squares below a count, two parts of their sum.
kernel void cs_squares(device const uint *in [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += i * i;
    }
    out[t] = uint(s >> 5);
}

kernel void cs_squares_above(device const uint *in [[buffer(0)]],
                             device uint *out [[buffer(1)]],
                             uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += i * i;
    }
    out[t] = uint(s >> 20);
}

/// The same from the count down, and of every third number.
kernel void cs_down(device const uint *in [[buffer(0)]],
                    device uint *out [[buffer(1)]],
                    uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = n; i > 0; --i) {
        s += i * i;
    }
    out[t] = uint(s >> 5);
}

kernel void cs_thirds(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; i += 3) {
        s += i * i;
    }
    out[t] = uint(s >> 5);
}

/// A sum as a place of a list.
kernel void cs_placed(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += i * i;
    }
    out[t] = in[(s >> 3) & 7];
}

/// Products whose factors hold two numbers the thread reads beside the count.
kernel void cs_products(device const uint *in [[buffer(0)]],
                        device uint *out [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += (i + in[(t + 1) & 7]) * (3 * i + in[(t + 2) & 7]);
    }
    out[t] = uint(s >> 5);
}

/// Factors below zero.
kernel void cs_signed(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    long n = in[t] & MOST;
    long s = 0;
    for (long i = 0; i < n; ++i) {
        s += i * (i - 40000);
    }
    out[t] = uint(s >> 5);
}
