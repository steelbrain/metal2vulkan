// Owned fixture: loops that add up numbers which count up themselves, in 64 bits. The compiler with
// its optimizations replaces most of them by the sum and leaves `ks_counted` a loop; without them it
// leaves them all. A driver's compiler that closes one in more than 64 bits has to hold the product.
// Every loop is bounded by a count of at most 1,023 (63 where one runs inside another), and each
// thread writes one word.

#include <metal_stdlib>
using namespace metal;

constant ulong MOST = 0x3ff;
constant ulong MOST_WITHIN = 0x3f;

kernel void ks_up(device const uint *in [[buffer(0)]],
                  device uint *out [[buffer(1)]],
                  uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += i;
    }
    out[t] = uint(s >> 5);
}

/// From a number a thread reads, by threes.
kernel void ks_started(device const uint *in [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = ulong(in[(t + 1) & 7]) << 9;
    for (ulong i = in[t] >> 28; i < n; i += 3) {
        s += i;
    }
    out[t] = uint(s >> 5);
}

kernel void ks_squares(device const uint *in [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += i * i;
    }
    out[t] = uint(s >> 5);
}

/// A sum below zero, taken away from.
kernel void ks_signed(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    long n = in[t] & MOST;
    long s = 0;
    for (long i = 0; i < n; ++i) {
        s -= i * (i + 7);
    }
    out[t] = uint(s >> 5);
}

/// A sum of the first loop's sums.
kernel void ks_twice(device const uint *in [[buffer(0)]],
                     device uint *out [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0, r = 0;
    for (ulong i = 0; i < n; ++i) {
        r += s;
        s += i;
    }
    out[t] = uint(r >> 5);
}

/// Two sums, the lanes of one vector.
kernel void ks_lanes(device const uint *in [[buffer(0)]],
                     device uint *out [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong2 s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += ulong2(i, n - i);
    }
    out[t] = uint(s.x >> 5) * 31 + uint(s.y >> 5);
}

/// How often a loop inside another runs, by either count.
kernel void ks_counted(device const uint *in [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST_WITHIN;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        for (ulong j = i; j < n; ++j) {
            s += 1;
        }
    }
    out[t] = uint(s >> 5);
}

kernel void ks_nested(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST_WITHIN;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        for (ulong j = 0; j < i; ++j) {
            s += i * j;
        }
    }
    out[t] = uint(s >> 5);
}

/// What is added is read from memory, which no compiler closes.
kernel void ks_loaded(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & MOST;
    ulong s = 0;
    for (ulong i = 0; i < n; ++i) {
        s += in[i & 7];
    }
    out[t] = uint(s >> 5);
}

/// A pointer walked by the counter, whose address the compiler cannot tell from a number.
kernel void ks_walked(device const uint *in [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong n = in[t] & 7;
    ulong start = ulong(in);
    device const uchar *p = (device const uchar *)(start + (in[t] >> 30));
    for (ulong i = 0; i < n; ++i) {
        p += i;
    }
    out[t] = uint(ulong(p) - start) * 256 + *p;
}
