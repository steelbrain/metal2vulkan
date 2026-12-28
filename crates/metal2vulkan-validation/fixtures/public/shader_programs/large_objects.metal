// Owned fixture: a kernel that keeps the buffers it is given as the fields of objects in thread
// memory and hands every function those objects. With its calls in line it holds 141,000
// instructions of AIR, and it must stay past 131,072: a smaller one takes another form. Nearly all
// of them are the straight code of `settled`, which every call works out over a number of its own
// that is known once the calls are in line, so the module made in line is small. The one loop makes
// four turns, no function calls itself, and a thread makes 64 calls of the last function.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The kernel's buffers, and a number beside them.
struct Buffers {
    constant uint *table;
    device const uint *more;
    uint turn;
};

// What a layer adds, which the layer itself points to.
struct Extra {
    uint add;
    uint turn;
};

struct Layer {
    uint kind;
    thread const Extra *extra;
};

struct Layers {
    uint count;
    Layer layers[4];
    Extra extras[4];
};

[[clang::noinline]] static uint added(thread const Layer &layer, uint x) {
    return layer.kind == 1u ? x + layer.extra->add : x ^ layer.extra->turn;
}

// Steps of straight code over a number: 7 instructions each.
#define STEP1(k) \
    n ^= n << 13; \
    n ^= n >> 17; \
    n ^= n << 5; \
    n += k;
#define STEPS8(k) \
    STEP1(k) STEP1(k + 1u) STEP1(k + 2u) STEP1(k + 3u) STEP1(k + 4u) STEP1(k + 5u) STEP1(k + 6u) \
        STEP1(k + 7u)
#define STEPS64(k) \
    STEPS8(k) STEPS8(k + 8u) STEPS8(k + 16u) STEPS8(k + 24u) STEPS8(k + 32u) STEPS8(k + 40u) \
        STEPS8(k + 48u) STEPS8(k + 56u)

// Reads the buffers at a place `n` says, another number for each call, and answers with the layer
// that `n` names, or none.
[[clang::noinline]] static thread const Layer *settled(thread const Buffers &buffers,
                                                       thread const Layers &layers,
                                                       thread uint &x, uint n) {
    STEPS64(1u)
    STEPS64(65u)
    STEPS64(129u)
    STEPS64(193u)
    STEPS64(257u)
    x += buffers.table[n >> 7 & 63u] ^ buffers.more[x & 63u];
    x = (x ^ x >> 15) * 0x9e3779b1u + layers.count + buffers.turn;
    x ^= x >> 16;
    return (n >> 5 & 3u) == 0u ? nullptr : &layers.layers[n >> 9 & 3u];
}

// Twice the calls of the function below it: `walked<N>` makes 2^N calls of `settled`.
template <int N>
[[clang::noinline]] static uint walked(thread const Buffers &buffers, thread const Layers &layers,
                                       uint x, uint n) {
    uint first = walked<N - 1>(buffers, layers, x * 3u + uint(N), n * 2u);
    return first ^
           walked<N - 1>(buffers, layers, added(layers.layers[first & 3u], first), n * 2u + 1u);
}

template <>
[[clang::noinline]] uint walked<0>(thread const Buffers &buffers, thread const Layers &layers,
                                   uint x, uint n) {
    thread const Layer *layer = settled(buffers, layers, x, n);
    return layer == nullptr ? x : added(*layer, x);
}

// A layer's number and where it points, one after another.
[[clang::noinline]] static void laid(thread Layers &layers, uint kind, uint add) {
    uint at = layers.count & 3u;
    layers.extras[at] = {add, add * 5u};
    layers.layers[at].kind = kind;
    layers.layers[at].extra = &layers.extras[at];
    layers.count += 1u;
}

// Eight calls, each with an object of its own. `which`: bit 0 has the later objects' buffers set
// again between the calls, bit 1 has the last call take the first object.
kernel void lo_walked(device uint *out [[buffer(0)]], constant uint *table [[buffer(1)]],
                      device const uint *more [[buffer(2)]], constant uint &which [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    Buffers each[8] = {{table, more, tid},           {table + 8, more + 56, 1u},
                       {table + 16, more + 48, tid}, {table + 24, more + 40, 3u},
                       {table + 32, more + 32, tid}, {table + 40, more + 24, 5u},
                       {table + 48, more + 16, tid}, {table + 56, more + 8, 7u}};
    Layers layers = {};
    for (uint n = 0; n < 4u; ++n) {
        laid(layers, n & 1u, n * 77u + tid);
    }
    uint held = out[tid & 7u];
    held ^= walked<3>(each[0], layers, held, 8u);
    held ^= walked<3>(each[1], layers, held, 9u);
    held ^= walked<3>(each[2], layers, held, 10u);
    if ((which & 1u) != 0u) {
        each[3].table = table + 64;
        each[5].more = more + 64;
        each[7].turn = held;
    }
    held ^= walked<3>(each[3], layers, held, 11u);
    held ^= walked<3>(each[4], layers, held, 12u);
    held ^= walked<3>(each[5], layers, held, 13u);
    held ^= walked<3>(each[6], layers, held, 14u);
    held ^= walked<3>((which & 2u) != 0u ? each[0] : each[7], layers, held, 15u);
    out[tid & 7u] = held;
}
