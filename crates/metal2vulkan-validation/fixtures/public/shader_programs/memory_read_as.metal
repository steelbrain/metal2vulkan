// metal-std: metal4.0
// Owned fixture: bytes, halves, floats and structures read through pointers of another type, and
// small views of a pointer and a length copied, moved on, halved and handed back, over each kind of
// memory: device, constant, threadgroup and a thread's own. Thread t takes four words of the input
// (`words`) and writes four words from 4t on. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

struct Mixed {
    ushort x;
    uchar y;
    char z;
    uint w;
};

template <typename Q> struct View {
    Q at;
    uint n;
    uint operator[](uint i) const thread { return at[i % n]; }
    View from(uint i) const thread { return {at + i, n - i}; }
};

template <typename Q> struct Halves {
    Q low;
    Q high;
};

template <typename Q> [[clang::noinline]] static uint summed(View<Q> v) {
    uint s = 0;
    for (uint i = 0; i < 6; ++i) s = s * 31 + v[i];
    return s;
}

template <typename Q> [[clang::noinline]] static void moved(thread View<Q> &v) {
    ++v.at;
    --v.n;
}

template <typename Q> [[clang::noinline]] static Halves<Q> halved(View<Q> v, bool turned) {
    if (turned) return {v.at + v.n / 2, v.at};
    return {v.at, v.at + v.n / 2};
}

template <typename Q> static uint viewed(Q p, uint4 w) {
    View<Q> v = {p, 16};
    uint s = summed(v) + summed(v.from(w.x & 7)) * 3;
    for (uint i = 0; i < 20; ++i) {
        s = s * 5 + (v.n ? *v.at : 1);
        if (v.n > 4 && (w.y >> i & 1)) moved(v);
    }
    Halves<Q> h = halved(View<Q>{p, 16}, w.z & 1);
    return s ^ h.low[w.w & 7] ^ h.high[1] * 7;
}

// `BYTES`, `SHORTS`, `PAIRS` and `MIXED`: pointers of `p`'s memory to those.
template <typename BYTES, typename SHORTS, typename PAIRS, typename MIXED, typename Q>
static uint2 read_as(Q p, uint4 w) {
    BYTES bytes = reinterpret_cast<BYTES>(p);
    uint s = 0;
    for (uint i = 0; i < 16; ++i) s = s * 7 + bytes[i * 3 + (w.x & 15)];
    SHORTS shorts = reinterpret_cast<SHORTS>(p);
    s = s * 31 + uint(int(shorts[w.y & 31]));
    PAIRS pairs = reinterpret_cast<PAIRS>(p);
    uint2 pair = as_type<uint2>(pairs[w.z & 7]);
    MIXED mixed = reinterpret_cast<MIXED>(p) + (w.w & 3);
    Mixed kept = *mixed;
    return uint2(s, pair.x ^ pair.y * 3 ^ (kept.x + kept.y * 5u + uint(int(kept.z)) * 7 + kept.w * 11) ^ mixed[1].y);
}

#define READ_AS(space, p)                                                                          \
    read_as<space const uchar *, space const short *, space const float2 *, space const Mixed *>(p, w)

kernel void ra_device(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    device const uint *p = in + (t & 30);
    tell(out, t, viewed(p, w), READ_AS(device, p).x, READ_AS(device, p).y);
}

kernel void ra_constant(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                        constant uint *also [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    constant uint *p = also + (t & 30);
    tell(out, t, viewed(p, w), READ_AS(constant, p).x, READ_AS(constant, p).y);
}

kernel void ra_threadgroup(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                           threadgroup uint2 *shared [[threadgroup(0)]],
                           uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    shared[t] = w.xy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uint *p = reinterpret_cast<threadgroup const uint *>(shared) + (t & 30);
    tell(out, t, viewed(p, w), READ_AS(threadgroup, p).x, READ_AS(threadgroup, p).y);
}

union Words {
    uint words[18];
    float2 pairs[9];
    Mixed mixed[9];
    uchar bytes[72];
    short shorts[36];
};

kernel void ra_thread(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    Words own;
    for (uint i = 0; i < 18; ++i) own.words[i] = in[(t + 3 * i) & 63];
    uint s = 0;
    for (uint i = 0; i < 16; ++i) s = s * 7 + own.bytes[i * 3 + (w.x & 15)];
    s = s * 31 + uint(int(own.shorts[w.y & 31]));
    own.pairs[w.z & 7].x = float(w.x & 1023);
    own.mixed[w.w & 7].y = 9;
    uint plain[18];
    for (uint i = 0; i < 18; ++i) plain[i] = own.words[i];
    thread uint *p = plain;
    tell(out, t, viewed(p, w), s, own.words[w.x & 15] ^ own.words[w.z % 18]);
}
