// metal-std: metal4.1
// Owned fixture: pointers whose memory the program picks as it runs: chosen by a condition, listed,
// walked to an end, handed to functions and to methods, null among them, and references to one word
// of any memory. Thread t takes four words of the input (`words`) and writes four words from 4t on.
// Written for this repository; no third-party source.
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

struct Shared {
    uint word;
    uint twice() const { return word * 2; }
    void raise(uint by) { word += by; }
};

[[clang::noinline]] static uint walked(const uint *at, const uint *end) {
    uint s = 0;
    for (; at != end; ++at) s = s * 31 + *at;
    return s;
}

[[clang::noinline]] static uint asked(const uint *p) { return p ? *p : 9; }

[[clang::noinline]] static void added(uint &a, uint b) { a += b; }

struct View {
    uint *at;
    uint n;
    uint read(uint i) const { return at[min(i, n - 1)]; }
};

kernel void gw_walks(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     threadgroup uint *shared [[threadgroup(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    threadgroup uint *mine = shared + 4 * t;
    uint own[4];
    for (uint i = 0; i < 4; ++i) {
        own[i] = w[i] & 255;
        mine[i] = w[i] >> 8 & 255;
    }
    const uint *list[4] = {own, in + (w.x & 31), mine, nullptr};
    const uint *from = list[w.y % 3];
    uint s = walked(own, own + 4) + walked(mine, mine + 3) * 3 + walked(in, in + 5) * 5;
    uint r = walked(from, from + 1 + (w.z & 3));
    uint q = asked(list[w.w & 3]) + asked(nullptr) + asked(&own[1]) * 1000;
    tell(out, t, s, r, q);
}

kernel void gw_writes(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      threadgroup uint *shared [[threadgroup(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    threadgroup uint *mine = shared + 4 * t;
    device uint *far = out + 4 * t;
    uint own[4] = {1, 2, 3, 4};
    for (uint i = 0; i < 4; ++i) mine[i] = far[i] = i + 10;
    for (uint i = 0; i < 6; ++i) {
        uint k = w[i & 3] >> i;
        uint *p = k % 3 == 0 ? (uint *)own : k % 3 == 1 ? (uint *)mine : (uint *)far;
        p[k >> 3 & 3] += k & 255;
        added(p[k >> 5 & 3], i);
    }
    added(own[0], mine[1]);
    uint s = 0;
    for (uint i = 0; i < 4; ++i) s = s * 31 + own[i] + mine[i] * 7;
    far[3] ^= s;
}

kernel void gw_methods(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                       device Shared *far [[buffer(2)]], threadgroup Shared *shared [[threadgroup(0)]],
                       uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    Shared own = {w.x & 1023};
    far[t].word = w.y & 1023;
    shared[t].word = w.z & 1023;
    own.raise(1);
    far[t].raise(2);
    shared[t].raise(3);
    Shared *any = w.w & 1 ? (Shared *)&own : (Shared *)&shared[t];
    any->raise(1000);
    View views[2] = {{&own.word, 1}, {(uint *)&far[t], 1}};
    tell(out, t, own.twice() + far[t].twice() * 3 + shared[t].twice() * 5, views[w.x & 1].read(w.y & 3), any->twice());
}
