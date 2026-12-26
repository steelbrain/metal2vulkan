// metal-optimize: off
// Owned fixture: structs that hold textures or a function, moved whole.
// - `abs_passed`: a struct of two textures and a sampler, passed to one function by value and
//   returned by another, which exchanges the textures.
// - `abs_chosen`: the same struct, assigned whole on one side of a branch.
// - `abs_entry`: a function table's entry kept in a variable, then called.
// - `abs_entry_in_struct`: the entry in a struct with a number, passed by value and called there.
// Compiled without optimization: each struct is stored to memory whole and loaded back whole.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> base;
    texture2d<float> detail;
    array<texture2d<float>, 2> layers;
    sampler first;
    sampler second;
    float4 tint;
};

struct Pair {
    texture2d<float> base;
    texture2d<float> detail;
    sampler own;
};

static Pair exchanged(Pair p) {
    Pair q;
    q.base = p.detail;
    q.detail = p.base;
    q.own = p.own;
    return q;
}

static float4 shown(Pair p, uint gid) {
    float2 at = (float2(gid & 1, 0) + 0.5f) / 2.0f;
    return p.base.read(uint2(gid & 1, 0)) + 0.5f * p.detail.sample(p.own, at, level(0));
}

kernel void abs_passed(constant Material &m [[buffer(0)]],
                       constant uint &pick [[buffer(1)]],
                       device float4 *out [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    Pair p = {m.base, m.detail, m.first};
    out[gid] = pick == 0 ? shown(p, gid) : shown(exchanged(p), gid);
}

kernel void abs_chosen(constant Material &m [[buffer(0)]],
                       constant uint &pick [[buffer(1)]],
                       device float4 *out [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    Pair p = {m.base, m.detail, m.first};
    if (pick != 0) {
        p = Pair{m.layers[0], m.base, m.second};
    }
    out[gid] = shown(p, gid);
}

typedef uint op_t(uint);

struct Step {
    op_t *function;
    uint more;
};

static uint taken(Step s, uint x) {
    return s.function(x) + s.more;
}

kernel void abs_entry(device uint *out [[buffer(0)]],
                      visible_function_table<op_t> t [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    op_t *f = t[tid % 3u];
    out[tid] = f(tid);
}

kernel void abs_entry_in_struct(device uint *out [[buffer(0)]],
                                visible_function_table<op_t> t [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    Step s = {t[tid % 3u], 100u * (tid & 1u)};
    out[tid] = taken(s, tid);
}
