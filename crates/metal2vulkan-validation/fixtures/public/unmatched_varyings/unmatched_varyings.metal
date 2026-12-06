// Owned fixture for the conformance case `unmatched-varyings`: render pipelines whose fragment
// function reads a varying at a key and type its vertex function does not write, the shapes link
// refuses as `UnmatchedVarying` (`NotRepresentable`), and one whose types match.
//
// `uv_vertex` draws Metal's fullscreen triangle and writes `user(locn0)` as a `float4` holding the
// same value at every vertex, (0.25, 0.5, 0.75, 1.0). Each fragment function reads its input flat
// and returns the bits it read as a `uint4`, unconverted:
//
// - `uv_float4` reads `user(locn0)` as the `float4` it is written as (the control);
// - `uv_int4` as an `int4` (another numeric class);
// - `uv_half4` as a `half4` (another bit width), each lane's 16 bits zero-extended;
// - `uv_float2` as a `float2` (another component count alone), lanes 2 and 3 zero;
// - `uv_unwritten` reads `user(locn1)`, which no output writes.
#include <metal_stdlib>
using namespace metal;

struct UvOut {
    float4 position [[position]];
    float4 v [[user(locn0)]];
};

vertex UvOut uv_vertex(uint vid [[vertex_id]]) {
    float2 corner = float2((vid << 1) & 2, vid & 2);
    UvOut out;
    out.position = float4(corner * 2.0f - 1.0f, 0.0f, 1.0f);
    out.v = float4(0.25f, 0.5f, 0.75f, 1.0f);
    return out;
}

struct UvFloat4 {
    float4 v [[user(locn0), flat]];
};

fragment uint4 uv_float4(UvFloat4 in [[stage_in]]) {
    return as_type<uint4>(in.v);
}

struct UvInt4 {
    int4 v [[user(locn0), flat]];
};

fragment uint4 uv_int4(UvInt4 in [[stage_in]]) {
    return as_type<uint4>(in.v);
}

struct UvHalf4 {
    half4 v [[user(locn0), flat]];
};

fragment uint4 uv_half4(UvHalf4 in [[stage_in]]) {
    return uint4(as_type<ushort4>(in.v));
}

struct UvFloat2 {
    float2 v [[user(locn0), flat]];
};

fragment uint4 uv_float2(UvFloat2 in [[stage_in]]) {
    return uint4(as_type<uint2>(in.v), 0u, 0u);
}

struct UvUnwritten {
    float4 w [[user(locn1), flat]];
};

fragment uint4 uv_unwritten(UvUnwritten in [[stage_in]]) {
    return as_type<uint4>(in.w);
}
