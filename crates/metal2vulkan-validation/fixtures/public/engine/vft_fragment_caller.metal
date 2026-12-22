// Owned MSL: a fragment function that calls visible functions through a `visible_function_table`,
// as `vft_vertex_caller`'s vertex function does. The fragment at pixel (x, 0) calls entry
// `x % size` of the `uint(uint, uint)` table at fragment buffer 1 with (x, 3) and writes the
// result to word `x` of fragment buffer 0 (0xfffffffd for a null entry, 0xfffffffe for an empty
// table, 0xffffffff for a null table). `vft_fragment_vertex` draws one triangle over the target.
// The functions come from `visible_table_functions.metal`, which the pipeline's fragment stage
// links. Loop-free.
#include <metal_stdlib>
using namespace metal;

using WordOp = uint(uint, uint);

vertex float4 vft_fragment_vertex(uint vid [[vertex_id]]) {
    return float4(vid == 1u ? 3.0f : -1.0f, vid == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
}

fragment float4 vft_fragment_dispatch(float4 at [[position]],
                                      device uint *out [[buffer(0)]],
                                      visible_function_table<WordOp> ops [[buffer(1)]]) {
    uint x = uint(at.x);
    uint r = 0xffffffffu;
    if (!is_null_visible_function_table(ops)) {
        uint n = ops.size();
        r = 0xfffffffeu;
        if (n > 0u) {
            WordOp *f = ops[x % n];
            r = f == nullptr ? 0xfffffffdu : f(x, 3u);
        }
    }
    out[x] = r;
    return float4(0.0f);
}
