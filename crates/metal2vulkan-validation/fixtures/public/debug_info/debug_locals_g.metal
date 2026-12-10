// Owned fixture: one kernel and one vertex and fragment pair, each holding a local array read at
// an index known only at run time, so Metal's compiler keeps the array in memory (an `alloca`),
// beside locals it keeps in registers. Compiled with full debug info, a module describes such
// locals to the debugger with calls to LLVM's debug markers (`llvm.dbg.*`), whose operands are
// metadata. `debug_locals_g.metal` is this text followed by the line that compiles it with `-g`,
// and the translator gives both modules the same SPIR-V
// (`metal2vulkan/src/tests/engine_debug_info.rs`). Written for this repository; no third-party
// source. `scripts/regen-air-fixtures/regen-air-fixtures.sh --dir debug_info` compiles both; no
// translator sweep reads this directory.
//
// - `dbg_gather`: eight values of `in` from eight times the thread's index, each scaled by one
//   more than its position, into a local array; the thread writes the entry at `(id + pick) & 7`
//   plus the entry at `pick & 7`.
// - `dbg_corner`: two triangles covering the target from the vertex index through a local table
//   of six corners, passing the corner on as the coordinate.
// - `dbg_tint`: one of four colours of a local palette, each scaled by `tint`, chosen by the cell
//   of a two-by-two grid the coordinate falls in.
#include <metal_stdlib>
using namespace metal;

kernel void dbg_gather(device const float *in [[buffer(0)]],
                       device float *out [[buffer(1)]],
                       constant uint &pick [[buffer(2)]],
                       uint id [[thread_position_in_grid]])
{
    float taps[8];
    for (uint i = 0; i < 8; ++i) {
        taps[i] = in[id * 8 + i] * float(i + 1);
    }
    out[id] = taps[(id + pick) & 7] + taps[pick & 7];
}

struct DbgOut {
    float4 position [[position]];
    float2 uv;
};

vertex DbgOut dbg_corner(uint vid [[vertex_id]])
{
    const float2 corners[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f),
        float2(1.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f),
    };
    float2 c = corners[vid % 6];
    DbgOut out;
    out.position = float4(c.x * 2.0f - 1.0f, 1.0f - c.y * 2.0f, 0.0f, 1.0f);
    out.uv = c;
    return out;
}

fragment float4 dbg_tint(DbgOut in [[stage_in]], constant float4 &tint [[buffer(0)]])
{
    float4 palette[4] = {
        float4(1.0f, 0.0f, 0.0f, 1.0f) * tint, float4(0.0f, 1.0f, 0.0f, 1.0f) * tint,
        float4(0.0f, 0.0f, 1.0f, 1.0f) * tint, float4(1.0f, 1.0f, 1.0f, 1.0f) * tint,
    };
    uint2 cell = uint2(saturate(in.uv) * 1.99f);
    return palette[cell.x + cell.y * 2];
}
// metal-debug-info: full
