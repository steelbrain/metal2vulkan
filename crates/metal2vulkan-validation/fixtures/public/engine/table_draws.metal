// Owned MSL: a draw whose vertex and fragment functions each call two entries of a visible-function
// table of their own, and write what the four calls answered.
//
// Instance `c` is the pixel column `c` of a target 8 wide and 1 high. Its vertex function calls
// entries 0 and 1 of the `uint(uint, uint)` table at vertex buffer 1 with (c, 3), its fragment
// function the same entries of the table at fragment buffer 1, and the pixel takes the four words in
// that order: 0xffffffff where the table is null, 0xfffffffe past the table's end, 0xfffffffd for a
// null entry. The functions come from `visible_table_functions.metal`, which the pipeline's stages
// link. Loop-free.
#include <metal_stdlib>
using namespace metal;

using WordOp = uint(uint, uint);

static uint called(visible_function_table<WordOp> ops, uint entry, uint a) {
    if (is_null_visible_function_table(ops)) {
        return 0xffffffffu;
    }
    if (entry >= ops.size()) {
        return 0xfffffffeu;
    }
    WordOp *f = ops[entry];
    return f == nullptr ? 0xfffffffdu : f(a, 3u);
}

struct Column {
    float4 at [[position]];
    uint column [[flat]];
    uint2 vertex_said [[flat]];
};

vertex Column table_draw_vertex(uint corner [[vertex_id]], uint column [[instance_id]],
                                visible_function_table<WordOp> ops [[buffer(1)]]) {
    Column out;
    float left = float(column + (corner & 1u)) / 4.0f - 1.0f;
    out.at = float4(left, corner < 2u ? 1.0f : -1.0f, 0.0f, 1.0f);
    out.column = column;
    out.vertex_said = uint2(called(ops, 0u, column), called(ops, 1u, column));
    return out;
}

fragment uint4 table_draw_fragment(Column in [[stage_in]],
                                   visible_function_table<WordOp> ops [[buffer(1)]]) {
    return uint4(in.vertex_said, called(ops, 0u, in.column), called(ops, 1u, in.column));
}
