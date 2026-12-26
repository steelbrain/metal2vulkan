#include <metal_stdlib>
using namespace metal;

// Buffers a program names at its own scope, read in another order than they are declared in, by a
// function kept out of line, behind a constant, or beside an argument; and by fragment functions.
constant bool gate [[function_constant(0)]];
constant uint *constant declared_first [[buffer(3)]];
constant uint *constant declared_second [[buffer(1)]];
constant uint &constant declared_third [[buffer(2)]];
device uint *constant declared_fourth [[buffer(4)]];
constant uint *constant never_read [[buffer(5)]];

kernel void backwards(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    declared_fourth[at] = 0x40 + at;
    out[at] = declared_third;
    out[2 + at] = declared_second[at];
    out[4 + at] = declared_first[at];
}

[[gnu::noinline]] static uint told(uint at) {
    return declared_first[at];
}

kernel void through_a_call(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    out[at] = declared_third;
    out[2 + at] = told(at);
}

kernel void behind_a_constant(device uint *out [[buffer(0)]], constant uint *own [[buffer(6)]],
                              uint at [[thread_position_in_grid]]) {
    out[at] = own[at];
    if (gate) {
        out[2 + at] = declared_second[at];
    }
}

kernel void none_of_them(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    out[at] = at;
}

vertex float4 corners(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0.25f * float(declared_third), 1.0f);
}

fragment float4 shown_alone() {
    return float4(float(declared_third), float(declared_second[0]), 0.0f, 1.0f);
}

fragment float4 shown_beside(constant float4 &own [[buffer(0)]]) {
    return own + float(declared_first[1]);
}
