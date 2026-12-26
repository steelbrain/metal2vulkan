// Owned fixture: arguments that function constants of every type allow.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant bool of_bool [[function_constant(0)]];
constant char of_char [[function_constant(1)]];
constant uchar of_uchar [[function_constant(2)]];
constant short of_short [[function_constant(3)]];
constant ushort of_ushort [[function_constant(4)]];
constant int of_int [[function_constant(5)]];
constant uint of_uint [[function_constant(6)]];
constant half of_half [[function_constant(7)]];
constant float of_float [[function_constant(8)]];

// Each argument is there where its constant is not zero, and read there alone.
kernel void predicates(device uint *out [[buffer(0)]],
                       constant uint &by_bool [[buffer(1), function_constant(of_bool)]],
                       constant uint &by_char [[buffer(2), function_constant(of_char)]],
                       constant uint &by_uchar [[buffer(3), function_constant(of_uchar)]],
                       constant uint &by_short [[buffer(4), function_constant(of_short)]],
                       constant uint &by_ushort [[buffer(5), function_constant(of_ushort)]],
                       constant uint &by_int [[buffer(6), function_constant(of_int)]],
                       constant uint &by_uint [[buffer(7), function_constant(of_uint)]],
                       constant uint &by_half [[buffer(8), function_constant(of_half)]],
                       constant uint &by_float [[buffer(9), function_constant(of_float)]]) {
    out[0] = of_bool ? by_bool : 1000;
    out[1] = of_char ? by_char : 1001;
    out[2] = of_uchar ? by_uchar : 1002;
    out[3] = of_short ? by_short : 1003;
    out[4] = of_ushort ? by_ushort : 1004;
    out[5] = of_int ? by_int : 1005;
    out[6] = of_uint ? by_uint : 1006;
    out[7] = of_half ? by_half : 1007;
    out[8] = of_float ? by_float : 1008;
}
