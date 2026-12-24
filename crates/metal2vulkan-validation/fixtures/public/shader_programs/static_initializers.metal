// metal-fast-math: off
// Owned fixture: program-scope constants computed from function constants. Read by the conformance
// suite's `shader_programs` family. Constant 3 (`b`) is one a case never gives a value, so what `b`
// itself fills is undefined, and a case compares none of it. Written for this repository.
#include <metal_stdlib>
using namespace metal;

constant float x [[function_constant(0)]];
constant uint n [[function_constant(1)]];
constant uint a [[function_constant(2)]];
constant uint b [[function_constant(3)]];

constant float reciprocal = 1.0f / x;
constant float quotient = (x - x) / x;
constant half narrow = 1.0h / half((1u << (n & 31)) - 1u);
constant float twice = x * 2.0f;
constant float raised = x + 0.5f;
constant float shared_by_255 = x / 255.0f;
constant float negated = -x;
constant float lowered = x - 1.0f;

// Every word is the constant's bits, but word 1, whether the quotient is a NaN.
kernel void si_floats(device uint *out [[buffer(0)]]) {
    out[0] = as_type<uint>(reciprocal);
    out[1] = isnan(quotient);
    out[2] = as_type<ushort>(narrow);
    out[3] = as_type<uint>(twice);
    out[4] = as_type<uint>(raised);
    out[5] = as_type<uint>(shared_by_255);
    out[6] = as_type<uint>(negated);
    out[7] = as_type<uint>(lowered);
}

struct Settings {
    uint first;
    uint second;
    float third;
};

constant Settings settings = {a, b, 0.75f};
constant uint4 lanes = uint4(a, 7, 8, b);
constant uint table[3] = {a, b, 9};

// Words 1, 6, 8 and 12 are `b`'s own, and word 17 holds its bits.
kernel void si_unsupplied(device uint *out [[buffer(0)]], constant uint &i [[buffer(1)]]) {
    out[0] = settings.first;
    out[1] = settings.second;
    out[2] = as_type<uint>(settings.third);
    *(device packed_uint4 *)(out + 3) = lanes;
    out[7] = table[i];
    out[8] = table[i + 1];
    out[9] = table[i + 2];
    out[10] = lanes[i + 1];
    out[11] = lanes[i + 2];
    *(device packed_uint4 *)(out + 12) = uint4(b, 7, 8, 9);
    *(device packed_float4 *)(out + 16) = float4(0.0f, as_type<float>(b), 0.5f, 1.0f);
}
