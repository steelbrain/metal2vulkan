// Owned fixture: what each setter of `MTLFunctionConstantValues` gives a function constant. Four runs
// of three constants, each run of one type, whose values an array may hold at a stride of its own, and
// one scalar constant a caller may set both by its index and by its name. A constant no value reaches
// writes the bits `UNSET` instead.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

constant float3 fcs_f1 [[function_constant(1)]];
constant float3 fcs_f2 [[function_constant(2)]];
constant float3 fcs_f3 [[function_constant(3)]];
constant half3 fcs_h1 [[function_constant(4)]];
constant half3 fcs_h2 [[function_constant(5)]];
constant half3 fcs_h3 [[function_constant(6)]];
constant bool fcs_b1 [[function_constant(7)]];
constant bool fcs_b2 [[function_constant(8)]];
constant bool fcs_b3 [[function_constant(9)]];
constant ushort2 fcs_s1 [[function_constant(10)]];
constant ushort2 fcs_s2 [[function_constant(11)]];
constant ushort2 fcs_s3 [[function_constant(12)]];
constant uint fcs_both [[function_constant(13)]];

constant uint UNSET = 0xa5a5a5a5;

#define FCS_FLOATS(at, value)                                                                      \
    out[at] = uint4(is_function_constant_defined(value) ? as_type<uint3>(float3(value))            \
                                                        : uint3(UNSET),                            \
                    0)
#define FCS_HALVES(at, value)                                                                      \
    out[at] = uint4(is_function_constant_defined(value) ? uint3(as_type<ushort3>(half3(value)))    \
                                                        : uint3(UNSET),                            \
                    1)
#define FCS_BOOL(value) (is_function_constant_defined(value) ? uint(value) : UNSET)
#define FCS_SHORTS(value) (is_function_constant_defined(value) ? as_type<uint>(ushort2(value)) : UNSET)

kernel void function_constant_setters(device uint4 *out [[buffer(0)]]) {
    FCS_FLOATS(0, fcs_f1);
    FCS_FLOATS(1, fcs_f2);
    FCS_FLOATS(2, fcs_f3);
    FCS_HALVES(3, fcs_h1);
    FCS_HALVES(4, fcs_h2);
    FCS_HALVES(5, fcs_h3);
    out[6] = uint4(FCS_BOOL(fcs_b1), FCS_BOOL(fcs_b2), FCS_BOOL(fcs_b3), 2);
    out[7] = uint4(FCS_SHORTS(fcs_s1), FCS_SHORTS(fcs_s2), FCS_SHORTS(fcs_s3), 3);
    out[8] = uint4(is_function_constant_defined(fcs_both) ? fcs_both : UNSET, 4, 4, 4);
}
