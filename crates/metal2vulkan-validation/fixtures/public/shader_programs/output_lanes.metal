// Owned fixture: fragment functions that return one to four components of floats and of unsigned and
// signed integers. Which color formats Metal makes a pipeline of each with is the question of the
// conformance suite's `pipelines_made_or_not` family; nothing here is drawn. Written for this
// repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Placed { float4 position [[position]]; };

vertex Placed ol_vertex(uint i [[vertex_id]]) { return {float4(i & 1, i >> 1, 0, 1)}; }

fragment float ol_float() { return 1; }
fragment float2 ol_float2() { return 1; }
fragment float3 ol_float3() { return 1; }
fragment float4 ol_float4() { return 1; }

fragment uint ol_uint() { return 1; }
fragment uint2 ol_uint2() { return 1; }
fragment uint3 ol_uint3() { return 1; }
fragment uint4 ol_uint4() { return 1; }

fragment int ol_int() { return 1; }
fragment int2 ol_int2() { return 1; }
fragment int3 ol_int3() { return 1; }
fragment int4 ol_int4() { return 1; }
