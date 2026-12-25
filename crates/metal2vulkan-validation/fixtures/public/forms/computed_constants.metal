// Owned fixture: program-scope constants Metal computes from function constants before a pipeline's
// first thread: a float made an integer, and a sum of vectors. `initializers_unread` reads neither.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float scale [[function_constant(0)]];
constant float2 pair [[function_constant(1)]];
constant int whole = int(scale);
constant float2 sums = pair + float2(scale, 1.0f);

kernel void initializer_of_a_whole(device int *out [[buffer(0)]]) { out[0] = whole; }

kernel void initializer_of_a_vector(device float2 *out [[buffer(0)]]) { out[0] = sums; }

kernel void initializers_unread(device float *out [[buffer(0)]]) { out[0] = scale; }
