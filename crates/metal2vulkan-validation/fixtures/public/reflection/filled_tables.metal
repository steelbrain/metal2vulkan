// Owned fixture: a kernel that binds a buffer to an intersection function table, for the functions
// a later kernel's rays call. It traces no ray. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

kernel void reflection_filled_table(intersection_function_table<triangle_data, instancing> hits [[buffer(0)]],
                                    device uint *words [[buffer(1)]]) {
    hits.set_buffer(words, 2);
}
