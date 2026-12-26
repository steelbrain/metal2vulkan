// Owned fixture: a kernel that takes what ray tracing takes as arguments of its own, acceleration
// structures of both kinds and an intersection function table, and traces no ray: it uses the buffer
// behind them alone. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

kernel void reflection_ray_arguments(instance_acceleration_structure scene [[buffer(0)]],
                                     primitive_acceleration_structure mesh [[buffer(1)]],
                                     intersection_function_table<triangle_data, instancing> hits
                                     [[buffer(2)]],
                                     device uint *words [[buffer(3)]],
                                     uint tid [[thread_position_in_grid]]) {
    words[tid] = tid;
}
