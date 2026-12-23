// Owned fixture (written for this repository): the quad-groups of a threadgroup of the size
// specified at dispatch, as a kernel's parameter and as Metal 3.1's program-scope variable, and
// the stage-in region as program-scope variables. Loop-free.
// - `dispatch_quadgroups_parameter`: thread i writes out[i] = (dispatch_quadgroups_per_threadgroup,
//   quadgroups_per_threadgroup, dispatch_simdgroups_per_threadgroup), each a ushort parameter.
// - `dispatch_quadgroups_global`: thread i writes the same through program-scope variables, uints.
// - `stage_in_region_global`: thread i writes the stage-in region's origin at out[2 i] and its size
//   at out[2 i + 1].
// metal-std: metal3.1
#include <metal_stdlib>
using namespace metal;

uint nominal_quad_count [[dispatch_quadgroups_per_threadgroup]];
uint quad_count [[quadgroups_per_threadgroup]];
uint nominal_simd_count [[dispatch_simdgroups_per_threadgroup]];
uint3 region_origin [[grid_origin]];
uint3 region_size [[grid_size]];

kernel void dispatch_quadgroups_parameter(
    device uint3 *out [[buffer(0)]], ushort nominal [[dispatch_quadgroups_per_threadgroup]],
    ushort own [[quadgroups_per_threadgroup]], ushort simds [[dispatch_simdgroups_per_threadgroup]],
    uint i [[thread_position_in_grid]])
{
    out[i] = uint3(nominal, own, simds);
}

kernel void dispatch_quadgroups_global(device uint3 *out [[buffer(0)]],
                                       uint i [[thread_position_in_grid]])
{
    out[i] = uint3(nominal_quad_count, quad_count, nominal_simd_count);
}

kernel void stage_in_region_global(device uint3 *out [[buffer(0)]],
                                   uint i [[thread_position_in_grid]])
{
    out[2 * i] = region_origin;
    out[2 * i + 1] = region_size;
}
