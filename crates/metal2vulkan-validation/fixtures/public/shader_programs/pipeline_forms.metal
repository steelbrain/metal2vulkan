// Owned fixture: vertex, fragment and kernel functions whose outputs, inputs or limits a pipeline's
// descriptor matches or not. Read by the conformance suite's `pipelines_made_or_not` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Placed { float4 position [[position]]; float2 at; };
struct Sized { float4 position [[position]]; float size [[point_size]]; };
struct Layered { float4 position [[position]]; uint layer [[render_target_array_index]]; };
struct Floats { float2 position [[attribute(0)]]; float2 at [[attribute(1)]]; };
struct Whole { uint2 position [[attribute(0)]]; };

static float4 corner(uint i) { return float4(i & 1, i >> 1, 0, 1); }

vertex Placed pf_vertex(uint i [[vertex_id]]) { return {corner(i), corner(i).xy}; }
vertex Sized pf_vertex_sized(uint i [[vertex_id]]) { return {corner(i), 1}; }
vertex Layered pf_vertex_layered(uint i [[vertex_id]]) { return {corner(i), 0}; }
vertex Placed pf_vertex_floats(Floats in [[stage_in]]) { return {float4(in.position, 0, 1), in.at}; }
vertex Placed pf_vertex_whole(Whole in [[stage_in]]) { return {float4(float2(in.position), 0, 1), 0}; }
vertex void pf_vertex_void(uint i [[vertex_id]], device uint *out [[buffer(0)]]) { out[i & 3] = i; }

struct Two { float4 first [[color(0)]]; float4 second [[color(1)]]; };
struct Far { float4 first [[color(0)]]; float4 last [[color(3)]]; };
struct Sources { float4 first [[color(0), index(0)]]; float4 second [[color(0), index(1)]]; };
struct Deep { float4 color [[color(0)]]; float depth [[depth(any)]]; };
struct Stenciled { float4 color [[color(0)]]; uint stencil [[stencil]]; };
struct Masked { float4 color [[color(0)]]; uint mask [[sample_mask]]; };

fragment float4 pf_float4() { return 1; }
fragment float2 pf_float2() { return 1; }
fragment float pf_float() { return 1; }
fragment uint4 pf_uint4() { return 1; }
fragment int4 pf_int4() { return 1; }
fragment Two pf_two() { return {1, 1}; }
fragment Far pf_far() { return {1, 1}; }
fragment Sources pf_sources() { return {1, 1}; }
fragment Deep pf_deep() { return {1, 0.5f}; }
fragment Stenciled pf_stenciled() { return {1, 1}; }
fragment Masked pf_masked() { return {1, 1}; }
fragment void pf_void() {}
fragment float4 pf_fetches(float4 held [[color(0)]]) { return held; }
fragment uint4 pf_fetches_uint(uint4 held [[color(0)]]) { return held; }
fragment float4 pf_reads(Placed in [[stage_in]]) { return in.at.xyxy; }

kernel void pf_kernel(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = i;
}

kernel void pf_kernel_floats(Floats in [[stage_in]], device float2 *out [[buffer(30)]],
                             uint i [[thread_position_in_grid]]) {
    out[i] = in.position + in.at;
}

// 48,000 bytes, past the 32 KiB a threadgroup has.
kernel void pf_kernel_long(device uint *out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup uint held[12000];
    held[i] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = held[(i * 7) % 12000];
}

[[max_total_threads_per_threadgroup(2048)]]
kernel void pf_kernel_many(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = i;
}
