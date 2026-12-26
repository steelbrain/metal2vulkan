#include <metal_stdlib>
using namespace metal;

struct Row { float4 row; };
struct Shaped {
    texture2d<half> flat; texture2d_array<float> layers; sampler smooth; float2x2 turn; constant Row *rows; device uint &word;
    array_ref<float> held; long wide; ulong wider; short narrow; char tiny; packed_float3 packed; const char kept; const bool shown; const float set; const int count; const uint2 pair;
};
[[stitchable]] float4 of_shapes(const thread Shaped &shaped, float2 at) { return float4(shaped.flat.sample(shaped.smooth, at)) + shaped.rows[0].row; }
struct Empty {};
// Types behind a reference to a constant, which a type's description states as a qualifier.
[[stitchable]] float of_constants(const thread texture2d<half> &flat, const thread texture2d_array<float> &layers, const thread float2x2 &turn,
                                  const thread bool &shown, const thread uchar &tiny, const thread int &count, const thread packed_float3 &packed,
                                  constant Row *const thread &rows, const thread Empty &empty) {
    return float(flat.get_width() + layers.get_width()) + turn[0].x + shown + tiny + count + packed[0] + rows->row.x;
}
[[stitchable]] void of_void(device void *bytes, constant const void *read) { *(device uint *)bytes = *(constant uint *)read; }
