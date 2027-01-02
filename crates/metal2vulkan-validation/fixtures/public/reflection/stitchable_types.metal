// Owned fixture: stitchable functions whose signatures have a type of every kind Metal's returnType
// and arguments tell apart (and the ones it gives no data type for). Nothing calls them.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

enum Plain : uint { first, second };
enum class Scoped : uchar { one, two };
union Either { float f; int i; };
struct Inner { float a; half2 b; };
struct Packed { float2 p; int k[3]; packed_float3 q; half3 h; };
struct Nested {
    Inner i; Inner j[2]; device float *p; texture2d<float> t; sampler s; float2x2 m; bool b; Plain e;
    array<int, 3> ar;
};

[[stitchable]] half4 scaled(half4 c, float k) { return c * k; }
[[stitchable]] Packed values(Packed a, bool b, char c, uchar4 d, float3x3 m, half2x2 n, long l, ushort2 us,
                             packed_float3 pf, packed_half4 ph, float2x4 w, bfloat bf, bfloat3 b3) { return a; }
[[stitchable]] float untyped(Plain e, Scoped s, Either u, array<float, 4> ar, array<texture2d<float>, 3> t,
                             visible_function_table<float(float)> v, rgba8unorm<half4> g) { return ar[0]; }
[[stitchable]] void pointers(thread float &o, device int *q, constant Packed &a, threadgroup uint *w,
                             device void *v, device atomic_uint *at, device float *device *pp,
                             constant float (&r)[4], device int2 (*rows)[3], constant array<float4, 2> &aa) { o = q[0]; }
[[stitchable]] float nested(Nested n, device Nested &r) { return n.i.a; }
[[stitchable]] float4 textures(texture2d<float> t, sampler s, texture2d<half, access::read_write> r,
                               depth2d<float> d, texture2d_array<uint> ta, texture3d<short, access::write> w,
                               texture1d<float> a, texture1d_array<float> b, texturecube<half> c,
                               texturecube_array<float> ca, texture2d_ms<float> ms, texture2d_ms_array<float> ma,
                               depth2d_array<float> da, depthcube<float> dc, depthcube_array<float> dca,
                               depth2d_ms<float> dm, texture_buffer<float> tb) { return t.sample(s, float2(0)); }
[[stitchable]] device float *passed(device float *p) { return p; }
[[visible]] float unstitched(float x) { return x; }
// The stitchable entry of the private-answers-of-a-function conformance case.
[[stitchable]] uint3 ck_stitchable(uint a) { return a; }
