// Owned fixture: MSL's packed pixel types, each loaded from a buffer into `float`s and, where MSL
// has it, `half`s, and stored again.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A lane is a whole number of its format's parts: `parts` times it, rounded, is that number.
template <template <typename> class Pixel, typename T>
static void through(const device Pixel<T> *in, device Pixel<T> *again, device float4 *lanes, float parts) {
    T value = in[0];
    lanes[0] = float4(0);
    for (uint i = 0; i < vec_elements<T>::value; i++)
        lanes[0][i] = rint(float(((thread make_scalar_t<T> *)&value)[i]) * parts);
    again[0] = value;
}

#define ONE(P, T, PARTS) through<P, T>((const device P<T> *)in, (device P<T> *)again, lanes, PARTS); again++; lanes++;
#define BOTH(P, H, F, PARTS) ONE(P, H, PARTS) ONE(P, F, PARTS)
kernel void pixels(const device ulong *words [[buffer(0)]], device ulong *again [[buffer(1)]],
                   device float4 *lanes [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    const device ulong *in = words + t;
    again += 26 * t;
    lanes += 26 * t;
    BOTH(r8unorm, half, float, 255) BOTH(r8snorm, half, float, 127)
    BOTH(rg8unorm, half2, float2, 255) BOTH(rg8snorm, half2, float2, 127)
    BOTH(rgba8unorm, half4, float4, 255) BOTH(rgba8snorm, half4, float4, 127)
    BOTH(srgba8unorm, half4, float4, 64) BOTH(rgb10a2, half4, float4, 1023)
    BOTH(rg11b10f, half3, float3, 1024) BOTH(rgb9e5, half3, float3, 1024)
    ONE(r16unorm, float, 65535) ONE(r16snorm, float, 32767)
    ONE(rg16unorm, float2, 65535) ONE(rg16snorm, float2, 32767)
    ONE(rgba16unorm, float4, 65535) ONE(rgba16snorm, float4, 32767)
}
