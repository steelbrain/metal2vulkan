// Owned fixture: the visible functions `linked_calls.metal`'s kernels call. The kernel only gives
// the module an entry point. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Bound {
    texture2d<float> image;
    sampler state;
};

// Calls itself `n` deep, and switches on the answer, two of whose values go one way.
[[visible]] uint lf_descend(uint n) {
    if (n == 0) {
        return 1;
    }
    uint below = lf_descend(n - 1);
    uint scale;
    switch (below % 5) {
    case 1:
    case 4:
        scale = 3;
        break;
    case 2:
        scale = below;
        break;
    default:
        scale = n * 7;
        break;
    }
    return below + scale + 1;
}

[[visible]] float4 lf_shade(const constant void *bound, float2 at) {
    const constant Bound *held = static_cast<const constant Bound *>(bound);
    return held->image.sample(held->state, at, level(0.0f));
}

kernel void linked_functions(device uint *out [[buffer(0)]]) { out[0] = 0; }
