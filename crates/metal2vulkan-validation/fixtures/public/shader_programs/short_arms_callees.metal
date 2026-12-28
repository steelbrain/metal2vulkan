// metal-std: metal4.0
//
// Owned fixture: visible functions whose short arms hold a function of a quad or of a SIMD group, which a
// kernel of another library links. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

[[visible]] uint broadcast_in_an_arm(uint x, uint taken) {
    uint r = 7777u;
    if (taken != 0) { r = quad_broadcast_first(x); }
    return r;
}

[[visible]] uint first_in_an_arm(uint x, uint taken) {
    uint r = 7777u;
    if (taken != 0) { r = x + uint(simd_is_first()); }
    return r;
}
