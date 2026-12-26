// Owned fixture: a visible function that reads a buffer bound at program scope, which
// `seldom_calls.metal` calls. Written for this repository; no third-party source.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

constant uint *constant words [[buffer(0)]];

[[visible]] uint rk_bound(uint i) {
    return words[i] * 3;
}
