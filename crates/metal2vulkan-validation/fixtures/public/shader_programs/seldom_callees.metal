// Owned fixture: the visible functions `seldom_calls.metal` calls. Written for this repository; no
// third-party source.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

struct Two {
    uint x;
    uint y;
};

[[visible]] uint rk_twice(uint x) {
    return x * 2;
}

[[visible]] uint rk_square(uint x) {
    return x * x;
}

[[visible]] uint rk_sum(Two two) {
    return two.x * 1000 + two.y;
}
