// The high halves of products of 64-bit integers.
#include <metal_stdlib>
using namespace metal;

kernel void wp_high(constant ulong2 *x [[buffer(0)]], device ulong4 *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    ulong2 a = x[i];
    long2 s = as_type<long2>(a);
    ulong2 u = mulhi(a, a.yx + ulong2(i, 0));
    out[i] = ulong4(as_type<ulong>(mulhi(s.x, s.y)), mulhi(a.x, a.y), as_type<ulong>(mulhi(s, s.yx).x),
                    u.x ^ u.y);
}
