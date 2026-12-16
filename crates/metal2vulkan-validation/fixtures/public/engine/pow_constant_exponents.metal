// Owned fixture: `pow` and `powr` raised to a constant integer exponent, precise and fast, on
// `float` and `half`, without fast math (`-fno-fast-math`: no call carries `nnan` or `ninf`, so a
// NaN or infinite operand asks a defined question, and the symbols are the precise ones).
//
// Thread t of 20 reads `xf[t]` and `xh[t]` and writes 30 words at `out[30 t]`: for each exponent
// k of 2, 3, 8, 15 and 16 (in that order, six words each) the bits of `precise::pow(x, k)`
// (`air.pow.f32`), `fast::pow(x, k)` (`air.fast_pow.f32`), `precise::powr(x, k)`
// (`air.powr.f32`) and `fast::powr(x, k)` (`air.fast_powr.f32`), then of the `half` `pow(h, k)`
// (`air.pow.f16`) and `powr(h, k)` (`air.powr.f16`), each zero-extended. Threads 0 to 4 also read
// `vf[t]` and `vh[t]`, the same operands four at a time, and write 16 words at `out[600 + 16 t]`:
// `precise::pow(v, 3)` (`air.pow.v4f32`), `fast::powr(v, 16)` (`air.fast_powr.v4f32`), and the
// `half4` `pow(w, 15)` (`air.pow.v4f16`) and `powr(w, 2)` (`air.powr.v4f16`), each exponent a
// splat. Every exponent is a literal, so the call's exponent operand is a constant unless Metal's
// compiler folds or expands the call. Loop-free.
// metal-fast-math: off
#include <metal_stdlib>
using namespace metal;

#define POWERS(k, j)                                                          \
    o[6 * j + 0] = as_type<uint>(precise::pow(x, float(k)));                  \
    o[6 * j + 1] = as_type<uint>(fast::pow(x, float(k)));                     \
    o[6 * j + 2] = as_type<uint>(precise::powr(x, float(k)));                 \
    o[6 * j + 3] = as_type<uint>(fast::powr(x, float(k)));                    \
    o[6 * j + 4] = uint(as_type<ushort>(pow(h, half(k))));                    \
    o[6 * j + 5] = uint(as_type<ushort>(powr(h, half(k))));

kernel void pow_constant_exponents(
    device const float *xf [[buffer(0)]],
    device const half *xh [[buffer(1)]],
    device const float4 *vf [[buffer(2)]],
    device const half4 *vh [[buffer(3)]],
    device uint *out [[buffer(4)]],
    uint t [[thread_position_in_grid]])
{
    const float x = xf[t];
    const half h = xh[t];
    device uint *o = out + 30 * t;
    POWERS(2, 0)
    POWERS(3, 1)
    POWERS(8, 2)
    POWERS(15, 3)
    POWERS(16, 4)
    if (t < 5) {
        const float4 v = vf[t];
        const half4 w = vh[t];
        device uint4 *p = (device uint4 *)(out + 600 + 16 * t);
        p[0] = as_type<uint4>(precise::pow(v, float4(3.0f)));
        p[1] = as_type<uint4>(fast::powr(v, float4(16.0f)));
        p[2] = uint4(as_type<ushort4>(pow(w, half4(15.0h))));
        p[3] = uint4(as_type<ushort4>(powr(w, half4(2.0h))));
    }
}
