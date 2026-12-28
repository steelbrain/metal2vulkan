// Owned fixture: unsigned differences that a program puts 0 in the place of (`lower::arith::difference`),
// in the shapes Metal's compiler leaves as they are, and the ones it makes `llvm.usub.sat`; and
// differences that never meet a 0. The translator's tests read the modules' shape. Written for this
// repository.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

#define KERNEL(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],         \
                     constant uint *others [[buffer(2)]], uint i [[thread_position_in_grid]])
#define READ uint a = in[2 * i], b = in[2 * i + 1]

[[gnu::noinline]] static uint less(uint a, uint b) { return a - b; }

// Held at 0.
KERNEL(saturating) { READ; out[i] = subsat(a, b); }
KERNEL(chosen) { READ; out[i] = a < b ? 0u : a - b; }
KERNEL(branched) { READ; uint r = 0; if (a > b) r = a - b; out[i] = r; }
KERNEL(beside_a_load) {
    READ;
    uint r = 0, s = 7;
    if (b <= a) { r = a - b; s = others[5]; }
    out[2 * i] = r;
    out[2 * i + 1] = s;
}
KERNEL(behind_another_condition) {
    READ;
    uint r = 0;
    if (a >= b && in[i + 64] > 3u) r = a - b;
    out[i] = r;
}
KERNEL(of_a_function) { READ; out[i] = a < b ? 0u : less(a, b); }
KERNEL(of_a_function_beside_a_load) {
    READ;
    uint r = 0, s = 7;
    if (a >= b) { r = less(a, b); s = others[5]; }
    out[2 * i] = r;
    out[2 * i + 1] = s;
}
KERNEL(factor) { READ; out[i] = uint(a >= b) * less(a, b); }
KERNEL(masked) { READ; out[i] = -uint(a >= b) & less(a, b); }
KERNEL(vector) {
    READ;
    uint2 v = uint2(a, b), w = uint2(in[i + 64], in[i + 65]);
    v = select(uint2(less(v.x, w.x), less(v.y, w.y)), uint2(0), v < w);
    out[i] = v.x * 3u + v.y;
}
KERNEL(sixteen_bits) {
    const device ushort *in16 = (const device ushort *)in;
    ushort a = in16[2 * i], b = in16[2 * i + 1], r = 0;
    uint s = 7;
    if (a >= b) { r = a - b; s = others[5]; }
    out[2 * i] = r;
    out[2 * i + 1] = s;
}

// Never beside a 0, or beside another comparison.
KERNEL(wrapped) { READ; out[i] = a >= b ? a - b : a; }
KERNEL(distance_apart) { READ; out[i] = a >= b ? a - b : less(b, a); }
KERNEL(uncompared) { READ; out[i] = a - b; }
KERNEL(of_another_comparison) { READ; out[i] = in[i + 64] < b ? 0u : a - b; }
KERNEL(of_a_signed_comparison) { READ; out[i] = int(a) < int(b) ? 0u : a - b; }
