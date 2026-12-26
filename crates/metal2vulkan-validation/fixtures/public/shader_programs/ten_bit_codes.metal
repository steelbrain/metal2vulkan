// Owned fixture: words of ten-bit codes, signed and unsigned, unpacked. Read by the conformance
// suite's `quiet_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

kernel void tb_codes(device const uint *in [[buffer(0)]], device float4 *out [[buffer(1)]],
                     device float4 *halves [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[2 * i] = unpack_snorm10a2_to_float(in[i]);
    out[2 * i + 1] = unpack_unorm10a2_to_float(in[i]);
    halves[i] = float4(unpack_snorm10a2_to_half(in[i]));
}
