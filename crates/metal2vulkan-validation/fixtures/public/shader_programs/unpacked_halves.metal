// Owned fixture: words of packed normalized numbers unpacked to `half`, by each function that has
// that form. Each writes the `half`s' own bits. Read by the conformance suite's `shader_words`
// family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

kernel void uh_words(device const uint *in [[buffer(0)]], device uint2 *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    out[6 * i] = as_type<uint2>(unpack_unorm4x8_to_half(in[i]));
    out[6 * i + 1] = as_type<uint2>(unpack_snorm4x8_to_half(in[i]));
    out[6 * i + 2] = uint2(as_type<uint>(unpack_unorm2x16_to_half(in[i])),
                           as_type<uint>(unpack_snorm2x16_to_half(in[i])));
    out[6 * i + 3] = as_type<uint2>(unpack_unorm10a2_to_half(in[i]));
    out[6 * i + 4] = as_type<uint2>(unpack_snorm10a2_to_half(in[i]));
    out[6 * i + 5] = as_type<uint2>(half4(unpack_unorm565_to_half(ushort(in[i])), 0.0h));
}
