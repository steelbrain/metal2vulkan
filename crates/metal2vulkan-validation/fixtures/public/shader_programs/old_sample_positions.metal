// metal-std: macos-metal1.2
// metal-macos-min: 10.12
// Owned fixture: `get_sample_position` as a library for macOS 10.12 calls it, with one operand.
// The functions are those of `engine/sample_position_reads`. A fragment of a one-pixel target writes where each of the
// pass's samples lies, asked by an index only the draw knows, and sample 1 asked by a constant.
// Written for this repository; no third-party source. Loops over at most eight samples.
#include <metal_stdlib>
using namespace metal;

vertex float4 sample_position_vertex(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
}

// Buffer 1 holds the pass's sample count. `o[i]` is sample `i`'s position and `o[8]` sample 1's.
fragment float4 sample_position_reads(device float2 *o [[buffer(0)]],
                                      constant uint &count [[buffer(1)]]) {
    for (uint i = 0; i < min(count, 8u); i++) {
        o[i] = get_sample_position(i);
    }
    o[8] = get_sample_position(1);
    return float4(1.0);
}
