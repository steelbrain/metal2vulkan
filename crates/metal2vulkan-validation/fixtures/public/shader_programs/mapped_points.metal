// Owned fixture: points a kernel maps from the screen to a rasterization rate map's pixels and back.
// Read by the conformance suite's `quiet_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

// Thread `i` maps point `i` of the screen to the map's pixels and point `i` of those to the screen.
kernel void mp_points(constant rasterization_rate_map_data &map [[buffer(0)]],
                      device const float4 *in [[buffer(1)]], device float4 *out [[buffer(2)]],
                      constant uint &layer [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(map);
    out[i] = float4(decoder.map_screen_to_physical_coordinates(in[i].xy, layer),
                    decoder.map_physical_to_screen_coordinates(in[i].zw, layer));
}
