#include <metal_stdlib>
using namespace metal;

constant uint first [[function_constant(0)]];
constant uint second [[function_constant(1)]];
constant bool gate [[function_constant(2)]];
constant uint after = first + 1;

struct Outer { float4 row; uint tail[4]; };

// Textures whose places are constants, alone and behind another constant, read by each access.
kernel void placed_textures(device float4 *out [[buffer(0)]],
                            texture2d<float> sampled [[texture(first)]],
                            texture2d<float, access::read> read [[texture(after)]],
                            texture2d<float> gated_sampled [[texture(second), function_constant(gate)]],
                            texture2d<float, access::read> gated_read [[texture(second + 1), function_constant(gate)]],
                            texture2d<float, access::write> written [[texture(second + 2)]],
                            texture2d<float, access::write> gated_written [[texture(second + 3), function_constant(gate)]],
                            texture2d<float> unused_sampled [[texture(second + 4), function_constant(gate)]],
                            texture2d<float, access::read> unused_read [[texture(second + 5), function_constant(gate)]],
                            texture2d<float, access::write> unused_written [[texture(second + 6), function_constant(gate)]],
                            sampler near [[sampler(second)]],
                            uint2 place [[thread_position_in_grid]]) {
    float4 sum = sampled.sample(near, (float2(place) + 0.5) / 4.0) + 2.0 * read.read(place);
    written.write(sum, place);
    if (gate) {
        sum += 4.0 * gated_sampled.read(place) + 8.0 * gated_read.read(place);
        gated_written.write(sum, place);
    }
    out[place.y * 4 + place.x] = sum;
}

// Arrays of textures whose first place is a constant.
kernel void placed_texture_arrays(device float4 *out [[buffer(0)]],
                                  array<texture2d<float>, 3> several [[texture(first)]],
                                  array<texture2d<float, access::write>, 2> written [[texture(second), function_constant(gate)]],
                                  uint2 place [[thread_position_in_grid]]) {
    float4 sum = several[0].read(place) + 2.0 * several[1].read(place) + 4.0 * several[2].read(place);
    if (gate) {
        written[0].write(sum, place);
        written[1].write(sum + 1.0, place);
    }
    out[place.y * 4 + place.x] = sum;
}

// Buffers whose places are constants.
kernel void placed_buffers_by_constants(device uint *out [[buffer(0)]],
                                        constant Outer &one [[buffer(first)]],
                                        const device uint *words [[buffer(after)]],
                                        device uint *written [[buffer(second)]],
                                        constant uint *gated_words [[buffer(second + 1), function_constant(gate)]],
                                        device Outer *gated_written [[buffer(second + 2), function_constant(gate)]],
                                        const device Outer *unused [[buffer(second + 3)]],
                                        threadgroup uint *shared_words [[threadgroup(first)]],
                                        uint thread_index [[thread_index_in_threadgroup]]) {
    shared_words[thread_index] = one.tail[thread_index];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = shared_words[3 - thread_index] + words[thread_index];
    written[thread_index] = sum + 0x100;
    if (gate) {
        sum += gated_words[thread_index];
        gated_written[1].tail[thread_index] = sum;
    }
    out[thread_index] = sum;
}

struct Placed { float4 position [[position]]; float4 tint; };

vertex Placed placed_vertex(uint vertex_index [[vertex_id]],
                            constant float4 *tints [[buffer(first)]],
                            texture2d<float> sampled [[texture(second)]],
                            texture2d<float> gated_sampled [[texture(second + 1), function_constant(gate)]]) {
    Placed placed;
    placed.position = float4(vertex_index == 1 ? 3.0 : -1.0, vertex_index == 2 ? 3.0 : -1.0, 0.5, 1.0);
    placed.tint = tints[0] + sampled.read(uint2(0));
    if (gate) {
        placed.tint += gated_sampled.read(uint2(1, 0));
    }
    return placed;
}

struct Shaded {
    float4 one [[color(first)]];
    float4 two [[color(second), function_constant(gate)]];
};

fragment Shaded placed_fragment(Placed placed [[stage_in]],
                                texture2d<float> sampled [[texture(first)]],
                                texture2d<float> gated_sampled [[texture(second), function_constant(gate)]],
                                texture2d<float, access::read> gated_read [[texture(second + 1), function_constant(gate)]],
                                texture2d<float, access::write> written [[texture(second + 2)]],
                                texture2d<float> unused_sampled [[texture(second + 3), function_constant(gate)]],
                                texture2d<float, access::read> unused_read [[texture(second + 4), function_constant(gate)]]) {
    uint2 place = uint2(placed.position.xy);
    Shaded shaded;
    shaded.one = placed.tint + sampled.read(place);
    written.write(shaded.one, place);
    if (gate) {
        shaded.two = gated_sampled.read(place) + gated_read.read(place);
    }
    return shaded;
}

// The colours the targets hold, their numbers constants.
fragment float4 placed_fetch(float4 position [[position]],
                             float4 held [[color(first)]],
                             float4 gated_held [[color(second), function_constant(gate)]]) {
    return gate ? held + 2.0 * gated_held : held + 0.125;
}
