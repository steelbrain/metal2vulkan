// Buffers whose elements are no numbers and no structure the program lays out: handles of textures,
// samplers, function tables, command buffers and acceleration structures, which the compiler takes
// by a reference to an array of no length alone, a rate map's data, and a structure the program
// only declares. Each kernel reads what it can of its own, so that every buffer counts as used.
// Read by the conformance suite's reflection cases alone.
#include <metal_stdlib>
using namespace metal;

struct Unseen;
using Kind = uint(uint);
using Scene = raytracing::instance_acceleration_structure;

kernel void bh_images(constant texture2d<float> (&images [[buffer(0)]])[],
                      constant depth2d<float> (&depths [[buffer(1)]])[],
                      const device texture2d<half, access::read_write> (&drawn [[buffer(2)]])[],
                      constant texture_buffer<uint, access::read> (&words [[buffer(3)]])[],
                      device uint *out [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = images[i].get_width() + depths[i].get_width() + drawn[i].get_width()
        + words[i].get_width();
}

kernel void bh_objects(constant sampler (&how [[buffer(0)]])[],
                       constant visible_function_table<Kind> (&tables [[buffer(1)]])[],
                       constant command_buffer (&lists [[buffer(2)]])[],
                       constant Scene (&scenes [[buffer(3)]])[],
                       device uint *out [[buffer(4)]],
                       texture2d<float> image [[texture(0)]],
                       uint i [[thread_position_in_grid]]) {
    out[i] = uint(image.sample(how[i], float2(0.5), level(0)).x);
}

kernel void bh_rate_map(constant rasterization_rate_map_data &rates [[buffer(0)]],
                        constant rasterization_rate_map_data (&more [[buffer(1)]])[],
                        device float2 *out [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = rasterization_rate_map_decoder(rates).map_screen_to_physical_coordinates(float2(i));
}

kernel void bh_unseen(constant Unseen *held [[buffer(0)]],
                      device Unseen *more [[buffer(1)]],
                      device uint *out [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = uint(held != nullptr) + uint(more != nullptr);
}
