// Owned fixture: `mixed_encoders_by_lot` with depths, for the conformance suite's case of that name. A
// draw lies at one depth, and a step may read a depth texture, whose depths are whole numbers of 64ths:
// whole, or through a view of one level of one slice. No function loops, and none reads or writes past
// what it is given.
#include "mixed_encoders_by_lot.metal"

constant bool of_depths = source == 8;
constant bool of_depth_slices = source == 9;

static uint4 of_a_depth(float depth) {
    uint n = uint(depth * 64.0);
    return uint4(n, n ^ 21, n * 5, 255 - n);
}

static uint4 depth_found(uint2 at, constant Step &step, depth2d<float> depths,
                         depth2d_array<float> slices) {
    uint2 there = at & step.last;
    return of_a_depth(of_depths ? depths.read(there) : slices.read(there, step.slice, step.level));
}

vertex float4 whole_at(uint number [[vertex_id]], constant float &depth [[buffer(0)]]) {
    float2 at = float2(uint2(number << 1, number) & 2);
    return float4(at * 2.0 - 1.0, depth, 1.0);
}

fragment Told drawn_of_depths(float4 position [[position]], constant Step &step [[buffer(0)]],
                              device uint *kept [[buffer(2), function_constant(keeps)]],
                              depth2d<float> depths
                                  [[texture(8), function_constant(of_depths)]],
                              depth2d_array<float> slices
                                  [[texture(9), function_constant(of_depth_slices)]]) {
    uint2 at = uint2(position.xy);
    uint4 n = numbers(depth_found(at, step, depths, slices), step.salt);
    if (keeps) {
        kept[place(step.into, at)] = word(n);
    }
    return {codes(n), floats(n), word(n)};
}

kernel void moved_of_depths(uint2 number [[thread_position_in_grid]],
                            constant Step &step [[buffer(0)]],
                            device uint *into_buffer
                                [[buffer(2), function_constant(to_a_buffer)]],
                            depth2d<float> depths [[texture(8), function_constant(of_depths)]],
                            depth2d_array<float> slices
                                [[texture(9), function_constant(of_depth_slices)]],
                            texture2d<float, access::write> into_texels
                                [[texture(4), function_constant(to_texels)]],
                            texture2d<uint, access::write> into_words
                                [[texture(5), function_constant(to_words)]],
                            texture2d_array<float, access::write> into_slices
                                [[texture(6), function_constant(to_slices)]],
                            texture2d_array<uint, access::write> into_word_slices
                                [[texture(7), function_constant(to_word_slices)]]) {
    uint2 at = step.origin + number;
    uint4 n = numbers(depth_found(at, step, depths, slices), step.salt);
    uint4 one = uint4(word(n), 0, 0, 0);
    switch (target) {
        case 1: into_texels.write(codes(n), at); break;
        case 2: into_texels.write(floats(n), at); break;
        case 3: into_words.write(one, at); break;
        case 4: into_slices.write(codes(n), at, step.into_slice, step.into_level); break;
        case 5: into_slices.write(floats(n), at, step.into_slice, step.into_level); break;
        case 6: into_word_slices.write(one, at, step.into_slice, step.into_level); break;
        case 7: into_buffer[place(step.into, at)] = word(n); break;
        default: break;
    }
}
