// Owned fixture: `mixed_encoders_of_targets_by_lot` with steps that sample, for the conformance suite's
// case of that name. A step takes its four whole numbers from a texture through a sampler of the nearest
// texel, at the texel's middle and at one level: whole, or through a view of one level of one slice. No
// function loops, and none reads or writes past what it is given.
#include "mixed_encoders_of_targets_by_lot.metal"

// 13 and 14: codes of a view and of the whole texture, 15 and 16: floats of the same.
constant bool of_samples = source == 13 || source == 15;
constant bool of_sampled_slices = source == 14 || source == 16;

static uint4 sampled(uint2 at, constant Step &step, texture2d<float> texels,
                     texture2d_array<float> slices) {
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest,
                              mip_filter::nearest);
    float2 there = (float2(at & step.last) + 0.5) / float(step.last + 1);
    float4 texel = of_samples ? texels.sample(nearest, there, level(0.0))
                              : slices.sample(nearest, there, step.slice, level(float(step.level)));
    return of_a_texel(texel, source <= 14);
}

fragment Told drawn_of_samples(float4 position [[position]], constant Step &step [[buffer(0)]],
                               device uint *kept [[buffer(2), function_constant(keeps)]],
                               texture2d<float> texels
                                   [[texture(10), function_constant(of_samples)]],
                               texture2d_array<float> slices
                                   [[texture(11), function_constant(of_sampled_slices)]]) {
    uint2 at = uint2(position.xy);
    uint4 n = numbers(sampled(at, step, texels, slices), step.salt);
    if (keeps) {
        kept[place(step.into, at)] = word(n);
    }
    return {codes(n), floats(n), word(n)};
}

kernel void moved_of_samples(uint2 number [[thread_position_in_grid]],
                             constant Step &step [[buffer(0)]],
                             device uint *into_buffer
                                 [[buffer(2), function_constant(to_a_buffer)]],
                             texture2d<float> texels
                                 [[texture(10), function_constant(of_samples)]],
                             texture2d_array<float> slices
                                 [[texture(11), function_constant(of_sampled_slices)]],
                             texture2d<float, access::write> into_texels
                                 [[texture(4), function_constant(to_texels)]],
                             texture2d<uint, access::write> into_words
                                 [[texture(5), function_constant(to_words)]],
                             texture2d_array<float, access::write> into_slices
                                 [[texture(6), function_constant(to_slices)]],
                             texture2d_array<uint, access::write> into_word_slices
                                 [[texture(7), function_constant(to_word_slices)]]) {
    uint2 at = step.origin + number;
    uint4 n = numbers(sampled(at, step, texels, slices), step.salt);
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
