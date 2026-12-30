// Owned fixture: `mixed_encoders_of_targets_by_lot` with vertex functions that read and write memory, for
// the conformance suite's cases of barriers inside a pass and of three queues. `stored` is a step whose
// threads are the vertices: the number of the vertex is its column and the number of the instance its
// row. `whole_told` reads one word for all of its draw's fragments, and `drawn_told` adds it to the
// step's salt. No function loops, and none reads or writes past what it is given.
#include "mixed_encoders_of_targets_by_lot.metal"

vertex void stored(uint column [[vertex_id]], uint row [[instance_id]],
                   constant Step &step [[buffer(0)]],
                   const device uint *buffer [[buffer(1), function_constant(of_a_buffer)]],
                   device uint *into_buffer [[buffer(2), function_constant(to_a_buffer)]],
                   texture2d<float> texels [[texture(0), function_constant(of_texels)]],
                   texture2d<uint> words [[texture(1), function_constant(of_words)]],
                   texture2d_array<float> slices [[texture(2), function_constant(of_slices)]],
                   texture2d_array<uint> word_slices
                       [[texture(3), function_constant(of_word_slices)]],
                   texture2d<float, access::write> into_texels
                       [[texture(4), function_constant(to_texels)]],
                   texture2d<uint, access::write> into_words
                       [[texture(5), function_constant(to_words)]],
                   texture2d_array<float, access::write> into_slices
                       [[texture(6), function_constant(to_slices)]],
                   texture2d_array<uint, access::write> into_word_slices
                       [[texture(7), function_constant(to_word_slices)]]) {
    uint2 at = step.origin + uint2(column, row);
    uint4 n = numbers(found(at, step, texels, words, slices, word_slices, buffer), step.salt);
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

// What the vertex function of a draw reads, numbered as `source`: 3, 6 or 7.
constant uint told [[function_constant(3)]];
constant bool told_of_words = told == 3;
constant bool told_of_slices = told == 6;
constant bool told_of_a_buffer = told == 7;

struct Told_at {
    uint2 at;
    uint level;
    uint slice;
    // The word of a buffer.
    uint first;
    uint unused;
};

struct Corner {
    float4 position [[position]];
    uint more [[flat]];
};

vertex Corner whole_told(uint number [[vertex_id]], constant float &depth [[buffer(0)]],
                         constant Told_at &from [[buffer(3)]],
                         const device uint *buffer
                             [[buffer(1), function_constant(told_of_a_buffer)]],
                         texture2d<uint> words [[texture(1), function_constant(told_of_words)]],
                         texture2d_array<uint> slices
                             [[texture(3), function_constant(told_of_slices)]]) {
    float2 at = float2(uint2(number << 1, number) & 2);
    uint more = told_of_a_buffer ? buffer[from.first]
                : told_of_words  ? words.read(from.at).x
                                 : slices.read(from.at, from.slice, from.level).x;
    return {float4(at * 2.0 - 1.0, depth, 1.0), more & 255};
}

fragment Told drawn_told(Corner corner [[stage_in]], constant Step &step [[buffer(0)]],
                         const device uint *buffer [[buffer(1), function_constant(of_a_buffer)]],
                         device uint *kept [[buffer(2), function_constant(keeps)]],
                         texture2d<float> texels [[texture(0), function_constant(of_texels)]],
                         texture2d<uint> words [[texture(1), function_constant(of_words)]],
                         texture2d_array<float> slices
                             [[texture(2), function_constant(of_slices)]],
                         texture2d_array<uint> word_slices
                             [[texture(3), function_constant(of_word_slices)]]) {
    uint2 at = uint2(corner.position.xy);
    uint4 n = numbers(found(at, step, texels, words, slices, word_slices, buffer),
                      step.salt + corner.more);
    if (keeps) {
        kept[place(step.into, at)] = word(n);
    }
    return {codes(n), floats(n), word(n)};
}
