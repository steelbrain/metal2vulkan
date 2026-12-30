// Owned fixture: `mixed_encoders_by_lot` whose steps find what they read and write in a table in memory,
// textures by their resource IDs and buffers by their addresses, for the conformance suite's case of
// that. A step names the places of the table it takes; the encoder declares the resources there. No
// function loops, and none reads or writes past what it is given.
#include "mixed_encoders_by_lot.metal"

// One entry holds what a step reads or writes, all others zero.
struct Things {
    // An image alone: of codes or floats, and of words.
    array<texture2d<float>, 14> texels;
    array<texture2d<uint>, 6> words;
    // A texture whole.
    array<texture2d_array<float>, 2> slices;
    array<texture2d_array<uint>, 1> word_slices;
    // The same to write.
    array<texture2d<float, access::write>, 14> into_texels;
    array<texture2d<uint, access::write>, 6> into_words;
    array<texture2d_array<float, access::write>, 2> into_slices;
    array<texture2d_array<uint, access::write>, 1> into_word_slices;
    const device uint *buffers[4];
    device uint *into_buffers[4];
};

struct Through {
    Step step;
    // The places of what the step reads and of what it writes, each among those of its kind.
    uint from;
    uint into;
};

static uint4 found_through(uint2 at, constant Through &through, constant Things &things) {
    constant Step &step = through.step;
    uint2 there = at & step.last;
    uint from = through.from;
    switch (source) {
        case 1:
        case 2: return of_a_texel(things.texels[from].read(there), source == 1);
        case 3: return of_a_word(things.words[from].read(there).x);
        case 4:
        case 5:
            return of_a_texel(things.slices[from].read(there, step.slice, step.level), source == 4);
        case 6: return of_a_word(things.word_slices[from].read(there, step.slice, step.level).x);
        case 7: return of_a_word(things.buffers[from][place(step.first, at)]);
        default: return uint4(at.x, at.y, at.x ^ at.y, at.x + at.y);
    }
}

fragment Told drawn_through(float4 position [[position]], constant Through &through [[buffer(0)]],
                            constant Things &things [[buffer(1)]]) {
    uint2 at = uint2(position.xy);
    uint4 n = numbers(found_through(at, through, things), through.step.salt);
    if (keeps) {
        things.into_buffers[through.into][place(through.step.into, at)] = word(n);
    }
    return {codes(n), floats(n), word(n)};
}

kernel void moved_through(uint2 number [[thread_position_in_grid]],
                          constant Through &through [[buffer(0)]],
                          constant Things &things [[buffer(1)]]) {
    constant Step &step = through.step;
    uint into = through.into;
    uint2 at = step.origin + number;
    uint4 n = numbers(found_through(at, through, things), step.salt);
    uint4 one = uint4(word(n), 0, 0, 0);
    switch (target) {
        case 1: things.into_texels[into].write(codes(n), at); break;
        case 2: things.into_texels[into].write(floats(n), at); break;
        case 3: things.into_words[into].write(one, at); break;
        case 4: things.into_slices[into].write(codes(n), at, step.into_slice, step.into_level); break;
        case 5: things.into_slices[into].write(floats(n), at, step.into_slice, step.into_level); break;
        case 6: things.into_word_slices[into].write(one, at, step.into_slice, step.into_level); break;
        case 7: things.into_buffers[into][place(step.into, at)] = word(n); break;
        default: break;
    }
}
