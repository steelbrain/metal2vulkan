// Owned fixture: `mixed_encoders_with_depth_by_lot` with draws that read a target of their own pass, for
// the conformance suite's case of that name. A step reads its four whole numbers from what the pixel
// holds of one target, as the draws before left it. No function loops, and none reads or writes past
// what it is given.
#include "mixed_encoders_with_depth_by_lot.metal"

// 10 to 12: codes, floats and words of the pass's own target.
constant bool of_target_codes = source == 10;
constant bool of_target_floats = source == 11;
constant bool of_target_words = source == 12;

fragment Told drawn_of_targets(float4 position [[position]], constant Step &step [[buffer(0)]],
                               device uint *kept [[buffer(2), function_constant(keeps)]],
                               float4 under_codes
                                   [[color(0), function_constant(of_target_codes)]],
                               float4 under_floats
                                   [[color(1), function_constant(of_target_floats)]],
                               uint under_words
                                   [[color(2), function_constant(of_target_words)]]) {
    uint2 at = uint2(position.xy);
    uint4 held;
    if (of_target_codes) {
        held = of_a_texel(under_codes, true);
    } else if (of_target_floats) {
        held = of_a_texel(under_floats, false);
    } else {
        held = of_a_word(under_words);
    }
    uint4 n = numbers(held, step.salt);
    if (keeps) {
        kept[place(step.into, at)] = word(n);
    }
    return {codes(n), floats(n), word(n)};
}
