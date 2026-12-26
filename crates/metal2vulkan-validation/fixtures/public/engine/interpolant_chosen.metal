// Owned fixture: an `interpolant` input chosen at run time, each pixel by a value of its own: among
// three by nested conditions, by a switch whose cases do more than choose, by a loop that turns the
// three round, and by an index into an array of them, of structs that hold one beside a number, of a
// copy of an array changed after, of one of two arrays, and of structs that hold one beside a
// pointer. The varyings are each pixel's place in the
// target, moved apart by whole numbers, so which interpolant a read was of shows in its answer;
// every result is rounded to a sixteenth of a pixel, which the offsets are whole numbers of.
// Written for this repository; no third-party source. The loop runs at most 4 times.
#include <metal_stdlib>
using namespace metal;

struct IchVarying {
    float4 position [[position]];
    float2 a;
    float2 b;
    float2 c;
};

struct IchIn {
    interpolant<float2, interpolation::perspective> a;
    interpolant<float2, interpolation::perspective> b;
    interpolant<float2, interpolation::perspective> c;
};

// The whole target's rectangle, of `size` pixels.
vertex IchVarying ich_place(uint vid [[vertex_id]], constant float2 &size [[buffer(0)]]) {
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    IchVarying out;
    out.position = float4(right ? 1.0f : -1.0f, up ? 1.0f : -1.0f, 0.0f, 1.0f);
    out.a = float2(right ? size.x : 0.0f, up ? 0.0f : size.y);
    out.b = out.a.yx + float2(32.0f, 64.0f);
    out.c = -out.a;
    return out;
}

static float4 sixteenths(float4 v) {
    return rint(v * 16.0f) / 16.0f;
}

// words[x mod 4] chooses, 0 and 1 the first two and any other the third.
fragment float4 ich_of_three(IchIn in [[stage_in]], float4 position [[position]],
                             constant uint *words [[buffer(0)]],
                             constant float2 *offsets [[buffer(1)]]) {
    uint word = words[uint(position.x) & 3u];
    auto chosen = word == 0u ? in.a : (word == 1u ? in.b : in.c);
    return sixteenths(float4(chosen.interpolate_at_center(),
                             chosen.interpolate_at_offset(offsets[word & 3u])));
}

// words[x mod 4] chooses the case, and each case an offset and a scale of its own; the odd rows of
// the third case leave before the read.
fragment float4 ich_by_a_switch(IchIn in [[stage_in]], float4 position [[position]],
                                constant uint *words [[buffer(0)]],
                                constant float2 *offsets [[buffer(1)]]) {
    uint word = words[uint(position.x) & 3u];
    auto chosen = in.a;
    float2 offset = offsets[0];
    switch (word) {
    case 0u:
        break;
    case 1u:
        chosen = in.b;
        offset = offsets[uint(position.y) & 3u];
        break;
    case 2u:
        if ((uint(position.y) & 1u) != 0u) {
            return float4(-1.0f, -2.0f, -3.0f, -4.0f);
        }
        chosen = in.c;
        offset = offsets[2] + offsets[1];
        break;
    default:
        chosen = in.b;
        offset = offsets[3];
        break;
    }
    return sixteenths(float4(chosen.interpolate_at_offset(offset), offset));
}

// Reads the first of the three and turns them round, (x + y) mod 4 + 1 times.
fragment float4 ich_in_a_loop(IchIn in [[stage_in]], float4 position [[position]],
                              constant float2 *offsets [[buffer(1)]]) {
    uint2 at = uint2(position.xy);
    uint count = ((at.x + at.y) & 3u) + 1u;
    auto first = in.a;
    auto second = in.b;
    auto third = in.c;
    float2 sum = 0.0f;
    for (uint i = 0u; i < count; ++i) {
        sum = sum * 2.0f + first.interpolate_at_offset(offsets[i]);
        auto turned = first;
        first = second;
        second = third;
        third = turned;
    }
    return sixteenths(float4(sum, first.interpolate_at_center()));
}

// words[x mod 4] indexes an array of the three.
fragment float4 ich_of_an_array(IchIn in [[stage_in]], float4 position [[position]],
                                constant uint *words [[buffer(0)]],
                                constant float2 *offsets [[buffer(1)]]) {
    interpolant<float2, interpolation::perspective> all[3] = {in.a, in.b, in.c};
    uint word = min(words[uint(position.x) & 3u], 2u);
    return sixteenths(float4(all[word].interpolate_at_center(),
                             all[word].interpolate_at_offset(offsets[word])));
}

struct IchPick {
    interpolant<float2, interpolation::perspective> read;
    float scale;
    uint offset;
};

// The same index names a struct of an interpolant, a scale and the place of its offset.
fragment float4 ich_of_a_struct(IchIn in [[stage_in]], float4 position [[position]],
                                constant uint *words [[buffer(0)]],
                                constant float2 *offsets [[buffer(1)]]) {
    IchPick picks[3] = {{in.a, 1.0f, 3u}, {in.b, 2.0f, 2u}, {in.c, 0.5f, words[3] & 3u}};
    uint word = min(words[uint(position.x) & 3u], 2u);
    float2 read = picks[word].read.interpolate_at_offset(offsets[picks[word].offset]);
    return sixteenths(float4(read * picks[word].scale, picks[word].scale, 1.0f));
}

// The odd rows change one element of a copy of the array; both arrays are then read.
fragment float4 ich_of_a_copy(IchIn in [[stage_in]], float4 position [[position]],
                              constant uint *words [[buffer(0)]],
                              constant float2 *offsets [[buffer(1)]]) {
    interpolant<float2, interpolation::perspective> all[3] = {in.a, in.b, in.c};
    uint word = min(words[uint(position.x) & 3u], 2u);
    interpolant<float2, interpolation::perspective> copy[3] = {in.c, in.c, in.c};
    if ((uint(position.y) & 2u) != 0u) {
        for (uint i = 0u; i < 3u; ++i) {
            copy[i] = all[i];
        }
    }
    if ((uint(position.y) & 1u) != 0u) {
        copy[word] = all[(word + 1u) % 3u];
    }
    return sixteenths(float4(copy[word].interpolate_at_offset(offsets[word]),
                             all[2u - word].interpolate_at_center()));
}

// The odd rows index one array and the even rows another.
fragment float4 ich_of_two_arrays(IchIn in [[stage_in]], float4 position [[position]],
                                  constant uint *words [[buffer(0)]],
                                  constant float2 *offsets [[buffer(1)]]) {
    interpolant<float2, interpolation::perspective> up[3] = {in.a, in.b, in.c};
    interpolant<float2, interpolation::perspective> down[2] = {in.c, in.b};
    uint word = words[uint(position.x) & 3u] & 1u;
    thread auto *from = (uint(position.y) & 1u) != 0u ? &up[word] : &down[word];
    return sixteenths(float4(from->interpolate_at_offset(offsets[word]),
                             from->interpolate_at_center()));
}

struct IchBeside {
    interpolant<float2, interpolation::perspective> read;
    device const float2 *offset;
};

// A struct of an interpolant and a pointer to its offset, a form the translator refuses.
fragment float4 ich_beside_a_pointer(IchIn in [[stage_in]], float4 position [[position]],
                                     constant uint *words [[buffer(0)]],
                                     device const float2 *offsets [[buffer(1)]]) {
    IchBeside picks[3] = {{in.a, offsets}, {in.b, offsets + 2}, {in.c, offsets + 1}};
    uint word = min(words[uint(position.x) & 3u], 2u);
    return sixteenths(float4(picks[word].read.interpolate_at_offset(*picks[word].offset),
                             *picks[word].offset));
}
