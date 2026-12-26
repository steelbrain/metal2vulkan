// metal-optimize: off
// Owned fixture: the fields of a struct in thread memory, each written several times and read
// afterwards under compares, compiled without optimization, so every local is an object there and
// every read and write of one an access.
//
// - ffw_straight: one block writes a field two or three times, with a constant last or a value of
//   the buffer last, and the branches after it ask what it holds: a weight written 0.5 and then 0
//   takes no branch, one written 0 and then 0.5 takes it.
// - ffw_arms: a field written before a branch and again in one arm, in both, in an arm of an arm,
//   and in the cases of a switch, one of which falls into the next.
// - ffw_loop: fields each turn of a loop writes, some on some turns alone, with a `continue` and a
//   `break` between two writes, read in the next turn and after the loop.
// - ffw_whole: a struct written whole, from another or from none, between writes of its members, of
//   one component of a vector and of a struct inside it; two structs change places.
// - ffw_indexed: an array inside a struct, and an array of structs, written at an index the pixel
//   gives and at constant ones, beside fields written again.
// - ffw_called: a function that is not inlined writes the fields it was given a reference to, some
//   under a branch, twice.
//
// The target is `RGBA32Uint`, 16 texels a row. Every float is a small number of quarters, so every
// sum and product is exact.
#include <metal_stdlib>
using namespace metal;

struct FfwVaryings {
    float4 position [[position]];
};

vertex FfwVaryings ffw_vertex(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    FfwVaryings out;
    out.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return out;
}

struct FfwTint {
    float2 low;
    half2 high;
};

struct FfwShade {
    float weight;
    uint mode;
    float3 color;
    FfwTint tint;
    bool lit;
};

struct FfwInput {
    float weights[4];
    float4 colors[2];
};

/// A color in quarters, and a word beside it.
static uint4 ffw_out(float3 color, uint more) {
    return uint4(uint(color.x * 4.0f), uint(color.y * 4.0f), uint(color.z * 4.0f), more);
}

static uint ffw_pixel(FfwVaryings in) {
    uint2 p = uint2(in.position.xy);
    return p.y * 16u + p.x;
}

fragment uint4 ffw_straight(FfwVaryings in [[stage_in]], constant FfwInput &from [[buffer(0)]]) {
    uint at = ffw_pixel(in);
    FfwShade a, b, c;
    a.weight = 0.5f;
    a.color = from.colors[0].xyz;
    a.weight = 0.0f;
    b.weight = 0.0f;
    b.color = from.colors[1].xyz;
    b.weight = 0.5f;
    c.weight = 0.5f;
    c.color = float3(1.0f);
    c.weight = from.weights[at & 3u];
    c.mode = 3u;
    c.mode = at % 3u;
    c.mode += 1u;
    float3 color = float3(1.0f, 2.0f, 3.0f);
    uint taken = 0u;
    if (a.weight > 0.0f) {
        color *= a.color;
        taken |= 1u;
    }
    if (b.weight > 0.0f) {
        color += b.color * b.weight;
        taken |= 2u;
    }
    if (c.weight > 0.25f) {
        color += c.color * c.weight;
        taken |= 4u;
    }
    if (c.weight == 0.0f) {
        color *= 2.0f;
        taken |= 8u;
    }
    if (c.mode == 2u || a.weight == b.weight) {
        color.y += float(c.mode);
        taken |= 16u;
    }
    return ffw_out(color, taken * 1000u + at);
}

fragment uint4 ffw_arms(FfwVaryings in [[stage_in]], constant FfwInput &from [[buffer(0)]]) {
    uint at = ffw_pixel(in);
    FfwShade s;
    s.weight = 0.0f;
    s.mode = 0u;
    s.color = from.colors[0].xyz;
    s.lit = false;
    if ((at & 1u) != 0u) {
        s.weight = 0.5f;
        s.weight = from.weights[at & 3u];
        s.lit = s.weight > 0.25f;
    }
    if ((at & 2u) != 0u) {
        s.color = from.colors[1].xyz;
        s.mode = 1u;
        if ((at & 4u) != 0u) {
            s.mode = 2u;
            s.color.x = 7.0f;
        }
    } else {
        s.color = s.color + float3(0.25f);
        s.mode = 5u;
    }
    switch (at % 6u) {
        case 0u:
            s.weight = 1.0f;
            break;
        case 1u:
            s.weight += 0.5f;
            [[fallthrough]];
        case 2u:
            s.mode += 10u;
            s.lit = !s.lit;
            break;
        case 3u:
            s.lit = true;
            s.lit = false;
            break;
        default:
            break;
    }
    float3 color = s.color;
    if (s.lit) {
        color *= 2.0f;
    }
    if (s.weight >= 0.5f) {
        color += s.weight;
    } else if (s.mode > 5u) {
        color.z = 0.0f;
    }
    return ffw_out(color, s.mode * 1000u + at);
}

fragment uint4 ffw_loop(FfwVaryings in [[stage_in]], constant FfwInput &from [[buffer(0)]]) {
    uint at = ffw_pixel(in);
    FfwShade s;
    s.weight = 0.5f;
    s.weight = 0.0f;
    s.mode = at;
    s.color = float3(0.0f);
    s.lit = false;
    uint taken = 0u;
    for (uint i = 0u; i <= (at % 7u); i++) {
        s.weight = 0.25f;
        if (((s.mode + i) & 3u) == 0u) {
            s.mode += 3u;
            continue;
        }
        s.weight = from.weights[(at + i) & 3u];
        if (s.lit) {
            s.color += from.colors[i & 1u].xyz;
            taken++;
        }
        s.lit = s.weight > 0.25f;
        if (s.mode > 120u) {
            s.mode = 1u;
            break;
        }
        s.mode = s.mode + 1u;
    }
    float3 color = s.color;
    if (s.weight == 0.25f) {
        color.x += 9.0f;
    }
    if (s.lit) {
        color.y += 5.0f;
    }
    return ffw_out(color, s.mode * 1000u + taken);
}

fragment uint4 ffw_whole(FfwVaryings in [[stage_in]], constant FfwInput &from [[buffer(0)]]) {
    uint at = ffw_pixel(in);
    FfwShade s = {};
    FfwShade other;
    other.weight = 0.5f;
    other.mode = 4u;
    other.color = from.colors[1].xyz;
    other.tint.low = from.colors[0].xy;
    other.tint.high = half2(1.0h, 2.0h);
    other.lit = true;
    s.weight = from.weights[at & 3u];
    s.color.y = 3.0f;
    if ((at & 1u) != 0u) {
        s = other;
        s.weight = 0.0f;
        s.tint.high.y = 0.5h;
    }
    other.weight = 0.25f;
    other.tint.low.x = 0.0f;
    if ((at & 2u) != 0u) {
        FfwShade kept = s;
        s = other;
        other = kept;
    }
    other.mode += 1u;
    if ((at & 4u) != 0u) {
        s.tint = other.tint;
        s.color[at % 3u] = 6.0f;
    }
    if ((at & 8u) != 0u) {
        s = {};
        s.mode = 40u;
    }
    float3 color = s.color;
    if (s.weight > 0.0f) {
        color += s.weight;
    }
    if (s.lit) {
        color.xy += s.tint.low;
        color.z += float(s.tint.high.x) + float(s.tint.high.y);
    }
    if (other.weight == 0.0f) {
        color.x += 16.0f;
    }
    return ffw_out(color, (s.mode * 100u + other.mode) * 1000u + at);
}

struct FfwTable {
    uint before;
    float weights[4];
    uint after;
};

fragment uint4 ffw_indexed(FfwVaryings in [[stage_in]], constant FfwInput &from [[buffer(0)]]) {
    uint at = ffw_pixel(in);
    FfwTable t;
    t.before = 9u;
    t.after = 0u;
    for (uint i = 0u; i < 4u; i++) {
        t.weights[i] = 0.5f;
        t.weights[i] = 0.0f;
    }
    t.before = 0u;
    t.weights[at & 3u] = 0.75f;
    t.weights[1] = from.weights[1];
    t.weights[(at >> 2) & 3u] = from.weights[at & 3u];
    t.after = 7u;
    FfwShade shades[3];
    for (uint i = 0u; i < 3u; i++) {
        shades[i].weight = 0.5f;
        shades[i].mode = i;
        shades[i].color = from.colors[i & 1u].xyz;
        shades[i].weight = 0.0f;
    }
    shades[at % 3u].weight = 0.25f;
    shades[at % 3u].mode += t.after;
    shades[2].color.z = 5.0f;
    float3 color = float3(1.0f);
    uint taken = 0u;
    for (uint i = 0u; i < 4u; i++) {
        if (t.weights[i] > 0.0f) {
            color.x += t.weights[i];
            taken |= 1u << i;
        }
    }
    for (uint i = 0u; i < 3u; i++) {
        if (shades[i].weight > 0.0f) {
            color += shades[i].color;
            taken |= 16u << i;
        }
    }
    if (t.before == 0u && t.weights[2] == 0.75f) {
        color.y += 11.0f;
    }
    uint modes = shades[0].mode + shades[1].mode * 10u + shades[2].mode * 100u;
    return ffw_out(color, (taken * 1000u + modes) * 10u + t.after);
}

__attribute__((noinline)) static void ffw_set(thread FfwShade &s, constant FfwInput &from,
                                              uint i) {
    s.weight = 0.5f;
    s.mode += 1u;
    if ((i & 1u) != 0u) {
        s.weight = 0.0f;
        s.color = from.colors[(i >> 1) & 1u].xyz;
        return;
    }
    s.color.x += s.weight;
    s.weight = from.weights[(i >> 1) & 3u];
}

fragment uint4 ffw_called(FfwVaryings in [[stage_in]], constant FfwInput &from [[buffer(0)]]) {
    uint at = ffw_pixel(in);
    FfwShade s;
    s.weight = 3.0f;
    s.mode = 0u;
    s.color = float3(2.0f);
    ffw_set(s, from, at);
    float first = s.weight;
    if (s.weight > 0.0f) {
        s.color *= 2.0f;
        s.mode += 100u;
    }
    ffw_set(s, from, at / 3u);
    float3 color = s.color;
    if (s.weight == first) {
        color.y += 4.0f;
    }
    if (s.weight > 0.25f) {
        color.z += s.weight;
    }
    return ffw_out(color, s.mode * 1000u + at);
}
