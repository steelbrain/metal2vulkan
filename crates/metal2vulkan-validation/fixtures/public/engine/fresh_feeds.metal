// Owned fixture: functions of which each pipeline is made with a constant of its own, for the
// conformance cases `fresh_pipelines`. The constant picks what a function does in each of its rounds,
// so that no two pipelines hold the same program, and the pixels a pipeline leaves tell which one it
// was. A vertex function places boxes; one fragment function mixes a pixel's place with its box's
// number, one mixes in the texel of the picture under it, and one gives the box's colour; and a kernel
// writes such a picture from another. Every number is an integer or a code of an 8-bit channel.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint frf_kind [[function_constant(0)]];

struct FrfBox {
    int2 at;
    int2 size;
    uint number;
};

struct FrfVertex {
    float4 position [[position]];
    uint number [[flat]];
};

// Vertex `vid` of box `iid`, moved by `look.xy` on a target of `look.zw`.
vertex FrfVertex frf_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device FrfBox *boxes [[buffer(0)]],
                         constant int4 &look [[buffer(1)]]) {
    FrfBox box = boxes[iid];
    int2 corner = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                       vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    int2 at = box.at + look.xy + box.size * corner;
    FrfVertex out;
    out.position = float4(float(at.x) * 2.0 / float(look.z) - 1.0,
                          1.0 - float(at.y) * 2.0 / float(look.w), 0.0, 1.0);
    out.number = box.number;
    return out;
}

// `given` through 24 rounds, each one of four as two bits of the constant say.
static uint frf_mixed(uint given) {
    uint word = given ^ (frf_kind * 0x9e3779b1u);
    for (uint round = 0u; round < 24u; round++) {
        uint own = frf_kind * (round + 3u);
        switch ((frf_kind >> (round % 12u)) & 3u) {
        case 0u:
            word = (word ^ (word >> 13u)) * (2u * own + 0x01000193u);
            break;
        case 1u:
            word = rotate(word, 7u) + own;
            break;
        case 2u:
            word ^= (word << 5u) ^ own;
            break;
        default:
            word = word * 5u + (word >> 27u) + round;
            break;
        }
    }
    return word;
}

// An opaque colour of the word's 24 upper bits.
static float4 frf_color(uint word) {
    return unpack_unorm4x8_to_float(0xff000000u | (word >> 8u));
}

static uint frf_codes(float4 color) {
    uint4 codes = uint4(color * 255.0 + 0.5);
    return codes.x | codes.y << 8u | codes.z << 16u | codes.w << 24u;
}

static uint frf_place(uint2 at) {
    return at.x + at.y * 4099u;
}

fragment float4 frf_plain(FrfVertex in [[stage_in]]) {
    return frf_color(frf_mixed(frf_place(uint2(in.position.xy)) + in.number));
}

fragment float4 frf_over(FrfVertex in [[stage_in]],
                         texture2d<float, access::read> under [[texture(0)]]) {
    uint2 at = uint2(in.position.xy);
    return frf_color(frf_mixed(frf_place(at) + in.number + frf_codes(under.read(at))));
}

kernel void frf_write(uint2 at [[thread_position_in_grid]],
                      texture2d<float, access::read> from [[texture(0)]],
                      texture2d<float, access::write> into [[texture(1)]]) {
    into.write(frf_color(frf_mixed(frf_place(at) + frf_codes(from.read(at)))), at);
}
