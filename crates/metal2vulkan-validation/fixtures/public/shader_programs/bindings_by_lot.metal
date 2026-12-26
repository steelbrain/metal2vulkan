// Owned fixture: what an encoder's slots hold behind setters drawn by lot, for the conformance suite's
// cases of that name. Each function reads a word through every buffer, texture and sampler it takes
// and hands them on: a vertex function by the fragment function behind it, which writes the texel of
// the draw's own number, and a kernel into eight words at its slot 8. Of each kind there are four: one
// reads every slot, the others some of them. No function loops, and each reads fixed places.
#include <metal_stdlib>
using namespace metal;

constant uint UNREAD = 0xdeaddead;

struct Read {
    uint4 words;
    uint4 texels;
};

struct Drawn {
    float4 position [[position]];
    uint4 words [[flat]];
    uint4 texels [[flat]];
};

struct Written {
    uint4 vertex_words [[color(0)]];
    uint4 vertex_texels [[color(1)]];
    uint4 words [[color(2)]];
    uint4 texels [[color(3)]];
};

static uint whole(texture2d<uint> from) {
    uint4 texel = from.read(uint2(0), 0);
    return texel.x ^ texel.y << 8 ^ texel.z << 16 ^ texel.w << 24;
}

// Where the address mode says which texel: past the right edge by three eighths of the width.
static uint taken(texture2d<float> from, sampler by) {
    uint2 codes = uint2(from.sample(by, float2(1.375, 0.5), level(0.0)).xy * 255.0 + 0.5);
    return codes.x | codes.y << 8;
}

// A triangle about the centre of the texel of the draw's own number, in a target of 16 texels by one.
static Drawn placed(uint vertex_id, Read read) {
    float centre = (2.0 * float(vertex_id / 3) + 1.0) / 16.0 - 1.0;
    uint corner = vertex_id % 3;
    float2 at = float2(centre + 0.05 * (float(corner) - 1.0), corner == 1 ? 0.9 : -0.9);
    return {float4(at, 0.0, 1.0), read.words, read.texels};
}

static Written written(Drawn in, Read read) {
    return {in.words, in.texels, read.words, read.texels};
}

#define EVERY_SLOT                                                                                 \
    constant uint *b0 [[buffer(0)]], device const uint *b1 [[buffer(1)]],                          \
        constant uint *b2 [[buffer(2)]], device const uint *b3 [[buffer(3)]],                      \
        texture2d<uint> t0 [[texture(0)]], texture2d<uint> t1 [[texture(1)]],                      \
        texture2d<uint> t2 [[texture(2)]], texture2d<float> t3 [[texture(3)]],                     \
        texture2d<float> t4 [[texture(4)]], sampler s0 [[sampler(0)]], sampler s1 [[sampler(1)]]
#define READ_EVERY                                                                                 \
    { uint4(b0[0], b1[3], b2[1], b3[7]),                                                           \
      uint4(whole(t0), whole(t1), whole(t2), taken(t3, s0) | taken(t4, s1) << 16) }

#define ODD_SLOTS                                                                                  \
    device const uint *b1 [[buffer(1)]], device const uint *b3 [[buffer(3)]],                      \
        texture2d<uint> t2 [[texture(2)]], texture2d<float> t4 [[texture(4)]],                     \
        sampler s0 [[sampler(0)]]
#define READ_ODD                                                                                   \
    { uint4(UNREAD, b1[3], UNREAD, b3[7]), uint4(UNREAD, UNREAD, whole(t2), taken(t4, s0) << 16) }

#define EVEN_SLOTS                                                                                 \
    constant uint *b0 [[buffer(0)]], constant uint *b2 [[buffer(2)]],                              \
        texture2d<uint> t0 [[texture(0)]], texture2d<uint> t1 [[texture(1)]],                      \
        texture2d<float> t3 [[texture(3)]], sampler s1 [[sampler(1)]]
#define READ_EVEN                                                                                  \
    { uint4(b0[0], UNREAD, b2[1], UNREAD), uint4(whole(t0), whole(t1), UNREAD, taken(t3, s1)) }

#define LAST_SLOT device const uint *b3 [[buffer(3)]]
#define READ_LAST { uint4(UNREAD, UNREAD, UNREAD, b3[7]), uint4(UNREAD) }

#define OF_EACH_STAGE(name, SLOTS, READ)                                                           \
    vertex Drawn placed_##name(uint vertex_id [[vertex_id]], SLOTS) {                              \
        Read read = READ;                                                                          \
        return placed(vertex_id, read);                                                            \
    }                                                                                              \
    fragment Written read_##name(Drawn in [[stage_in]], SLOTS) {                                   \
        Read read = READ;                                                                          \
        return written(in, read);                                                                  \
    }                                                                                              \
    kernel void store_##name(SLOTS, device uint4 *into [[buffer(8)]]) {                            \
        Read read = READ;                                                                          \
        into[0] = read.words;                                                                      \
        into[1] = read.texels;                                                                     \
    }

OF_EACH_STAGE(every, EVERY_SLOT, READ_EVERY)
OF_EACH_STAGE(odd, ODD_SLOTS, READ_ODD)
OF_EACH_STAGE(even, EVEN_SLOTS, READ_EVEN)
OF_EACH_STAGE(last, LAST_SLOT, READ_LAST)
