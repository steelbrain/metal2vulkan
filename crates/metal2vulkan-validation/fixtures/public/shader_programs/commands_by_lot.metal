// Owned fixture: what indirect commands and the draws and dispatches between them read through their
// buffer slots, for the conformance suite's cases of that name. Each function reads a word through every
// buffer it takes: a vertex function hands them on to the fragment function behind it, which writes the
// texel of the draw's own number, and a kernel writes them at the place its threads name. Of each kind
// there are four: one takes every slot, the others some of them. No function loops, and each reads fixed
// places.
#include <metal_stdlib>
using namespace metal;

constant uint UNREAD = 0xdeaddead;

struct Drawn {
    float4 position [[position]];
    uint4 words [[flat]];
    uint2 instance [[flat]];
};

struct Written {
    uint4 vertex_words [[color(0)]];
    uint4 words [[color(1)]];
    uint4 instance [[color(2)]];
};

// A triangle about the centre of the texel of the draw's own number, in a target of 16 texels by 3.
static Drawn placed(uint vertex_id, uint2 instance, uint4 words) {
    uint number = vertex_id / 3;
    uint corner = vertex_id % 3;
    float2 texel = float2(number % 16, number / 16) + 0.5;
    texel += float2(0.4 * (float(corner) - 1.0), corner == 1 ? 0.4 : -0.4);
    float2 at = texel / float2(8.0, 1.5) - 1.0;
    return {float4(at.x, -at.y, 0.0, 1.0), words, instance};
}

#define EVERY_SLOT                                                                                 \
    constant uint *b0 [[buffer(0)]], device const uint *b1 [[buffer(1)]],                          \
        constant uint *b2 [[buffer(2)]], device const uint *b3 [[buffer(3)]]
#define READ_EVERY uint4(b0[0], b1[3], b2[1], b3[7])

#define ODD_SLOTS device const uint *b1 [[buffer(1)]], device const uint *b3 [[buffer(3)]]
#define READ_ODD uint4(UNREAD, b1[3], UNREAD, b3[7])

#define EVEN_SLOTS constant uint *b0 [[buffer(0)]], constant uint *b2 [[buffer(2)]]
#define READ_EVEN uint4(b0[0], UNREAD, b2[1], UNREAD)

#define LAST_SLOT device const uint *b3 [[buffer(3)]]
#define READ_LAST uint4(UNREAD, UNREAD, UNREAD, b3[7])

#define OF_EACH_STAGE(name, SLOTS, READ)                                                           \
    vertex Drawn placed_##name(uint vertex_id [[vertex_id]], uint instance [[instance_id]],        \
                               uint base [[base_instance]], SLOTS) {                               \
        return placed(vertex_id, uint2(instance, base), READ);                                     \
    }                                                                                              \
    fragment Written read_##name(Drawn in [[stage_in]], SLOTS) {                                   \
        return {in.words, READ, uint4(in.instance, 0, 1)};                                         \
    }                                                                                              \
    kernel void store_##name(SLOTS, device uint4 *into [[buffer(8)]],                              \
                             device uint *running [[buffer(9)]],                                   \
                             uint3 threads [[threads_per_threadgroup]],                            \
                             uint index [[thread_index_in_threadgroup]]) {                         \
        if (index == 0) {                                                                          \
            running[0] = running[0] * 31 + threads.x;                                              \
            into[2 * threads.x - 2] = READ;                                                        \
            into[2 * threads.x - 1] = uint4(running[0], 0, 0, 0);                                  \
        }                                                                                          \
    }

OF_EACH_STAGE(every, EVERY_SLOT, READ_EVERY)
OF_EACH_STAGE(odd, ODD_SLOTS, READ_ODD)
OF_EACH_STAGE(even, EVEN_SLOTS, READ_EVEN)
OF_EACH_STAGE(last, LAST_SLOT, READ_LAST)
