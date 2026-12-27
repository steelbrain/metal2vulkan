// Owned fixture: an element `k % 3` of an argument buffer's array, taken in a loop, whose quotient the
// compiler folds into the index of the member in front of it. Every index stays inside its array and
// every texture is one the program set. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Item {
    sampler edge;
    texture2d<float> map;
    uint tag;
};

struct Scene {
    Item items[3];
    Item one;
    texture2d<float> more[3];
};

struct Page {
    texture2d<float, access::write> to;
    uint tag;
};

struct Book {
    array<texture2d<float>, 3> maps[3];
    texture2d<float, access::write> outs[3];
    Page last;
};

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }

// Items are as large as the whole array.
kernel void a_texture_after_the_items(constant Scene &scene [[buffer(1)]], constant uint *keys [[buffer(2)]],
                                      device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Item own = scene.one;
    for (uint k = 0; k < 4; k++)
        own.map = scene.more[keys[i] % 3];
    out[i] = 32 * own.tag + seen(own.map);
}

// The member in front holds textures too, to be read.
kernel void a_size_after_the_maps(constant Book &book [[buffer(1)]], constant uint *keys [[buffer(2)]],
                                  device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Page own = {book.outs[0], book.last.tag};
    for (uint k = 0; k < 4; k++)
        own.to = book.outs[keys[i] % 3];
    out[i] = 32 * own.tag + own.to.get_width();
}

kernel void a_texture_written_after_the_maps(constant Book &book [[buffer(1)]], constant uint *keys [[buffer(2)]],
                                             uint i [[thread_position_in_grid]]) {
    Page own = {book.outs[0], book.last.tag};
    for (uint k = 0; k < 4; k++)
        own.to = book.outs[keys[i] % 3];
    own.to.write(float4(i, own.tag, 1, 2), uint2(i & 3, i >> 2));
}
