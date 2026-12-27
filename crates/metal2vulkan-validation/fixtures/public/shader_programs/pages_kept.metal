// Owned fixture: structures of handles out of one argument buffer, out of another it points to and of
// bound ones, kept in thread memory by the run. Metal's compiler moves the handles as integers, and
// the other's address reaches each load as one of two loads of it. Every index stays inside what it
// indexes and every texture is one the program set. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Page {
    sampler edge;
    texture2d<float> map;
    uint tag;
    texture2d<float> last;
};

struct Far {
    texture2d<float> front;
    Page last;
};

struct Scene {
    Page one;
    texture2d<float> first;
    constant Far *far;
};

#define BOUND array<texture2d<float>, 2> bound [[texture(0)]], array<sampler, 2> edges [[sampler(0)]], constant Scene *scenes [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }

kernel void a_page_kept(BOUND) {
    uint first = seen(i & 1 ? scenes[0].far->front : bound[0]) + scenes[0].far->last.tag;
    Page kept[2];
    for (uint k = 0; k < 2; k++)
        kept[k] = (keys[i] + k) & 1 ? scenes[0].far->last : (keys[i] + k) & 2 ? scenes[0].one : Page{edges[0], bound[1], i, bound[0]};
    Page own = kept[i >> 1 & 1];
    out[i] = 1024 * first + 32 * seen(own.map) + seen(own.last);
}

kernel void a_page_of_four(BOUND) {
    uint first = seen(i & 1 ? scenes[0].far->front : bound[0]) + scenes[0].far->last.tag;
    Page kept[4];
    for (uint k = 0; k < 4; k++)
        kept[k] = (keys[i] + k) & 1 ? scenes[0].far->last : (keys[i] + k) & 2 ? scenes[0].one : Page{edges[0], bound[1], i, bound[0]};
    Page own = kept[keys[i] & 3];
    out[i] = 32 * first + seen(own.map);
}
