// Owned fixture: textures of every shape made with no texture in them, and the test for one.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A bit for each shape: whether the texture the thread chose is null.
#define ASK(BIT, SHAPE, BOUND)                                                                       \
    {                                                                                                \
        SHAPE none = SHAPE();                                                                        \
        SHAPE chosen = choose ? BOUND : none;                                                        \
        seen |= uint(is_null_texture(chosen)) << BIT;                                                \
    }
kernel void null_or_bound(texture1d<float> a [[texture(0)]], texture1d_array<float> b [[texture(1)]],
                          texture2d<float> c [[texture(2)]], texture2d_array<float> d [[texture(3)]],
                          texture3d<float> e [[texture(4)]], texturecube<float> f [[texture(5)]],
                          texturecube_array<float> g [[texture(6)]], texture_buffer<float> h [[texture(7)]],
                          depth2d<float> i [[texture(8)]], depth2d_array<float> j [[texture(9)]],
                          depthcube<float> k [[texture(10)]], depthcube_array<float> l [[texture(11)]],
                          device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    bool choose = t & 1;
    uint seen = 0;
    ASK(0, texture1d<float>, a) ASK(1, texture1d_array<float>, b) ASK(2, texture2d<float>, c)
    ASK(3, texture2d_array<float>, d) ASK(4, texture3d<float>, e) ASK(5, texturecube<float>, f)
    ASK(6, texturecube_array<float>, g) ASK(7, texture_buffer<float>, h) ASK(8, depth2d<float>, i)
    ASK(9, depth2d_array<float>, j) ASK(10, depthcube<float>, k) ASK(11, depthcube_array<float>, l)
    out[t] = seen;
}
