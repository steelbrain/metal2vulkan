// Owned fixture (written for this repository): a thread's own writes to one read-write texture, read
// back behind `texture.fence()`, over 16 turns. Each thread owns one texel. In turn k the threads
// whose index and k differ in parity write new channels and fence; the others write nothing, so the
// threads of a group part at the fence. Every thread then reads its texel and compares it with what
// it wrote last. Buffer 0 takes one word a thread: the turns whose read was wrong in the high half,
// the last read's first channel in the low half. Buffer 1 has 255 in each channel the texture's
// format holds. One kernel for each texture type and texel type; every loop has a constant bound.
// metal-fast-math: off
#include <metal_stdlib>
using namespace metal;

constant uint TURNS = 16;

// The channels, bytes, that thread `at` writes in turn `k`: 101 is odd, so no turn repeats another's.
static uint4 channels(uint at, uint k)
{
    uint n = (at * 37u + k * 101u + 1u) & 255u;
    return uint4(n, 255u - n, n ^ 0x5au, (n + 77u) & 255u);
}

static float4 texel(float4, uint4 c) { return float4(c) / 255.0f; }
static uint4 texel(uint4, uint4 c) { return c; }
static uint4 bytes(float4 v) { return uint4(rint(v * 255.0f)); }
static uint4 bytes(uint4 v) { return v; }

template <typename V, typename T, typename P>
static uint turns(T t, P p, uint at, uint4 mask)
{
    uint4 held = channels(at, TURNS);
    t.write(texel(V(0), held), p);
    t.fence();
    uint wrong = 0;
    uint last = 0;
    for (uint k = 0; k < TURNS; k++) {
        if (((at ^ k) & 1u) != 0) {
            held = channels(at, k);
            t.write(texel(V(0), held), p);
            t.fence();
        }
        uint4 got = bytes(t.read(p));
        wrong += any(((got ^ held) & mask) != 0) ? 1u : 0u;
        last = got.x;
    }
    return wrong << 16 | (last & 0xffffu);
}

kernel void fence_2d_float(texture2d<float, access::read_write> t [[texture(0)]],
                           device uint *out [[buffer(0)]],
                           constant uint4 &mask [[buffer(1)]],
                           uint3 g [[thread_position_in_grid]],
                           uint3 n [[threads_per_grid]])
{
    uint at = g.x + n.x * g.y;
    out[at] = turns<float4>(t, g.xy, at, mask);
}

kernel void fence_2d_uint(texture2d<uint, access::read_write> t [[texture(0)]],
                          device uint *out [[buffer(0)]],
                          constant uint4 &mask [[buffer(1)]],
                          uint3 g [[thread_position_in_grid]],
                          uint3 n [[threads_per_grid]])
{
    uint at = g.x + n.x * g.y;
    out[at] = turns<uint4>(t, g.xy, at, mask);
}

// `texture2d_array` takes the slice apart from the position.
template <typename V, typename T>
struct Layer {
    T t;
    uint slice;
    void write(V v, uint2 p) { t.write(v, p, slice); }
    void fence() { t.fence(); }
    V read(uint2 p) { return t.read(p, slice); }
};

kernel void fence_2d_array_float(texture2d_array<float, access::read_write> t [[texture(0)]],
                                 device uint *out [[buffer(0)]],
                                 constant uint4 &mask [[buffer(1)]],
                                 uint3 g [[thread_position_in_grid]],
                                 uint3 n [[threads_per_grid]])
{
    uint at = g.x + n.x * (g.y + n.y * g.z);
    Layer<float4, texture2d_array<float, access::read_write>> layer{t, g.z};
    out[at] = turns<float4>(layer, g.xy, at, mask);
}

kernel void fence_2d_array_uint(texture2d_array<uint, access::read_write> t [[texture(0)]],
                                device uint *out [[buffer(0)]],
                                constant uint4 &mask [[buffer(1)]],
                                uint3 g [[thread_position_in_grid]],
                                uint3 n [[threads_per_grid]])
{
    uint at = g.x + n.x * (g.y + n.y * g.z);
    Layer<uint4, texture2d_array<uint, access::read_write>> layer{t, g.z};
    out[at] = turns<uint4>(layer, g.xy, at, mask);
}

kernel void fence_3d_float(texture3d<float, access::read_write> t [[texture(0)]],
                           device uint *out [[buffer(0)]],
                           constant uint4 &mask [[buffer(1)]],
                           uint3 g [[thread_position_in_grid]],
                           uint3 n [[threads_per_grid]])
{
    uint at = g.x + n.x * (g.y + n.y * g.z);
    out[at] = turns<float4>(t, g, at, mask);
}

kernel void fence_3d_uint(texture3d<uint, access::read_write> t [[texture(0)]],
                          device uint *out [[buffer(0)]],
                          constant uint4 &mask [[buffer(1)]],
                          uint3 g [[thread_position_in_grid]],
                          uint3 n [[threads_per_grid]])
{
    uint at = g.x + n.x * (g.y + n.y * g.z);
    out[at] = turns<uint4>(t, g, at, mask);
}

kernel void fence_buffer_float(texture_buffer<float, access::read_write> t [[texture(0)]],
                               device uint *out [[buffer(0)]],
                               constant uint4 &mask [[buffer(1)]],
                               uint at [[thread_position_in_grid]])
{
    out[at] = turns<float4>(t, at, at, mask);
}

kernel void fence_buffer_uint(texture_buffer<uint, access::read_write> t [[texture(0)]],
                              device uint *out [[buffer(0)]],
                              constant uint4 &mask [[buffer(1)]],
                              uint at [[thread_position_in_grid]])
{
    out[at] = turns<uint4>(t, at, at, mask);
}
