// Owned fixture: textures whose texels are one word of 64 bits, of every shape: reads and writes at
// 32-bit and at 16-bit coordinates, gathers, and the atomic minimum and maximum.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A thread copies a texel to another place, so that a coordinate taken for another moves it.
#define BARE(...) __VA_ARGS__
#define COPY(NAME, SHAPE, W, FROM, TO)                                                               \
    kernel void NAME(SHAPE<ulong, access::read> from [[texture(0)]],                                 \
                     SHAPE<ulong, access::write> to [[texture(1)]],                                  \
                     uint3 t [[thread_position_in_grid]]) {                                          \
        typedef W Index;                                                                             \
        vec<W, 3> at = vec<W, 3>(t);                                                                 \
        to.write(from.read FROM, BARE TO);                                                           \
    }
#define BOTH(NAME, SHAPE, FROM, ...)                                                                 \
    COPY(NAME##_at_32_bits, SHAPE, uint, FROM, (__VA_ARGS__))                                        \
    COPY(NAME##_at_16_bits, SHAPE, ushort, FROM, (__VA_ARGS__))
BOTH(line, texture1d, (at.x), Index(3 - at.x))
BOTH(lines, texture1d_array, (at.x, at.z), Index(3 - at.x), Index(2 - at.z))
BOTH(row, texture_buffer, (at.x), Index(3 - at.x))
BOTH(plane, texture2d, (at.xy), 3 - at.xy)
BOTH(planes, texture2d_array, (at.xy, at.z), 3 - at.xy, Index(2 - at.z))
BOTH(block, texture3d, (at), 3 - at)
BOTH(cube, texturecube, (at.xy, at.z), 3 - at.xy, Index((at.z + 1) % 6))
BOTH(cubes, texturecube_array, (at.xy, Index(at.z % 6), Index(at.z / 6)), 3 - at.xy, Index((at.z + 1) % 6), Index(1 - at.z / 6))

// The lesser of a texel of each shape but the cubes (whose atomics are a feature of the Apple10
// family) and a word at one place, and the greater at another.
template <typename W>
static void both(texture1d<ulong, access::read_write> a, texture1d_array<ulong, access::read_write> b,
                 texture2d<ulong, access::read_write> c, texture2d_array<ulong, access::read_write> d,
                 texture3d<ulong, access::read_write> e, texture_buffer<ulong, access::read_write> f,
                 W at, ulong4 word) {
    typedef vec<W, 2> Pair;
    W next = at + 1;
    a.atomic_min(at, word); a.atomic_max(next, word);
    b.atomic_min(at, W(1), word); b.atomic_max(next, W(1), word);
    c.atomic_min(Pair(at, 1), word); c.atomic_max(Pair(next, 1), word);
    d.atomic_min(Pair(at, 1), W(1), word); d.atomic_max(Pair(next, 1), W(1), word);
    e.atomic_min(vec<W, 3>(at, 1, 1), word); e.atomic_max(vec<W, 3>(next, 1, 1), word);
    f.atomic_min(at, word); f.atomic_max(next, word);
}
kernel void least_and_most(texture1d<ulong, access::read_write> a [[texture(0)]],
                           texture1d_array<ulong, access::read_write> b [[texture(1)]],
                           texture2d<ulong, access::read_write> c [[texture(2)]],
                           texture2d_array<ulong, access::read_write> d [[texture(3)]],
                           texture3d<ulong, access::read_write> e [[texture(4)]],
                           texture_buffer<ulong, access::read_write> f [[texture(5)]],
                           constant ulong4 &word [[buffer(0)]]) {
    both<uint>(a, b, c, d, e, f, 0, word);
    both<ushort>(a, b, c, d, e, f, 2, word);
}
