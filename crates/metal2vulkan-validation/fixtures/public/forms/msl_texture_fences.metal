// Owned fixture: `fence()` of a `read_write` texture1d and texture1d_array, the shapes
// texture_fence_turns.metal has not. Sixty-four threads, one a texel. Each writes its number,
// fences and reads it back; then writes twice that and one, fences and reads again. Metal promises
// a thread's own write after the fence and nothing of another's. Loop-free.
#include <metal_stdlib>
using namespace metal;

#define AT_LINE(i) (i)
#define AT_LINES(i) (i) & 15u, (i) >> 4

#define FENCES(name, shape, T, AT)                                                                 \
    kernel void name(shape<T, access::read_write> x [[texture(0)]],                                \
                     device T *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {            \
        x.write(vec<T, 4>(T(t)), AT(t));                                                           \
        x.fence();                                                                                 \
        T first = x.read(AT(t)).x;                                                                 \
        x.write(vec<T, 4>(first * T(2) + T(1)), AT(t));                                            \
        x.fence();                                                                                 \
        out[2u * t] = first;                                                                       \
        out[2u * t + 1u] = x.read(AT(t)).x;                                                        \
    }

FENCES(mtf_1d, texture1d, uint, AT_LINE)
FENCES(mtf_1d_array, texture1d_array, uint, AT_LINES)
