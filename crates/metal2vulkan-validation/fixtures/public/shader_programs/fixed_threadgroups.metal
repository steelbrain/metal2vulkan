// Owned fixture: kernels that state the size of their threadgroups. Read by the conformance suite's
// `pipelines_made_or_not` family. Each is a kernel of its own, told apart by the number it writes,
// since Metal's compiler answers a kernel it compiled before from what it then kept. Written for this
// repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

#define SIZED(NAME, NUMBER)                                                                        \
    [[required_threads_per_threadgroup(4, 2, 1)]]                                                  \
    kernel void NAME(device uint4 *out [[buffer(0)]], uint3 at [[thread_position_in_grid]],        \
                     uint3 size [[threads_per_threadgroup]],                                       \
                     uint3 group [[threadgroup_position_in_grid]],                                 \
                     uint3 grid [[threads_per_grid]]) {                                            \
        out[at.y * grid.x + at.x] = uint4(size, NUMBER * 256 + group.y * 16 + group.x);            \
    }

SIZED(ft_none, 1)
SIZED(ft_same, 2)
SIZED(ft_shape, 3)
SIZED(ft_fewer, 4)
SIZED(ft_more, 5)
