// Owned fixture: loads and stores of memory that is coherent across the device, volatile and not, of
// scalars of every width and of vectors.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define MOVE(NAME, T)                                                                                \
    kernel void NAME(device coherent(device) T *here [[buffer(0)]],                                  \
                     volatile device coherent(device) T *there [[buffer(1)]],                        \
                     uint t [[thread_position_in_grid]]) {                                           \
        T value = here[t];                                                                           \
        there[t] = value;                                                                            \
        here[t] = there[t + 4];                                                                      \
    }
MOVE(of_char, char)
MOVE(of_short, short)
MOVE(of_int, int)
MOVE(of_long, long)
MOVE(of_half, half)
MOVE(of_float, float)
MOVE(of_uchar4, uchar4)
MOVE(of_half4, half4)
MOVE(of_float2, float2)
MOVE(of_int4, int4)
