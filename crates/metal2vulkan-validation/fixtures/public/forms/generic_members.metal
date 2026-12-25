// Owned fixture: a pointer of MSL 4.1's generic address space kept in a buffer's struct, written and
// read back by one thread. Written for this repository; no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

struct Holder {
    int *to;
    int beside;
};

kernel void generic_pointer_in_a_buffer(device int *in [[buffer(0)]], device Holder *held [[buffer(1)]],
                                        device int *out [[buffer(2)]],
                                        uint t [[thread_position_in_grid]]) {
    held[t].to = &in[t];
    held[t].beside = 1000;
    out[t] = *held[t].to + held[t].beside;
}
