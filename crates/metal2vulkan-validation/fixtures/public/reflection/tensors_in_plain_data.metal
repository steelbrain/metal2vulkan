// metal-std: metal4.0
// A structure that holds tensors, taken as an array of no length by reference, which the compiler
// describes as plain data. The kernel reads one word, so that the buffer counts as used. Read by
// the conformance suite's reflection cases alone.
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;

struct Weighed {
    tensor<device half, dextents<int, 2>> weights;
    tensor<device float, dextents<int, 1>> bias;
    tensor<device half, dextents<int, 2>> pair[2];
    uint at;
};

kernel void tp_open(constant Weighed (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at;
}
