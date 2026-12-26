// Owned fixture: a kernel that takes a tensor as an argument and one in an argument buffer, and uses
// the buffer behind them alone. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;

struct TensorMembers {
    tensor<device float, dextents<int, 2>> held [[id(0)]];
    device uint *words [[id(1)]];
};

kernel void reflection_tensor_arguments(tensor<device half, dextents<int, 3>> bound [[buffer(0)]],
                                        constant TensorMembers &args [[buffer(1)]],
                                        uint tid [[thread_position_in_grid]]) {
    args.words[tid] = tid;
}
