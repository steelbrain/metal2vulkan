// metal-std: metal4.0
//
// Metal 4's tensors outside MetalPerformancePrimitives: one made in the function over a buffer's
// bytes, whose elements and strides are read and written.
#include <metal_stdlib>
#include <metal_tensor>

using namespace metal;

kernel void tensor_elements(device float *in [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            uint gid [[thread_position_in_grid]])
{
    auto a = tensor<device float, dextents<int, 2>, tensor_inline>(in, dextents<int, 2>(4, 4));
    out[gid] = a[int(gid & 3), int(gid >> 2)] + float(a.get_stride(1));
    a[int(gid & 3), 0] = 1.0f;
}
