// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: `atomic_compare_exchange_weak_explicit` of an `atomic<float>`, in device memory,
// in threadgroup memory and in thread memory. Thread `i` alone touches its own atomic: it stores
// the first word of its row, compares with the second and offers the third. It writes whether the
// exchange was made, the expected value's bits after it and the atomic's bits after it. Written for
// this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename A>
static uint3 exchange(A at, uint3 row) {
    atomic_store_explicit(at, as_type<float>(row.x), memory_order_relaxed);
    float expected = as_type<float>(row.y), desired = as_type<float>(row.z);
    bool made = atomic_compare_exchange_weak_explicit(at, &expected, desired, memory_order_relaxed,
                                                      memory_order_relaxed);
    float after = atomic_load_explicit(at, memory_order_relaxed);
    return uint3(made, as_type<uint>(expected), as_type<uint>(after));
}

kernel void float_compare_exchange_device(device const packed_uint3 *rows [[buffer(0)]],
                                          device atomic<float> *at [[buffer(1)]],
                                          device packed_uint3 *o [[buffer(2)]],
                                          uint i [[thread_position_in_grid]]) {
    o[i] = exchange(at + i, uint3(rows[i]));
}

kernel void float_compare_exchange_threadgroup(device const packed_uint3 *rows [[buffer(0)]],
                                               device packed_uint3 *o [[buffer(1)]],
                                               threadgroup atomic<float> *at [[threadgroup(0)]],
                                               uint i [[thread_position_in_grid]],
                                               uint l [[thread_index_in_threadgroup]]) {
    o[i] = exchange(at + l, uint3(rows[i]));
}

kernel void float_compare_exchange_thread(device const packed_uint3 *rows [[buffer(0)]],
                                          device packed_uint3 *o [[buffer(1)]],
                                          uint i [[thread_position_in_grid]]) {
    atomic<float> at;
    o[i] = exchange(&at, uint3(rows[i]));
}
