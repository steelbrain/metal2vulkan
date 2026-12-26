// Owned fixture: words a kernel stores and loads again in one dispatch, beside buffers of the same
// element type that it only reads. The compiler can hand none of the loads the value of a store: each
// word is another thread's, or at an index loaded from a buffer. Loops of eight rounds.
#include <metal_stdlib>
using namespace metal;

// Each thread's word is loaded by the thread beside it, behind a barrier.
kernel void sw_of_the_next(device const uint *added [[buffer(0)]],
                           device uint *kept [[buffer(1)]],
                           device uint *answer [[buffer(2)]],
                           uint thread_index [[thread_position_in_grid]]) {
    kept[thread_index] = added[thread_index] + 7u;
    threadgroup_barrier(mem_flags::mem_device);
    answer[thread_index] = kept[thread_index ^ 1u];
}

// A row of eight words a thread, filled at places loaded from a buffer and added up in order.
kernel void sw_filled_by_place(device const uint *places [[buffer(0)]],
                               device uint *kept [[buffer(1)]],
                               device uint *answer [[buffer(2)]],
                               uint thread_index [[thread_position_in_grid]]) {
    uint row = 8u * thread_index;
    for (uint k = 0u; k < 8u; ++k) {
        kept[row + places[row + k]] = thread_index + 3u * k;
    }
    uint sum = 0u;
    for (uint k = 0u; k < 8u; ++k) {
        sum = 3u * sum + kept[row + k];
    }
    answer[thread_index] = sum;
}

// A row of eight words a thread, each made from an earlier one whose place is loaded from a buffer.
kernel void sw_from_an_earlier(device const uint *earlier [[buffer(0)]],
                               device uint *kept [[buffer(1)]],
                               device uint *answer [[buffer(2)]],
                               uint thread_index [[thread_position_in_grid]]) {
    uint row = 8u * thread_index;
    kept[row] = thread_index + 1u;
    for (uint k = 1u; k < 8u; ++k) {
        kept[row + k] = 5u * kept[row + earlier[row + k]] + k;
    }
    answer[thread_index] = kept[row + 7u];
}
