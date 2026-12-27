// Owned fixture: copies and fills of 1 KiB and more inside a loop, each round's of its own. Slot 0
// takes a thread's words and slot 1 holds 26 blocks: two that are read, then three a thread.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename Words> static uint summed(Words words, uint count, uint sum) {
    for (uint i = 0u; i < count; i++) {
        sum = sum * 31u + words[i];
    }
    return sum;
}

// The three blocks of the thread `tid`.
#define TOLD(N)                                                                                    \
    for (uint i = 0u; i < 3u; i++) {                                                               \
        out[tid * 3u + i] = summed(blocks[2u + tid * 3u + i].words, N, i);                         \
    }

#define KERNELS(N)                                                                                 \
    struct Block##N {                                                                              \
        uint words[N];                                                                             \
    };                                                                                             \
    /* From a buffer to a buffer. */                                                               \
    kernel void lc_moved_##N(device uint *out [[buffer(0)]],                                       \
                             device Block##N *blocks [[buffer(1)]],                                \
                             uint tid [[thread_position_in_grid]]) {                               \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            blocks[2u + tid * 3u + i] = blocks[(tid + i) & 1u];                                    \
        }                                                                                          \
        TOLD(N)                                                                                    \
    }                                                                                              \
    /* From a buffer to a variable. */                                                             \
    kernel void lc_held_##N(device uint *out [[buffer(0)]],                                        \
                            device const Block##N *blocks [[buffer(1)]],                           \
                            uint tid [[thread_position_in_grid]]) {                                \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            Block##N block = blocks[(tid + i) & 1u];                                               \
            block.words[(tid * 5u + i) % N] += i + 1u;                                             \
            out[tid * 3u + i] = summed(block.words, N, i);                                         \
        }                                                                                          \
    }                                                                                              \
    /* From constant memory to a variable. */                                                      \
    kernel void lc_given_##N(device uint *out [[buffer(0)]],                                       \
                             constant Block##N *blocks [[buffer(1)]],                              \
                             uint tid [[thread_position_in_grid]]) {                               \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            Block##N block = blocks[(tid + i) & 1u];                                               \
            block.words[(tid * 5u + i) % N] += i + 1u;                                             \
            out[tid * 3u + i] = summed(block.words, N, i);                                         \
        }                                                                                          \
    }                                                                                              \
    /* From a variable to a buffer. */                                                             \
    kernel void lc_kept_##N(device uint *out [[buffer(0)]],                                        \
                            device Block##N *blocks [[buffer(1)]],                                 \
                            uint tid [[thread_position_in_grid]]) {                                \
        Block##N block = blocks[tid & 1u];                                                         \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            block.words[(tid * 5u + i) % N] += i + 1u;                                             \
            blocks[2u + tid * 3u + i] = block;                                                     \
        }                                                                                          \
        TOLD(N)                                                                                    \
    }                                                                                              \
    /* From a buffer to a threadgroup's memory and back, the threadgroup one thread. */            \
    kernel void lc_shared_##N(device uint *out [[buffer(0)]],                                      \
                              device Block##N *blocks [[buffer(1)]],                               \
                              uint tid [[thread_position_in_grid]]) {                              \
        threadgroup Block##N block;                                                                \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            block = blocks[(tid + i) & 1u];                                                        \
            block.words[(tid * 5u + i) % N] += i + 1u;                                             \
            blocks[2u + tid * 3u + i] = block;                                                     \
        }                                                                                          \
        TOLD(N)                                                                                    \
    }                                                                                              \
    /* A variable made zero. */                                                                    \
    kernel void lc_made_##N(device uint *out [[buffer(0)]],                                        \
                            device const Block##N *blocks [[buffer(1)]],                           \
                            uint tid [[thread_position_in_grid]]) {                                \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            Block##N block = {};                                                                   \
            block.words[(tid * 5u + i) % N] = blocks[0].words[tid + i];                            \
            out[tid * 3u + i] = summed(block.words, N, i);                                         \
        }                                                                                          \
    }                                                                                              \
    /* A buffer made zero. */                                                                      \
    kernel void lc_cleared_##N(device uint *out [[buffer(0)]],                                     \
                               device Block##N *blocks [[buffer(1)]],                              \
                               uint tid [[thread_position_in_grid]]) {                             \
        for (uint i = 0u; i < 3u; i++) {                                                           \
            blocks[2u + tid * 3u + i] = Block##N{};                                                \
            blocks[2u + tid * 3u + i].words[(tid * 5u + i) % N] = tid + 1u;                        \
        }                                                                                          \
        TOLD(N)                                                                                    \
    }

KERNELS(256)
KERNELS(257)
KERNELS(1000)
