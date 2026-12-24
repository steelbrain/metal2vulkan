// What Metal does with an atomic through a generic pointer (MSL 4.1's, of no address space) that
// points into threadgroup or device memory as the run decides. Its compiler writes such an atomic as
// `air.atomic.generic.add.u.i32` of an `addrspace(8)` pointer, which the translator refuses.
//
// Eight threads of one threadgroup, `in[i] = i`: each adds t + 1 to a threadgroup counter where
// in[t] < 4 and to `sums[0]` otherwise; after a barrier every thread writes the threadgroup counter
// to out[t]. Added where each pointer points, the counters are 1 + 2 + 3 + 4 = 10 and
// 5 + 6 + 7 + 8 = 26.
//
//   clang -fobjc-arc -fmodules -framework Metal -framework Foundation \
//       -o generic_pointer_atomic generic_pointer_atomic.m
//   ./generic_pointer_atomic
//
// WHAT IT MEASURED, Apple M3 Max, macOS 27.0.1 (26A434), two runs alike, and a third under Metal's
// validation layer: the threadgroup counter 10 and `sums[0]` 26.
//
// Nothing here can fault a GPU: one threadgroup, no loop, every access inside its buffer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

enum { kThreads = 8 };

static NSString *const kShaders = @R"MSL(
#include <metal_stdlib>
using namespace metal;
__attribute__((noinline)) void add(atomic_uint *p, uint x) {
    atomic_fetch_add_explicit(p, x, memory_order_relaxed);
}
kernel void mixed_atomic(device uint *out [[buffer(0)]],
                         device const float *in [[buffer(1)]],
                         device atomic_uint *sums [[buffer(2)]],
                         uint t [[thread_position_in_grid]],
                         uint l [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint near;
    if (l == 0)
        atomic_store_explicit(&near, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    add(in[t] < 4.0f ? (atomic_uint *)&near : (atomic_uint *)sums, t + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t] = atomic_load_explicit(&near, memory_order_relaxed);
}
)MSL";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)((4 << 16) + 1);
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kShaders options:options error:&error];
        if (!library) {
            printf("no library: %s\n", error.description.UTF8String);
            return 1;
        }
        id<MTLFunction> function = [library newFunctionWithName:@"mixed_atomic"];
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function
                                                                                  error:&error];
        if (!state) {
            printf("no pipeline: %s\n", error.description.UTF8String);
            return 1;
        }
        float in[kThreads];
        for (int i = 0; i < kThreads; i++)
            in[i] = (float)i;
        uint32_t zero = 0;
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        id<MTLBuffer> out = [device newBufferWithLength:4 * kThreads options:shared];
        id<MTLBuffer> input = [device newBufferWithBytes:in length:sizeof in options:shared];
        id<MTLBuffer> sums = [device newBufferWithBytes:&zero length:4 options:shared];
        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:state];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:sums offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(kThreads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        printf("status %lu\nthreadgroup", (unsigned long)commands.status);
        for (int i = 0; i < kThreads; i++)
            printf(" %u", ((uint32_t *)out.contents)[i]);
        printf("\ndevice %u\n", *(uint32_t *)sums.contents);
    }
    return 0;
}
