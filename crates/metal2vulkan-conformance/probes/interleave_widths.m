// Which of MSL 4.1's `interleave` and `deinterleave` a device's pipelines take, by width and by the
// lanes of the operand, and what each gives.
//
// The library compiles for every one; whether the GPU has the instruction shows only as its pipeline
// is made.
//
//   WIDTH <kernel> <the words it wrote, or `nil:` and the error's text>
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation \
//       -o interleave_widths interleave_widths.m
//   ./interleave_widths; MTL_DEBUG_LAYER=1 ./interleave_widths
//
// It prints `DEVICE <name> / RELEASE <os>`, the `WIDTH` lines and `DONE`.
//
// WHAT IT MEASURED: an Apple M3 Max, macOS 27.0.1 (26A434), 2026-12-23, twice alike and once under
// the validation layer.
//
// No pipeline of any of the nine: at 8, 16 and 32 bits, of scalars and of vectors, the error is
// "Encountered unlowered function call to air.interleave.i16. Verify device or GPU architecture
// supports this feature", or its like of `air.deinterleave` and the width.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

#define KERNEL(name, body)                                                                         \
    "kernel void " name "(constant uint2 &v [[buffer(0)]], device uint4 *out [[buffer(1)]]) {\n"  \
    "  *out = uint4(0); " body " }\n"

static NSString *const kSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    KERNEL("join_uchar", "out->x = interleave(uchar(v.x), uchar(v.y));")
    KERNEL("join_ushort", "out->x = interleave(ushort(v.x), ushort(v.y));")
    KERNEL("join_uint", "out->xy = as_type<uint2>(interleave(v.x, v.y));")
    KERNEL("join_uchar2", "out->x = interleave(uchar2(v.x, v.y));")
    KERNEL("join_ushort2", "out->x = interleave(ushort2(v.x, v.y));")
    KERNEL("join_uint2", "out->xy = as_type<uint2>(interleave(v));")
    KERNEL("part_ushort", "out->xy = uint2(deinterleave(ushort(v.x)));")
    KERNEL("part_uint", "out->xy = uint2(deinterleave(v.x));")
    KERNEL("part_ulong", "out->xy = deinterleave(as_type<ulong>(v));");

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        printf("DEVICE %s / RELEASE %s\n", device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_1;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:options error:&error];
        if (!library) {
            printf("WIDTH library %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        const char *names[] = {"join_uchar",  "join_ushort",  "join_uint",
                               "join_uchar2", "join_ushort2", "join_uint2",
                               "part_ushort", "part_uint",    "part_ulong"};
        for (int n = 0; n < 9; n++) {
            error = nil;
            id<MTLFunction> function = [library newFunctionWithName:@(names[n])];
            id<MTLComputePipelineState> state =
                function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!state) {
                printf("WIDTH %s nil: %s\n", names[n],
                       error ? error.localizedDescription.UTF8String : "no function");
                continue;
            }
            const uint32_t words[2] = {0x89abcdef, 0x01234567};
            id<MTLBuffer> out = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:state];
            [e setBytes:words length:sizeof words atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint32_t *got = out.contents;
            printf("WIDTH %s status %ld: %08x %08x\n", names[n], (long)cb.status, got[0], got[1]);
        }
        printf("DONE\n");
    }
    return 0;
}
