// What a kernel's `[[stage_in]]` fetch reads through a layout of `MTLBufferLayoutStrideDynamic`
// whose buffer is bound by a setter WITHOUT an `attributeStride`: `setBuffer:offset:atIndex:`,
// `setBufferOffset:atIndex:` and `setBytes:length:atIndex:`, alone and after a stride setter
// bound the slot at a stride of its own.
//
// Metal's headers say the stride setters are the ones to call for such a layout ("only call this
// when the kernel-buffer is part of the stageInputDescriptor and has set its stride to
// `MTLBufferLayoutStrideDynamic`") and say nothing of what a plain bind of it reads. So the
// answer is a reading, and this probe takes it.
//
// The kernel reads one `uint` attribute (attribute 0, offset 0, buffer index 1) through a
// thread-position-in-grid-x layout at step rate 1 of a dynamic stride, and stores it at the
// thread's position in buffer 0. The source buffer holds `0x10 + w` at word `w`, so the words a
// row reads name the stride it fetched at: stride 0 reads `0x10` for every thread, 4 reads
// `0x10, 0x11, ...`, 8 reads `0x10, 0x12, ...`. Eight threads in one threadgroup, the stage-in
// region the grid's own; every fetch at a stride of at most 16 lies inside the 256-byte source.
//
// The rows, each its own command buffer and encoder:
//
//   plain-buffer            setBuffer:offset:0 atIndex:1, nothing else
//   stride-8                setBuffer:offset:0 attributeStride:8 atIndex:1 (the control: it must
//                           read 0x10, 0x12, ..., or the probe measures nothing)
//   stride-8-then-buffer    the stride bind, then setBuffer:offset:0 atIndex:1 of the same buffer
//   stride-8-then-offset    the stride bind, then setBufferOffset:0 atIndex:1
//   plain-bytes             setBytes:length:256 atIndex:1 of the source's words
//   stride-8-then-bytes     the stride bind, then setBytes:length:256 atIndex:1
//
// Each row prints the eight words read, the stride they imply (or "other"), and the command
// buffer's status.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation \
//       -o dynamic_stride_plain_binds dynamic_stride_plain_binds.m
//   ./dynamic_stride_plain_binds
//   MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=nslog ./dynamic_stride_plain_binds
//
// The measuring run keeps `MTL_DEBUG_LAYER` out of the environment; the layer's messages are
// taken in the second run and reported as the layer's, never as plain Metal's answer.
//
// WHAT IT MEASURED: see the commit that adds the reading, with the run it came from.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static NSString *const SOURCE =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct In { uint v [[attribute(0)]]; };\n"
     "kernel void fetch(In in [[stage_in]], device uint *out [[buffer(0)]],\n"
     "                  uint tid [[thread_position_in_grid]]) {\n"
     "  out[tid] = in.v;\n"
     "}\n";

enum { THREADS = 8, WORDS = 64 };

typedef enum { PLAIN_BUFFER, STRIDE_8, STRIDE_THEN_BUFFER, STRIDE_THEN_OFFSET, PLAIN_BYTES,
               STRIDE_THEN_BYTES, ROWS } Row;

static const char *NAMES[ROWS] = {"plain-buffer",         "stride-8",
                                  "stride-8-then-buffer", "stride-8-then-offset",
                                  "plain-bytes",          "stride-8-then-bytes"};

static void run(id<MTLDevice> device, id<MTLComputePipelineState> state,
                id<MTLCommandQueue> queue, id<MTLBuffer> source, Row row) {
    id<MTLBuffer> out = [device newBufferWithLength:THREADS * 4
                                            options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, THREADS * 4);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setBuffer:out offset:0 atIndex:0];
    switch (row) {
    case PLAIN_BUFFER:
        [encoder setBuffer:source offset:0 atIndex:1];
        break;
    case STRIDE_8:
        [encoder setBuffer:source offset:0 attributeStride:8 atIndex:1];
        break;
    case STRIDE_THEN_BUFFER:
        [encoder setBuffer:source offset:0 attributeStride:8 atIndex:1];
        [encoder setBuffer:source offset:0 atIndex:1];
        break;
    case STRIDE_THEN_OFFSET:
        [encoder setBuffer:source offset:0 attributeStride:8 atIndex:1];
        [encoder setBufferOffset:0 atIndex:1];
        break;
    case PLAIN_BYTES:
        [encoder setBytes:source.contents length:WORDS * 4 atIndex:1];
        break;
    case STRIDE_THEN_BYTES:
        [encoder setBuffer:source offset:0 attributeStride:8 atIndex:1];
        [encoder setBytes:source.contents length:WORDS * 4 atIndex:1];
        break;
    default:
        break;
    }
    [encoder setStageInRegion:MTLRegionMake1D(0, THREADS)];
    [encoder dispatchThreads:MTLSizeMake(THREADS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
    [encoder endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const uint32_t *w = out.contents;
    // The stride the words imply: every thread t read word t * k for one k, stride 4k bytes.
    long stride = -1;
    for (int k = 0; k <= 4 && stride < 0; k++) {
        int all = 1;
        for (int t = 0; t < THREADS; t++)
            if (w[t] != 0x10u + (uint32_t)(t * k)) all = 0;
        if (all) stride = 4 * k;
    }
    printf("%-21s status %ld%s:", NAMES[row], (long)cb.status, cb.error ? " (error)" : "");
    for (int t = 0; t < THREADS; t++) printf(" %#x", w[t]);
    if (stride >= 0)
        printf("  -> stride %ld\n", stride);
    else
        printf("  -> other\n");
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:SOURCE
                                                      options:[MTLCompileOptions new]
                                                        error:&error];
        if (!library) {
            printf("library: %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        MTLStageInputOutputDescriptor *stage = [MTLStageInputOutputDescriptor new];
        stage.attributes[0].format = MTLAttributeFormatUInt;
        stage.attributes[0].offset = 0;
        stage.attributes[0].bufferIndex = 1;
        stage.layouts[1].stride = MTLBufferLayoutStrideDynamic;
        stage.layouts[1].stepFunction = MTLStepFunctionThreadPositionInGridX;
        stage.layouts[1].stepRate = 1;
        MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = [library newFunctionWithName:@"fetch"];
        descriptor.stageInputDescriptor = stage;
        id<MTLComputePipelineState> state =
            [device newComputePipelineStateWithDescriptor:descriptor
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:&error];
        if (!state) {
            printf("state: %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        id<MTLBuffer> source = [device newBufferWithLength:WORDS * 4
                                                   options:MTLResourceStorageModeShared];
        uint32_t *words = source.contents;
        for (int w = 0; w < WORDS; w++) words[w] = 0x10u + (uint32_t)w;
        printf("%s, macOS %s\n", device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        for (int row = 0; row < ROWS; row++) run(device, state, queue, source, (Row)row);
    }
    return 0;
}
