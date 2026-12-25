// What Metal makes of a kernel whose stage-input layout steps by each MTLStepFunction, those of a
// render pipeline among them: a pipeline, nil with an error, or the process's end.
//
// Each step function runs in a process of its own, since a refusal may be a failed assertion: the
// program starts itself anew with the step's number, as Metal compiles nothing in a forked child.
//
// Build and run:
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o stage_in_step_functions \
//     stage_in_step_functions.m && ./stage_in_step_functions
//   and once more under MTL_DEBUG_LAYER=1.
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1, job 126189), with the validation layer and without:
// the constant step function at a rate of 0, which every thread reads the first element by, and the
// four of a compute grid make a pipeline. The four of vertices, instances and patches end the
// process: "Serialized Descriptor Creation / invalid stepFunction value".
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/wait.h>
#include <unistd.h>

static void ask(MTLStepFunction step, NSUInteger rate) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
                        "struct In { uint v [[attribute(0)]]; };\n"
                        "kernel void k(In in [[stage_in]], device uint *out [[buffer(0)]],"
                        " uint i [[thread_position_in_grid]]) { out[i] = in.v; }";
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    if (!library) {
        printf("no library: %s\n", error.localizedDescription.UTF8String);
        return;
    }
    MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = [library newFunctionWithName:@"k"];
    MTLStageInputOutputDescriptor *input = [MTLStageInputOutputDescriptor new];
    input.attributes[0].format = MTLAttributeFormatUInt;
    input.attributes[0].bufferIndex = 1;
    input.layouts[1].stride = 4;
    input.layouts[1].stepFunction = step;
    input.layouts[1].stepRate = rate;
    descriptor.stageInputDescriptor = input;
    id<MTLComputePipelineState> state =
        [device newComputePipelineStateWithDescriptor:descriptor
                                              options:MTLPipelineOptionNone
                                           reflection:nil
                                                error:&error];
    printf("%s%s\n", state ? "made" : "nil: ", state ? "" : error.localizedDescription.UTF8String);
    if (!state) return;
    id<MTLBuffer> words = [device newBufferWithLength:64 options:0];
    for (uint32_t i = 0; i < 16; i++) ((uint32_t *)words.contents)[i] = 100 + i;
    id<MTLBuffer> out = [device newBufferWithLength:16 options:0];
    id<MTLCommandBuffer> buffer = [[device newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setBuffer:out offset:0 atIndex:0];
    [encoder setBuffer:words offset:0 atIndex:1];
    [encoder setStageInRegion:MTLRegionMake1D(0, 4)];
    [encoder dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [encoder endEncoding];
    [buffer commit];
    [buffer waitUntilCompleted];
    uint32_t *read = out.contents;
    printf("  status %lu, read %u %u %u %u\n", (unsigned long)buffer.status, read[0], read[1],
           read[2], read[3]);
}

int main(int argc, char **argv) {
    if (argc > 1) {
        @autoreleasepool {
            MTLStepFunction step = (MTLStepFunction)atoi(argv[1]);
            ask(step, step == MTLStepFunctionConstant ? 0 : 1);
        }
        return 0;
    }
    for (NSUInteger step = 0; step <= MTLStepFunctionThreadPositionInGridYIndexed; step++) {
        printf("step %lu: ", (unsigned long)step);
        fflush(stdout);
        pid_t child = fork();
        if (child == 0) {
            char number[4];
            snprintf(number, sizeof number, "%lu", (unsigned long)step);
            execl(argv[0], argv[0], number, NULL);
            _exit(1);
        }
        int status = 0;
        waitpid(child, &status, 0);
        if (WIFSIGNALED(status)) printf("the process ended by signal %d\n", WTERMSIG(status));
    }
    return 0;
}
