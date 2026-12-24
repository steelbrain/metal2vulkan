// Whether IOSurfaceLock, called with no wait for the command buffer's completion, sees what the
// command buffer's kernel writes to a texture over the surface, however the kernel reaches the
// texture: bound at a slot, or through an argument buffer, from the encoder or from an indirect
// command buffer, resident by useResource: or by a residency set. Each way is asked twice: with
// the lock right behind the commit, and behind waitUntilScheduled.
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//     -o /tmp/p surface_lock_without_a_wait.m && /tmp/p
//
// 4 GiB of fills go ahead of the kernel in each command buffer, so the lock is called while the GPU
// still works. Each line says the command buffer's status as the lock returned, and how many of the
// surface's 4,096 texels held the kernel's value then, and once the command buffer completed.
//
// Measured on an Apple M3 Max, macOS 27.0.1, over three runs, one of them under the API validation
// layer. Behind the commit, the lock returned at once in all 54 rounds: status Committed, none of
// the 4,096 texels written. Behind waitUntilScheduled it waited for the write, and showed all 4,096,
// in every round where the write was declared, and in some where it was not. Rounds of 9 with all
// 4,096 texels, the others with none:
//   bound at a slot 9, argument buffer with useResource: Read | Write 9, with a residency set 5;
//   indirect commands with useResource: Read | Write 9, with Read alone 5, with a residency set 2.
// Once the command buffer completed, all 4,096 were there in every round. So the lock waits for
// scheduled work whose write is declared, and what it shows of the rest is timing: no conformance
// case holds it.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

static NSString *const source = @""
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Held { texture2d<float, access::write> t [[id(0)]]; };\n"
    "kernel void bound(texture2d<float, access::write> t [[texture(0)]],\n"
    "                  uint2 at [[thread_position_in_grid]]) { t.write(float4(1), at); }\n"
    "kernel void held(constant Held &h [[buffer(0)]],\n"
    "                 uint2 at [[thread_position_in_grid]]) { h.t.write(float4(1), at); }\n";

enum { SIDE = 64, FILLS = 64, ROUNDS = 3 };
enum Way { Bound, HeldDeclared, HeldResident, CommandsDeclared, CommandsReadAlone, CommandsResident, Ways };
static const char *const names[] = {"bound at a slot",
                                    "argument buffer, useResource: Read | Write",
                                    "argument buffer, residency set",
                                    "indirect commands, useResource: Read | Write",
                                    "indirect commands, useResource: Read",
                                    "indirect commands, residency set"};

static unsigned count(IOSurfaceRef surface) {
    const uint8_t *base = IOSurfaceGetBaseAddress(surface);
    size_t stride = IOSurfaceGetBytesPerRow(surface);
    unsigned written = 0;
    for (unsigned y = 0; y < SIDE; y++)
        for (unsigned x = 0; x < SIDE; x++) written += base[y * stride + 4 * x] == 0xff;
    return written;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) { printf("no library: %s\n", error.description.UTF8String); return 1; }
        id<MTLComputePipelineState> states[2];
        for (int at = 0; at < 2; at++) {
            MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
            d.computeFunction = [library newFunctionWithName:at == 0 ? @"bound" : @"held"];
            d.supportIndirectCommandBuffers = at == 1;
            states[at] = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
            if (states[at] == nil) { printf("no state: %s\n", error.description.UTF8String); return 1; }
        }
        id<MTLBuffer> ahead = [device newBufferWithLength:64 << 20 options:MTLResourceStorageModePrivate];
        for (int scheduled = 0; scheduled < 2; scheduled++) for (int way = 0; way < Ways; way++) for (int round = 0; round < ROUNDS; round++) @autoreleasepool {
            IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{
                (id)kIOSurfaceWidth : @(SIDE), (id)kIOSurfaceHeight : @(SIDE),
                (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA')});
            IOSurfaceLock(surface, 0, NULL);
            memset(IOSurfaceGetBaseAddress(surface), 0x11, IOSurfaceGetAllocSize(surface));
            IOSurfaceUnlock(surface, 0, NULL);
            MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:SIDE height:SIDE mipmapped:NO];
            t.usage = MTLTextureUsageShaderWrite;
            t.storageMode = MTLStorageModeShared;
            id<MTLTexture> texture = [device newTextureWithDescriptor:t iosurface:surface plane:0];
            id<MTLBuffer> held = [device newBufferWithLength:16 options:0];
            *(MTLResourceID *)held.contents = texture.gpuResourceID;
            id<MTLCommandQueue> queue = [device newCommandQueue];
            if (way == HeldResident || way == CommandsResident) {
                id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
                [set addAllocation:texture];
                [set addAllocation:held];
                [set commit];
                [queue addResidencySet:set];
            }
            id<MTLCommandBuffer> work = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [work blitCommandEncoder];
            for (int fill = 0; fill < FILLS; fill++) [blit fillBuffer:ahead range:NSMakeRange(0, ahead.length) value:(uint8_t)fill];
            [blit endEncoding];
            id<MTLIndirectCommandBuffer> commands = nil;
            if (way >= CommandsDeclared) {
                MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
                d.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
                d.inheritBuffers = NO;
                d.inheritPipelineState = NO;
                d.maxKernelBufferBindCount = 1;
                commands = [device newIndirectCommandBufferWithDescriptor:d maxCommandCount:1 options:MTLResourceStorageModeShared];
                id<MTLIndirectComputeCommand> command = [commands indirectComputeCommandAtIndex:0];
                [command setComputePipelineState:states[1]];
                [command setKernelBuffer:held offset:0 atIndex:0];
                [command concurrentDispatchThreads:MTLSizeMake(SIDE, SIDE, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            }
            id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
            if (way == HeldDeclared || way == CommandsDeclared) [encoder useResource:texture usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            if (way == CommandsReadAlone) [encoder useResource:texture usage:MTLResourceUsageRead];
            if (commands != nil) {
                [encoder useResource:held usage:MTLResourceUsageRead];
                [encoder executeCommandsInBuffer:commands withRange:NSMakeRange(0, 1)];
            } else {
                [encoder setComputePipelineState:states[way != Bound]];
                if (way == Bound) [encoder setTexture:texture atIndex:0];
                else [encoder setBuffer:held offset:0 atIndex:0];
                [encoder dispatchThreads:MTLSizeMake(SIDE, SIDE, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            }
            [encoder endEncoding];
            [work commit];
            if (scheduled) [work waitUntilScheduled];
            IOSurfaceLock(surface, kIOSurfaceLockReadOnly, NULL);
            MTLCommandBufferStatus status = work.status;
            unsigned locked = count(surface);
            IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, NULL);
            [work waitUntilCompleted];
            IOSurfaceLock(surface, kIOSurfaceLockReadOnly, NULL);
            unsigned done = count(surface);
            IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, NULL);
            printf("%s, lock behind %s: status %lu as the lock returned, %u of %u texels written; %u once completed; error %ld\n", names[way], scheduled ? "waitUntilScheduled" : "commit",
                   (unsigned long)status, locked, SIDE * SIDE, done, (long)work.error.code);
            CFRelease(surface);
        }
    }
    return 0;
}
