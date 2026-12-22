// How Metal orders the four times of a command buffer, kernelStartTime, kernelEndTime, GPUStartTime
// and GPUEndTime, among themselves and between the command buffers of one queue, which neither
// MTLCommandBuffer.h nor Apple's pages for the four state.
//
// Each case commits a burst of command buffers back to back on one queue, waits for all, then reads
// the four times of each. Bursts are repeated; the totals are over every command buffer, or every two
// neighbours in commit order, of the case.
//
//   empty            nothing encoded.
//   fill             one 256-byte fill of one tracked buffer, the same in every command buffer.
//   short-alone      one dispatch of a short kernel, each command buffer writing a buffer of its own.
//   short-shared     the same, every command buffer writing one tracked buffer.
//   mixed-alone      short and long (about 1 ms) kernels in turn, a buffer each.
//   mixed-shared     the same, one tracked buffer.
//   render-shared    a render pass drawing over one tracked 1024x1024 texture (load, blend), short and
//                    long fragment functions in turn.
//   render-dispatch  render-shared's pass and a dispatch that reads its texture, in turn.
//   event-wait       a short dispatch, a wait for a shared event the host sets 5 ms after the commit,
//                    a short dispatch; one command buffer a burst.
//   present          a clear of a CAMetalLayer drawable, presented (presentDrawable:), one command
//                    buffer a burst; the layer is in no window and no layer tree, so nothing shows.
//   present-shared   a clear of the drawable, presented, then a fill, a burst of two.
//
// Build and run (no cargo target needed, opens no window):
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -framework QuartzCore \
//       -o command_buffer_time_order command_buffer_time_order.m
//   ./command_buffer_time_order
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1, job 106077; every command buffer completed, every
// drawable came):
//   Each command buffer, 7,840 of them: kernelStart <= kernelEnd <= GPUEnd and kernelStart <=
//     GPUStart <= GPUEnd, never broken. kernelEnd <= GPUStart, never broken but by event-wait: each
//     of its 40 was scheduled after its first dispatch began, by up to 7.5 ms. The 80 that present
//     keep the order of the rest.
//   Neighbours that write one buffer (fill, short-shared, mixed-shared: 2,760 pairs), and empty
//     ones (920): the next one's GPUStart is never before this one's GPUEnd.
//   Neighbours that share nothing overlap: 675 of 920 (short-alone), 580 of 920 (mixed-alone, by
//     up to 3.4 ms), and start and end out of commit order (388 and 390 of mixed-alone).
//   render-shared: every pair overlaps (the next one's vertex work runs beside this one's fragment
//     work), but none starts or ends out of order. render-dispatch: 440 of 920 overlap and start out
//     of order, and none ends so.
//   The kernel times of a queue follow one another in every case: kernelEnd <= the next one's
//     kernelStart.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <unistd.h>

// One relation "a is no later than b": how often it was broken, and by how much at most.
typedef struct {
    const char *what;
    long broken, of;
    double most;
} Order;

static void hold(Order *order, double a, double b) {
    order->of++;
    if (a > b) {
        order->broken++;
        order->most = MAX(order->most, a - b);
    }
}

static void say(const Order *orders, int count) {
    for (int i = 0; i < count; i++) {
        printf("  %-34s broken %ld of %ld, by at most %.1f us\n", orders[i].what, orders[i].broken,
               orders[i].of, orders[i].most * 1e6);
    }
}

static NSString *const SOURCE =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void spin(device uint *out [[buffer(0)]], constant uint &turns [[buffer(1)]],\n"
     "                 uint id [[thread_position_in_grid]]) {\n"
     "    uint x = out[id] + id;\n"
     "    for (uint i = 0; i < turns; i++) { x = x * 1664525u + 1013904223u; }\n"
     "    out[id] = x;\n"
     "}\n"
     "kernel void take(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],\n"
     "                 uint id [[thread_position_in_grid]]) {\n"
     "    out[id] += from.read(uint2(id, id));\n"
     "}\n"
     "vertex float4 cover(uint id [[vertex_id]]) {\n"
     "    return float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.0, 1.0);\n"
     "}\n"
     "fragment float4 shade(constant uint &turns [[buffer(0)]], float4 at [[position]]) {\n"
     "    uint x = uint(at.x) + uint(at.y);\n"
     "    for (uint i = 0; i < turns; i++) { x = x * 1664525u + 1013904223u; }\n"
     "    return float4(float(x & 1u), 0.5, 0.5, 0.5);\n"
     "}\n";

enum { BURST = 24, ROUNDS = 40 };

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:SOURCE options:nil error:&error];
        id<MTLComputePipelineState> spin =
            [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"spin"] error:&error];
        id<MTLComputePipelineState> take =
            [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"take"] error:&error];
        MTLRenderPipelineDescriptor *described = [MTLRenderPipelineDescriptor new];
        described.vertexFunction = [library newFunctionWithName:@"cover"];
        described.fragmentFunction = [library newFunctionWithName:@"shade"];
        described.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        described.colorAttachments[0].blendingEnabled = YES;
        described.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        id<MTLRenderPipelineState> shade =
            [device newRenderPipelineStateWithDescriptor:described error:&error];
        if (!spin || !take || !shade) {
            printf("pipelines: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        NSMutableArray<id<MTLBuffer>> *own = [NSMutableArray new];
        for (int i = 0; i < BURST; i++) {
            [own addObject:[device newBufferWithLength:65536 options:MTLResourceStorageModeShared]];
        }
        id<MTLBuffer> shared = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        MTLTextureDescriptor *flat =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:1024
                                                              height:1024
                                                           mipmapped:NO];
        flat.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        flat.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [device newTextureWithDescriptor:flat];
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.drawableSize = CGSizeMake(256, 256);
        id<MTLSharedEvent> event = [device newSharedEvent];
        __block uint64_t value = 0;
        printf("device %s, %s\n", device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);

        void (^dispatch)(id<MTLCommandBuffer>, id<MTLBuffer>, uint32_t) =
            ^(id<MTLCommandBuffer> cb, id<MTLBuffer> out, uint32_t turns) {
              id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
              [e setComputePipelineState:spin];
              [e setBuffer:out offset:0 atIndex:0];
              [e setBytes:&turns length:4 atIndex:1];
              [e dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
              [e endEncoding];
            };
        void (^draw)(id<MTLCommandBuffer>, uint32_t) = ^(id<MTLCommandBuffer> cb, uint32_t turns) {
          MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
          pass.colorAttachments[0].texture = target;
          pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
          pass.colorAttachments[0].storeAction = MTLStoreActionStore;
          id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
          [e setRenderPipelineState:shade];
          [e setFragmentBytes:&turns length:4 atIndex:0];
          [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
          [e endEncoding];
        };
        void (^fill)(id<MTLCommandBuffer>) = ^(id<MTLCommandBuffer> cb) {
          id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
          [e fillBuffer:shared range:NSMakeRange(0, 256) value:7];
          [e endEncoding];
        };
        BOOL (^present)(id<MTLCommandBuffer>) = ^(id<MTLCommandBuffer> cb) {
          id<CAMetalDrawable> drawable = [layer nextDrawable];
          if (!drawable) {
              return NO;
          }
          MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
          pass.colorAttachments[0].texture = drawable.texture;
          pass.colorAttachments[0].loadAction = MTLLoadActionClear;
          pass.colorAttachments[0].storeAction = MTLStoreActionStore;
          [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
          [cb presentDrawable:drawable];
          return YES;
        };

        const char *cases[] = {"empty",         "fill",         "short-alone",     "short-shared",
                               "mixed-alone",   "mixed-shared", "render-shared",   "render-dispatch",
                               "event-wait",    "present",      "present-shared"};
        for (int which = 0; which < 11; which++) {
            Order each[] = {
                {"kernelStart <= kernelEnd"}, {"kernelStart <= GPUStart"}, {"kernelEnd <= GPUStart"},
                {"kernelEnd <= GPUEnd"},      {"GPUStart <= GPUEnd"},
            };
            Order next[] = {
                {"this GPUEnd <= next GPUStart"},       {"this GPUStart <= next GPUStart"},
                {"this GPUEnd <= next GPUEnd"},         {"this kernelEnd <= next kernelStart"},
                {"this kernelStart <= next kernelStart"},
            };
            int burst = which < 8 ? BURST : (which == 10 ? 2 : 1);
            long failed = 0, bare = 0;
            for (int round = 0; round < ROUNDS; round++) {
                @autoreleasepool {
                    NSMutableArray<id<MTLCommandBuffer>> *all = [NSMutableArray new];
                    for (int i = 0; i < burst; i++) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        uint32_t turns = i % 2 ? 100000 : 100;
                        switch (which) {
                            case 0: break;
                            case 1: fill(cb); break;
                            case 2: dispatch(cb, own[i], 100); break;
                            case 3: dispatch(cb, shared, 100); break;
                            case 4: dispatch(cb, own[i], turns); break;
                            case 5: dispatch(cb, shared, turns); break;
                            case 6: draw(cb, i % 2 ? 2000 : 10); break;
                            case 7:
                                if (i % 2 == 0) {
                                    draw(cb, 200);
                                } else {
                                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                                    [e setComputePipelineState:take];
                                    [e setTexture:target atIndex:0];
                                    [e setBuffer:shared offset:0 atIndex:0];
                                    [e dispatchThreads:MTLSizeMake(1024, 1, 1)
                                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                    [e endEncoding];
                                }
                                break;
                            case 8:
                                dispatch(cb, shared, 100);
                                value++;
                                [cb encodeWaitForEvent:event value:value];
                                dispatch(cb, shared, 100);
                                break;
                            case 9: bare += present(cb) ? 0 : 1; break;
                            case 10:
                                if (i == 0) {
                                    bare += present(cb) ? 0 : 1;
                                } else {
                                    fill(cb);
                                }
                                break;
                        }
                        [all addObject:cb];
                    }
                    for (id<MTLCommandBuffer> cb in all) {
                        [cb commit];
                    }
                    if (which == 8) {
                        usleep(5000);
                        event.signaledValue = value;
                    }
                    for (id<MTLCommandBuffer> cb in all) {
                        [cb waitUntilCompleted];
                        failed += cb.status != MTLCommandBufferStatusCompleted;
                    }
                    for (int i = 0; i < burst; i++) {
                        id<MTLCommandBuffer> cb = all[i];
                        hold(&each[0], cb.kernelStartTime, cb.kernelEndTime);
                        hold(&each[1], cb.kernelStartTime, cb.GPUStartTime);
                        hold(&each[2], cb.kernelEndTime, cb.GPUStartTime);
                        hold(&each[3], cb.kernelEndTime, cb.GPUEndTime);
                        hold(&each[4], cb.GPUStartTime, cb.GPUEndTime);
                        if (i + 1 < burst) {
                            id<MTLCommandBuffer> after = all[i + 1];
                            hold(&next[0], cb.GPUEndTime, after.GPUStartTime);
                            hold(&next[1], cb.GPUStartTime, after.GPUStartTime);
                            hold(&next[2], cb.GPUEndTime, after.GPUEndTime);
                            hold(&next[3], cb.kernelEndTime, after.kernelStartTime);
                            hold(&next[4], cb.kernelStartTime, after.kernelStartTime);
                        }
                    }
                }
            }
            printf("CASE %s: %d bursts of %d, %ld not completed, %ld without a drawable\n", cases[which],
                   ROUNDS, burst, failed, bare);
            say(each, 5);
            if (burst > 1) {
                say(next, 5);
            }
        }
        return 0;
    }
}
