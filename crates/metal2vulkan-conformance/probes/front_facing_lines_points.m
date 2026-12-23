// What `[[front_facing]]` reads in a fragment of a line or a point, and whether a cull mode drops
// one.
//
// MSL gives the attribute without naming a primitive type, and Metal's header describes winding and
// culling for triangles; Vulkan has every line and point face front.
//
// Each draw is one primitive in a pass of its own over a 32 by 32 `R8Uint` target cleared to 9; the
// fragment function writes 1 where it reads true, 0 where false:
//
//   line, line-reversed   (4, 16.5) to (28, 16.5) and back
//   strip                 the same line as a strip of two segments that turns back on itself
//   point                 at (16.5, 16.5), size 8
//   triangle-cw, -ccw     over the target, each winding on screen: the control
//
//   FACE <primitive> front=<cw|ccw> cull=<none|front|back> <the byte at (16, 16)>
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation \
//       -o front_facing_lines_points front_facing_lines_points.m
//   ./front_facing_lines_points; MTL_DEBUG_LAYER=1 ./front_facing_lines_points
//
// It prints `DEVICE <name> / RELEASE <os>`, the `FACE` lines and `DONE`.
//
// WHAT IT MEASURED: an Apple M3 Max, macOS 27.0.1 (26A434), 2026-12-23, twice alike and once under
// the validation layer.
//
// A line, a strip and a point read true under either winding and are drawn under every cull mode. A
// triangle reads and is culled by its winding.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

enum { SIDE = 32, PITCH = 256 };

static NSString *const kSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Sized { float4 p [[position]]; float size [[point_size]]; };\n"
    "static float4 where(float2 at) { return float4(at.x / 16 - 1, 1 - at.y / 16, 0.5, 1); }\n"
    "vertex Sized place_point(uint i [[vertex_id]], constant float2 *at [[buffer(0)]]) {\n"
    "  return {where(at[i]), 8}; }\n"
    "vertex float4 place(uint i [[vertex_id]], constant float2 *at [[buffer(0)]]) {\n"
    "  return where(at[i]); }\n"
    "fragment uint face(bool front [[front_facing]]) { return front ? 1 : 0; }\n";

typedef struct {
    const char *name;
    MTLPrimitiveType type;
    MTLPrimitiveTopologyClass topology;
    int count;
    float at[3][2];
} Shape;

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        printf("DEVICE %s / RELEASE %s\n", device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) {
            printf("FACE library %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        const Shape shapes[] = {
            {"line", MTLPrimitiveTypeLine, MTLPrimitiveTopologyClassLine, 2,
             {{4, 16.5f}, {28, 16.5f}}},
            {"line-reversed", MTLPrimitiveTypeLine, MTLPrimitiveTopologyClassLine, 2,
             {{28, 16.5f}, {4, 16.5f}}},
            {"strip", MTLPrimitiveTypeLineStrip, MTLPrimitiveTopologyClassLine, 3,
             {{4, 16.5f}, {28, 16.5f}, {4, 16.5f}}},
            {"point", MTLPrimitiveTypePoint, MTLPrimitiveTopologyClassPoint, 1, {{16.5f, 16.5f}}},
            {"triangle-cw", MTLPrimitiveTypeTriangle, MTLPrimitiveTopologyClassTriangle, 3,
             {{0, 0}, {64, 0}, {0, 64}}},
            {"triangle-ccw", MTLPrimitiveTypeTriangle, MTLPrimitiveTopologyClassTriangle, 3,
             {{0, 0}, {0, 64}, {64, 0}}},
        };
        const char *culls[] = {"none", "front", "back"};
        MTLTextureDescriptor *t =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                                               width:SIDE
                                                              height:SIDE
                                                           mipmapped:NO];
        t.usage = MTLTextureUsageRenderTarget;
        t.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [device newTextureWithDescriptor:t];
        for (int s = 0; s < 6; s++) {
            const Shape shape = shapes[s];
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library
                newFunctionWithName:shape.type == MTLPrimitiveTypePoint ? @"place_point" : @"place"];
            d.fragmentFunction = [library newFunctionWithName:@"face"];
            d.colorAttachments[0].pixelFormat = MTLPixelFormatR8Uint;
            d.inputPrimitiveTopology = shape.topology;
            id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d
                                                                                      error:&error];
            if (!state) {
                printf("FACE %s state %s\n", shape.name, error.localizedDescription.UTF8String);
                continue;
            }
            for (int winding = 0; winding < 2; winding++) {
                for (int cull = 0; cull < 3; cull++) {
                    id<MTLBuffer> bytes = [device newBufferWithLength:PITCH
                                                              options:MTLResourceStorageModeShared];
                    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                    pass.colorAttachments[0].texture = target;
                    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    pass.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
                    [e setRenderPipelineState:state];
                    [e setFrontFacingWinding:winding ? MTLWindingCounterClockwise
                                                     : MTLWindingClockwise];
                    [e setCullMode:(MTLCullMode)cull];
                    [e setVertexBytes:shape.at length:sizeof shape.at atIndex:0];
                    [e drawPrimitives:shape.type vertexStart:0 vertexCount:shape.count];
                    [e endEncoding];
                    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
                    [b copyFromTexture:target
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(16, 16, 0)
                                      sourceSize:MTLSizeMake(1, 1, 1)
                                        toBuffer:bytes
                               destinationOffset:0
                          destinationBytesPerRow:PITCH
                        destinationBytesPerImage:PITCH];
                    [b endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        printf("FACE %s status %ld error %s\n", shape.name, (long)cb.status,
                               cb.error ? cb.error.localizedDescription.UTF8String : "none");
                        continue;
                    }
                    printf("FACE %s front=%s cull=%s %d\n", shape.name, winding ? "ccw" : "cw",
                           culls[cull], *(const uint8_t *)bytes.contents);
                }
            }
        }
        printf("DONE\n");
    }
    return 0;
}
