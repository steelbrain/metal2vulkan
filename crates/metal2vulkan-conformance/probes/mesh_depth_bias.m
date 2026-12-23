// Whether Metal's depth bias (`setDepthBias:slopeScale:clamp:`) moves the lines and points a mesh
// function emits, beside its triangles and beside a vertex function's draws of each kind.
//
// Metal's headers do not say which primitives the bias moves; Vulkan has a device bias triangles
// and lets it bias lines and points as well. The runtime records the bias for triangles alone.
//
// Each case is one draw in a pass of its own: a Depth32Float target of 16 by 16 cleared to 0.5, no
// colour, and primitives at depth 0.5 with depth writes on.
//
//   <stage>-<kind>   <stage> is `vertex` or `mesh`; <kind> is `triangle` (one over the whole
//                    target), `line` (two across it) or `point` (four, 1 pixel each)
//
// Each case draws under three biases: none, a constant of -2^20 (1/16 toward the near plane at
// this depth), and the same with a slope scale of -1; and under two compares: `Always`, which
// shows the depth written, and `Less`, which writes only where the bias brought the depth nearer.
// `READ` lines give the pixels that `Less` drew, and the least and the greatest depth of the
// pixels `Always` drew, which are found by a draw at depth 0.25 with no bias.
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation \
//       -o mesh_depth_bias mesh_depth_bias.m
//   ./mesh_depth_bias; MTL_DEBUG_LAYER=1 ./mesh_depth_bias
//
// It prints `DEVICE <name> / RELEASE <os>`, then each case's `READ` lines, and `DONE`.
//
// WHAT IT MEASURED, on an M3 Max under macOS 27.0.1, twice plain and once under
// `MTL_DEBUG_LAYER=1`, all three alike:
// - The bias moves triangles, behind a vertex function and behind a mesh function: with no bias the
//   256 pixels hold 0.5 and `Less` draws none; with the constant bias, with and without the slope
//   scale, they hold 0.4375 and `Less` draws all 256.
// - It moves no line and no point, behind either stage: the lines' 24 pixels and the points' 4 hold
//   0.5 under every bias, and `Less` draws none.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

enum { SIDE = 16, PITCH = 256 };

static NSString *const kSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Dot { float4 position [[position]]; float size [[point_size]]; };\n"
    "struct End { float4 position [[position]]; };\n"
    "static Dot at(uint kind, uint i, float depth) {\n"
    "  const float2 t[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};\n"
    "  const float2 l[4] = {float2(-0.75, 0.3125), float2(0.75, 0.3125),\n"
    "                       float2(-0.75, -0.3125), float2(0.75, -0.5625)};\n"
    "  const float2 p[4] = {float2(-0.5625, 0.5625), float2(0.5625, 0.5625),\n"
    "                       float2(-0.5625, -0.5625), float2(0.5625, -0.5625)};\n"
    "  float2 xy = kind == 0 ? t[i % 3] : kind == 1 ? l[i % 4] : p[i % 4];\n"
    "  return {float4(xy, depth, 1), 1.0};\n"
    "}\n"
    "vertex Dot vertex_any(uint i [[vertex_id]], constant uint &kind [[buffer(0)]],\n"
    "                      constant float &depth [[buffer(1)]]) { return at(kind, i, depth); }\n"
    "vertex End vertex_unsized(uint i [[vertex_id]], constant uint &kind [[buffer(0)]],\n"
    "    constant float &depth [[buffer(1)]]) { return {at(kind, i, depth).position}; }\n"
    "template <typename Mesh>\n"
    "static void emit(Mesh out, uint i, uint kind, uint vertices, uint primitives,\n"
    "                 float depth) {\n"
    "  if (i < vertices) { out.set_vertex(i, {at(kind, i, depth).position});\n"
    "                      out.set_index(i, i); }\n"
    "  if (i == 0) out.set_primitive_count(primitives);\n"
    "}\n"
    "[[mesh]] void mesh_triangle(metal::mesh<End, void, 3, 1, topology::triangle> out,\n"
    "    uint i [[thread_index_in_threadgroup]], constant float &depth [[buffer(1)]]) {\n"
    "  emit(out, i, 0, 3, 1, depth); }\n"
    "[[mesh]] void mesh_line(metal::mesh<End, void, 4, 2, topology::line> out,\n"
    "    uint i [[thread_index_in_threadgroup]], constant float &depth [[buffer(1)]]) {\n"
    "  emit(out, i, 1, 4, 2, depth); }\n"
    "[[mesh]] void mesh_point(metal::mesh<Dot, void, 4, 4, topology::point> out,\n"
    "    uint i [[thread_index_in_threadgroup]], constant float &depth [[buffer(1)]]) {\n"
    "  if (i < 4) { out.set_vertex(i, at(2, i, depth)); out.set_index(i, i); }\n"
    "  if (i == 0) out.set_primitive_count(4); }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLDepthStencilState> gAlways, gLess;

static id<MTLDepthStencilState> tests(MTLCompareFunction compare) {
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = compare;
    d.depthWriteEnabled = YES;
    return [gDevice newDepthStencilStateWithDescriptor:d];
}

/// The depths one draw of `kind` through `state` at `depth` leaves in a target cleared to 0.5.
static BOOL drawn(id<MTLRenderPipelineState> state, BOOL mesh, uint32_t kind, float depth,
                  id<MTLDepthStencilState> compare, const float bias[2], float out[SIDE * SIDE]) {
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:SIDE
                                                          height:SIDE
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [gDevice newTextureWithDescriptor:td];
    id<MTLBuffer> bytes = [gDevice newBufferWithLength:PITCH * SIDE
                                               options:MTLResourceStorageModeShared];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.depthAttachment.texture = target;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    pass.depthAttachment.clearDepth = 0.5;
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:state];
    [e setDepthStencilState:compare];
    [e setDepthBias:bias[0] slopeScale:bias[1] clamp:0];
    if (mesh) {
        [e setMeshBytes:&depth length:sizeof depth atIndex:1];
        [e drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(4, 1, 1)];
    } else {
        const MTLPrimitiveType types[] = {MTLPrimitiveTypeTriangle, MTLPrimitiveTypeLine,
                                          MTLPrimitiveTypePoint};
        [e setVertexBytes:&kind length:sizeof kind atIndex:0];
        [e setVertexBytes:&depth length:sizeof depth atIndex:1];
        [e drawPrimitives:types[kind] vertexStart:0 vertexCount:kind == 0 ? 3 : 4];
    }
    [e endEncoding];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:target
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(SIDE, SIDE, 1)
                        toBuffer:bytes
               destinationOffset:0
          destinationBytesPerRow:PITCH
        destinationBytesPerImage:PITCH * SIDE];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("READ status %ld error %s\n", (long)cb.status,
               cb.error ? cb.error.localizedDescription.UTF8String : "none");
        return NO;
    }
    for (int y = 0; y < SIDE; y++)
        memcpy(out + y * SIDE, (const char *)bytes.contents + y * PITCH, SIDE * sizeof(float));
    return YES;
}

int main(void) {
    @autoreleasepool {
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        printf("DEVICE %s / RELEASE %s\n", gDevice.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        NSError *error = nil;
        id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:nil error:&error];
        if (!library) {
            printf("READ library %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        gAlways = tests(MTLCompareFunctionAlways);
        gLess = tests(MTLCompareFunctionLess);
        const char *kinds[] = {"triangle", "line", "point"};
        const MTLPrimitiveTopologyClass classes[] = {MTLPrimitiveTopologyClassTriangle,
                                                     MTLPrimitiveTopologyClassLine,
                                                     MTLPrimitiveTopologyClassPoint};
        const float biases[][2] = {{0, 0}, {-1048576, 0}, {-1048576, -1}};
        for (int mesh = 0; mesh < 2; mesh++) {
            for (uint32_t kind = 0; kind < 3; kind++) {
                id<MTLRenderPipelineState> state;
                if (mesh) {
                    MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                    d.meshFunction = [library
                        newFunctionWithName:[NSString stringWithFormat:@"mesh_%s", kinds[kind]]];
                    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                    state = [gDevice newRenderPipelineStateWithMeshDescriptor:d
                                                                      options:MTLPipelineOptionNone
                                                                   reflection:nil
                                                                        error:&error];
                } else {
                    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                    d.vertexFunction = [library
                        newFunctionWithName:kind == 2 ? @"vertex_any" : @"vertex_unsized"];
                    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                    d.inputPrimitiveTopology = classes[kind];
                    state = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
                }
                const char *stage = mesh ? "mesh" : "vertex";
                if (!state) {
                    printf("READ %s-%s state %s\n", stage, kinds[kind],
                           error.localizedDescription.UTF8String);
                    continue;
                }
                float where[SIDE * SIDE], always[SIDE * SIDE], less[SIDE * SIDE];
                if (!drawn(state, mesh, kind, 0.25, gAlways, biases[0], where)) return 2;
                for (int b = 0; b < 3; b++) {
                    if (!drawn(state, mesh, kind, 0.5, gAlways, biases[b], always)) return 2;
                    if (!drawn(state, mesh, kind, 0.5, gLess, biases[b], less)) return 2;
                    int covered = 0, passed = 0;
                    float low = 2, high = -1;
                    for (int i = 0; i < SIDE * SIDE; i++) {
                        passed += less[i] != 0.5f;
                        if (where[i] == 0.5f) continue;
                        covered++;
                        low = MIN(low, always[i]);
                        high = MAX(high, always[i]);
                    }
                    printf("READ %s-%s bias %g slope %g: covered %d, depth %.9g to %.9g, Less "
                           "drew %d\n",
                           stage, kinds[kind], biases[b][0], biases[b][1], covered, low, high,
                           passed);
                }
            }
        }
        printf("DONE\n");
    }
    return 0;
}
