// Which level a sample reads where its level, its bias or its sampler's bias or clamps are NaN or
// infinite.
//
// Metal's headers and MSL define none of these. The texture is 16 by 16 `R32Float` with all five
// levels, every texel of level l holding l, so a sample names the level it read; each row reads
// through a sampler whose mip filter is nearest and one whose mip filter is linear.
//
//   level      a kernel's `level(x)`, x NaN, either infinity, -1, 1.5 and 9
//   bias       a fragment's `bias(x)` over a level-0 footprint, x as above
//   lod-bias   the sampler's own `lodBias`, the same values, over the same footprint
//   clamps     `level(3)` under the binding's clamps, a NaN in either or both
//   own-clamps `level(3)` under the sampler's own `lodMinClamp` and `lodMaxClamp`, the same pairs
//
//   LEVEL <row> <the values> <nearest|linear> <the float read>
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation -o nan_levels nan_levels.m
//   ./nan_levels; MTL_DEBUG_LAYER=1 ./nan_levels
//
// It prints `DEVICE <name> / RELEASE <os>`, the `LEVEL` lines and `DONE`.
//
// WHAT IT MEASURED: an Apple M3 Max, macOS 27.0.1 (26A434), 2026-12-23, twice alike and once under
// the validation layer.
//
// Nearest and linear alike but for 1.5:
//
//   level, bias   NaN, -infinity and -1 read level 0; infinity and 9 read level 4; 1.5 reads level 1
//                 through the nearest filter and 1.5 through the linear one
//   lod-bias      level 0 for every value: this GPU does not add the sampler's own `lodBias`
//   clamps        (NaN, 2) and (NaN, NaN) read level 3, as no clamp does; (1, NaN) reads level 0
//   own-clamps    as clamps

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

enum { SIDE = 16, LEVELS = 5, PITCH = 256 };

static NSString *const kSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void at_level(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],\n"
    "                     constant float &x [[buffer(0)]], device float *out [[buffer(1)]]) {\n"
    "  *out = t.sample(s, float2(0.5), level(x)).x; }\n"
    "struct Quad { float4 p [[position]]; float2 uv; };\n"
    "vertex Quad quad_vertex(uint i [[vertex_id]]) {\n"
    "  float2 at = float2(i == 1 ? 2 : 0, i == 2 ? 2 : 0);\n"
    "  return {float4(at.x * 2 - 1, 1 - at.y * 2, 0.5, 1), at}; }\n"
    "fragment float at_bias(Quad in [[stage_in]], texture2d<float> t [[texture(0)]],\n"
    "                       sampler s [[sampler(0)]], constant float &x [[buffer(0)]]) {\n"
    "  return t.sample(s, in.uv, bias(x)).x; }\n"
    "fragment float at_implicit(Quad in [[stage_in]], texture2d<float> t [[texture(0)]],\n"
    "                           sampler s [[sampler(0)]]) { return t.sample(s, in.uv).x; }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLTexture> gLevels;
static id<MTLComputePipelineState> gLevel;
static id<MTLRenderPipelineState> gBias, gImplicit;

static MTLSamplerDescriptor *described(BOOL linear) {
    MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
    d.mipFilter = linear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
    return d;
}

static float finished(id<MTLCommandBuffer> cb, id<MTLBuffer> out) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("LEVEL status %ld error %s\n", (long)cb.status,
               cb.error ? cb.error.localizedDescription.UTF8String : "none");
        return -99;
    }
    return *(const float *)out.contents;
}

/// `level(x)` through `s`, bound with `clamps` where it is given.
static float atLevel(id<MTLSamplerState> s, float x, const float *clamps) {
    id<MTLBuffer> out = [gDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:gLevel];
    [e setTexture:gLevels atIndex:0];
    if (clamps)
        [e setSamplerState:s lodMinClamp:clamps[0] lodMaxClamp:clamps[1] atIndex:0];
    else
        [e setSamplerState:s atIndex:0];
    [e setBytes:&x length:sizeof x atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    return finished(cb, out);
}

/// The middle pixel of a 16 by 16 quad that samples level 0's footprint, with `bias(*x)` where it
/// is given.
static float drawn(id<MTLSamplerState> s, const float *x) {
    MTLTextureDescriptor *t =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:SIDE
                                                          height:SIDE
                                                       mipmapped:NO];
    t.usage = MTLTextureUsageRenderTarget;
    t.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [gDevice newTextureWithDescriptor:t];
    id<MTLBuffer> out = [gDevice newBufferWithLength:PITCH options:MTLResourceStorageModeShared];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(-7, 0, 0, 0);
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:x ? gBias : gImplicit];
    [e setFragmentTexture:gLevels atIndex:0];
    [e setFragmentSamplerState:s atIndex:0];
    if (x) [e setFragmentBytes:x length:sizeof *x atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:target
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(SIDE / 2, SIDE / 2, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:out
               destinationOffset:0
          destinationBytesPerRow:PITCH
        destinationBytesPerImage:PITCH];
    [b endEncoding];
    return finished(cb, out);
}

static id<MTLRenderPipelineState> drawing(id<MTLLibrary> library, NSString *name) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"quad_vertex"];
    d.fragmentFunction = [library newFunctionWithName:name];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
    NSError *error = nil;
    id<MTLRenderPipelineState> state = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
    if (!state) printf("LEVEL state %s\n", error.localizedDescription.UTF8String);
    return state;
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
            printf("LEVEL library %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        gLevel = [gDevice
            newComputePipelineStateWithFunction:[library newFunctionWithName:@"at_level"]
                                          error:&error];
        gBias = drawing(library, @"at_bias");
        gImplicit = drawing(library, @"at_implicit");
        if (!gLevel || !gBias || !gImplicit) return 2;
        MTLTextureDescriptor *t =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                               width:SIDE
                                                              height:SIDE
                                                           mipmapped:YES];
        t.storageMode = MTLStorageModeShared;
        gLevels = [gDevice newTextureWithDescriptor:t];
        for (int l = 0; l < LEVELS; l++) {
            float texels[SIDE * SIDE];
            for (int i = 0; i < SIDE * SIDE; i++) texels[i] = l;
            const int side = SIDE >> l;
            [gLevels replaceRegion:MTLRegionMake2D(0, 0, side, side)
                       mipmapLevel:l
                         withBytes:texels
                       bytesPerRow:side * sizeof(float)];
        }
        const float values[] = {NAN, INFINITY, -INFINITY, -1, 1.5f, 9};
        const float clamps[][2] = {{0, FLT_MAX}, {NAN, 2}, {1, NAN}, {NAN, NAN}, {0, 2}, {4, 4}};
        for (int linear = 0; linear < 2; linear++) {
            const char *mip = linear ? "linear" : "nearest";
            id<MTLSamplerState> plain =
                [gDevice newSamplerStateWithDescriptor:described(linear)];
            for (int i = 0; i < 6; i++) {
                const float x = values[i];
                printf("LEVEL level %g %s %g\n", x, mip, atLevel(plain, x, NULL));
                printf("LEVEL bias %g %s %g\n", x, mip, drawn(plain, &x));
                MTLSamplerDescriptor *d = described(linear);
                if (@available(macOS 26.0, *)) {
                    d.lodBias = x;
                    id<MTLSamplerState> biased = [gDevice newSamplerStateWithDescriptor:d];
                    printf("LEVEL lod-bias %g %s %g\n", x, mip, biased ? drawn(biased, NULL) : -98);
                }
            }
            for (int i = 0; i < 6; i++) {
                const float *c = clamps[i];
                printf("LEVEL clamps %g,%g %s %g\n", c[0], c[1], mip, atLevel(plain, 3, c));
                MTLSamplerDescriptor *d = described(linear);
                d.lodMinClamp = c[0];
                d.lodMaxClamp = c[1];
                id<MTLSamplerState> own = [gDevice newSamplerStateWithDescriptor:d];
                printf("LEVEL own-clamps %g,%g %s %g\n", c[0], c[1], mip,
                       own ? atLevel(own, 3, NULL) : -98);
            }
        }
        printf("DONE\n");
    }
    return 0;
}
