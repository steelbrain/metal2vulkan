// What Metal answers at two places the fragment function's own blend into a 32-bit float target
// (`ChannelWrite::FloatBlend`) may answer otherwise:
//
// - `runs`: how often a fragment function runs on a 4-sample `R32Float` target. It counts its runs
//   with an atomic, reads neither `[[sample_mask]]` nor `[[sample_id]]`, and covers every pixel of
//   a 16 x 16 target with one triangle, so 256 is once a pixel and 1024 once a sample. Three
//   passes: no blend, One + One, and the control, a function that reads `[[sample_id]]`.
// - `blend`: the words Metal's fixed-function blend stores in an `RGBA32Float` target for every
//   pair of twelve sources and twelve destinations (zeros, ones, denormals, infinities, NaNs):
//   the minimum, the maximum, One + One, Zero + One, One + Zero, and the saturated source alpha
//   (source color 1, factor `SourceAlphaSaturated`, destination factor `Zero`: `min(As, 1 - Ad)`).
//   Each `ROW` is one source, its twelve words the twelve destinations in the `VALUES` order.
//
//   clang -fobjc-arc -fmodules -framework Metal -framework Foundation \
//       -o float_blend_runs_and_nans float_blend_runs_and_nans.m
//   ./float_blend_runs_and_nans
//
// WHAT IT MEASURED, Apple M3 Max, macOS 27.0.1 (26A434), one run:
//
// - `runs`: 1024 in all three passes: once a sample, every one covered, without a blend and with
//   one, for a function whose only input is the counter.
// - `blend`, 144 pairs each. The minimum and the maximum answer the number beside a NaN, and the
//   destination, bits and all, of two NaNs, of `+0` and `-0`, and of a denormal beside a zero or
//   a denormal. The sums and the saturated source alpha answer IEEE 754's result of the products
//   and the sum (an infinity times the factor zero is a NaN), every NaN as `0x7fc00000`, and read
//   and write a denormal as the zero of its sign; the saturated factor is the number of `As` and
//   `1 - Ad` where one is a NaN.
//
// Nothing here can fault a GPU: one triangle a pass, no loop, every fetch inside its buffer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

enum { kSide = 16, kValues = 12 };

static const uint32_t kWords[kValues] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x00000001, 0x80400000,
    0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7fc00123, 0x7f800001,
};

static NSString *const kShaders = @R"MSL(
#include <metal_stdlib>
using namespace metal;
vertex float4 cover(uint id [[vertex_id]]) {
    float2 a = float2(float(id & 1u), float(id >> 1));
    return float4(4.0 * a - 1.0, 0.0, 1.0);
}
fragment float4 counted(device atomic_uint &runs [[buffer(0)]]) {
    atomic_fetch_add_explicit(&runs, 1u, memory_order_relaxed);
    return float4(0.25);
}
fragment float4 counted_by_sample(device atomic_uint &runs [[buffer(0)]],
                                  uint s [[sample_id]]) {
    atomic_fetch_add_explicit(&runs, 1u, memory_order_relaxed);
    return float4(float(s));
}
fragment float4 of_row(float4 p [[position]], const device uint *words [[buffer(0)]]) {
    return float4(as_type<float>(words[uint(p.y)]));
}
fragment float4 one_with_alpha(float4 p [[position]], const device uint *words [[buffer(0)]]) {
    return float4(1.0, 1.0, 1.0, as_type<float>(words[uint(p.y)]));
}
)MSL";

typedef struct {
    const char *name;
    MTLBlendFactor source, destination;
    MTLBlendOperation operation;
    BOOL saturated;
} Blend;

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;

static id<MTLRenderPipelineState> pipeline(NSString *fragment, MTLPixelFormat format,
                                           NSUInteger samples, const Blend *b) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [gLibrary newFunctionWithName:@"cover"];
    d.fragmentFunction = [gLibrary newFunctionWithName:fragment];
    d.rasterSampleCount = samples;
    MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
    c.pixelFormat = format;
    if (b) {
        c.blendingEnabled = YES;
        c.sourceRGBBlendFactor = b->source;
        c.destinationRGBBlendFactor = b->destination;
        c.rgbBlendOperation = b->operation;
        // The saturated factor is one for alpha, and the color alone is read there.
        c.sourceAlphaBlendFactor = b->saturated ? MTLBlendFactorOne : b->source;
        c.destinationAlphaBlendFactor = b->destination;
        c.alphaBlendOperation = b->operation;
    }
    NSError *error = nil;
    id<MTLRenderPipelineState> s = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
    if (!s) {
        printf("PIPELINE nil %s\n", error.localizedDescription.UTF8String);
    }
    return s;
}

static BOOL draw(id<MTLRenderPipelineState> state, id<MTLTexture> target, MTLLoadAction load,
                 id<MTLBuffer> buffer) {
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor new];
    p.colorAttachments[0].texture = target;
    p.colorAttachments[0].loadAction = load;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:state];
    [e setFragmentBuffer:buffer offset:0 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("COMMAND BUFFER %s\n", cb.error.localizedDescription.UTF8String);
        return NO;
    }
    return YES;
}

static int runs(void) {
    const Blend added = {"one-one", MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationAdd, NO};
    const struct {
        const char *name;
        NSString *fragment;
        const Blend *blend;
    } shapes[] = {
        {"unblended", @"counted", NULL},
        {"blended one-one", @"counted", &added},
        {"control, reads sample_id", @"counted_by_sample", NULL},
    };
    if (![gDevice supportsTextureSampleCount:4] || !gDevice.supports32BitMSAA) {
        printf("SKIPPED runs: no 4-sample R32Float target\n");
        return 0;
    }
    MTLTextureDescriptor *t = [MTLTextureDescriptor new];
    t.textureType = MTLTextureType2DMultisample;
    t.pixelFormat = MTLPixelFormatR32Float;
    t.width = t.height = kSide;
    t.sampleCount = 4;
    t.usage = MTLTextureUsageRenderTarget;
    t.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [gDevice newTextureWithDescriptor:t];
    int bad = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        id<MTLBuffer> count = [gDevice newBufferWithLength:4 options:MTLResourceStorageModeShared];
        memset(count.contents, 0, 4);
        id<MTLRenderPipelineState> s =
            pipeline(shapes[i].fragment, MTLPixelFormatR32Float, 4, shapes[i].blend);
        if (!s || !draw(s, target, MTLLoadActionClear, count)) {
            bad = 1;
            continue;
        }
        printf("RUNS %s: %u over %d pixels at 4 samples\n", shapes[i].name,
               *(uint32_t *)count.contents, kSide * kSide);
    }
    return bad;
}

static int blend(void) {
    const Blend blends[] = {
        {"min", MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationMin, NO},
        {"max", MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationMax, NO},
        {"one-one", MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendOperationAdd, NO},
        {"zero-one", MTLBlendFactorZero, MTLBlendFactorOne, MTLBlendOperationAdd, NO},
        {"one-zero", MTLBlendFactorOne, MTLBlendFactorZero, MTLBlendOperationAdd, NO},
        {"saturated", MTLBlendFactorSourceAlphaSaturated, MTLBlendFactorZero, MTLBlendOperationAdd,
         YES},
    };
    id<MTLBuffer> words = [gDevice newBufferWithBytes:kWords
                                               length:sizeof(kWords)
                                              options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *t = [MTLTextureDescriptor new];
    t.pixelFormat = MTLPixelFormatRGBA32Float;
    t.width = t.height = kValues;
    t.usage = MTLTextureUsageRenderTarget;
    t.storageMode = MTLStorageModeShared;
    printf("VALUES");
    for (int i = 0; i < kValues; i++) {
        printf(" %08x", kWords[i]);
    }
    printf("\n");
    int bad = 0;
    const MTLRegion all = MTLRegionMake2D(0, 0, kValues, kValues);
    for (size_t i = 0; i < sizeof(blends) / sizeof(blends[0]); i++) {
        const Blend *b = &blends[i];
        id<MTLTexture> target = [gDevice newTextureWithDescriptor:t];
        static uint32_t texels[kValues][kValues][4];
        for (int y = 0; y < kValues; y++) {
            for (int x = 0; x < kValues; x++) {
                for (int c = 0; c < 4; c++) {
                    // The saturated blend's destination color is zero, its alpha the value.
                    texels[y][x][c] = b->saturated && c < 3 ? 0 : kWords[x];
                }
            }
        }
        [target replaceRegion:all mipmapLevel:0 withBytes:texels bytesPerRow:sizeof(texels[0])];
        id<MTLRenderPipelineState> s = pipeline(b->saturated ? @"one_with_alpha" : @"of_row",
                                                MTLPixelFormatRGBA32Float, 1, b);
        if (!s || !draw(s, target, MTLLoadActionLoad, words)) {
            bad = 1;
            continue;
        }
        [target getBytes:texels bytesPerRow:sizeof(texels[0]) fromRegion:all mipmapLevel:0];
        for (int y = 0; y < kValues; y++) {
            printf("ROW %s %08x:", b->name, kWords[y]);
            for (int x = 0; x < kValues; x++) {
                printf(" %08x", texels[y][x][0]);
            }
            printf("\n");
        }
    }
    return bad;
}

int main(void) {
    @autoreleasepool {
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        printf("DEVICE %s\nRELEASE macOS %s\n", gDevice.name.UTF8String,
               [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String);
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        gLibrary = [gDevice newLibraryWithSource:kShaders options:o error:&error];
        if (!gLibrary) {
            printf("LIBRARY nil %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        int bad = runs() | blend();
        printf("DONE %d\n", bad);
        return bad;
    }
}
