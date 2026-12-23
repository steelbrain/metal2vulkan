// Which code Metal stores for a pass's `Clear` of a colour or depth channel: at a tie between two
// codes and one step of a `double` either side of it, through its sRGB encoding, and where a half or
// a small float has to round.
//
// Apple's header gives the clear value as a `double` and says nothing of its conversion.
//
// Every pass clears all four channels of a 16 by 16 target to one value, and stores. The routes:
//
//   store      a pass of no draw;
//   scissored  a pass that draws the target's left half black, so its tiles are shaded: the texel
//              read is of the right half;
//   resolve    a 4-sample target cleared, no draw, `StoreAndMultisampleResolve`: the texel read is
//              the resolve texture's.
//
//   CODE <format> <route> <value> <the bits of the double> <texel (15, 15), its bytes in order>
//
// The values: of a normalized format with codes to n, (k + 0.5) / n for the k at either end and in
// the middle, and the double above and below each; `RGBA8Snorm`'s of both signs; of
// `RGBA8Unorm_sRGB`, linear values midway between codes 99 to 116 and four greys; of
// `Depth16Unorm`, as a normalized format's, by the first route alone; of a float format, values
// midway between two halves, past the largest, and a tenth and a third.
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation -o clear_codes clear_codes.m
//   ./clear_codes; MTL_DEBUG_LAYER=1 ./clear_codes
//
// It prints `DEVICE <name> / RELEASE <os>`, the `CODE` lines and `DONE`.
//
// WHAT IT MEASURED: an Apple M3 Max, macOS 27.0.1 (26A434), 2026-12-23, twice alike and once under
// the validation layer.
//
// The clear value becomes a `float` first. Then:
//
// - `RGBA8Unorm` and `BGRA8Unorm` store the code nearest the float, by every route.
// - `RGB10A2Unorm`, `RGBA16Unorm` and `RGBA8Snorm` by a store or a resolve of no draw: the float times
//   the highest code, as a float, a half going up (away from zero); so 0.5 / 1023 stores 1 and 0.5 /
//   65535 stores 1. Where a draw shaded the tile they store the code nearest the float, so the same
//   two store 0.
// - `Depth16Unorm`: a half of the float product goes down: 0.5 / 65535 stores 0, 32767.5 / 65535
//   stores 32767. The conformance case `depth16-clear-codes` clears to other fractions of a code:
//   each is dropped.
// - `RGBA16Float`: the nearest half, a tie to even; 65520 stores an infinity.
// - `RG11B10Float`: the nearest, a tie to even; 65520 stores 65024, the largest finite one, and a value
//   below 0 stores 0. `RGB9E5Float`: a half goes up, and a value below 0 stores 0.
// - `RGBA8Unorm_sRGB`: 0.5 stores 0xbc, 0.0031308 stores 0x0a, 0.21404 stores 0x7f.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { SIDE = 16, PITCH = 256 };

static NSString *const kSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "vertex float4 cover(uint i [[vertex_id]]) {\n"
    "  return float4(float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1), 0, 1); }\n"
    "fragment float4 black() { return 0; }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;

typedef struct {
    const char *name;
    MTLPixelFormat format;
    int bytes;
    double codes; // the largest code of a normalized format, 0 for the others
} Format;

static id<MTLTexture> target(MTLPixelFormat format, int samples) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:SIDE
                                                                                height:SIDE
                                                                             mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    if (samples > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    }
    return [gDevice newTextureWithDescriptor:d];
}

/// Encodes the copy of texel (15, 15) of `texture` to `at` of `bytes`.
static void copyTexel(id<MTLCommandBuffer> cb, id<MTLTexture> texture, id<MTLBuffer> bytes,
                      NSUInteger at) {
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:texture
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(SIDE - 1, SIDE - 1, 0)
                      sourceSize:MTLSizeMake(1, 1, 1)
                        toBuffer:bytes
               destinationOffset:at
          destinationBytesPerRow:PITCH
        destinationBytesPerImage:PITCH];
    [b endEncoding];
}

static void codes(Format f, NSArray<NSNumber *> *values, BOOL depth) {
    @autoreleasepool {
        const char *routes[] = {"store", "scissored", "resolve"};
        const int count = depth ? 1 : 3;
        id<MTLTexture> single = target(f.format, 1);
        id<MTLTexture> multi = depth ? nil : target(f.format, 4);
        id<MTLRenderPipelineState> black = nil;
        if (!depth) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [gLibrary newFunctionWithName:@"cover"];
            d.fragmentFunction = [gLibrary newFunctionWithName:@"black"];
            d.colorAttachments[0].pixelFormat = f.format;
            NSError *error = nil;
            black = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
            if (!black) {
                printf("CODE %s state %s\n", f.name, error.localizedDescription.UTF8String);
                return;
            }
        }
        id<MTLBuffer> bytes = [gDevice newBufferWithLength:PITCH * values.count * 3
                                                   options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        for (NSUInteger v = 0; v < values.count; v++) {
            const double value = values[v].doubleValue;
            for (int r = 0; r < count; r++) {
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                if (depth) {
                    pass.depthAttachment.texture = single;
                    pass.depthAttachment.loadAction = MTLLoadActionClear;
                    pass.depthAttachment.storeAction = MTLStoreActionStore;
                    pass.depthAttachment.clearDepth = value;
                } else {
                    MTLRenderPassColorAttachmentDescriptor *a = pass.colorAttachments[0];
                    a.texture = r == 2 ? multi : single;
                    a.loadAction = MTLLoadActionClear;
                    a.clearColor = MTLClearColorMake(value, value, value, value);
                    a.storeAction = MTLStoreActionStore;
                    if (r == 2) {
                        a.resolveTexture = single;
                        a.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                    }
                }
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
                if (r == 1) {
                    [e setRenderPipelineState:black];
                    [e setScissorRect:(MTLScissorRect){0, 0, SIDE / 2, SIDE}];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [e endEncoding];
                copyTexel(cb, single, bytes, PITCH * (3 * v + r));
            }
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            printf("CODE %s status %ld error %s\n", f.name, (long)cb.status,
                   cb.error ? cb.error.localizedDescription.UTF8String : "none");
            return;
        }
        for (NSUInteger v = 0; v < values.count; v++) {
            const double value = values[v].doubleValue;
            uint64_t bits;
            memcpy(&bits, &value, sizeof bits);
            for (int r = 0; r < count; r++) {
                const uint8_t *texel = (const uint8_t *)bytes.contents + PITCH * (3 * v + r);
                printf("CODE %s %s %.17g %016llx", f.name, routes[r], value, bits);
                for (int i = 0; i < f.bytes; i++) printf("%s%02x", i ? "" : " ", texel[i]);
                printf("\n");
            }
        }
    }
}

/// `value` and the doubles above and below it.
static void around(NSMutableArray<NSNumber *> *values, double value) {
    [values addObject:@(nextafter(value, -INFINITY))];
    [values addObject:@(value)];
    [values addObject:@(nextafter(value, INFINITY))];
}

/// The ties of a format of codes 0 to `n`.
static NSMutableArray<NSNumber *> *ties(double n) {
    const double middle = floor(n / 2);
    const double at[] = {0, 1, 2, middle - 1, middle, middle + 1, n - 2, n - 1};
    NSMutableArray<NSNumber *> *values = [NSMutableArray array];
    for (int i = 0; i < 8; i++) around(values, (at[i] + 0.5) / n);
    return values;
}

/// The linear value of the sRGB-encoded `c`.
static double linear(double c) {
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

int main(void) {
    @autoreleasepool {
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        printf("DEVICE %s / RELEASE %s\n", gDevice.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        NSError *error = nil;
        gLibrary = [gDevice newLibraryWithSource:kSource options:nil error:&error];
        if (!gLibrary) {
            printf("CODE library %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        const Format normalized[] = {
            {"RGBA8Unorm", MTLPixelFormatRGBA8Unorm, 4, 255},
            {"BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4, 255},
            {"RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, 4, 1023},
            {"RGBA16Unorm", MTLPixelFormatRGBA16Unorm, 8, 65535},
        };
        for (int i = 0; i < 4; i++) codes(normalized[i], ties(normalized[i].codes), NO);

        NSMutableArray<NSNumber *> *both = ties(127);
        for (NSNumber *value in [both copy]) [both addObject:@(-value.doubleValue)];
        codes((Format){"RGBA8Snorm", MTLPixelFormatRGBA8Snorm, 4, 127}, both, NO);

        NSMutableArray<NSNumber *> *greys = [@[ @0.0031308, @0.21404, @0.5, @0.735 ] mutableCopy];
        for (int k = 99; k < 116; k++) [greys addObject:@(linear((k + 0.5) / 255))];
        codes((Format){"RGBA8Unorm_sRGB", MTLPixelFormatRGBA8Unorm_sRGB, 4, 0}, greys, NO);

        NSArray<NSNumber *> *floats = @[
            @0.1, @(1.0 / 3), @65519.996, @65520.0, @(ldexp(1, -25)), @(ldexp(1.5, -24)),
            @(1 + ldexp(1, -11)), @(1 + ldexp(3, -11)), @(1 + ldexp(1, -7)), @(1 + ldexp(3, -7)),
            @(1 + ldexp(1, -6)), @(1 + ldexp(3, -6)), @-0.1
        ];
        codes((Format){"RGBA16Float", MTLPixelFormatRGBA16Float, 8, 0}, floats, NO);
        codes((Format){"RG11B10Float", MTLPixelFormatRG11B10Float, 4, 0}, floats, NO);
        codes((Format){"RGB9E5Float", MTLPixelFormatRGB9E5Float, 4, 0}, floats, NO);

        codes((Format){"Depth16Unorm", MTLPixelFormatDepth16Unorm, 2, 65535}, ties(65535), YES);
        printf("DONE\n");
    }
    return 0;
}
