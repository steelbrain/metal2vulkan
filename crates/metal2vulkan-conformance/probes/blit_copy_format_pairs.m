// Which pairs of pixel formats Metal takes in `copyFromTexture:sourceSlice:sourceLevel:
// sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`, and
// what bytes land where it takes them. Apple's page for the call asks the destination for "The
// pixel format is the same as `sourceTexture`. The sample count is the same as `sourceTexture`."
//
// ONE CASE PER PROCESS, chosen on the command line (CASE STORAGE [DEVICE], STORAGE `shared` or
// `private`, DEVICE an index into MTLCopyAllDevices, else the default device), each run plainly
// and under MTL_DEBUG_LAYER=1, whose validation layer stops the process at a copy it does not take.
// Both textures are 2D 8x8 with one level, usage ShaderRead (the source of `samples` 2D
// multisample of four samples, usage RenderTarget). A case marked `checked` loads the source with
// byte k = (37k + 11) & 0xff and the destination with 0xEE (a Private texture through Shared
// buffers, by blits in command buffers of their own), copies the source's 4x4 texels at (0, 0) to
// the destination's (2, 1), and prints whether the destination holds the source's region's bytes
// as they are there and 0xEE elsewhere. A case marked `validated` runs under the validation layer
// alone: plain Metal has no defined answer for it.
//
//   same                  RGBA8Unorm into RGBA8Unorm (the control)        checked
//   r8unorm_r8uint        R8Unorm into R8Uint                             checked
//   r8uint_r8unorm        R8Uint into R8Unorm                             checked
//   r8unorm_r8snorm       R8Unorm into R8Snorm                            checked
//   r8unorm_r8sint        R8Unorm into R8Sint                             checked
//   rg8unorm_r16uint      RG8Unorm into R16Uint                           checked
//   r16float_r16uint      R16Float into R16Uint                           checked
//   word                  RGBA8Unorm into R32Uint                         checked
//   uint                  RGBA8Unorm into RGBA8Uint                       checked
//   order                 RGBA8Unorm into BGRA8Unorm                      checked
//   srgb                  RGBA8Unorm into RGBA8Unorm_sRGB                 checked
//   float                 R32Uint into R32Float                           checked
//   depth                 Depth32Float into R32Float, Private             validated
//   block                 BC1_RGBA into RG32Uint, Private                 validated
//   samples               RGBA8Unorm of four samples into one, Private    validated
//   sizes                 R8Unorm into RGBA8Unorm (two texel sizes)       validated
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation \
//       -o blit_copy_format_pairs blit_copy_format_pairs.m
//   for c in same r8unorm_r8uint r8uint_r8unorm r8unorm_r8snorm r8unorm_r8sint rg8unorm_r16uint \
//            r16float_r16uint word uint order srgb float; do
//       for s in shared private; do
//           ./blit_copy_format_pairs $c $s; MTL_DEBUG_LAYER=1 ./blit_copy_format_pairs $c $s; done
//   done
//   for c in depth block samples sizes; do
//       MTL_DEBUG_LAYER=1 ./blit_copy_format_pairs $c private; done
//
// On the MacBook below the validation layer stops a Shared texture's descriptor, so there the
// Private rows are the answers; it runs each case with each storage once for each device
// (DEVICE 0 and 1).
//
// WHAT IT MEASURED. The Apple M3 Max (macOS 27.0.1), Shared and Private: plain Metal takes every
// checked case and copies the bytes as they are; the validation layer takes `same` and stops
// every other case with "[sourceTexture pixelFormat](...) must equal [destinationTexture
// pixelFormat](...)", `samples` with "[sourceTexture sampleCount](4) must equal
// [destinationTexture sampleCount](1)". The AMD Radeon Pro 5300M (macOS 26.7.1), Private: every
// checked case copies the bytes as they are, plainly and under the validation layer, which takes
// `depth` and `block` too, stops `samples` as the M3 Max's does, and stops `sizes` with
// "[sourceTexture pixelFormat](MTLPixelFormatR8Unorm) must be compatible with [destinationTexture
// pixelFormat](MTLPixelFormatRGBA8Unorm)". The Intel UHD Graphics 630 of the same MacBook (macOS
// 26.7.1), Private: `same` copies the bytes; every other checked case completes, plainly and under
// the validation layer, and leaves the destination unwritten; the validation layer answers
// `depth`, `block`, `samples` and `sizes` as on the 5300M.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Case {
    const char *name;
    MTLPixelFormat from, to;
    unsigned from_bytes, to_bytes;
    NSUInteger samples;
    int checked;
};

static const struct Case kCases[] = {
    {"same", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm, 4, 4, 1, 1},
    {"r8unorm_r8uint", MTLPixelFormatR8Unorm, MTLPixelFormatR8Uint, 1, 1, 1, 1},
    {"r8uint_r8unorm", MTLPixelFormatR8Uint, MTLPixelFormatR8Unorm, 1, 1, 1, 1},
    {"r8unorm_r8snorm", MTLPixelFormatR8Unorm, MTLPixelFormatR8Snorm, 1, 1, 1, 1},
    {"r8unorm_r8sint", MTLPixelFormatR8Unorm, MTLPixelFormatR8Sint, 1, 1, 1, 1},
    {"rg8unorm_r16uint", MTLPixelFormatRG8Unorm, MTLPixelFormatR16Uint, 2, 2, 1, 1},
    {"r16float_r16uint", MTLPixelFormatR16Float, MTLPixelFormatR16Uint, 2, 2, 1, 1},
    {"word", MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Uint, 4, 4, 1, 1},
    {"uint", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Uint, 4, 4, 1, 1},
    {"order", MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm, 4, 4, 1, 1},
    {"srgb", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB, 4, 4, 1, 1},
    {"float", MTLPixelFormatR32Uint, MTLPixelFormatR32Float, 4, 4, 1, 1},
    {"depth", MTLPixelFormatDepth32Float, MTLPixelFormatR32Float, 4, 4, 1, 0},
    {"block", MTLPixelFormatBC1_RGBA, MTLPixelFormatRG32Uint, 0, 8, 1, 0},
    {"samples", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm, 4, 4, 4, 0},
    {"sizes", MTLPixelFormatR8Unorm, MTLPixelFormatRGBA8Unorm, 1, 4, 1, 0},
};

enum { SIDE = 8, N = 4, DX = 2, DY = 1 };

static id<MTLTexture> make(id<MTLDevice> dev, MTLPixelFormat format, NSUInteger samples, BOOL shared) {
    MTLTextureDescriptor *desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:SIDE height:SIDE mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;
    if (samples > 1) {
        desc.textureType = MTLTextureType2DMultisample;
        desc.sampleCount = samples;
        desc.usage = MTLTextureUsageRenderTarget;
    }
    return [dev newTextureWithDescriptor:desc];
}

static void run(id<MTLCommandQueue> queue, void (^encode)(id<MTLBlitCommandEncoder>), const char *what) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    encode(blit);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    printf("%s: status %ld%s%s\n", what, (long)cb.status, cb.error ? ", error " : "",
           cb.error ? cb.error.localizedDescription.UTF8String : "");
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3 && argc != 4) {
            printf("usage: blit_copy_format_pairs CASE shared|private [DEVICE]\n");
            return 2;
        }
        const struct Case *c = NULL;
        for (size_t i = 0; i < sizeof kCases / sizeof kCases[0]; i++) {
            if (strcmp(kCases[i].name, argv[1]) == 0) c = &kCases[i];
        }
        if (!c) {
            printf("no case %s\n", argv[1]);
            return 2;
        }
        BOOL shared = strcmp(argv[2], "shared") == 0;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (argc == 4) {
            NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
            int k = atoi(argv[3]);
            if (k < 0 || k >= (int)all.count) {
                printf("no device %d\n", k);
                return 2;
            }
            dev = all[k];
        }
        const char *debug = getenv("MTL_DEBUG_LAYER");
        printf("case %s storage %s debug %s device %s\n", c->name, shared ? "shared" : "private",
               debug ? debug : "-", dev.name.UTF8String);
        id<MTLTexture> from = make(dev, c->from, c->samples, shared);
        id<MTLTexture> to = make(dev, c->to, 1, shared);
        if (!from || !to) {
            printf("%s: no texture\n", c->name);
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSUInteger fpitch = SIDE * c->from_bytes, tpitch = SIDE * c->to_bytes;
        unsigned char src[SIDE * SIDE * 8], dst[SIDE * SIDE * 8], got[SIDE * SIDE * 8];
        for (unsigned k = 0; k < sizeof src; k++) src[k] = (unsigned char)((37 * k + 11) & 0xff);
        memset(dst, 0xEE, sizeof dst);
        memset(got, 0, sizeof got);
        MTLRegion all = MTLRegionMake2D(0, 0, SIDE, SIDE);
        id<MTLBuffer> back = nil;
        if (c->checked && shared) {
            [from replaceRegion:all mipmapLevel:0 withBytes:src bytesPerRow:fpitch];
            [to replaceRegion:all mipmapLevel:0 withBytes:dst bytesPerRow:tpitch];
        } else if (c->checked) {
            id<MTLBuffer> sb = [dev newBufferWithBytes:src length:fpitch * SIDE options:MTLResourceStorageModeShared];
            id<MTLBuffer> db = [dev newBufferWithBytes:dst length:tpitch * SIDE options:MTLResourceStorageModeShared];
            run(queue, ^(id<MTLBlitCommandEncoder> blit) {
                [blit copyFromBuffer:sb sourceOffset:0 sourceBytesPerRow:fpitch sourceBytesPerImage:fpitch * SIDE
                          sourceSize:MTLSizeMake(SIDE, SIDE, 1) toTexture:from destinationSlice:0
                    destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit copyFromBuffer:db sourceOffset:0 sourceBytesPerRow:tpitch sourceBytesPerImage:tpitch * SIDE
                          sourceSize:MTLSizeMake(SIDE, SIDE, 1) toTexture:to destinationSlice:0
                    destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            }, "load");
            back = [dev newBufferWithLength:tpitch * SIDE options:MTLResourceStorageModeShared];
        }
        run(queue, ^(id<MTLBlitCommandEncoder> blit) {
            [blit copyFromTexture:from sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(N, N, 1) toTexture:to destinationSlice:0 destinationLevel:0
                destinationOrigin:MTLOriginMake(DX, DY, 0)];
        }, "copy");
        if (!c->checked) return 0;
        if (shared) {
            [to getBytes:got bytesPerRow:tpitch fromRegion:all mipmapLevel:0];
        } else {
            run(queue, ^(id<MTLBlitCommandEncoder> blit) {
                [blit copyFromTexture:to sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(SIDE, SIDE, 1) toBuffer:back destinationOffset:0
               destinationBytesPerRow:tpitch destinationBytesPerImage:tpitch * SIDE];
            }, "read-back");
            memcpy(got, back.contents, tpitch * SIDE);
        }
        // The region holds the source's region's bytes as they are (the texel sizes are equal),
        // the rest 0xEE.
        int region = 1, rest = 1, first = -1;
        for (unsigned y = 0; y < SIDE; y++) {
            for (unsigned x = 0; x < tpitch; x++) {
                unsigned char g = got[y * tpitch + x];
                unsigned tx = x / c->to_bytes;
                int inside = tx >= DX && tx < DX + N && y >= DY && y < DY + N;
                int ok = inside ? g == src[(y - DY) * fpitch + (tx - DX) * c->from_bytes + x % c->to_bytes]
                                : g == 0xEE;
                if (!ok) {
                    if (inside) region = 0;
                    else rest = 0;
                    if (first < 0) first = (int)(y * tpitch + x);
                }
            }
        }
        printf("bytes: region %s, outside %s", region ? "as copied" : "DIFFER", rest ? "0xEE" : "DIFFER");
        if (first >= 0) printf(", first difference at byte %d: 0x%02x", first, got[first]);
        printf("\nrow %u:", DY);
        for (unsigned x = 0; x < tpitch; x++) printf(" %02x", got[DY * tpitch + x]);
        printf("\n");
    }
    return 0;
}
