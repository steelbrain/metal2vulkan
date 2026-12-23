// Which slices and levels Metal's two copies of whole surfaces move, and what its API validation
// layer stops: `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:`
// `destinationLevel:sliceCount:levelCount:` and `copyFromTexture:toTexture:`, over cubes, cube
// arrays, 2D arrays and 3D textures, from a texture into itself, and between textures whose
// formats, sample counts, sizes or counts do not match. `MTLBlitCommandEncoder.h` counts the
// second call's slices as "min(sourceTexture.arrayLength, destinationTexture.arrayLength)", and a
// cube's `arrayLength` is 1 though it has six faces, so the cubes are the question.
//
// Build (no GPU needed):
//
//   xcrun clang -O1 -fobjc-arc -fmodules -framework Metal -framework Foundation \
//       -o whole_surface_copies whole_surface_copies.m
//
// Run one shape a process, plainly and with MTL_DEBUG_LAYER=1 (the shapes under `layer only` name
// slices or levels a texture does not hold, and refuse to run without the layer):
//
//   ./whole_surface_copies <shape>
//   ./whole_surface_copies --list
//
// Every texture is Private, `R32Uint` unless the shape names another format. Each texel of the
// source holds `(slice + 1) * 65536 + (level + 1) * 4096 + texel`, each of the destination
// 0xcdcdcdcd. After the copy one line is printed for each slice and level of the destination:
// `s<slice> l<level> <- s<slice> l<level>` where the whole surface holds that source surface's
// texels, `kept` where it holds its own, `mixed` with its first texel else. A shape Metal ends
// prints no `DONE`.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;

static id<MTLTexture> made(MTLTextureType type, NSUInteger w, NSUInteger h, NSUInteger d,
                           NSUInteger levels, NSUInteger array) {
    MTLTextureDescriptor *t = [[MTLTextureDescriptor alloc] init];
    t.textureType = type;
    t.pixelFormat = MTLPixelFormatR32Uint;
    t.width = w;
    t.height = h;
    t.depth = d;
    t.mipmapLevelCount = levels;
    t.arrayLength = array;
    t.storageMode = MTLStorageModePrivate;
    t.usage = MTLTextureUsageShaderRead;
    return [gDevice newTextureWithDescriptor:t];
}

static NSUInteger slices_of(id<MTLTexture> t) {
    BOOL cube = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray;
    return t.arrayLength * (cube ? 6 : 1);
}

static NSUInteger at_level(NSUInteger n, NSUInteger level) {
    return (n >> level) ? (n >> level) : 1;
}

static uint32_t word(NSUInteger slice, NSUInteger level, NSUInteger texel) {
    return (uint32_t)((slice + 1) * 65536 + (level + 1) * 4096 + texel);
}

// Every surface of `t` moved through one buffer: into it from `fill`'s words, or out of it.
static void each_surface(id<MTLTexture> t, BOOL into, BOOL seed) {
    for (NSUInteger s = 0; s < slices_of(t); s++) {
        for (NSUInteger l = 0; l < t.mipmapLevelCount; l++) {
            NSUInteger w = at_level(t.width, l), h = at_level(t.height, l);
            NSUInteger d = at_level(t.depth, l), n = w * h * d;
            id<MTLBuffer> b = [gDevice newBufferWithLength:n * 4
                                                   options:MTLResourceStorageModeShared];
            uint32_t *words = b.contents;
            for (NSUInteger i = 0; into && i < n; i++) {
                words[i] = seed ? word(s, l, i) : 0xcdcdcdcdu;
            }
            id<MTLCommandBuffer> cb = [gQueue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (into) {
                [blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:w * 4
                    sourceBytesPerImage:w * h * 4 sourceSize:MTLSizeMake(w, h, d) toTexture:t
                       destinationSlice:s destinationLevel:l
                      destinationOrigin:MTLOriginMake(0, 0, 0)];
            } else {
                [blit copyFromTexture:t sourceSlice:s sourceLevel:l
                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
                             toBuffer:b destinationOffset:0 destinationBytesPerRow:w * 4
               destinationBytesPerImage:w * h * 4];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (into) {
                continue;
            }
            uint32_t first = words[0];
            NSUInteger from_s = first / 65536 - 1, from_l = (first % 65536) / 4096 - 1;
            BOOL kept = YES, whole = YES;
            for (NSUInteger i = 0; i < n; i++) {
                kept = kept && words[i] == 0xcdcdcdcdu;
                whole = whole && words[i] == word(from_s, from_l, i);
            }
            if (kept) {
                printf("READ s%lu l%lu kept\n", (unsigned long)s, (unsigned long)l);
            } else if (whole) {
                printf("READ s%lu l%lu <- s%lu l%lu\n", (unsigned long)s, (unsigned long)l,
                       (unsigned long)from_s, (unsigned long)from_l);
            } else {
                printf("READ s%lu l%lu mixed first 0x%08x\n", (unsigned long)s, (unsigned long)l,
                       first);
            }
        }
    }
    fflush(stdout);
}

struct Counts {
    NSUInteger fs, fl, ts, tl, slices, levels;
};

static void copy_and_read(id<MTLTexture> a, id<MTLTexture> b, const struct Counts *c, BOOL read) {
    printf("COPY source levels %lu array %lu destination levels %lu array %lu\n",
           (unsigned long)a.mipmapLevelCount, (unsigned long)a.arrayLength,
           (unsigned long)b.mipmapLevelCount, (unsigned long)b.arrayLength);
    fflush(stdout);
    if (read) {
        if (a != b) {
            each_surface(b, YES, NO);
        }
        each_surface(a, YES, YES);
    }
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (c) {
        [blit copyFromTexture:a sourceSlice:c->fs sourceLevel:c->fl toTexture:b
             destinationSlice:c->ts destinationLevel:c->tl sliceCount:c->slices
                   levelCount:c->levels];
    } else {
        [blit copyFromTexture:a toTexture:b];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    printf("READ status %ld error %s\n", (long)cb.status,
           cb.error ? cb.error.localizedDescription.UTF8String : "(none)");
    if (read) {
        each_surface(b, NO, NO);
    }
}

static const char *const kShapes[] = {
    // The whole call's slices.
    "whole-cube", "whole-cube-array", "whole-cube-to-2d-array", "whole-2d-array-to-cube",
    "whole-cube-array-to-cube", "whole-3d", "whole-2d-array-3-to-2",
    // The counted call over a cube's faces, and between types.
    "counts-cube", "counts-cube-face-2-to-array", "counts-2d-to-3d-of-one",
    // One texture's slices onto its own, one apart each way.
    "self-up", "self-down", "self-levels",
    // Counts of 0, in range and out of it.
    "none-slices", "none-levels", "none-slices-past", "none-levels-past",
    // Rules (layer only where a surface is not there).
    "size-smaller", "size-larger", "format", "samples", "past-slices", "past-levels",
    "past-cube-slices", "pair-none", "pair-one-past", "pair-two-past",
};

int main(int argc, const char *argv[]) {
    if (argc == 2 && strcmp(argv[1], "--list") == 0) {
        for (size_t i = 0; i < sizeof(kShapes) / sizeof(kShapes[0]); i++) {
            printf("%s\n", kShapes[i]);
        }
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s <shape>|--list\n", argv[0]);
        return 2;
    }
    const char *shape = argv[1];
    const char *layer = getenv("MTL_DEBUG_LAYER");
    BOOL checked = layer && strcmp(layer, "0") != 0;
    @autoreleasepool {
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        if (gQueue == nil) {
            return 2;
        }
        printf("SHAPE %s on %s, macOS %s, layer %s\n", shape, gDevice.name.UTF8String,
               [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String,
               checked ? "on" : "off");
        fflush(stdout);
#define IS(s) (strcmp(shape, s) == 0)
        const MTLTextureType D2 = MTLTextureType2D, A2 = MTLTextureType2DArray;
        const MTLTextureType C = MTLTextureTypeCube, CA = MTLTextureTypeCubeArray;
        const MTLTextureType D3 = MTLTextureType3D;
        id<MTLTexture> a = nil, b = nil;
        struct Counts c = {0, 0, 0, 0, 1, 1};
        BOOL whole = strncmp(shape, "whole", 5) == 0 || strncmp(shape, "pair", 4) == 0;
        BOOL read = YES;
        if (IS("whole-cube") || IS("counts-cube")) {
            a = made(C, 4, 4, 1, 3, 1);
            b = made(C, 4, 4, 1, 3, 1);
            c = (struct Counts){0, 0, 0, 0, 6, 3};
        } else if (IS("whole-cube-array")) {
            a = made(CA, 4, 4, 1, 3, 2);
            b = made(CA, 4, 4, 1, 3, 2);
        } else if (IS("whole-cube-to-2d-array")) {
            a = made(C, 4, 4, 1, 3, 1);
            b = made(A2, 4, 4, 1, 3, 6);
        } else if (IS("whole-2d-array-to-cube")) {
            a = made(A2, 4, 4, 1, 3, 6);
            b = made(C, 4, 4, 1, 3, 1);
        } else if (IS("whole-cube-array-to-cube")) {
            a = made(CA, 4, 4, 1, 3, 2);
            b = made(C, 4, 4, 1, 3, 1);
        } else if (IS("whole-3d")) {
            a = made(D3, 4, 4, 4, 3, 1);
            b = made(D3, 4, 4, 4, 3, 1);
        } else if (IS("whole-2d-array-3-to-2")) {
            a = made(A2, 8, 8, 1, 4, 3);
            b = made(A2, 4, 4, 1, 2, 2);
        } else if (IS("counts-cube-face-2-to-array")) {
            a = made(C, 4, 4, 1, 3, 1);
            b = made(A2, 4, 4, 1, 3, 5);
            c = (struct Counts){2, 1, 1, 1, 4, 2};
        } else if (IS("counts-2d-to-3d-of-one")) {
            a = made(D2, 4, 4, 1, 1, 1);
            b = made(D3, 4, 4, 1, 1, 1);
        } else if (IS("self-up") || IS("self-down")) {
            a = b = made(A2, 128, 128, 1, 1, 5);
            c = IS("self-up") ? (struct Counts){0, 0, 1, 0, 4, 1}
                              : (struct Counts){1, 0, 0, 0, 4, 1};
        } else if (IS("self-levels")) {
            a = b = made(A2, 8, 8, 1, 4, 4);
            c = (struct Counts){0, 1, 2, 1, 2, 3};
        } else if (strncmp(shape, "none", 4) == 0) {
            a = made(A2, 4, 4, 1, 2, 2);
            b = made(A2, 4, 4, 1, 2, 2);
            BOOL past = strstr(shape, "past") != NULL;
            c = strncmp(shape, "none-slices", 11) == 0
                    ? (struct Counts){past ? 9 : 0, 0, past ? 9 : 0, 0, 0, 2}
                    : (struct Counts){0, past ? 9 : 0, 0, past ? 9 : 0, 2, 0};
        } else if (IS("size-smaller")) {
            a = made(D2, 8, 8, 1, 1, 1);
            b = made(D2, 4, 4, 1, 1, 1);
        } else if (IS("size-larger")) {
            a = made(D2, 4, 4, 1, 1, 1);
            b = made(D2, 8, 8, 1, 1, 1);
        } else if (IS("format") || IS("samples")) {
            read = NO;
            a = made(D2, 4, 4, 1, 1, 1);
            MTLTextureDescriptor *t = [[MTLTextureDescriptor alloc] init];
            t.width = t.height = 4;
            t.storageMode = MTLStorageModePrivate;
            t.pixelFormat = IS("format") ? MTLPixelFormatR32Sint : MTLPixelFormatR32Uint;
            if (IS("samples")) {
                t.textureType = MTLTextureType2DMultisample;
                t.sampleCount = 4;
                t.usage = MTLTextureUsageRenderTarget;
            }
            b = [gDevice newTextureWithDescriptor:t];
        } else if (IS("past-slices") || IS("past-levels") || IS("past-cube-slices")) {
            if (!checked) {
                printf("LAYER ONLY\n");
                return 0;
            }
            BOOL cube = IS("past-cube-slices");
            a = made(cube ? C : A2, 4, 4, 1, 2, cube ? 1 : 2);
            b = made(A2, 4, 4, 1, 3, 8);
            c = IS("past-levels") ? (struct Counts){0, 0, 0, 0, 2, 3}
                                  : (struct Counts){0, 0, 0, 0, cube ? 7 : 3, 2};
        } else if (IS("pair-none")) {
            a = made(D2, 8, 8, 1, 4, 1);
            b = made(D2, 3, 3, 1, 2, 1);
        } else if (IS("pair-one-past")) {
            a = made(D2, 16, 16, 1, 1, 1);
            b = made(D2, 8, 8, 1, 1, 1);
        } else if (IS("pair-two-past")) {
            if (!checked) {
                printf("LAYER ONLY\n");
                return 0;
            }
            a = made(D2, 16, 16, 1, 1, 1);
            b = made(D2, 4, 4, 1, 1, 1);
        } else {
            return 3;
        }
        if (a == nil || b == nil) {
            printf("READ nil texture\n");
            return 2;
        }
        copy_and_read(a, b, whole ? NULL : &c, read);
        printf("DONE %s\n", shape);
    }
    return 0;
}
