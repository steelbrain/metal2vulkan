// What `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:
// destinationLevel:destinationOrigin:` leaves where its region ends past an edge of either texture.
// Metal's validation layer stops such a call ("(destinationOrigin.y + destinationSize.height)(2176)
// must be <= height(2160)."), and macOS makes it all the same: its viewer of High Performance Screen
// Sharing puts a display of 3840x2160 together from four strips of 3840x544, the last of them at row
// 1632, so that its 16 last rows lie past the display's.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//       -o copies_past_an_edge copies_past_an_edge.m
//   ./copies_past_an_edge [COPIES]   # the strips, then COPIES (40) of random regions a row
//   ./copies_past_an_edge case       # the copies of the case `copies-past-an-edge`, a hash of what each leaves
//
// Every texel of a source holds a value that follows from its place, below 0x80 in each byte, and
// every texel of a destination one of 0x80 and above that follows from its own. Compressed formats
// count in blocks, and a multisample texture's texel is its samples in order. After a copy, each
// texel of the destination's level is one of
//
//   inside   the region and both textures: `source` where it holds the source's texel, or `other`
//   past     the source's edge, in the region: `edge` where it holds the texel at the source's nearest
//            edge, `kept` its own, `zero`, or `other`
//   beside   the region: `kept` its own, or `other`
//
// It stops at the first command buffer that does not complete.
//
// WHAT IT MEASURED, Apple M2 Max, macOS 27.4 (Build 26D5036l), at 40 copies a row, 2,800 of each kind,
// of the twelve formats below in 2D, 2D array, cube and 3D textures, Private and Shared:
//
//   - past the destination's edge every texel inside it is the source's and every other its own, and so
//     where the region leaves the source too; a region that starts past the edge changes nothing;
//   - the last strip of a display lands its 528 rows inside, luma and chroma;
//   - of three images of a 3D texture into a slice of a 2D array the first lands, and the other slices
//     keep theirs;
//   - past the source's edge the texels of that edge are repeated;
//   - within one level of one texture the source is read whole before any texel is written, but of a 3D
//     texture, where 84 of 489,558 texels held one written before;
//   - the bytes of the case's copies are the same under the validation layer, which stops each of them.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    MTLPixelFormat format;
    NSUInteger unit, block, samples;
} Format;

static const Format FORMATS[] = {
    {"R8Unorm", MTLPixelFormatR8Unorm, 1, 1, 1},
    {"RG8Unorm", MTLPixelFormatRG8Unorm, 2, 1, 1},
    {"BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4, 1, 1},
    {"RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, 4, 1, 1},
    {"RGBA16Uint", MTLPixelFormatRGBA16Uint, 8, 1, 1},
    {"RGBA32Uint", MTLPixelFormatRGBA32Uint, 16, 1, 1},
    {"Depth16Unorm", MTLPixelFormatDepth16Unorm, 2, 1, 1},
    {"Depth32Float", MTLPixelFormatDepth32Float, 4, 1, 1},
    {"Stencil8", MTLPixelFormatStencil8, 1, 1, 1},
    {"BC1_RGBA", MTLPixelFormatBC1_RGBA, 8, 4, 1},
    {"BC3_RGBA", MTLPixelFormatBC3_RGBA, 16, 4, 1},
    {"BGRA8Unorm, 4 samples", MTLPixelFormatBGRA8Unorm, 16, 1, 4},
};

// A slice and level of a texture, `extent` in blocks.
typedef struct {
    id<MTLTexture> texture;
    Format format;
    NSUInteger slice, level, extent[3];
} Side;

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static uint32_t seed = 1;

static NSUInteger pick(NSUInteger low, NSUInteger high) {
    seed = seed * 1664525 + 1013904223;
    return low + (seed >> 8) % (high - low + 1);
}

static void texel(Format f, BOOL source, const NSUInteger *at, uint8_t *out) {
    for (NSUInteger k = 0; k < f.unit; k++) {
        uint32_t h = (uint32_t)(at[0] * 73856093u ^ at[1] * 19349663u ^ at[2] * 83492791u ^ k * 2654435761u);
        h = (h ^ (h >> 13)) * 1274126177u;
        out[k] = (uint8_t)(((h >> 16) & 0x7f) | (source ? 0 : 0x80));
    }
    if (f.format == MTLPixelFormatDepth32Float) {
        float depth = (out[0] | (out[1] & 0x7f) << 8) / 65536.f + (source ? 0 : .5f);
        memcpy(out, &depth, sizeof depth);
    }
}

static BOOL holds(const uint8_t *got, Format f, BOOL source, const NSUInteger *at) {
    uint8_t want[16];
    texel(f, source, at, want);
    return memcmp(got, want, f.unit) == 0;
}

static void run(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("%s: status %ld, error %s\n", what, (long)cb.status,
               cb.error ? cb.error.description.UTF8String : "none");
        exit(86);
    }
}

// The bytes of a side's whole level: written into it, a source's or a destination's, or read.
static id<MTLBuffer> level_bytes(Side s, BOOL source, BOOL write) {
    NSUInteger row = s.extent[0] * s.format.unit, image = row * s.extent[1];
    id<MTLBuffer> bytes = [device newBufferWithLength:image * s.extent[2]
                                              options:MTLResourceStorageModeShared];
    MTLSize size = MTLSizeMake(MAX(s.texture.width >> s.level, 1), MAX(s.texture.height >> s.level, 1),
                               s.extent[2]);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (write) {
        uint8_t *to = bytes.contents;
        for (NSUInteger z = 0; z < s.extent[2]; z++)
            for (NSUInteger y = 0; y < s.extent[1]; y++)
                for (NSUInteger x = 0; x < s.extent[0]; x++, to += s.format.unit)
                    texel(s.format, source, (NSUInteger[3]){x, y, z}, to);
        [blit copyFromBuffer:bytes
                   sourceOffset:0
              sourceBytesPerRow:row
            sourceBytesPerImage:image
                     sourceSize:size
                      toTexture:s.texture
               destinationSlice:s.slice
               destinationLevel:s.level
              destinationOrigin:MTLOriginMake(0, 0, 0)];
    } else {
        [blit copyFromTexture:s.texture
                         sourceSlice:s.slice
                         sourceLevel:s.level
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:size
                            toBuffer:bytes
                   destinationOffset:0
              destinationBytesPerRow:row
            destinationBytesPerImage:image];
    }
    [blit endEncoding];
    run(cb, write ? "fill" : "read back");
    return bytes;
}

typedef struct {
    NSUInteger copies, source, other, edge, kept, zero, else_, beside, touched;
} Count;

// Copies `size` blocks from `from` in `a` to `to` in `b`, and counts what `b`'s level then holds.
static void copy(Side a, const NSUInteger *from, Side b, const NSUInteger *to, const NSUInteger *size,
                 Count *count) {
    BOOL same = a.texture == b.texture;
    level_bytes(a, YES, YES);
    if (!same)
        level_bytes(b, NO, YES);
    NSUInteger n = a.format.block;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:a.texture
              sourceSlice:a.slice
              sourceLevel:a.level
             sourceOrigin:MTLOriginMake(from[0] * n, from[1] * n, from[2])
               sourceSize:MTLSizeMake(size[0] * n, size[1] * n, size[2])
                toTexture:b.texture
         destinationSlice:b.slice
         destinationLevel:b.level
        destinationOrigin:MTLOriginMake(to[0] * n, to[1] * n, to[2])];
    [blit endEncoding];
    run(cb, "copy");
    const uint8_t *got = level_bytes(b, NO, NO).contents, zero[16] = {0};
    for (NSUInteger z = 0; z < b.extent[2]; z++)
        for (NSUInteger y = 0; y < b.extent[1]; y++)
            for (NSUInteger x = 0; x < b.extent[0]; x++, got += b.format.unit) {
                NSUInteger at[3] = {x, y, z}, of[3];
                BOOL region = YES, has = YES;
                for (int i = 0; i < 3; i++) {
                    region &= at[i] >= to[i] && at[i] < to[i] + size[i];
                    of[i] = at[i] >= to[i] ? at[i] - to[i] + from[i] : 0;
                    has &= of[i] < a.extent[i];
                    of[i] = MIN(of[i], a.extent[i] - 1);
                }
                BOOL kept = holds(got, b.format, same, at), source = holds(got, a.format, YES, of);
                if (!region)
                    kept ? count->beside++ : count->touched++;
                else if (has)
                    source ? count->source++ : count->other++;
                else if (source)
                    count->edge++;
                else if (kept)
                    count->kept++;
                else
                    memcmp(got, zero, b.format.unit) == 0 ? count->zero++ : count->else_++;
            }
    count->copies++;
}

static void report(const char *name, Count c) {
    printf("%-62s %3lu copies; inside: %lu source, %lu other; past: %lu edge, %lu kept, %lu zero, %lu other; "
           "beside: %lu kept, %lu other\n",
           name, c.copies, c.source, c.other, c.edge, c.kept, c.zero, c.else_, c.beside, c.touched);
}

static Side side(Format f, MTLTextureType type, MTLStorageMode mode) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    NSUInteger levels = f.samples > 1 ? 1 : pick(1, 3), most = type == MTLTextureType3D ? 24 : 96;
    d.textureType = f.samples > 1 ? MTLTextureType2DMultisample : type;
    d.pixelFormat = f.format;
    d.sampleCount = f.samples;
    d.width = (pick(2, most) << (levels - 1)) * f.block;
    d.height = type == MTLTextureTypeCube ? d.width : (pick(2, most) << (levels - 1)) * f.block;
    d.depth = type == MTLTextureType3D ? pick(2, 6) << (levels - 1) : 1;
    d.arrayLength = type == MTLTextureType2DArray ? pick(1, 3) : 1;
    d.mipmapLevelCount = levels;
    d.storageMode = mode;
    d.usage = MTLTextureUsageShaderRead | (f.block > 1 ? 0 : MTLTextureUsageRenderTarget);
    NSUInteger slices = type == MTLTextureTypeCube ? 6 : d.arrayLength;
    Side s = {[device newTextureWithDescriptor:d], f, pick(0, slices - 1), pick(0, levels - 1)};
    s.extent[0] = ((d.width >> s.level) + f.block - 1) / f.block;
    s.extent[1] = ((d.height >> s.level) + f.block - 1) / f.block;
    s.extent[2] = type == MTLTextureType3D ? d.depth >> s.level : 1;
    return s;
}

static const char *TYPES[] = {[MTLTextureType2D] = "2D", [MTLTextureType2DArray] = "2D array",
                              [MTLTextureType3D] = "3D", [MTLTextureTypeCube] = "cube"};

// `n` copies whose region ends past `past`: 'd' the destination's edge, 's' the source's, 'b' both,
// 'm' the destination's, within one level of one texture; 'o': starts past the destination's.
static void sweep(Format f, MTLTextureType type, MTLStorageMode mode, char past, int n) {
    static const char *MODES[] = {"Shared", "Managed", "Private"};
    int axes = type == MTLTextureType3D ? 3 : 2;
    Count count = {0};
    for (int i = 0; i < n; i++)
        @autoreleasepool {
            Side a = side(f, type, mode), b = past == 'm' ? a : side(f, type, mode);
            NSUInteger from[3] = {0}, to[3] = {0}, size[3] = {1, 1, 1};
            NSUInteger over = pick(1, (1 << axes) - 1); // the axes it leaves along
            for (int k = 0; k < axes; k++) {
                from[k] = pick(0, a.extent[k] - 1);
                to[k] = pick(0, b.extent[k] - 1);
                NSUInteger in_a = a.extent[k] - from[k], in_b = b.extent[k] - to[k];
                size[k] = pick(1, MIN(in_a, in_b));
                if (!(over >> k & 1))
                    continue;
                if (past == 'b') {
                    size[k] = MAX(in_a, in_b) + pick(1, 40);
                } else if (past == 'o') {
                    to[k] = b.extent[k] + pick(0, 8);
                } else {
                    // Past the one and inside the other, where it has room for two blocks.
                    const Side *whole = past == 's' ? &b : &a, *left = past == 's' ? &a : &b;
                    NSUInteger *at = past == 's' ? to : from, *off = past == 's' ? from : to;
                    if (whole->extent[k] < 2)
                        continue;
                    at[k] = pick(0, whole->extent[k] - 2);
                    size[k] = pick(2, whole->extent[k] - at[k]);
                    off[k] = left->extent[k] - pick(1, MIN(size[k] - 1, left->extent[k]));
                }
            }
            copy(a, from, b, to, size, &count);
        }
    char name[128];
    snprintf(name, sizeof name, "%s, %s, %s, past %s", f.name, f.samples > 1 ? "2D" : TYPES[type],
             MODES[mode],
             past == 'd'   ? "the destination's edge"
             : past == 's' ? "the source's edge"
             : past == 'b' ? "both edges"
             : past == 'm' ? "its own edge"
                           : "it from the start");
    report(name, count);
}

// The last strip of a display as macOS puts it there: the two planes of IOSurfaces.
static void strips(void) {
    for (int plane = 0; plane < 2; plane++) {
        NSUInteger scale = plane ? 2 : 1;
        Side s[2];
        for (int i = 0; i < 2; i++) {
            NSUInteger w = 3840, h = i ? 2160 : 544;
            NSArray *planes = @[
                @{(id)kIOSurfacePlaneWidth : @(w), (id)kIOSurfacePlaneHeight : @(h), (id)kIOSurfacePlaneBytesPerElement : @1},
                @{(id)kIOSurfacePlaneWidth : @(w / 2), (id)kIOSurfacePlaneHeight : @(h / 2), (id)kIOSurfacePlaneBytesPerElement : @2},
            ];
            IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{
                (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h), (id)kIOSurfacePixelFormat : @((uint32_t)'420v'),
                (id)kIOSurfacePlaneInfo : planes
            });
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:FORMATS[plane].format
                                                                                         width:w / scale
                                                                                        height:h / scale
                                                                                     mipmapped:NO];
            s[i] = (Side){[device newTextureWithDescriptor:d iosurface:surface plane:plane], FORMATS[plane], 0, 0,
                          {w / scale, h / scale, 1}};
            CFRelease(surface);
        }
        NSUInteger from[3] = {0}, to[3] = {0, 1632 / scale, 0}, size[3] = {3840 / scale, 544 / scale, 1};
        Count count = {0};
        copy(s[0], from, s[1], to, size, &count);
        report(plane ? "the last strip of a display, chroma" : "the last strip of a display, luma", count);
    }
}

// Three images of a 3D texture into slice 1 of a 2D array, whose own depth is one.
static void images(void) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.width = d.height = 16;
    d.storageMode = MTLStorageModePrivate;
    d.textureType = MTLTextureType3D;
    d.depth = 4;
    Side a = {[device newTextureWithDescriptor:d], FORMATS[2], 0, 0, {16, 16, 4}};
    d.textureType = MTLTextureType2DArray;
    d.depth = 1;
    d.arrayLength = 4;
    id<MTLTexture> array = [device newTextureWithDescriptor:d];
    for (NSUInteger slice = 0; slice < 4; slice++) {
        // The slice named last, so that its count is the copy's and the others' fills stand.
        Side b = {array, FORMATS[2], slice, 0, {16, 16, 1}};
        level_bytes(b, NO, YES);
    }
    Count count = {0};
    Side b = {array, FORMATS[2], 1, 0, {16, 16, 1}};
    NSUInteger at[3] = {0}, size[3] = {16, 16, 3};
    copy(a, at, b, at, size, &count);
    report("three images of a 3D texture into a slice of a 2D array", count);
    for (NSUInteger slice = 0; slice < 4; slice++) {
        Side s = {array, FORMATS[2], slice, 0, {16, 16, 1}};
        const uint8_t *got = level_bytes(s, NO, NO).contents;
        printf("  slice %lu:", (unsigned long)slice);
        for (NSUInteger z = 0; z < 4; z++)
            if (holds(got, FORMATS[2], YES, (NSUInteger[3]){0, 0, z}))
                printf(" image %lu", (unsigned long)z);
        printf("%s\n", holds(got, FORMATS[2], NO, (NSUInteger[3]){0, 0, 0}) ? " its own" : "");
    }
}

// The copies of the conformance case `copies-past-an-edge`, over its bytes: the FNV-1a 64 of the
// destination's level after each.
typedef struct {
    const char *site;
    MTLPixelFormat format;
    NSUInteger bytes;
    NSUInteger from[5], into[5], slice, level, at[3], size[3]; // width, height, depth, slices, levels
} Shape;

static const Shape CASE[] = {
    {"the-last-strip-s-luma", MTLPixelFormatR8Unorm, 1, {48, 34, 1, 1, 1}, {48, 135, 1, 1, 1}, 0, 0, {0, 102, 0}, {48, 34, 1}},
    {"the-last-strip-s-chroma", MTLPixelFormatRG8Unorm, 2, {24, 17, 1, 1, 1}, {24, 67, 1, 1, 1}, 0, 0, {0, 51, 0}, {24, 17, 1}},
    {"past-the-right", MTLPixelFormatRGBA8Unorm, 4, {32, 16, 1, 1, 1}, {40, 20, 1, 1, 1}, 0, 0, {21, 3, 0}, {32, 16, 1}},
    {"past-both", MTLPixelFormatRGBA8Unorm, 4, {32, 32, 1, 1, 1}, {24, 24, 1, 1, 1}, 0, 0, {5, 7, 0}, {32, 32, 1}},
    {"past-the-images-of-a-3d-texture", MTLPixelFormatRGBA8Unorm, 4, {12, 12, 6, 1, 1}, {16, 16, 5, 1, 1}, 0, 0, {2, 3, 3}, {12, 12, 6}},
    {"into-a-smaller-level-of-a-slice", MTLPixelFormatRGBA8Unorm, 4, {32, 32, 1, 1, 1}, {44, 36, 1, 3, 3}, 1, 1, {4, 6, 0}, {32, 32, 1}},
    {"images-into-a-2d-slice", MTLPixelFormatRGBA8Unorm, 4, {12, 12, 3, 1, 1}, {16, 16, 1, 3, 1}, 1, 0, {2, 2, 0}, {12, 12, 3}},
    {"rows-down-in-a-texture", MTLPixelFormatRGBA8Unorm, 4, {0}, {32, 40, 1, 1, 1}, 0, 0, {0, 24, 0}, {32, 24, 1}},
};

static id<MTLTexture> shape_texture(MTLPixelFormat format, const NSUInteger *extent) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.textureType = extent[2] > 1 ? MTLTextureType3D : extent[3] > 1 ? MTLTextureType2DArray : MTLTextureType2D;
    d.pixelFormat = format;
    d.width = extent[0];
    d.height = extent[1];
    d.depth = extent[2];
    d.arrayLength = extent[3];
    d.mipmapLevelCount = extent[4];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead;
    return [device newTextureWithDescriptor:d];
}

static id<MTLBuffer> shape_bytes(id<MTLTexture> t, NSUInteger slice, NSUInteger level, NSUInteger bytes, int set) {
    MTLSize size = MTLSizeMake(MAX(t.width >> level, 1), MAX(t.height >> level, 1), MAX(t.depth >> level, 1));
    NSUInteger row = size.width * bytes, image = row * size.height, length = image * size.depth;
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    uint8_t *to = buffer.contents;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (set >= 0) {
        for (NSUInteger i = 0; i < length; i++)
            to[i] = (uint8_t)(i * 31 + i / 256 * 7 + (NSUInteger)set * 101 + 11);
        [blit copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:size
                   toTexture:t destinationSlice:slice destinationLevel:level destinationOrigin:MTLOriginMake(0, 0, 0)];
    } else {
        [blit copyFromTexture:t sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:size
                     toBuffer:buffer destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:image];
    }
    [blit endEncoding];
    run(cb, set >= 0 ? "fill" : "read back");
    return buffer;
}

static void shapes(void) {
    for (size_t i = 0; i < sizeof CASE / sizeof *CASE; i++) {
        Shape s = CASE[i];
        id<MTLTexture> into = shape_texture(s.format, s.into), from = into;
        shape_bytes(into, s.slice, s.level, s.bytes, 0);
        if (s.from[0]) {
            from = shape_texture(s.format, s.from);
            shape_bytes(from, 0, 0, s.bytes, 1);
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:from
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(s.size[0], s.size[1], s.size[2])
                    toTexture:into
             destinationSlice:s.slice
             destinationLevel:s.level
            destinationOrigin:MTLOriginMake(s.at[0], s.at[1], s.at[2])];
        [blit endEncoding];
        run(cb, s.site);
        id<MTLBuffer> got = shape_bytes(into, s.slice, s.level, s.bytes, -1);
        uint64_t hash = 0xcbf29ce484222325ull;
        for (NSUInteger k = 0; k < got.length; k++)
            hash = (hash ^ ((const uint8_t *)got.contents)[k]) * 0x100000001b3ull;
        printf("%-32s %6lu bytes, fnv %016llx\n", s.site, (unsigned long)got.length, (unsigned long long)hash);
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IONBF, 0);
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        printf("%s, %s, MTL_DEBUG_LAYER %s\n", device.name.UTF8String,
               [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String,
               getenv("MTL_DEBUG_LAYER") ?: "unset");
        if (argc > 1 && strcmp(argv[1], "case") == 0) {
            shapes();
            return 0;
        }
        strips();
        images();
        int n = argc > 1 ? atoi(argv[1]) : 40;
        const MTLTextureType types[] = {MTLTextureType2D, MTLTextureType2DArray, MTLTextureTypeCube,
                                        MTLTextureType3D};
        for (const char *past = "dmsbo"; *past; past++)
            for (size_t f = 0; f < sizeof FORMATS / sizeof *FORMATS; f++) {
                BOOL plain = FORMATS[f].samples == 1;
                BOOL depth = FORMATS[f].format >= MTLPixelFormatDepth16Unorm && FORMATS[f].format < 300;
                for (size_t t = 0; t < (plain ? 4 : 1); t++) {
                    if (types[t] == MTLTextureType3D && (depth || FORMATS[f].block > 1))
                        continue;
                    sweep(FORMATS[f], types[t], MTLStorageModePrivate, *past, n);
                    if (plain && !depth)
                        sweep(FORMATS[f], types[t], MTLStorageModeShared, *past, n);
                }
            }
    }
    return 0;
}
