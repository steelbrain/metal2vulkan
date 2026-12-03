// Whether a Metal blit copy gives the source's bytes from before the copy where its source and its
// destination are two resources over one memory: a texture placed in a placement heap and another
// resource of the heap placed over its bytes, and an IOSurface plane's texture and a no-copy buffer
// over the surface's own bytes.
//
// The runtime refuses the first (`Gap::OverlappingCopy`: a heap texture's texels lie as the device
// chooses, so no cut of Vulkan copy commands keeps one command's source and destination apart),
// and copies the second a row at a time from the source as it was before the copy. MTLHeap.h of a
// placement heap's resources: "Any resources that exist in this heap at overlapping half-open
// range [offset, offset + requiredSize) are implicitly aliased with the new resource."
//
// Cases, one a process, ROUNDS (8) rounds each, each round with words of its own:
//
//   heap-<mode>-b2t    a buffer and a 64x64 RGBA8Unorm texture, both at offset 0 of a placement
//                      heap: the buffer is written (a blit from a Shared buffer), then copied
//                      whole into the texture, which is then read out
//   heap-<mode>-t2b    the texture is written, then copied whole into the buffer, which is read out
//   heap-<mode>-t2t    two such textures at offset 0: the first is written, then copied whole into
//                      the second, which is read out
//   heap-private-<shape>-apart
//                      controls: the second resource placed past the first's bytes
//   tex-shift          two such textures in a Private placement heap, the second one texture
//                      alignment on: `copyFromTexture:toTexture:` from the first to the second
//   tex-half           the second half the texture's bytes on (rounded up to the alignment)
//   tex-region         both at 0: the region method (`copyFromTexture:sourceSlice:...`) over the
//                      whole level
//   tex-region-half    the region method over the whole level, the second half the bytes on
//   tex-region-part    both at 0: the region method, texels (0, 0) to (31, 31) into (32, 32)
//   tex-inplace-to     a heap texture at 0 and a linear texture over a heap buffer at 0
//                      (`newTextureWithDescriptor:offset:bytesPerRow:`): `copyFromTexture:toTexture:`
//                      from the heap texture to the linear one
//   tex-inplace-from   the same, from the linear texture to the heap texture
//   buf-alias-<way>-<n>
//                      two buffers at offset 0 of a Private placement heap, 64 KiB and 4 KiB more
//                      each: `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:` of
//                      64 KiB from the first to the second, the destination <n> bytes past the
//                      source (`up`) or the source <n> bytes past the destination (`down`)
//   buf-one-up-4       control: one such buffer into itself, the destination 4 bytes past the
//                      source, which Apple's page for the copy allows only where the size is less
//                      than the offsets' distance
//   surface-in-up      a 64x16 BGRA8Unorm IOSurface's plane texture and a no-copy buffer over the
//                      surface's bytes: buffer rows 1-15 into texture rows 0-14
//   surface-in-down    buffer rows 0-14 into texture rows 1-15
//   surface-in-right   texels 0-55 of each buffer row into texels 8-63 of the texture's
//   surface-out-up     texture rows 1-15 into buffer rows 0-14
//   surface-out-down   texture rows 0-14 into buffer rows 1-15
//   surface-out-right  texels 0-55 of each texture row into texels 8-63 of the buffer's
//
// <mode> is the heap's storage mode, `private` or `shared`. Every resource is tracked. Each step is
// a command buffer of its own, waited for, so the copy is one blit command alone.
//
// Each heap round prints how many of the destination's 32-bit words hold the source's word from
// before the copy ("source") and how many do not ("other"), with the destination's FNV-1a 64. Each
// surface round prints, over the destination region, how many words hold the source's word from
// before the copy ("source"), the word a copy of texels in place front to back would leave
// ("forward"), back to front ("backward"), or none of them ("other"), and how many words outside
// the region changed ("outside"). Each case ends with `SUMMARY <case> whole <n> of <ROUNDS>`: the
// rounds whose every destination word was the source's.
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//       -o overlapping_alias_copies overlapping_alias_copies.m
//   for c in $(./overlapping_alias_copies --list); do
//     ./overlapping_alias_copies $c; MTL_DEBUG_LAYER=1 ./overlapping_alias_copies $c
//   done
//
// Every case prints `DEVICE <name> / RELEASE <os>`, then `CASE <case>`, `READ` lines, and `DONE
// <case>`. A case whose process Metal ends prints no `DONE`, and its exit status is the reading.
//
// WHAT IT MEASURED: on an Apple M3 Max, macOS 27.0.1 (26A434), jobs m3-max-81486 (heap-*,
// surface-*) and m3-max-81493 (tex-*). The texture's heap footprint was 16512 bytes at an
// alignment of 128.
//
// - With the API validation off, every case gave the source's words from before the copy in 8 of
//   8 rounds, including the aliases at 0, 128 and 8320 bytes apart. The surface cases also left
//   no word outside the region changed.
// - With MTL_DEBUG_LAYER=1, these cases end the process (status 134) at the copy:
//   - heap-{private,shared}-{b2t,t2b}, tex-region, tex-region-half and tex-region-part:
//     "validateResourceAliasing:332: failed assertion `blitting between aliasing resources is
//     defined on a placement heap only when using a blit method copying entire texture surfaces,
//     or when copying between buffers.'"
//   - tex-inplace-to and tex-inplace-from: "validateResourceAliasing:332: failed assertion
//     `blitting between aliasing resources is defined on a placement heap only when both textures
//     are linear and have the same bufferBytesPerRow value.'"
// - Under validation, the other cases run to the end with the same words: heap-*-t2t, tex-shift
//   and tex-half (copyFromTexture:toTexture:), the -apart controls, and every surface-* case.
// - Job m3-max-81544 (buf-*): with the API validation off, every case gave memmove's bytes in 8 of
//   8 rounds, buf-one-up-4 too. With MTL_DEBUG_LAYER=1, buf-one-up-4 runs to the end with the same
//   bytes, and every buf-alias-* case ends the process (status 134) inside the layer's own
//   aliasing check, "-[MTLDebugBuffer width]: unrecognized selector sent to instance",
//   from `validateResourceAliasing` under `-[MTLDebugBlitCommandEncoder
//   copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:]`: the layer's fault, not a
//   refusal; its assertion text above names copies between buffers among the defined ones.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    ROUNDS = 8,
    SIDE = 64,
    ROW = SIDE * 4,
    TEXELS = SIDE * SIDE,
    SURFACE_WIDTH = 64,
    SURFACE_HEIGHT = 16,
    SURFACE_PITCH = 256,
    SHIFT = 8,
};

static id<MTLDevice> gDevice = nil;
static id<MTLCommandQueue> gQueue = nil;

static const char *kCases[] = {
    "heap-private-b2t",       "heap-private-t2b",       "heap-private-t2t",
    "heap-shared-b2t",        "heap-shared-t2b",        "heap-shared-t2t",
    "heap-private-b2t-apart", "heap-private-t2b-apart", "heap-private-t2t-apart",
    "tex-shift",              "tex-half",               "tex-region",
    "tex-region-half",        "tex-region-part",        "tex-inplace-to",
    "tex-inplace-from",
    "buf-alias-up-4",         "buf-alias-down-4",       "buf-alias-up-4096",
    "buf-alias-down-4096",    "buf-one-up-4",
    "surface-in-up",          "surface-in-down",        "surface-in-right",
    "surface-out-up",         "surface-out-down",       "surface-out-right",
};

static NSUInteger round_up(NSUInteger value, NSUInteger multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

static uint64_t fnv(const uint8_t *bytes, size_t len) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; i++) {
        h ^= bytes[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

/// Commits `cb`, waits for it, and prints its status where it did not complete.
static void run(id<MTLCommandBuffer> cb, const char *step) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("READ step %s status %ld error %s\n", step, (long)cb.status,
               cb.error ? cb.error.localizedDescription.UTF8String : "none");
        fflush(stdout);
    }
}

// ---- heap cases ----------------------------------------------------------------------------

static int heap_case(MTLStorageMode mode, const char *shape, BOOL apart, const char *name) {
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:SIDE
                                                          height:SIDE
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = mode;
    td.hazardTrackingMode = MTLHazardTrackingModeTracked;
    MTLResourceOptions bo =
        (mode == MTLStorageModePrivate ? MTLResourceStorageModePrivate
                                       : MTLResourceStorageModeShared) |
        MTLResourceHazardTrackingModeTracked;
    MTLSizeAndAlign ts = [gDevice heapTextureSizeAndAlignWithDescriptor:td];
    NSUInteger blen = ts.size;
    MTLSizeAndAlign bs = [gDevice heapBufferSizeAndAlignWithLength:blen options:bo];
    NSUInteger align = MAX(ts.align, bs.align);
    NSUInteger span = MAX(ts.size, bs.size);
    NSUInteger second = apart ? round_up(span, align) : 0;
    printf("READ texture_size %lu texture_align %lu buffer_size %lu buffer_align %lu second_at %lu\n",
           (unsigned long)ts.size, (unsigned long)ts.align, (unsigned long)bs.size,
           (unsigned long)bs.align, (unsigned long)second);

    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = mode;
    hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hd.size = round_up(second + span, 1u << 16) + (1u << 16);
    id<MTLHeap> heap = [gDevice newHeapWithDescriptor:hd];
    if (!heap) {
        printf("READ heap nil\n");
        return 2;
    }
    BOOL b2t = strcmp(shape, "b2t") == 0, t2b = strcmp(shape, "t2b") == 0;
    BOOL t2t = strcmp(shape, "t2t") == 0;
    // The first resource at 0, the second at `second`: the texture first for t2b and t2t, the
    // buffer first for b2t.
    id<MTLTexture> texture = [heap newTextureWithDescriptor:td offset:(b2t ? second : 0)];
    id<MTLBuffer> buffer =
        (b2t || t2b) ? [heap newBufferWithLength:blen options:bo offset:(b2t ? 0 : second)] : nil;
    id<MTLTexture> texture2 = t2t ? [heap newTextureWithDescriptor:td offset:second] : nil;
    if (!texture || ((b2t || t2b) && !buffer) || (t2t && !texture2)) {
        printf("READ resource nil texture %d buffer %d texture2 %d\n", texture != nil,
               buffer != nil, texture2 != nil);
        return 2;
    }
    id<MTLBuffer> src = [gDevice newBufferWithLength:TEXELS * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [gDevice newBufferWithLength:TEXELS * 4 options:MTLResourceStorageModeShared];
    MTLSize whole = MTLSizeMake(SIDE, SIDE, 1);
    MTLOrigin zero = MTLOriginMake(0, 0, 0);
    int wholeRounds = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        uint32_t *words = (uint32_t *)src.contents;
        for (uint32_t i = 0; i < TEXELS; i++) words[i] = 0x80000000u | (round << 16) | i;
        memset(out.contents, 0xEE, TEXELS * 4);

        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (b2t) {
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:buffer destinationOffset:0
                            size:TEXELS * 4];
        } else {
            [blit copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:ROW
                sourceBytesPerImage:ROW * SIDE sourceSize:whole toTexture:texture
                   destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
        }
        [blit endEncoding];
        run(cb, "write");

        cb = [gQueue commandBuffer];
        blit = [cb blitCommandEncoder];
        if (b2t) {
            [blit copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:ROW
                sourceBytesPerImage:ROW * SIDE sourceSize:whole toTexture:texture
                   destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
        } else if (t2b) {
            [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:zero
                       sourceSize:whole toBuffer:buffer destinationOffset:0
           destinationBytesPerRow:ROW destinationBytesPerImage:ROW * SIDE];
        } else {
            [blit copyFromTexture:texture toTexture:texture2];
        }
        [blit endEncoding];
        run(cb, "copy");

        cb = [gQueue commandBuffer];
        blit = [cb blitCommandEncoder];
        if (t2b) {
            [blit copyFromBuffer:buffer sourceOffset:0 toBuffer:out destinationOffset:0
                            size:TEXELS * 4];
        } else {
            [blit copyFromTexture:(b2t ? texture : texture2) sourceSlice:0 sourceLevel:0
                     sourceOrigin:zero sourceSize:whole toBuffer:out destinationOffset:0
           destinationBytesPerRow:ROW destinationBytesPerImage:ROW * SIDE];
        }
        [blit endEncoding];
        run(cb, "read");

        const uint32_t *got = (const uint32_t *)out.contents;
        int source = 0, other = 0, first = -1;
        for (int i = 0; i < TEXELS; i++) {
            if (got[i] == words[i]) {
                source++;
            } else {
                other++;
                if (first < 0) first = i;
            }
        }
        printf("READ %s round %u source %d other %d", name, round, source, other);
        if (first >= 0) printf(" first_other %d word 0x%08x", first, got[first]);
        printf(" fnv %016llx\n", (unsigned long long)fnv(out.contents, TEXELS * 4));
        fflush(stdout);
        if (other == 0) wholeRounds++;
    }
    printf("SUMMARY %s whole %d of %d\n", name, wholeRounds, ROUNDS);
    return 0;
}

// ---- texture to texture in a Private placement heap ---------------------------------------

/// How a `tex-*` case copies: `copyFromTexture:toTexture:` (`WHOLE`), or the region method over
/// the whole level (`REGION_WHOLE`) or over its 32 x 32 texels at (0, 0) into (32, 32)
/// (`REGION_PART`).
typedef enum { WHOLE, REGION_WHOLE, REGION_PART } Method;

/// The second texture at `at` (`0`, `1` the texture alignment, `2` half the texture's bytes rounded
/// up to it); `inPlace` 1 where the destination, 2 where the source, is a linear texture over a heap
/// buffer at offset 0 (`newTextureWithDescriptor:offset:bytesPerRow:`) instead of a heap texture.
static int tex_case(int at, Method method, int inPlace, const char *name) {
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:SIDE
                                                          height:SIDE
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeTracked;
    MTLResourceOptions bo = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked;
    MTLSizeAndAlign ts = [gDevice heapTextureSizeAndAlignWithDescriptor:td];
    NSUInteger second = at == 0 ? 0 : at == 1 ? ts.align : round_up(ts.size / 2, ts.align);
    printf("READ texture_size %lu texture_align %lu second_at %lu linear_align %lu\n",
           (unsigned long)ts.size, (unsigned long)ts.align, (unsigned long)second,
           (unsigned long)[gDevice minimumLinearTextureAlignmentForPixelFormat:td.pixelFormat]);
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hd.size = round_up(second + ts.size, 1u << 16) + (1u << 16);
    id<MTLHeap> heap = [gDevice newHeapWithDescriptor:hd];
    id<MTLTexture> first = [heap newTextureWithDescriptor:td offset:0];
    id<MTLTexture> other = nil;
    id<MTLBuffer> under = nil;
    if (inPlace) {
        under = [heap newBufferWithLength:ts.size options:bo offset:second];
        other = [under newTextureWithDescriptor:td offset:0 bytesPerRow:ROW];
    } else {
        other = [heap newTextureWithDescriptor:td offset:second];
    }
    if (!heap || !first || !other) {
        printf("READ resource nil heap %d first %d other %d\n", heap != nil, first != nil,
               other != nil);
        return 2;
    }
    id<MTLTexture> source = inPlace == 2 ? other : first;
    id<MTLTexture> destination = inPlace == 2 ? first : other;
    id<MTLBuffer> src = [gDevice newBufferWithLength:TEXELS * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [gDevice newBufferWithLength:TEXELS * 4 options:MTLResourceStorageModeShared];
    MTLSize whole = MTLSizeMake(SIDE, SIDE, 1);
    MTLOrigin zero = MTLOriginMake(0, 0, 0);
    int half = SIDE / 2, wholeRounds = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        uint32_t *words = (uint32_t *)src.contents;
        for (uint32_t i = 0; i < TEXELS; i++) words[i] = 0x80000000u | (round << 16) | i;
        memset(out.contents, 0xEE, TEXELS * 4);

        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:ROW
            sourceBytesPerImage:ROW * SIDE sourceSize:whole toTexture:source
               destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
        [blit endEncoding];
        run(cb, "write");

        cb = [gQueue commandBuffer];
        blit = [cb blitCommandEncoder];
        if (method == WHOLE) {
            [blit copyFromTexture:source toTexture:destination];
        } else {
            BOOL part = method == REGION_PART;
            [blit copyFromTexture:source sourceSlice:0 sourceLevel:0 sourceOrigin:zero
                       sourceSize:(part ? MTLSizeMake(half, half, 1) : whole)
                        toTexture:destination destinationSlice:0 destinationLevel:0
                destinationOrigin:(part ? MTLOriginMake(half, half, 0) : zero)];
        }
        [blit endEncoding];
        run(cb, "copy");

        cb = [gQueue commandBuffer];
        blit = [cb blitCommandEncoder];
        [blit copyFromTexture:destination sourceSlice:0 sourceLevel:0 sourceOrigin:zero
                   sourceSize:whole toBuffer:out destinationOffset:0
       destinationBytesPerRow:ROW destinationBytesPerImage:ROW * SIDE];
        [blit endEncoding];
        run(cb, "read");

        const uint32_t *got = (const uint32_t *)out.contents;
        int source_words = 0, other_words = 0, region = 0, firstOther = -1;
        for (int y = 0; y < SIDE; y++) {
            for (int x = 0; x < SIDE; x++) {
                int i = y * SIDE + x, from = i;
                if (method == REGION_PART) {
                    if (x < half || y < half) continue;
                    from = (y - half) * SIDE + (x - half);
                }
                region++;
                if (got[i] == words[from]) {
                    source_words++;
                } else {
                    other_words++;
                    if (firstOther < 0) firstOther = i;
                }
            }
        }
        printf("READ %s round %u region %d source %d other %d", name, round, region, source_words,
               other_words);
        if (firstOther >= 0) printf(" first_other %d word 0x%08x", firstOther, got[firstOther]);
        printf(" fnv %016llx\n", (unsigned long long)fnv(out.contents, TEXELS * 4));
        fflush(stdout);
        if (other_words == 0) wholeRounds++;
    }
    printf("SUMMARY %s whole %d of %d\n", name, wholeRounds, ROUNDS);
    return 0;
}

// ---- buffer to buffer in a Private placement heap ------------------------------------------

/// A copy of 64 KiB between two buffers at offset 0 of a placement heap (one buffer where `one`),
/// the destination `shift` bytes past the source (before it where negative). A third buffer over
/// the same bytes writes them first and reads them after; each round prints how many of the bytes
/// the copy's two ranges cover hold memmove's answer ("source") and how many do not ("other").
static int buf_case(long shift, BOOL one, const char *name) {
    enum { SIZE = 64 << 10, MORE = 4 << 10, SPAN = SIZE + MORE };
    MTLResourceOptions bo = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked;
    MTLSizeAndAlign bs = [gDevice heapBufferSizeAndAlignWithLength:SPAN options:bo];
    printf("READ buffer_size %lu buffer_align %lu\n", (unsigned long)bs.size,
           (unsigned long)bs.align);
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hd.size = round_up(bs.size, 1u << 16) + (1u << 16);
    id<MTLHeap> heap = [gDevice newHeapWithDescriptor:hd];
    id<MTLBuffer> whole = [heap newBufferWithLength:SPAN options:bo offset:0];
    id<MTLBuffer> first = [heap newBufferWithLength:SPAN options:bo offset:0];
    id<MTLBuffer> second = one ? first : [heap newBufferWithLength:SPAN options:bo offset:0];
    if (!heap || !whole || !first || !second) {
        printf("READ resource nil\n");
        return 2;
    }
    id<MTLBuffer> src = [gDevice newBufferWithLength:SPAN options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [gDevice newBufferWithLength:SPAN options:MTLResourceStorageModeShared];
    NSUInteger from = shift < 0 ? (NSUInteger)-shift : 0, to = shift < 0 ? 0 : (NSUInteger)shift;
    uint8_t *want = malloc(SPAN);
    int wholeRounds = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        uint8_t *bytes = (uint8_t *)src.contents;
        for (uint32_t i = 0; i < SPAN; i++) bytes[i] = (uint8_t)(i * 131u + i / 251u + round * 17u);
        memcpy(want, bytes, SPAN);
        memmove(want + to, want + from, SIZE);
        memset(out.contents, 0xEE, SPAN);

        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:0 toBuffer:whole destinationOffset:0 size:SPAN];
        [blit endEncoding];
        run(cb, "write");

        cb = [gQueue commandBuffer];
        blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:first sourceOffset:from toBuffer:second destinationOffset:to size:SIZE];
        [blit endEncoding];
        run(cb, "copy");

        cb = [gQueue commandBuffer];
        blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:whole sourceOffset:0 toBuffer:out destinationOffset:0 size:SPAN];
        [blit endEncoding];
        run(cb, "read");

        const uint8_t *got = (const uint8_t *)out.contents;
        int source = 0, other = 0;
        long firstOther = -1;
        for (long i = 0; i < SPAN; i++) {
            if (got[i] == want[i]) {
                source++;
            } else {
                other++;
                if (firstOther < 0) firstOther = i;
            }
        }
        printf("READ %s round %u source %d other %d", name, round, source, other);
        if (firstOther >= 0)
            printf(" first_other %ld byte 0x%02x want 0x%02x", firstOther, got[firstOther],
                   want[firstOther]);
        printf(" fnv %016llx\n", (unsigned long long)fnv(out.contents, SPAN));
        fflush(stdout);
        if (other == 0) wholeRounds++;
    }
    free(want);
    printf("SUMMARY %s whole %d of %d\n", name, wholeRounds, ROUNDS);
    return 0;
}

// ---- surface cases -------------------------------------------------------------------------

/// A copy of `w` by `h` texels from `(sx, sy)` to `(dx, dy)` on the plane's grid of words, done
/// in place one word at a time, front to back (`forward`) or back to front.
static void in_place(uint32_t *grid, int pitchWords, int sx, int sy, int dx, int dy, int w, int h,
                     BOOL forward) {
    for (int k = 0; k < w * h; k++) {
        int i = forward ? k : w * h - 1 - k;
        int x = i % w, y = i / w;
        grid[(dy + y) * pitchWords + dx + x] = grid[(sy + y) * pitchWords + sx + x];
    }
}

static int surface_case(const char *shape, const char *name) {
    NSDictionary *props = @{
        (__bridge NSString *)kIOSurfaceWidth : @(SURFACE_WIDTH),
        (__bridge NSString *)kIOSurfaceHeight : @(SURFACE_HEIGHT),
        (__bridge NSString *)kIOSurfaceBytesPerElement : @4,
        (__bridge NSString *)kIOSurfaceBytesPerRow : @(SURFACE_PITCH),
        (__bridge NSString *)kIOSurfacePixelFormat : @((uint32_t)'BGRA'),
    };
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!surface) {
        printf("READ surface nil\n");
        return 2;
    }
    uint8_t *base = (uint8_t *)IOSurfaceGetBaseAddress(surface);
    size_t alloc = IOSurfaceGetAllocSize(surface), pitch = IOSurfaceGetBytesPerRow(surface);
    size_t page = (size_t)getpagesize();
    printf("READ surface alloc %zu pitch %zu base_page_offset %zu page %zu\n", alloc, pitch,
           (size_t)((uintptr_t)base % page), page);
    if ((uintptr_t)base % page != 0 || pitch % 4 != 0) {
        printf("READ skipped: the surface's bytes take no no-copy buffer\n");
        return 2;
    }
    id<MTLBuffer> buffer = [gDevice
        newBufferWithBytesNoCopy:base
                          length:round_up(alloc, page)
                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked
                     deallocator:nil];
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:SURFACE_WIDTH
                                                          height:SURFACE_HEIGHT
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModeShared;
    td.hazardTrackingMode = MTLHazardTrackingModeTracked;
    id<MTLTexture> texture = [gDevice newTextureWithDescriptor:td iosurface:surface plane:0];
    if (!buffer || !texture) {
        printf("READ resource nil buffer %d texture %d\n", buffer != nil, texture != nil);
        return 2;
    }
    BOOL into = strncmp(shape, "in-", 3) == 0;
    const char *move = shape + (into ? 3 : 4);
    int sx = 0, sy = 0, dx = 0, dy = 0, w = SURFACE_WIDTH, h = SURFACE_HEIGHT;
    if (strcmp(move, "up") == 0) {
        sy = 1;
        h -= 1;
    } else if (strcmp(move, "down") == 0) {
        dy = 1;
        h -= 1;
    } else {
        dx = SHIFT;
        w -= SHIFT;
    }
    int pitchWords = (int)(pitch / 4);
    size_t bytes = pitch * SURFACE_HEIGHT;
    uint32_t *before = malloc(bytes), *expect = malloc(bytes), *forward = malloc(bytes),
             *backward = malloc(bytes);
    int wholeRounds = 0;
    for (uint32_t round = 0; round < ROUNDS; round++) {
        IOSurfaceLock(surface, 0, NULL);
        uint32_t *grid = (uint32_t *)base;
        for (int y = 0; y < SURFACE_HEIGHT; y++)
            for (int x = 0; x < pitchWords; x++)
                grid[y * pitchWords + x] = 0xC0000000u | (round << 16) | ((uint32_t)y << 8) |
                                           (uint32_t)x;
        memcpy(before, grid, bytes);
        IOSurfaceUnlock(surface, 0, NULL);
        memcpy(expect, before, bytes);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                expect[(dy + y) * pitchWords + dx + x] = before[(sy + y) * pitchWords + sx + x];
        memcpy(forward, before, bytes);
        in_place(forward, pitchWords, sx, sy, dx, dy, w, h, YES);
        memcpy(backward, before, bytes);
        in_place(backward, pitchWords, sx, sy, dx, dy, w, h, NO);

        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (into) {
            [blit copyFromBuffer:buffer sourceOffset:(NSUInteger)(sy * pitch + sx * 4)
                 sourceBytesPerRow:pitch sourceBytesPerImage:pitch * h
                        sourceSize:MTLSizeMake(w, h, 1) toTexture:texture destinationSlice:0
                  destinationLevel:0 destinationOrigin:MTLOriginMake(dx, dy, 0)];
        } else {
            [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0
                       sourceOrigin:MTLOriginMake(sx, sy, 0) sourceSize:MTLSizeMake(w, h, 1)
                           toBuffer:buffer destinationOffset:(NSUInteger)(dy * pitch + dx * 4)
             destinationBytesPerRow:pitch destinationBytesPerImage:pitch * h];
        }
        [blit endEncoding];
        run(cb, "copy");

        IOSurfaceLock(surface, kIOSurfaceLockReadOnly, NULL);
        const uint32_t *got = (const uint32_t *)base;
        int source = 0, fwd = 0, bwd = 0, other = 0, outside = 0, first = -1;
        for (int y = 0; y < SURFACE_HEIGHT; y++) {
            for (int x = 0; x < pitchWords; x++) {
                int i = y * pitchWords + x;
                BOOL inRegion = y >= dy && y < dy + h && x >= dx && x < dx + w;
                if (!inRegion) {
                    outside += got[i] != before[i];
                    continue;
                }
                BOOL any = NO;
                if (got[i] == expect[i]) source++, any = YES;
                if (got[i] == forward[i]) fwd++, any = YES;
                if (got[i] == backward[i]) bwd++, any = YES;
                if (!any) {
                    other++;
                    if (first < 0) first = i;
                }
            }
        }
        printf("READ %s round %u region %d source %d forward %d backward %d other %d outside %d",
               name, round, w * h, source, fwd, bwd, other, outside);
        if (first >= 0) printf(" first_other %d word 0x%08x", first, got[first]);
        printf("\n");
        fflush(stdout);
        if (source == w * h && outside == 0) wholeRounds++;
        IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, NULL);
    }
    printf("SUMMARY %s whole %d of %d\n", name, wholeRounds, ROUNDS);
    free(before);
    free(expect);
    free(forward);
    free(backward);
    CFRelease(surface);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) {
            fprintf(stderr, "usage: %s <case> | --list\n", argv[0]);
            return 64;
        }
        if (strcmp(argv[1], "--list") == 0) {
            for (size_t i = 0; i < sizeof kCases / sizeof kCases[0]; i++) printf("%s\n", kCases[i]);
            return 0;
        }
        const char *name = argv[1];
        BOOL known = NO;
        for (size_t i = 0; i < sizeof kCases / sizeof kCases[0]; i++)
            known |= strcmp(kCases[i], name) == 0;
        if (!known) {
            fprintf(stderr, "unknown case %s\n", name);
            return 64;
        }
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        printf("DEVICE %s\n", gDevice.name.UTF8String);
        printf("RELEASE macOS %s\n",
               [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String);
        printf("CASE %s\n", name);
        fflush(stdout);
        int rc;
        if (strncmp(name, "heap-", 5) == 0) {
            MTLStorageMode mode = strncmp(name + 5, "private", 7) == 0 ? MTLStorageModePrivate
                                                                       : MTLStorageModeShared;
            const char *shape = name + 5 + (mode == MTLStorageModePrivate ? 8 : 7);
            char base[8] = {0};
            strncpy(base, shape, 3);
            rc = heap_case(mode, base, strstr(shape, "-apart") != NULL, name);
        } else if (strncmp(name, "buf-", 4) == 0) {
            BOOL one = strncmp(name, "buf-one-", 8) == 0;
            const char *way = name + (one ? 8 : 10);
            BOOL up = strncmp(way, "up-", 3) == 0;
            long n = atol(way + (up ? 3 : 5));
            rc = buf_case(up ? n : -n, one, name);
        } else if (strncmp(name, "tex-", 4) == 0) {
            const char *t = name + 4;
            if (strcmp(t, "shift") == 0) rc = tex_case(1, WHOLE, 0, name);
            else if (strcmp(t, "half") == 0) rc = tex_case(2, WHOLE, 0, name);
            else if (strcmp(t, "region") == 0) rc = tex_case(0, REGION_WHOLE, 0, name);
            else if (strcmp(t, "region-half") == 0) rc = tex_case(2, REGION_WHOLE, 0, name);
            else if (strcmp(t, "region-part") == 0) rc = tex_case(0, REGION_PART, 0, name);
            else if (strcmp(t, "inplace-to") == 0) rc = tex_case(0, WHOLE, 1, name);
            else rc = tex_case(0, WHOLE, 2, name);
        } else {
            rc = surface_case(name + 8, name);
        }
        printf("DONE %s\n", name);
        fflush(stdout);
        return rc;
    }
}
