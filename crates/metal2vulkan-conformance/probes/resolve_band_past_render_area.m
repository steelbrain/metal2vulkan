// Whether Metal's MultisampleResolve writes the resolve texture past the pass's render area
// (`renderTargetWidth` and `renderTargetHeight`), where the runtime's Vulkan render area is the
// Metal one rounded up to 32 texels a side.
//
// ONE CASE PER PROCESS, chosen on the command line, run once under MTL_DEBUG_LAYER=1 and once
// without it. The attachment is a 600x600 4-sample BGRA8Unorm colour texture (RenderTarget,
// Private); the resolve texture a 600x600 1-sample BGRA8Unorm 2D texture (RenderTarget |
// ShaderRead, Private), whose bytes a blit from a Shared buffer first sets to 0xee. A first pass
// over the whole 600x600 clears the attachment to (0.25, 0.5, 0.75, 1.0) and stores it. The
// case's pass draws nothing and resolves the attachment into the resolve texture
// (MultisampleResolve):
//
//   load    loads the attachment, render area 300x300
//   clear   clears the attachment to (1.0, 0.0, 0.0, 1.0), render area 300x300
//   full    loads the attachment, no render area set (the control: all 600x600 resolve)
//
// Read back by a blit into a Shared buffer (BGRA bytes, rows tight), the case prints the command
// buffers' status and error, and for three regions how many texels changed from 0xee: the area
// (x and y below 300), the band (x and y below 320, not in the area) and the rest (x or y at 320
// or past). It prints the texels at (0, 0), (310, 0), (0, 310), (310, 310), (330, 0) and
// (599, 599).
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation \
//       -o resolve_band_past_render_area resolve_band_past_render_area.m
//   for c in load clear full; do
//     MTL_DEBUG_LAYER=1 ./resolve_band_past_render_area $c
//     env -u MTL_DEBUG_LAYER ./resolve_band_past_render_area $c
//   done
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1, job m3-max-83924; the same with and without the
// layer, every command buffer completed without an error):
//
//   load    area 90000 of 90000, band 12400 of 12400, rest 0 of 257600 changed: the loaded
//           clear (BGRA bf 80 40 ff) to 320 a side, 0xee past it
//   clear   every texel of all three regions changed, to the clear (BGRA 00 00 ff ff)
//   full    every texel of all three regions changed, to the loaded clear

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static const NSUInteger SIDE = 600;
static const NSUInteger AREA = 300;
static const NSUInteger BAND = 320;

static id<MTLTexture> texture(id<MTLDevice> device, NSUInteger samples, MTLTextureUsage usage) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    d.pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.width = SIDE;
    d.height = SIDE;
    d.sampleCount = samples;
    d.usage = usage;
    d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}

static void finish(const char *name, const char *what, id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    printf("%s: %s: status %ld, error %s\n", name, what, (long)cb.status,
           cb.error ? cb.error.description.UTF8String : "none");
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 2) {
            printf("usage: resolve_band_past_render_area CASE\n");
            return 2;
        }
        const char *name = argv[1];
        BOOL load = strcmp(name, "load") == 0 || strcmp(name, "full") == 0;
        BOOL area = strcmp(name, "full") != 0;
        if (!load && strcmp(name, "clear") != 0) {
            printf("no case %s\n", name);
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        printf("%s: device %s\n", name, device.name.UTF8String);
        id<MTLTexture> msaa = texture(device, 4, MTLTextureUsageRenderTarget);
        id<MTLTexture> resolve =
            texture(device, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        const NSUInteger row = SIDE * 4;
        id<MTLBuffer> bytes = [device newBufferWithLength:row * SIDE
                                                  options:MTLResourceStorageModeShared];
        memset(bytes.contents, 0xee, bytes.length);
        id<MTLCommandQueue> queue = [device newCommandQueue];

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> fill = [cb blitCommandEncoder];
        [fill copyFromBuffer:bytes
                   sourceOffset:0
              sourceBytesPerRow:row
            sourceBytesPerImage:row * SIDE
                     sourceSize:MTLSizeMake(SIDE, SIDE, 1)
                      toTexture:resolve
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [fill endEncoding];
        MTLRenderPassDescriptor *first = [MTLRenderPassDescriptor renderPassDescriptor];
        first.colorAttachments[0].texture = msaa;
        first.colorAttachments[0].loadAction = MTLLoadActionClear;
        first.colorAttachments[0].storeAction = MTLStoreActionStore;
        first.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
        [[cb renderCommandEncoderWithDescriptor:first] endEncoding];
        finish(name, "fill and first pass", cb);

        cb = [queue commandBuffer];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = msaa;
        pass.colorAttachments[0].resolveTexture = resolve;
        pass.colorAttachments[0].loadAction = load ? MTLLoadActionLoad : MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(1.0, 0.0, 0.0, 1.0);
        pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        if (area) {
            pass.renderTargetWidth = AREA;
            pass.renderTargetHeight = AREA;
        }
        id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:pass];
        printf("%s: encoder %s\n", name, encoder ? "made" : "not made");
        [encoder endEncoding];
        id<MTLBlitCommandEncoder> read = [cb blitCommandEncoder];
        [read copyFromTexture:resolve
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(SIDE, SIDE, 1)
                            toBuffer:bytes
                   destinationOffset:0
              destinationBytesPerRow:row
            destinationBytesPerImage:row * SIDE];
        [read endEncoding];
        finish(name, "case pass and read back", cb);

        const uint8_t *texels = bytes.contents;
        NSUInteger changed[3] = {0, 0, 0};
        for (NSUInteger y = 0; y < SIDE; y++) {
            for (NSUInteger x = 0; x < SIDE; x++) {
                const uint8_t *t = texels + y * row + x * 4;
                BOOL kept = t[0] == 0xee && t[1] == 0xee && t[2] == 0xee && t[3] == 0xee;
                NSUInteger region = (x < AREA && y < AREA) ? 0 : (x < BAND && y < BAND) ? 1 : 2;
                changed[region] += kept ? 0 : 1;
            }
        }
        printf("%s: changed texels: area %lu of %lu, band %lu of %lu, rest %lu of %lu\n", name,
               (unsigned long)changed[0], (unsigned long)(AREA * AREA),
               (unsigned long)changed[1], (unsigned long)(BAND * BAND - AREA * AREA),
               (unsigned long)changed[2], (unsigned long)(SIDE * SIDE - BAND * BAND));
        const NSUInteger at[6][2] = {{0, 0}, {310, 0}, {0, 310}, {310, 310}, {330, 0}, {599, 599}};
        for (int i = 0; i < 6; i++) {
            const uint8_t *t = texels + at[i][1] * row + at[i][0] * 4;
            printf("%s: texel (%lu, %lu) BGRA %02x %02x %02x %02x\n", name, (unsigned long)at[i][0],
                   (unsigned long)at[i][1], t[0], t[1], t[2], t[3]);
        }
    }
    return 0;
}
