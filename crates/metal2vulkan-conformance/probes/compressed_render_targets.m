// What Metal answers for a block-compressed texture made with `MTLTextureUsageRenderTarget`:
// whether the texture is made and the usage it answers, what a kernel reads and samples of its
// texels against a twin made for `ShaderRead` alone, and what a render pass that attaches it as
// colour attachment 0 does. The formats are `BC1_RGBA` and `ASTC_4x4_LDR`; `RGBA8Unorm` is the
// control. One shape per process, so a process that ends is attributable to the shape that ended
// it; every process prints the device and the release first.
//
// Build (no GPU needed):
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation \
//       -o compressed_render_targets compressed_render_targets.m
//
// Run each shape twice, once under the API validation layer with its reporting mode that lets the
// call run, and once without it:
//
//   MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=nslog ./compressed_render_targets <shape>
//   env -u MTL_DEBUG_LAYER ./compressed_render_targets <shape>
//   ./compressed_render_targets --list
//
// Shapes, each of `bc1`, `astc` and `rgba8` (16 x 16 texels, Shared):
//
//   make-<f>      a texture of usage ShaderRead | RenderTarget, and one of usage Unknown (0),
//                 each loaded with the format's blocks (`replaceRegion:`), beside a twin of
//                 ShaderRead alone: whether each is made, the usage it answers, and the FNV-1a 64
//                 of what a kernel's `read()` of every texel and a nearest `sample()` at every
//                 texel's centre answer, as `float4`s.
//   encoder-<f>   a render pass whose colour attachment 0 is a texture of usage
//                 ShaderRead | RenderTarget, cleared to (0.25, 0.5, 0.75, 1) and stored: whether
//                 `renderCommandEncoderWithDescriptor:` answers an encoder. The command buffer is
//                 never committed.
//   commit-rgba8  the control's pass, its encoder ended and its command buffer committed and
//                 waited for: the status, the error, and the FNV-1a 64 of the texture's bytes
//                 before and after (`getBytes:`). There is no commit shape of a compressed format:
//                 Metal's validation says such an attachment is not colour-renderable, so what
//                 the GPU would do with it is not defined, and the oracle does not run it.
//
// Every shape prints `DEVICE <name>`, `RELEASE <os>`, then `READ <key> <value>` lines, then
// `DONE <shape>`. A shape whose process Metal ends prints no `DONE`, and its exit status is the
// reading.
//
// WHAT IT MEASURED, Apple M3 Max, macOS 27.0.1 (Build 26A434), job m3-max-99665, every shape the
// same with the validation layer and without it except where said:
//
//   - make-bc1, make-astc, make-rgba8: every texture is made; usage ShaderRead answers 0x1,
//     ShaderRead | RenderTarget 0x5, and Unknown 0x17. For each format the three textures'
//     read() and sample() answer the same bytes (BC1 FNV a4659dfa3e5847c8, ASTC d23bfe4560095a25,
//     RGBA8Unorm 1e0dd65b772223b8), so RenderTarget changes no texel a shader reads. The layer
//     says nothing.
//   - encoder-bc1, encoder-astc: plain Metal makes the encoder and ends it. The layer reports
//     "RenderPass Descriptor Validation" and "PixelFormat MTLPixelFormatBC1_RGBA at color
//     attachment 0 is not color renderable" (MTLPixelFormatASTC_4x4_LDR for the ASTC shape), and
//     in its reporting mode lets the call make the encoder.
//   - encoder-rgba8: the encoder is made, and the layer says nothing.
//   - commit-rgba8: status 4 (completed), no error, the texture's bytes the clear colour
//     (40 80 bf ff a texel).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static id<MTLDevice> gDevice = nil;
static id<MTLCommandQueue> gQueue = nil;

static const NSUInteger kSide = 16;

static void readv(const char *key, const char *fmt, ...) {
    printf("READ %s ", key);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
}

static NSString *kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void crt_read(texture2d<float, access::read> t [[texture(0)]],\n"
     "                     device float4 *out [[buffer(0)]],\n"
     "                     uint2 p [[thread_position_in_grid]]) {\n"
     "    out[p.y * 16 + p.x] = t.read(p);\n"
     "}\n"
     "kernel void crt_sample(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],\n"
     "                       device float4 *out [[buffer(0)]],\n"
     "                       uint2 p [[thread_position_in_grid]]) {\n"
     "    out[p.y * 16 + p.x] = t.sample(s, (float2(p) + 0.5) / 16.0);\n"
     "}\n";

static uint64_t fnv(const uint8_t *bytes, NSUInteger length) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (NSUInteger i = 0; i < length; i++) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

// A splitmix64 stream of bytes.
static void stream(uint64_t seed, uint8_t *out, NSUInteger n) {
    uint64_t state = seed;
    for (NSUInteger i = 0; i < n; i++) {
        state += 0x9e3779b97f4a7c15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        out[i] = (uint8_t)(z ^ (z >> 31));
    }
}

typedef struct {
    const char *name;
    MTLPixelFormat format;
    NSUInteger blockBytes;  // a 4 x 4 block's bytes, or a texel's for an uncompressed format
    NSUInteger blockSide;   // 4, or 1
} Format;

static const Format kFormats[] = {
    {"bc1", MTLPixelFormatBC1_RGBA, 8, 4},
    {"astc", MTLPixelFormatASTC_4x4_LDR, 16, 4},
    {"rgba8", MTLPixelFormatRGBA8Unorm, 4, 1},
};

// The bytes a row of blocks takes, and the rows.
static NSUInteger rowBytes(const Format *f) { return kSide / f->blockSide * f->blockBytes; }
static NSUInteger rows(const Format *f) { return kSide / f->blockSide; }

// The format's bytes: a seeded stream; for ASTC every other block an LDR void-extent block of
// (0x4000, 0x8000, 0xc000, 0xffff), so some blocks decode to a colour rather than the error colour.
static NSData *content(const Format *f) {
    NSUInteger length = rowBytes(f) * rows(f);
    NSMutableData *data = [NSMutableData dataWithLength:length];
    uint8_t *bytes = data.mutableBytes;
    stream(0x5eedc0de, bytes, length);
    if (f->format == MTLPixelFormatASTC_4x4_LDR) {
        static const uint8_t voidExtent[16] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                               0x00, 0x40, 0x00, 0x80, 0x00, 0xc0, 0xff, 0xff};
        for (NSUInteger b = 0; b < length / 16; b += 2) {
            memcpy(bytes + 16 * b, voidExtent, 16);
        }
    }
    return data;
}

static id<MTLTexture> makeTexture(const Format *f, MTLTextureUsage usage, BOOL load) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.textureType = MTLTextureType2D;
    d.pixelFormat = f->format;
    d.width = kSide;
    d.height = kSide;
    d.usage = usage;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [gDevice newTextureWithDescriptor:d];
    if (t != nil && load) {
        NSData *data = content(f);
        [t replaceRegion:MTLRegionMake2D(0, 0, kSide, kSide)
             mipmapLevel:0
               withBytes:data.bytes
             bytesPerRow:rowBytes(f)];
    }
    return t;
}

// What `entry` answers of every texel of `t`, as FNV-1a 64 of the `float4`s, and texel (5, 7).
static void readTexels(const char *key, id<MTLTexture> t, NSString *entry) {
    NSError *error = nil;
    id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:nil error:&error];
    id<MTLFunction> function = [library newFunctionWithName:entry];
    id<MTLComputePipelineState> state = [gDevice newComputePipelineStateWithFunction:function
                                                                               error:&error];
    if (state == nil) {
        readv(key, "no pipeline: %s", error.description.UTF8String);
        return;
    }
    NSUInteger length = kSide * kSide * 16;
    id<MTLBuffer> out = [gDevice newBufferWithLength:length options:MTLResourceStorageModeShared];
    memset(out.contents, 0xab, length);
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = MTLSamplerMinMagFilterNearest;
    sd.magFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> sampler = [gDevice newSamplerStateWithDescriptor:sd];
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:state];
    [enc setTexture:t atIndex:0];
    [enc setSamplerState:sampler atIndex:0];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(kSide, kSide, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const float *v = (const float *)out.contents + 4 * (7 * kSide + 5);
    readv(key, "status %ld fnv %016llx texel(5,7) %.9g %.9g %.9g %.9g", (long)cb.status,
          (unsigned long long)fnv(out.contents, length), v[0], v[1], v[2], v[3]);
}

static void make(const Format *f) {
    struct {
        const char *what;
        MTLTextureUsage usage;
    } usages[] = {
        {"read", MTLTextureUsageShaderRead},
        {"read-rt", MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget},
        {"unknown", MTLTextureUsageUnknown},
    };
    for (size_t i = 0; i < sizeof usages / sizeof usages[0]; i++) {
        id<MTLTexture> t = makeTexture(f, usages[i].usage, YES);
        char key[64];
        snprintf(key, sizeof key, "%s/made", usages[i].what);
        if (t == nil) {
            readv(key, "nil");
            continue;
        }
        readv(key, "usage 0x%lx", (unsigned long)t.usage);
        snprintf(key, sizeof key, "%s/read", usages[i].what);
        readTexels(key, t, @"crt_read");
        snprintf(key, sizeof key, "%s/sample", usages[i].what);
        readTexels(key, t, @"crt_sample");
    }
}

static void attach(const Format *f, BOOL commit) {
    id<MTLTexture> t =
        makeTexture(f, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, YES);
    if (t == nil) {
        readv("texture", "nil");
        return;
    }
    readv("texture", "usage 0x%lx", (unsigned long)t.usage);
    NSUInteger length = rowBytes(f) * rows(f);
    NSMutableData *before = [NSMutableData dataWithLength:length];
    [t getBytes:before.mutableBytes
        bytesPerRow:rowBytes(f)
         fromRegion:MTLRegionMake2D(0, 0, kSide, kSide)
        mipmapLevel:0];
    readv("before", "fnv %016llx", (unsigned long long)fnv(before.bytes, length));
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = t;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    readv("encoder", "asked");
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    readv("encoder", "%s", enc == nil ? "nil" : "made");
    if (enc != nil) {
        [enc endEncoding];
        readv("ended", "yes");
    }
    if (!commit) {
        return;
    }
    [cb commit];
    [cb waitUntilCompleted];
    readv("status", "%ld", (long)cb.status);
    readv("error", "%s", cb.error == nil ? "none" : cb.error.description.UTF8String);
    NSMutableData *after = [NSMutableData dataWithLength:length];
    [t getBytes:after.mutableBytes
        bytesPerRow:rowBytes(f)
         fromRegion:MTLRegionMake2D(0, 0, kSide, kSide)
        mipmapLevel:0];
    const uint8_t *a = after.bytes;
    readv("after", "fnv %016llx first %02x %02x %02x %02x %02x %02x %02x %02x",
          (unsigned long long)fnv(after.bytes, length), a[0], a[1], a[2], a[3], a[4], a[5], a[6],
          a[7]);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 2) {
            fprintf(stderr, "usage: compressed_render_targets <shape> | --list\n");
            return 2;
        }
        const char *shape = argv[1];
        const char *verbs[] = {"make", "encoder"};
        if (strcmp(shape, "--list") == 0) {
            for (size_t v = 0; v < 2; v++) {
                for (size_t i = 0; i < sizeof kFormats / sizeof kFormats[0]; i++) {
                    printf("%s-%s\n", verbs[v], kFormats[i].name);
                }
            }
            printf("commit-rgba8\n");
            return 0;
        }
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        printf("DEVICE %s\n", gDevice.name.UTF8String);
        printf("RELEASE %s\n",
               [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String);
        fflush(stdout);
        for (size_t i = 0; i < sizeof kFormats / sizeof kFormats[0]; i++) {
            const Format *f = &kFormats[i];
            char name[64];
            snprintf(name, sizeof name, "make-%s", f->name);
            if (strcmp(shape, name) == 0) {
                make(f);
                printf("DONE %s\n", shape);
                return 0;
            }
            snprintf(name, sizeof name, "encoder-%s", f->name);
            if (strcmp(shape, name) == 0) {
                attach(f, NO);
                printf("DONE %s\n", shape);
                return 0;
            }
            snprintf(name, sizeof name, "commit-%s", f->name);
            if (f->blockSide == 1 && strcmp(shape, name) == 0) {
                attach(f, YES);
                printf("DONE %s\n", shape);
                return 0;
            }
        }
        fprintf(stderr, "no shape %s\n", shape);
        return 2;
    }
}
