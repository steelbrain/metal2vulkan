// Whether Metal makes a view of a texture buffer in another pixel format, and what a kernel reads
// through one.
//
// ONE CASE PER PROCESS, chosen on the command line, run under MTL_DEBUG_LAYER=1 and without it: the
// validation layer stops the process at a call it does not take, so a case that prints "made" was
// made. The parent is a texture buffer of 8 texels over a Shared buffer whose byte `i` is
// `(uint8_t)(i * 31 + 21)`; its usage is ShaderRead, and PixelFormatView too where the case's name
// ends in `-usage`. A view that is made prints its type, format and width, and the texels a kernel
// reads of it with `read()`, as the bits of each channel.
//
//   same           RGBA8Unorm view of an RGBA8Unorm parent
//   uint           RGBA8Uint view of an RGBA8Unorm parent (the same component layout)
//   uint-usage     the same
//   bgra           BGRA8Unorm view of an RGBA8Unorm parent
//   bgra-usage     the same
//   word           R32Uint view of an RGBA8Unorm parent (another layout, the same texel size)
//   word-usage     the same
//   float          R32Float view of an R32Uint parent
//   float-usage    the same
//   narrow-usage   R8Uint view of an RGBA8Unorm parent (another texel size)
//   1d-usage       R32Uint view of an RGBA8Unorm parent, of type 1D
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation \
//       -o texture_buffer_view_rules texture_buffer_view_rules.m
//   for c in same uint uint-usage bgra bgra-usage word word-usage float float-usage narrow-usage \
//       1d-usage; do
//     MTL_DEBUG_LAYER=1 ./texture_buffer_view_rules $c; ./texture_buffer_view_rules $c
//   done
//
// **What it answered** (an Apple M3 Max under macOS 27.0.1, 26A434; one run):
//
//   * Each view of the same texel size is made, a texture buffer of the view's format, with and
//     without `PixelFormatView`. The validation layer stops those without it but `same`: "texture
//     usage (0x01) doesn't specify MTLTextureUsagePixelFormatView (0x10)".
//   * Each reads the buffer's bytes as its own format does: `bgra` the first and third byte
//     swapped, `word` the four bytes as one little-endian word, then 0, 0 and 1, `float` the word's
//     bits, then 0, 0 and 1.0.
//   * `narrow-usage` and `1d-usage` end the process, with the layer and without it: "source
//     texture pixelFormat (MTLPixelFormatRGBA8Unorm) not compatible with texture view pixelFormat
//     (MTLPixelFormatR8Uint)", "source texture textureType (MTLTextureTypeTextureBuffer) not
//     compatible with texture view textureType (MTLTextureType1D)".

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static NSString *const source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void f(texture_buffer<float, access::read> t [[texture(0)]],\n"
     "              device uint4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
     "    out[i] = as_type<uint4>(t.read(i));\n"
     "}\n"
     "kernel void u(texture_buffer<uint, access::read> t [[texture(0)]],\n"
     "              device uint4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
     "    out[i] = t.read(i);\n"
     "}\n";

int main(int argc, const char **argv) {
    @autoreleasepool {
        const MTLTextureType buffer = MTLTextureTypeTextureBuffer;
        const struct {
            const char *name;
            MTLPixelFormat parent, view;
            MTLTextureType type;
        } cases[] = {
            {"same", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm, buffer},
            {"uint", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Uint, buffer},
            {"bgra", MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm, buffer},
            {"word", MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Uint, buffer},
            {"float", MTLPixelFormatR32Uint, MTLPixelFormatR32Float, buffer},
            {"narrow", MTLPixelFormatRGBA8Unorm, MTLPixelFormatR8Uint, buffer},
            {"1d", MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Uint, MTLTextureType1D},
        };
        NSString *name = argc == 2 ? @(argv[1]) : @"";
        const BOOL viewed = [name hasSuffix:@"-usage"];
        NSString *stem = viewed ? [name substringToIndex:name.length - 6] : name;
        const NSUInteger count = sizeof cases / sizeof cases[0];
        NSUInteger found = 0;
        while (found < count && ![stem isEqualToString:@(cases[found].name)]) {
            found++;
        }
        if (found == count) {
            printf("usage: texture_buffer_view_rules CASE\n");
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLBuffer> bytes = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        for (NSUInteger i = 0; i < 256; i++) {
            ((uint8_t *)bytes.contents)[i] = (uint8_t)(i * 31 + 21);
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor
            textureBufferDescriptorWithPixelFormat:cases[found].parent
                                             width:8
                                   resourceOptions:MTLResourceStorageModeShared
                                             usage:MTLTextureUsageShaderRead |
                                                   (viewed ? MTLTextureUsagePixelFormatView : 0)];
        id<MTLTexture> parent = [bytes newTextureWithDescriptor:d offset:0 bytesPerRow:256];
        if (parent == nil) {
            printf("%s: no parent\n", name.UTF8String);
            return 1;
        }
        id<MTLTexture> view = [parent newTextureViewWithPixelFormat:cases[found].view
                                                       textureType:cases[found].type
                                                            levels:NSMakeRange(0, 1)
                                                            slices:NSMakeRange(0, 1)];
        if (view == nil) {
            printf("%s: nil\n", name.UTF8String);
            return 0;
        }
        printf("%s: made, type %lu format %lu width %lu, on %s\n", name.UTF8String,
               (unsigned long)view.textureType, (unsigned long)view.pixelFormat,
               (unsigned long)view.width, device.name.UTF8String);
        if (view.textureType != buffer) {
            return 0;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        const BOOL whole = cases[found].view == MTLPixelFormatRGBA8Uint ||
                           cases[found].view == MTLPixelFormatR32Uint ||
                           cases[found].view == MTLPixelFormatR8Uint;
        id<MTLFunction> kernel = [library newFunctionWithName:whole ? @"u" : @"f"];
        id<MTLComputePipelineState> state =
            [device newComputePipelineStateWithFunction:kernel error:&error];
        if (state == nil) {
            printf("%s: no state: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLBuffer> out = [device newBufferWithLength:128 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:state];
        [encoder setTexture:view atIndex:0];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const uint32_t *got = out.contents;
        for (NSUInteger i = 0; i < 8; i++) {
            printf("%s[%lu] %08x %08x %08x %08x\n", name.UTF8String, (unsigned long)i, got[4 * i],
                   got[4 * i + 1], got[4 * i + 2], got[4 * i + 3]);
        }
        printf("%s: status %ld\n", name.UTF8String, (long)cb.status);
    }
    return 0;
}
