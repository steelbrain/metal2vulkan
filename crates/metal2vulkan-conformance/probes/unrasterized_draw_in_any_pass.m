// What Metal does with a draw through a render pipeline state made with `rasterizationEnabled` NO
// whose descriptor names other attachment formats and another sample count than the pass has.
//
// ONE CASE PER PROCESS, named on the command line, since the API validation layer ends the process
// at its first error. Every case records, in one render encoder:
//   1. a normal draw of a triangle over the whole pass, through a state of the pass's own formats
//      (value 0.25 in each colour channel);
//   2. the draw in question, 8 points, whose vertex function stores a word a vertex in a buffer;
//   3. the normal draw again with value 0.5, over the left half (a scissor).
// The pass clears its colours to 0. A pass with no attachment has draw 2 alone.
//
// STATE (of draw 2; its descriptor names one `RGBA8Unorm_sRGB` colour, no depth, 1 sample):
//   void        `vertex void`, no fragment function.
//   position    a vertex function that returns a position, no fragment function.
//   fragment    as position, with a fragment function that writes the colour.
//   rasterized  as fragment with `rasterizationEnabled` YES: the control that shows whether
//               validation compares the formats. Only under MTL_DEBUG_LAYER, where the draw is
//               stopped.
// PASS:
//   same        one `RGBA8Unorm_sRGB`, 1 sample.
//   linear4     one `RGBA8Unorm` and a `Depth32Float`, 4 samples, the colour resolved.
//   none        no attachment, 8 by 8, a default raster sample count of 4.
//   others      `RGBA16Float` at 0 and `R32Float` at 1, 1 sample.
//
// Reported: the pipeline state made or its error; the words draw 2 stored; the first colour's
// value at the left half and the right half (0.5 and 0.25 where the draws beside it rendered);
// the command buffer's status and error.
//
// WHAT IT MEASURED (an Apple M3 Max, macOS 27.0.1), without and with MTL_DEBUG_LAYER alike:
//   void        in every pass: 8 of 8 words stored, 0.5 in the left half and 0.25 in the right as
//               the draws beside it wrote them, the command buffer completed with no error and
//               the validation layer silent. Metal draws such a state in any pass.
//   position,   no state: "RasterizationEnabled is false but the vertex shader's return type is
//   fragment    not void".
//   rasterized  under MTL_DEBUG_LAYER: drawn in `same`; in each other pass `Set Render Pipeline
//               State Validation` ends the process, so the layer compares a rasterizing state's
//               formats and samples with the pass's and leaves an unrasterized one's alone.
//
// Build and run:
//   clang -fobjc-arc -O1 -fmodules -o unrasterized_draw_in_any_pass \
//     unrasterized_draw_in_any_pass.m -framework Foundation -framework Metal
//   ./unrasterized_draw_in_any_pass STATE PASS
//   MTL_DEBUG_LAYER=1 ./unrasterized_draw_in_any_pass STATE PASS
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SIDE = 8, POINTS = 8 };

static NSString *const SRC =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "vertex void store(uint v [[vertex_id]], device uint* out [[buffer(0)]]) {\n"
     "  out[v] = 0x1000 + v; }\n"
     "struct Point { float4 p [[position]]; float size [[point_size]]; };\n"
     "vertex Point store_place(uint v [[vertex_id]], device uint* out [[buffer(0)]]) {\n"
     "  out[v] = 0x1000 + v; return {float4(0, 0, 0, 1), 64.0}; }\n"
     "fragment float4 ones() { return float4(1); }\n"
     "vertex float4 whole(uint v [[vertex_id]]) {\n"
     "  return float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.5, 1.0); }\n"
     "struct Two { float4 a [[color(0)]]; float b [[color(1)]]; };\n"
     "fragment float4 one(constant float& x [[buffer(0)]]) { return float4(x); }\n"
     "fragment Two two(constant float& x [[buffer(0)]]) { return {float4(x), x}; }\n";

static bool is(const char *a, const char *b) { return strcmp(a, b) == 0; }

static id<MTLTexture> target(id<MTLDevice> device, MTLPixelFormat format, NSUInteger samples) {
  MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                               width:SIDE
                                                                              height:SIDE
                                                                           mipmapped:NO];
  d.usage = MTLTextureUsageRenderTarget;
  d.storageMode = samples > 1 || format == MTLPixelFormatDepth32Float ? MTLStorageModePrivate
                                                                      : MTLStorageModeShared;
  d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
  d.sampleCount = samples;
  return [device newTextureWithDescriptor:d];
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 3) { printf("usage: STATE PASS\n"); return 2; }
    const char *kind = argv[1], *shape = argv[2];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:SRC options:nil error:&error];
    if (!library) { printf("RESULT no library: %s\n", error.description.UTF8String); return 1; }
    id<MTLFunction> (^function)(NSString *) = ^(NSString *name) {
      return [library newFunctionWithName:name];
    };

    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = function(is(kind, "void") ? @"store" : @"store_place");
    if (is(kind, "fragment") || is(kind, "rasterized")) d.fragmentFunction = function(@"ones");
    d.rasterizationEnabled = is(kind, "rasterized");
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
    id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
    if (!state) {
      printf("RESULT %s %s: no state: %s\n", kind, shape, error.localizedDescription.UTF8String);
      return 1;
    }

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
    MTLRenderPipelineDescriptor *own = [MTLRenderPipelineDescriptor new];
    own.vertexFunction = function(@"whole");
    own.fragmentFunction = function(@"one");
    id<MTLTexture> shown = nil;
    MTLPixelFormat first = MTLPixelFormatInvalid;
    if (is(shape, "none")) {
      pass.renderTargetWidth = pass.renderTargetHeight = SIDE;
      pass.defaultRasterSampleCount = 4;
      own = nil;
    } else {
      bool four = is(shape, "linear4");
      first = is(shape, "same") ? MTLPixelFormatRGBA8Unorm_sRGB
              : four            ? MTLPixelFormatRGBA8Unorm
                                : MTLPixelFormatRGBA16Float;
      shown = target(device, first, 1);
      pass.colorAttachments[0].texture = four ? target(device, first, 4) : shown;
      pass.colorAttachments[0].loadAction = MTLLoadActionClear;
      pass.colorAttachments[0].storeAction =
          four ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
      own.colorAttachments[0].pixelFormat = first;
      if (four) {
        pass.colorAttachments[0].resolveTexture = shown;
        pass.depthAttachment.texture = target(device, MTLPixelFormatDepth32Float, 4);
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        own.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        own.rasterSampleCount = 4;
      } else if (is(shape, "others")) {
        pass.colorAttachments[1].texture = target(device, MTLPixelFormatR32Float, 1);
        pass.colorAttachments[1].loadAction = MTLLoadActionClear;
        pass.colorAttachments[1].storeAction = MTLStoreActionStore;
        own.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
        own.fragmentFunction = function(@"two");
      }
    }
    id<MTLRenderPipelineState> normal =
        own ? [device newRenderPipelineStateWithDescriptor:own error:&error] : nil;
    if (own && !normal) {
      printf("RESULT the pass's own state: %s\n", error.localizedDescription.UTF8String);
      return 1;
    }

    id<MTLBuffer> out = [device newBufferWithLength:POINTS * 4
                                            options:MTLResourceStorageModeShared];
    memset(out.contents, 0, out.length);
    id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    float quarter = 0.25f, half = 0.5f;
    if (normal) {
      [e setRenderPipelineState:normal];
      [e setFragmentBytes:&quarter length:4 atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e setRenderPipelineState:state];
    [e setVertexBuffer:out offset:0 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:POINTS];
    if (normal) {
      [e setRenderPipelineState:normal];
      [e setFragmentBytes:&half length:4 atIndex:0];
      [e setScissorRect:(MTLScissorRect){0, 0, SIDE / 2, SIDE}];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    uint32_t stored = 0;
    for (uint32_t v = 0; v < POINTS; v++) stored += ((uint32_t *)out.contents)[v] == 0x1000 + v;
    printf("RESULT %-10s %-8s stored %u of %u words, status %d, error %s", kind, shape, stored,
           POINTS, (int)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "none");
    if (shown) {
      // How many of each half's texels hold one value, and its bytes' first word.
      uint64_t texels[SIDE * SIDE] = {0};
      NSUInteger size = first == MTLPixelFormatRGBA16Float ? 8 : 4;
      uint8_t bytes[SIDE * SIDE * 8];
      [shown getBytes:bytes
          bytesPerRow:SIDE * size
           fromRegion:MTLRegionMake2D(0, 0, SIDE, SIDE)
          mipmapLevel:0];
      for (int i = 0; i < SIDE * SIDE; i++) memcpy(&texels[i], bytes + i * size, size);
      for (int right = 0; right < 2; right++) {
        uint64_t value = texels[right ? SIDE / 2 : 0];
        int same = 0;
        for (int y = 0; y < SIDE; y++)
          for (int x = 0; x < SIDE / 2; x++)
            same += texels[y * SIDE + x + (right ? SIDE / 2 : 0)] == value;
        printf(", %s 0x%llx in %d of %d", right ? "right" : "left", value, same, SIDE * SIDE / 2);
      }
    }
    printf("\n");
  }
  return 0;
}
