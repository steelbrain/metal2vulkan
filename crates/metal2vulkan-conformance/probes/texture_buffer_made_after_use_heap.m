// Whether a dispatch or a draw reads a texture buffer MADE AFTER IT WAS ENCODED, in a heap its
// encoder declared with `useHeap:`, through an argument buffer that takes the texture's resource
// ID after that too.
//
// The runtime picks a draw's or dispatch's pipeline as it is encoded, before such a texture lives,
// so it runs the one that tests each texture buffer wherever the encoder declared a heap
// (`Kernel::binds_words`). Apple's page for `useHeap:` says it makes "the resources in heap"
// resident for the rest of the pass, and does not say whether one made after the call is among
// them. This probe asks Metal, and asks its shader validation, which reports a texture no
// `useHeap:` or `useResource:` call covers (`man MetalValidation`,
// MTL_SHADER_VALIDATION_TEXTURE_USAGE).
//
// Every run makes a heap, a buffer for the argument buffer and the textures anew. The texture
// buffer holds 16 texels whose bytes differ from run to run; the kernel or the fragment function
// reads each once. The argument buffer holds a null ID until the texture's own is written.
//
// Orders (H `useHeap:`, D the dispatch or draw, T the texture made, I its ID written):
//   before        T I H D commit: the control.
//   after         H D T I commit.
//   after-commit  wait for a shared event, H D commit, T I, then the CPU signals the event.
//   no-id         H D T commit, no ID written: the shader reads a null texture, so the count of
//                 wrong values shows that a wrong read is seen. Not a program Metal defines; run
//                 only under shader validation, which gives such a read zeros.
//   no-heap       as after, with no `useHeap:`: whether validation tells an undeclared texture
//                 from a declared one. Only under shader validation, for the same reason.
// Forms of T:
//   view          a texture over a buffer of the heap that lives before H.
//   buffer        the heap's buffer is made after D as well, then the texture over it.
//   texture       `newTextureWithDescriptor:` of the heap, its texels written with
//                 `replaceRegion:`.
//
// For each row: runs, wrong values out of runs * 16, runs with a wrong value, command buffers with
// an error, textures Metal did not make.
//
// WHAT IT MEASURED, 200 runs a row (an Apple M3 Max, macOS 27.0.1), the 12 rows of an order (a
// dispatch and a draw, each form, each format) alike, no command buffer with an error:
//
//                 validation off   validation on
//   before        0 wrong          0 wrong
//   after         0 wrong          0 wrong: `useHeap:` covers a texture made after it.
//   after-commit  0 wrong          every value wrong: "Texture is not resident or
//                                  MTLResourceUsage flags specified in useResource does not match
//                                  shader usage of texture", and the zeros validation reads.
//   no-id         not run          every value wrong: "Null texture access".
//   no-heap       not run          every value wrong, with the report of after-commit.
//
// Build and run:
//   clang -fobjc-arc -O1 -fmodules -o texture_buffer_made_after_use_heap \
//     texture_buffer_made_after_use_heap.m -framework Foundation -framework Metal
//   ./texture_buffer_made_after_use_heap [RUNS]
//   MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
//     ./texture_buffer_made_after_use_heap [RUNS]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { TEXELS = 16, SIDE = 4 };
typedef enum { BEFORE, AFTER, AFTER_COMMIT, NO_ID, NO_HEAP, ORDERS } Order;
typedef enum { VIEW, BUFFER, TEXTURE, FORMS } Form;
static const char *ORDER[] = {"before", "after", "after-commit", "no-id", "no-heap"};
static const char *FORM[] = {"view", "buffer", "texture"};

static NSString *const SRC =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Args { texture_buffer<float, access::read> t; };\n"
     "kernel void read_all(constant Args& a [[buffer(0)]], device float4* out [[buffer(1)]],\n"
     "                     uint i [[thread_position_in_grid]]) { out[i] = a.t.read(i); }\n"
     "vertex float4 whole(uint v [[vertex_id]]) {\n"
     "  return float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0); }\n"
     "fragment float4 read_one(float4 p [[position]], constant Args& a [[buffer(0)]]) {\n"
     "  return a.t.read(uint(p.y) * 4 + uint(p.x)); }\n";

typedef struct {
  MTLPixelFormat format;
  const char *name;
  uint32_t bytes;
} Format;
static const Format FORMATS[] = {{MTLPixelFormatA8Unorm, "A8Unorm", 1},
                                 {MTLPixelFormatRGBA8Unorm, "RGBA8Unorm", 4}};

/// The texels' bytes in run `run`: no byte is 0, so a null texture's zeros are wrong in each.
static uint8_t byte_of(uint32_t run, uint32_t at) { return 1 + (run * 37 + at * 11) % 255; }

int main(int argc, char **argv) {
  @autoreleasepool {
    uint32_t runs = argc > 1 ? (uint32_t)atoi(argv[1]) : 200;
    const char *set = getenv("MTL_SHADER_VALIDATION");
    bool validated = set && strcmp(set, "0") != 0;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:SRC options:nil error:&error];
    if (!library) { printf("RESULT no library: %s\n", error.description.UTF8String); return 1; }
    id<MTLComputePipelineState> compute =
        [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_all"]
                                              error:&error];
    MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
    rd.vertexFunction = [library newFunctionWithName:@"whole"];
    rd.fragmentFunction = [library newFunctionWithName:@"read_one"];
    rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    id<MTLRenderPipelineState> render = [device newRenderPipelineStateWithDescriptor:rd
                                                                               error:&error];
    if (!compute || !render) {
      printf("RESULT no pipeline: %s\n", error.description.UTF8String);
      return 1;
    }
    printf("RESULT device %s, %s, argument buffers tier %d, shader validation %s\n",
           device.name.UTF8String,
           NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String,
           (int)device.argumentBuffersSupport + 1, validated ? "on" : "off");
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLSharedEvent> event = [device newSharedEvent];
    uint64_t value = 0;
    uint32_t wrong_rows = 0;
    MTLTextureDescriptor *cd =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                           width:SIDE
                                                          height:SIDE
                                                       mipmapped:NO];
    cd.usage = MTLTextureUsageRenderTarget;
    cd.storageMode = MTLStorageModeShared;
    id<MTLTexture> color = [device newTextureWithDescriptor:cd];

    for (int draw = 0; draw < 2; draw++)
      for (Order order = 0; order < ORDERS; order++) {
        if ((order == NO_ID || order == NO_HEAP) && !validated) continue;
        for (Form form = 0; form < FORMS; form++)
          for (size_t f = 0; f < sizeof FORMATS / sizeof *FORMATS; f++) {
            const Format *format = &FORMATS[f];
            uint32_t wrong = 0, wrong_runs = 0, errors = 0, unmade = 0, early = 0;
            for (uint32_t run = 0; run < runs; run++) @autoreleasepool {
              MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
              hd.size = 256 << 10;
              hd.storageMode = MTLStorageModeShared;
              id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
              id<MTLBuffer> args = [device newBufferWithLength:sizeof(MTLResourceID)
                                                       options:MTLResourceStorageModeShared];
              memset(args.contents, 0, sizeof(MTLResourceID));
              id<MTLBuffer> out = [device newBufferWithLength:TEXELS * 16
                                                      options:MTLResourceStorageModeShared];
              for (int i = 0; i < TEXELS * 4; i++) ((float *)out.contents)[i] = -1;
              uint8_t values[TEXELS * 4], *texels = values;
              uint32_t length = TEXELS * format->bytes;
              for (uint32_t i = 0; i < length; i++) texels[i] = byte_of(run, i);

              __block id<MTLBuffer> bytes = nil;
              __block id<MTLTexture> texture = nil;
              void (^make_buffer)(void) = ^{
                bytes = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
                if (bytes) memcpy(bytes.contents, texels, length);
              };
              void (^make)(void) = ^{
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    textureBufferDescriptorWithPixelFormat:format->format
                                                     width:TEXELS
                                           resourceOptions:MTLResourceStorageModeShared
                                                     usage:MTLTextureUsageShaderRead];
                if (form == TEXTURE) {
                  texture = [heap newTextureWithDescriptor:td];
                  [texture replaceRegion:MTLRegionMake1D(0, TEXELS)
                             mipmapLevel:0
                               withBytes:texels
                             bytesPerRow:length];
                } else {
                  if (!bytes) make_buffer();
                  texture = [bytes newTextureWithDescriptor:td offset:0 bytesPerRow:256];
                }
                if (texture && order != NO_ID) *(MTLResourceID *)args.contents = texture.gpuResourceID;
              };

              if (form == VIEW) make_buffer();
              if (order == BEFORE) make();
              id<MTLCommandBuffer> cb = [queue commandBuffer];
              if (order == AFTER_COMMIT) [cb encodeWaitForEvent:event value:++value];
              if (draw) {
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
                pass.colorAttachments[0].texture = color;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(-1, -1, -1, -1);
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
                if (order != NO_HEAP) [e useHeap:heap stages:MTLRenderStageFragment];
                [e setRenderPipelineState:render];
                [e setFragmentBuffer:args offset:0 atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
              } else {
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                if (order != NO_HEAP) [e useHeap:heap];
                [e setComputePipelineState:compute];
                [e setBuffer:args offset:0 atIndex:0];
                [e setBuffer:out offset:0 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(TEXELS, 1, 1)];
                [e endEncoding];
              }
              if (order == AFTER_COMMIT) {
                [cb commit];
                // Every other run gives Metal time to schedule what it will before the texture
                // lives.
                if (run % 2) usleep(1000);
                early += cb.status >= MTLCommandBufferStatusCompleted;
                make();
                event.signaledValue = value;
              } else {
                if (order != BEFORE) make();
                [cb commit];
              }
              [cb waitUntilCompleted];
              errors += cb.status == MTLCommandBufferStatusError;
              unmade += texture == nil;

              float got[TEXELS * 4];
              if (draw)
                [color getBytes:got
                    bytesPerRow:SIDE * 16
                     fromRegion:MTLRegionMake2D(0, 0, SIDE, SIDE)
                    mipmapLevel:0];
              else
                memcpy(got, out.contents, sizeof got);
              uint32_t bad = 0;
              for (int t = 0; t < TEXELS; t++) {
                bool same = true;
                for (int c = 0; c < 4; c++) {
                  float want = format->bytes == 4 ? texels[4 * t + c] / 255.0f
                                                  : (c == 3 ? texels[t] / 255.0f : 0.0f);
                  same &= fabsf(got[4 * t + c] - want) < 1e-6f;
                }
                bad += !same;
              }
              wrong += bad;
              wrong_runs += bad != 0;
            }
            wrong_rows += wrong != 0 && order <= AFTER_COMMIT;
            printf("RESULT %-8s %-12s %-7s %-10s runs %u, wrong values %u of %u, in %u runs, "
                   "errors %u, not made %u, completed before the signal %u\n",
                   draw ? "draw" : "dispatch", ORDER[order], FORM[form], format->name, runs, wrong,
                   runs * TEXELS, wrong_runs, errors, unmade, early);
            fflush(stdout);
          }
      }
    printf("RESULT rows of the defined orders with a wrong value: %u\n", wrong_rows);
  }
  return 0;
}
