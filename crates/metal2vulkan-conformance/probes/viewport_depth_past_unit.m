// What Metal does with a viewport whose depth range lies past [0, 1]: znear -1, zfar 1, beside
// the control range znear 0, zfar 1.
//
// One render pass per case into a 5 by 1 RGBA32Float colour target and, where the case has one, a
// 5 by 1 Depth32Float attachment cleared to 0.5 (depth compare Always, writes on). Five quads
// cover the five columns, each at its own clip-space z (w = 1): 0, 0.25, 0.5, 0.75 and 1. Each
// fragment writes its [[position]].z and .w into the colour target; the `depth` fragment also
// writes [[depth(any)]] = [[position]].z. For each case and column it prints the z the quad
// was drawn at, the [[position]].z and .w the fragment read, and the depth the attachment
// stored, with the command buffer's status.
//
//   xcrun clang -fobjc-arc -O1 -framework Foundation -framework Metal \
//       -o viewport_depth_past_unit viewport_depth_past_unit.m
//   ./viewport_depth_past_unit
//   MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=nslog ./viewport_depth_past_unit
//
// The layer run says whether Metal's API validation takes the range; the plain run is Metal's
// answer (the layer is not passive).
//
// WHAT IT MEASURED, Apple M3 Max, macOS 27.0.1 (job m3-max-85541), the plain run and the layer
// run line for line alike, the layer printing nothing past "Metal API Validation Enabled":
//
//   - setViewport takes znear -1, zfar 1, and every command buffer completes with no error;
//   - [-1, 1]: position.z reads -1, -0.5, 0, 0.5 and 1 at clip z 0, 0.25, 0.5, 0.75 and 1
//     (znear + z * (zfar - znear), unclamped), position.w 1, with a depth attachment or without;
//   - [-1, 1]: the Depth32Float attachment stores 0, 0, 0, 0.5 and 1, that z clamped to [0, 1];
//     a [[depth(any)]] output of position.z stores the same;
//   - [0, 1], the control: position.z and the stored depth are clip z, with either fragment.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

static void P(const char *fmt, ...) {
  va_list ap; va_start(ap, fmt);
  fputs("RESULT ", stdout); vfprintf(stdout, fmt, ap); fputc('\n', stdout); fflush(stdout);
  va_end(ap);
}

static NSString *const SOURCE =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct V { float4 pos [[position]]; };\n"
     "constant float Z[5] = {0.0, 0.25, 0.5, 0.75, 1.0};\n"
     "vertex V quads(uint vid [[vertex_id]]) {\n"
     "  uint q = vid / 6, k = vid % 6;\n"
     "  float2 c[6] = {float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 0), float2(1, 1), float2(0, 1)};\n"
     "  float x0 = -1.0 + 2.0 * float(q) / 5.0, x1 = -1.0 + 2.0 * float(q + 1) / 5.0;\n"
     "  V o; o.pos = float4(mix(x0, x1, c[k].x), mix(-1.0, 1.0, c[k].y), Z[q], 1.0); return o; }\n"
     "fragment float4 plain(V in [[stage_in]]) { return float4(in.pos.z, in.pos.w, 0, 1); }\n"
     "struct D { float4 c [[color(0)]]; float d [[depth(any)]]; };\n"
     "fragment D depth(V in [[stage_in]]) {\n"
     "  D o; o.c = float4(in.pos.z, in.pos.w, 0, 1); o.d = in.pos.z; return o; }\n";

static const char *STATUS[] = {"NotEnqueued", "Enqueued", "Committed", "Scheduled", "Completed",
                               "Error"};

static id<MTLDevice> DEV;
static id<MTLCommandQueue> QUEUE;
static id<MTLLibrary> LIB;

static void run_case(const char *name, double znear, double zfar, int with_depth,
                     const char *fragment) {
  NSError *e = nil;
  MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
  pd.vertexFunction = [LIB newFunctionWithName:@"quads"];
  pd.fragmentFunction = [LIB newFunctionWithName:[NSString stringWithUTF8String:fragment]];
  pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
  if (with_depth) pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  id<MTLRenderPipelineState> ps = [DEV newRenderPipelineStateWithDescriptor:pd error:&e];
  if (!ps) { P("%s: pipeline failed: %s", name, [[e description] UTF8String]); return; }

  MTLTextureDescriptor *cd = [MTLTextureDescriptor
      texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:5 height:1 mipmapped:NO];
  cd.usage = MTLTextureUsageRenderTarget; cd.storageMode = MTLStorageModePrivate;
  id<MTLTexture> colour = [DEV newTextureWithDescriptor:cd];
  id<MTLTexture> depth = nil;
  if (with_depth) {
    MTLTextureDescriptor *dd = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:5 height:1 mipmapped:NO];
    dd.usage = MTLTextureUsageRenderTarget; dd.storageMode = MTLStorageModePrivate;
    depth = [DEV newTextureWithDescriptor:dd];
  }
  id<MTLBuffer> cread = [DEV newBufferWithLength:5 * 16 options:MTLResourceStorageModeShared];
  id<MTLBuffer> dread = [DEV newBufferWithLength:256 options:MTLResourceStorageModeShared];
  memset(cread.contents, 0xFF, cread.length); memset(dread.contents, 0xFF, dread.length);

  MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = colour;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(-9, -9, -9, -9);
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  if (depth) {
    rp.depthAttachment.texture = depth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 0.5;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
  }
  MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
  dsd.depthCompareFunction = MTLCompareFunctionAlways;
  dsd.depthWriteEnabled = with_depth ? YES : NO;
  id<MTLDepthStencilState> dss = [DEV newDepthStencilStateWithDescriptor:dsd];

  id<MTLCommandBuffer> cb = [QUEUE commandBuffer];
  id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
  [re setRenderPipelineState:ps];
  [re setDepthStencilState:dss];
  MTLViewport vp = {0, 0, 5, 1, znear, zfar};
  [re setViewport:vp];
  P("%s: setViewport znear %g zfar %g returned", name, znear, zfar);
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:30];
  [re endEncoding];
  id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
  [be copyFromTexture:colour sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
           sourceSize:MTLSizeMake(5, 1, 1) toBuffer:cread destinationOffset:0
  destinationBytesPerRow:5 * 16 destinationBytesPerImage:5 * 16];
  if (depth) {
    [be copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(5, 1, 1) toBuffer:dread destinationOffset:0
    destinationBytesPerRow:5 * 4 destinationBytesPerImage:5 * 4];
  }
  [be endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  NSError *err = cb.error;
  P("%s: status %s error %s", name, ((unsigned)cb.status < 6) ? STATUS[cb.status] : "?",
    err ? [[err localizedDescription] UTF8String] : "none");
  static const float Z[5] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
  const float *c = (const float *)cread.contents;
  const float *d = (const float *)dread.contents;
  for (int i = 0; i < 5; i++) {
    if (depth)
      P("%s: clip z %.2f position.z %.9g position.w %.9g stored depth %.9g", name, Z[i],
        c[i * 4], c[i * 4 + 1], d[i]);
    else
      P("%s: clip z %.2f position.z %.9g position.w %.9g (no depth attachment)", name, Z[i],
        c[i * 4], c[i * 4 + 1]);
  }
}

int main(void) {
  @autoreleasepool {
    NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
    P("macOS %ld.%ld.%ld MTL_DEBUG_LAYER=%s", (long)v.majorVersion, (long)v.minorVersion,
      (long)v.patchVersion, getenv("MTL_DEBUG_LAYER") ?: "unset");
    DEV = MTLCreateSystemDefaultDevice();
    if (!DEV) { P("fatal: no device"); return 3; }
    P("device %s", [[DEV name] UTF8String]);
    QUEUE = [DEV newCommandQueue];
    NSError *e = nil;
    LIB = [DEV newLibraryWithSource:SOURCE options:nil error:&e];
    if (!LIB) { P("fatal: library: %s", [[e description] UTF8String]); return 3; }
    run_case("unit-depth", 0.0, 1.0, 1, "plain");
    run_case("past-depth", -1.0, 1.0, 1, "plain");
    run_case("past-fragdepth", -1.0, 1.0, 1, "depth");
    run_case("unit-fragdepth", 0.0, 1.0, 1, "depth");
    run_case("past-nodepth", -1.0, 1.0, 0, "plain");
    P("done");
  }
  return 0;
}
