// What plain Metal returns for its pull-model interpolation where some of the quad's threads have
// left or never read: the reference the runtime's `interpolation_exact` tests and the
// translator's `lower::fragment::interpolate` (a read where the quad may have left is made at the
// function's entry) are read against. The Metal source is this file's own (`kSource`): the
// tests' functions, written in MSL.
//
// A triangle whose vertices are red, green and blue covers the whole target (clip positions
// (-1, -1), (3, -1), (-1, 3)), so the colour varies from pixel to pixel, and each fragment
// function reads it as an `interpolant<float4, interpolation::perspective>`. One case a process:
//
//   flow   an 8 x 8 target: `interpolate_at_offset(0.25, 0.25)` and `interpolate_at_sample(0)`
//          at 1 sample, and the mean of the four sample indices at 4 samples, in uniform flow, in
//          a branch the odd columns take, in a loop whose trip count is the column's (x & 3, at 4
//          samples (x & 3) + 1 reading sample i), and after a `discard_fragment` the odd columns
//          take;
//   alone  a 1 x 1 target, whose quad holds the covered thread and three helpers: each sample
//          index of four and the offset, at 1 and 4 samples, in uniform flow, in a loop over
//          `[[sample_mask]]` by the sample index `ctz` computes, in a branch on
//          `simd_is_helper_thread()`, and after a `discard_fragment` taken past the pixel; and
//          the count of the mask's bits.
//
// Each function's every pixel is compared with the value the tests expect: the geometry's
// (barycentric weights of the pixel's position: x right and y down from the target's upper-left
// corner, the offset measured from the corner, the four samples at (0.375, 0.125),
// (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)), through what the function does with it, to
// 1e-4. A line a function: how many pixels differ, the first, and pixel (1, 0)'s value. A 4-sample
// attachment is read sample by sample (`read_samples`) and each pixel's samples averaged, as a
// resolve would.
//
// Run it WITHOUT MTL_DEBUG_LAYER, each case with the Mac's GPU to itself:
//
//   clang -fobjc-arc -framework Metal -framework Foundation -o pull_model_interpolation_flow \
//     pull_model_interpolation_flow.m
//   /usr/bin/env -u MTL_DEBUG_LAYER ./pull_model_interpolation_flow flow
//   /usr/bin/env -u MTL_DEBUG_LAYER ./pull_model_interpolation_flow alone
//
// WHAT IT MEASURED, Apple M3 Max, macOS 27.0.1: every function reads the geometry's value at
// every pixel, wherever the thread is and whichever threads of its quad have left.
//   - flow: each of the twelve functions is 0 of 64 pixels off; pixel (1, 0) reads
//     [0.4375, 0.078125, 0.484375, 1] at the offset and [0.4375, 0.09375, 0.46875, 1] at sample 0
//     and as the four samples' mean, in uniform flow and in the branch; a quarter of the offset's
//     in `offset_loop` and of sample 0's in `sample_loop` (one trip); [0.2070312, 0.05078125,
//     0.2421875, 0.5] in `four_loop` (two trips, samples 0 and 1); and the clear,
//     [0, 0, 0, 1], where the odd column discards.
//   - alone: the mask counts 1 bit at 1 sample and 4 at 4, and each of the 28 reads is 0 of 1
//     pixel off: sample 0 at 1 sample reads [0.5, 0.25, 0.25, 1]; at 4 samples sample 0
//     [0.375, 0.1875, 0.4375, 1], 1 [0.25, 0.4375, 0.3125, 1], 2 [0.75, 0.0625, 0.1875, 1] and
//     3 [0.625, 0.3125, 0.0625, 1]; the offset [0.5, 0.125, 0.375, 1] at both; the same in
//     uniform flow, in the mask loop, in the helper branch and after the discard.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *kSource =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct VOut { float4 position [[position]]; float4 color; };\n"
    "vertex VOut colored_vertex(const device float2 *positions [[buffer(0)]],\n"
    "                           const device float4 *colors [[buffer(1)]], uint id [[vertex_id]]) {\n"
    "  VOut o; o.position = float4(positions[id], 0.0, 1.0); o.color = colors[id]; return o;\n"
    "}\n"
    "struct FIn { float4 position [[position]];\n"
    "             interpolant<float4, interpolation::perspective> color; };\n"
    "static bool odd(float4 p) { return (int(p.x) & 1) != 0; }\n"
    "#define OFFSET(in) in.color.interpolate_at_offset(float2(0.25, 0.25))\n"
    "#define SAMPLE(in) in.color.interpolate_at_sample(0)\n"
    "#define SINGLE(K, READ) \\\n"
    "fragment float4 K##_uniform(FIn in [[stage_in]]) { return READ(in); } \\\n"
    "fragment float4 K##_branch(FIn in [[stage_in]]) { \\\n"
    "  float4 v = float4(0.0); if (odd(in.position)) { v = READ(in); } return v; } \\\n"
    "fragment float4 K##_loop(FIn in [[stage_in]]) { \\\n"
    "  int n = int(in.position.x) & 3; float4 acc = float4(0.0); \\\n"
    "  for (int i = 0; i < n; i++) { acc += READ(in) * 0.25; } return acc; } \\\n"
    "fragment float4 K##_discard(FIn in [[stage_in]]) { \\\n"
    "  if (odd(in.position)) { discard_fragment(); } return READ(in); }\n"
    "SINGLE(offset, OFFSET)\n"
    "SINGLE(sample, SAMPLE)\n"
    "static float4 mean4(FIn in) {\n"
    "  float4 a = in.color.interpolate_at_sample(0) + in.color.interpolate_at_sample(1);\n"
    "  float4 b = in.color.interpolate_at_sample(2) + in.color.interpolate_at_sample(3);\n"
    "  return (a + b) * 0.25; }\n"
    "fragment float4 four_uniform(FIn in [[stage_in]]) { return mean4(in); }\n"
    "fragment float4 four_branch(FIn in [[stage_in]]) {\n"
    "  float4 v = float4(0.0); if (odd(in.position)) { v = mean4(in); } return v; }\n"
    "fragment float4 four_discard(FIn in [[stage_in]]) {\n"
    "  if (odd(in.position)) { discard_fragment(); } return mean4(in); }\n"
    "fragment float4 four_loop(FIn in [[stage_in]]) {\n"
    "  uint count = (uint(in.position.x) & 3) + 1; float4 acc = float4(0.0);\n"
    "  for (uint i = 0; i < count; i++) { acc += in.color.interpolate_at_sample(i) * 0.25; }\n"
    "  return acc; }\n"
    "fragment float4 four_reference_loop(FIn in [[stage_in]]) {\n"
    "  uint count = (uint(in.position.x) & 3) + 1; float4 r[4];\n"
    "  for (uint i = 0; i < 4; i++) { r[i] = in.color.interpolate_at_sample(i); }\n"
    "  float4 acc = float4(0.0);\n"
    "  for (uint i = 0; i < 4; i++) { acc += (count > i ? r[i] : float4(0.0)) * 0.25; }\n"
    "  return acc; }\n"
    "#define READ_S(in, k) in.color.interpolate_at_sample(k)\n"
    "#define READ_O(in, k) in.color.interpolate_at_offset(float2(0.25, 0.25))\n"
    "#define ALONE(NAME, READ, K) \\\n"
    "fragment float4 alone_whole_##NAME(FIn in [[stage_in]], uint mask [[sample_mask]]) { \\\n"
    "  return READ(in, K); } \\\n"
    "fragment float4 alone_mask_##NAME(FIn in [[stage_in]], uint mask [[sample_mask]]) { \\\n"
    "  float4 acc = float4(0.0); uint m = mask; \\\n"
    "  while (m != 0) { uint i = ctz(m); m &= m - 1; float4 v = READ(in, i); \\\n"
    "    if (i == K) { acc = v; } } \\\n"
    "  return acc; } \\\n"
    "fragment float4 alone_helper_##NAME(FIn in [[stage_in]], uint mask [[sample_mask]]) { \\\n"
    "  float4 v = float4(0.0); if (!simd_is_helper_thread()) { v = READ(in, K); } return v; } \\\n"
    "fragment float4 alone_discard_##NAME(FIn in [[stage_in]], uint mask [[sample_mask]]) { \\\n"
    "  if (in.position.x > 1.0 || in.position.y > 1.0) { discard_fragment(); } \\\n"
    "  return READ(in, K); }\n"
    "ALONE(0, READ_S, 0)\n"
    "ALONE(1, READ_S, 1)\n"
    "ALONE(2, READ_S, 2)\n"
    "ALONE(3, READ_S, 3)\n"
    "ALONE(offset, READ_O, 0)\n"
    "fragment float4 alone_coverage(FIn in [[stage_in]], uint mask [[sample_mask]]) {\n"
    "  float c = float(popcount(mask)); return float4(c, c, c, 1.0); }\n"
    "kernel void read_samples(texture2d_ms<float, access::read> t [[texture(0)]],\n"
    "                         device float4 *out [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {\n"
    "  uint n = t.get_num_samples();\n"
    "  out[(g.y * t.get_width() + g.x) * n + g.z] = t.read(g.xy, g.z); }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;

typedef struct {
  float c[4];
} F4;

static id<MTLFunction> function(const char *name) {
  id<MTLFunction> f = [gLibrary newFunctionWithName:@(name)];
  if (!f) {
    fprintf(stderr, "no function %s\n", name);
    exit(1);
  }
  return f;
}

// The texels of a draw of `fragment` into an RGBA32Float target `side` x `side` at `samples`
// samples, cleared to (0, 0, 0, 1): each pixel's samples averaged, row-major.
static F4 *draw(const char *fragment, int side, NSUInteger samples) {
  MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = function("colored_vertex");
  d.fragmentFunction = function(fragment);
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
  d.rasterSampleCount = samples;
  NSError *error = nil;
  id<MTLRenderPipelineState> state = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
  if (!state) {
    fprintf(stderr, "pipeline %s: %s\n", fragment, error.localizedDescription.UTF8String);
    exit(1);
  }
  MTLTextureDescriptor *td =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                         width:side
                                                        height:side
                                                     mipmapped:NO];
  td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  td.storageMode = samples > 1                ? MTLStorageModePrivate
                   : gDevice.hasUnifiedMemory ? MTLStorageModeShared
                                              : MTLStorageModeManaged;
  td.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
  td.sampleCount = samples;
  id<MTLTexture> target = [gDevice newTextureWithDescriptor:td];
  MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  const float positions[6] = {-1, -1, 3, -1, -1, 3};
  const float colors[12] = {1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1};
  id<MTLCommandBuffer> cb = [gQueue commandBuffer];
  id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
  [enc setRenderPipelineState:state];
  [enc setCullMode:MTLCullModeNone];
  [enc setVertexBytes:positions length:sizeof positions atIndex:0];
  [enc setVertexBytes:colors length:sizeof colors atIndex:1];
  [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [enc endEncoding];
  size_t per = (size_t)side * side * samples;
  id<MTLBuffer> out = [gDevice newBufferWithLength:per * 16 options:MTLResourceStorageModeShared];
  if (samples > 1) {
    id<MTLComputePipelineState> read =
        [gDevice newComputePipelineStateWithFunction:function("read_samples") error:&error];
    if (!read) {
      fprintf(stderr, "read_samples: %s\n", error.localizedDescription.UTF8String);
      exit(1);
    }
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:read];
    [ce setTexture:target atIndex:0];
    [ce setBuffer:out offset:0 atIndex:0];
    [ce dispatchThreads:MTLSizeMake(side, side, samples) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];
  } else if (!gDevice.hasUnifiedMemory) {
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b synchronizeResource:target];
    [b endEncoding];
  }
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) {
    fprintf(stderr, "command buffer: %s\n", cb.error.localizedDescription.UTF8String);
    exit(1);
  }
  F4 *all = malloc(per * sizeof(F4));
  if (samples > 1) {
    memcpy(all, out.contents, per * sizeof(F4));
  } else {
    [target getBytes:all
         bytesPerRow:side * 16
          fromRegion:MTLRegionMake2D(0, 0, side, side)
         mipmapLevel:0];
  }
  F4 *px = calloc((size_t)side * side, sizeof(F4));
  for (int p = 0; p < side * side; p++) {
    for (NSUInteger s = 0; s < samples; s++) {
      for (int c = 0; c < 4; c++) px[p].c[c] += all[p * samples + s].c[c] / (float)samples;
    }
  }
  free(all);
  return px;
}

// The geometry's colour at (x, y) of a target `side` a side, (dx, dy) pixels from its centre.
static F4 geometry(int side, int x, int y, float dx, float dy) {
  float px = x + 0.5f + dx, py = y + 0.5f + dy;
  float w1 = px / (2.0f * side), w2 = (side - py) / (2.0f * side);
  F4 v = {{1.0f - w1 - w2, w1, w2, 1.0f}};
  return v;
}

static int close4(F4 a, F4 b) {
  for (int c = 0; c < 4; c++) {
    if (!(fabsf(a.c[c] - b.c[c]) <= 1e-4f)) return 0;
  }
  return 1;
}

static void print4(const char *label, F4 v) {
  printf("%s [%.7g, %.7g, %.7g, %.7g]", label, v.c[0], v.c[1], v.c[2], v.c[3]);
}

// A function's line: its pixels against `want`, how many differ, the first, and pixel (1, 0) or
// (0, 0).
static void report(const char *fragment, int side, NSUInteger samples, F4 *got,
                   F4 (*want)(int, int, int, F4 *), F4 *reference) {
  int wrong = 0, first = -1;
  for (int p = 0; p < side * side; p++) {
    if (!close4(got[p], want(side, p % side, p / side, reference))) {
      wrong++;
      if (first < 0) first = p;
    }
  }
  printf("FLOW %s x%lu: %d of %d pixels off", fragment, (unsigned long)samples, wrong, side * side);
  int shown = side > 1 ? 1 : 0;
  print4(";", got[shown]);
  if (first >= 0) {
    printf("; first (%d, %d):", first % side, first / side);
    print4("", got[first]);
    print4(" want", want(side, first % side, first / side, reference));
  }
  printf("\n");
}

static F4 gZero = {{0, 0, 0, 0}};
static F4 gCleared = {{0, 0, 0, 1}};
static float gAt[2];

static F4 want_geometry(int side, int x, int y, F4 *r) {
  (void)r;
  return geometry(side, x, y, gAt[0], gAt[1]);
}
static F4 want_branch(int side, int x, int y, F4 *r) {
  return (x & 1) ? r[y * side + x] : gZero;
}
static F4 want_loop(int side, int x, int y, F4 *r) {
  F4 v = r[y * side + x];
  for (int c = 0; c < 4; c++) v.c[c] *= 0.25f * (float)(x % 4);
  return v;
}
static F4 want_discard(int side, int x, int y, F4 *r) {
  return (x & 1) ? gCleared : r[y * side + x];
}
static F4 want_same(int side, int x, int y, F4 *r) {
  return r[y * side + x];
}

static void flow(void) {
  const int side = 8;
  const char *kinds[2] = {"offset", "sample"};
  const float at[2][2] = {{-0.25f, -0.25f}, {0, 0}};
  for (int k = 0; k < 2; k++) {
    char name[64];
    gAt[0] = at[k][0];
    gAt[1] = at[k][1];
    snprintf(name, sizeof name, "%s_uniform", kinds[k]);
    F4 *ref = draw(name, side, 1);
    report(name, side, 1, ref, want_geometry, NULL);
    snprintf(name, sizeof name, "%s_branch", kinds[k]);
    F4 *got = draw(name, side, 1);
    report(name, side, 1, got, want_branch, ref);
    free(got);
    snprintf(name, sizeof name, "%s_loop", kinds[k]);
    got = draw(name, side, 1);
    report(name, side, 1, got, want_loop, ref);
    free(got);
    snprintf(name, sizeof name, "%s_discard", kinds[k]);
    got = draw(name, side, 1);
    report(name, side, 1, got, want_discard, ref);
    free(got);
    free(ref);
  }
  gAt[0] = gAt[1] = 0;
  F4 *ref = draw("four_uniform", side, 4);
  report("four_uniform", side, 4, ref, want_geometry, NULL);
  F4 *got = draw("four_branch", side, 4);
  report("four_branch", side, 4, got, want_branch, ref);
  free(got);
  got = draw("four_discard", side, 4);
  report("four_discard", side, 4, got, want_discard, ref);
  free(got);
  F4 *ref_loop = draw("four_reference_loop", side, 4);
  got = draw("four_loop", side, 4);
  report("four_loop", side, 4, got, want_same, ref_loop);
  free(got);
  free(ref_loop);
  free(ref);
}

static void alone(void) {
  const char *reads[5] = {"0", "1", "2", "3", "offset"};
  const float sample_at[4][2] = {{-0.125f, -0.375f}, {0.375f, -0.125f}, {-0.375f, 0.125f},
                                 {0.125f, 0.375f}};
  const char *flows[4] = {"whole", "mask", "helper", "discard"};
  for (NSUInteger n = 1; n <= 4; n *= 4) {
    F4 *c = draw("alone_coverage", 1, n);
    printf("ALONE alone_coverage x%lu: the mask's bits", (unsigned long)n);
    print4("", c[0]);
    printf(", want %lu\n", (unsigned long)n);
    free(c);
    for (int r = 0; r < 5; r++) {
      if (n == 1 && r > 0 && r < 4) continue;
      if (r == 4) {
        gAt[0] = gAt[1] = -0.25f;
      } else if (n == 1) {
        gAt[0] = gAt[1] = 0;
      } else {
        gAt[0] = sample_at[r][0];
        gAt[1] = sample_at[r][1];
      }
      for (int f = 0; f < 4; f++) {
        char name[64];
        snprintf(name, sizeof name, "alone_%s_%s", flows[f], reads[r]);
        F4 *got = draw(name, 1, n);
        report(name, 1, n, got, want_geometry, NULL);
        free(got);
      }
    }
  }
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      fprintf(stderr, "usage: %s flow|alone\n", argv[0]);
      return 2;
    }
    gDevice = MTLCreateSystemDefaultDevice();
    gQueue = [gDevice newCommandQueue];
    NSError *error = nil;
    gLibrary = [gDevice newLibraryWithSource:@(kSource) options:nil error:&error];
    if (!gLibrary) {
      fprintf(stderr, "library: %s\n", error.localizedDescription.UTF8String);
      return 1;
    }
    printf("DEVICE %s\n", gDevice.name.UTF8String);
    if (strcmp(argv[1], "flow") == 0) {
      flow();
    } else if (strcmp(argv[1], "alone") == 0) {
      alone();
    } else {
      fprintf(stderr, "no case %s\n", argv[1]);
      return 2;
    }
  }
  return 0;
}
