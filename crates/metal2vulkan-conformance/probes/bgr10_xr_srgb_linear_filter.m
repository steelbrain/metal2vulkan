// How Metal filters `BGR10_XR_sRGB`: the arithmetic of a linear sample's four decoded texels, of the
// blend of two levels, and of a `half` result, beside the rules `metal2vulkan`'s
// `lower/sampler/xr_srgb.rs` takes (`terms`, `taps`, `away`) and those it does not. No recording can tell them apart alone: they differ by one
// step of 1/8192 at a few samples in a thousand.
//
// Random codes in a 64 x 64 texture of seven levels are sampled by a kernel at points whose
// fractions are random 256ths, at the base level (clamp to edge, repeat, mirrored repeat, clamp to
// zero, an opaque white border, a texel offset, an array layer, a swizzled view) and between two
// levels at whole 64ths. The texels' values are Metal's own, read from a texture of every code. For
// each run the line counts the lanes whose answer equals:
//   exact    the four values, whole 1/8192 steps, times their weights in 1/65536, summed exactly
//            and rounded to a step, a half step up;
//   terms    each product rounded down to 1/512 of a step first, then summed and rounded so;
// and of a `half` result, the `float` answer to the nearest `half`:
//   away     a tie away from zero;  even     a tie to the even `half`;
// with the ties themselves counted. Between levels, of the two levels' four-tap sums A and B:
//   steps    A and B rounded to steps (`terms`), blended in 1/64 and rounded, a half step up;
//   sums     A and B left in 1/512 of a step, each times its weight rounded down to 1/512, summed
//            and rounded so;
//   taps     each tap's weight shared between the levels in 64ths and rounded to 1/65536, a half
//            up, its product with it rounded down to 1/512, the eight summed and rounded so: the
//            nearest of the rules tried, the lowering's.
// Then a read, a nearest sample and a gather of every code as `half`, by the two tie rules.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o bgr10_xr_srgb_linear_filter \
//     bgr10_xr_srgb_linear_filter.m
//   /usr/bin/env -u MTL_DEBUG_LAYER ./bgr10_xr_srgb_linear_filter
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SIDE = 64, LEVELS = 7, POINTS = 1 << 18, LAYERS = 3 };

static const char *SRC =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define K(name, T, TEX, CALL) \\\n"
    "kernel void name(TEX<T> t [[texture(0)]], sampler s [[sampler(0)]], \\\n"
    "    device const float4 *p [[buffer(0)]], device T##4 *o [[buffer(1)]], \\\n"
    "    uint i [[thread_position_in_grid]]) { o[i] = CALL; }\n"
    "K(plain_float, float, texture2d, t.sample(s, p[i].xy, level(p[i].w)))\n"
    "K(plain_half, half, texture2d, t.sample(s, p[i].xy, level(p[i].w)))\n"
    "K(offset_float, float, texture2d, t.sample(s, p[i].xy, level(p[i].w), int2(3, -2)))\n"
    "K(offset_half, half, texture2d, t.sample(s, p[i].xy, level(p[i].w), int2(3, -2)))\n"
    "K(array_float, float, texture2d_array, t.sample(s, p[i].xy, 1, level(p[i].w)))\n"
    "K(array_half, half, texture2d_array, t.sample(s, p[i].xy, 1, level(p[i].w)))\n"
    "K(gather_float, float, texture2d, t.gather(s, p[i].xy, int2(0), component::x))\n"
    "K(gather_half, half, texture2d, t.gather(s, p[i].xy, int2(0), component::x))\n"
    "K(read_float, float, texture2d, t.read(uint2(p[i].xy)))\n"
    "K(read_half, half, texture2d, t.read(uint2(p[i].xy)))\n";

static uint64_t sm = 19;
static uint64_t next64(void) {
  uint64_t z = (sm += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static uint32_t r32(void) { return (uint32_t)(next64() >> 32); }

static id<MTLDevice> dev;
static id<MTLLibrary> lib;
static id<MTLCommandQueue> queue;
static uint32_t *texels[LAYERS][LEVELS];
static int32_t table[1024];

static id<MTLBuffer> run(NSString *name, id<MTLTexture> t, id<MTLSamplerState> s, id<MTLBuffer> points, NSUInteger n) {
  NSError *err = nil;
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
  id<MTLBuffer> out = [dev newBufferWithLength:n * 16 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:p];
  [e setTexture:t atIndex:0];
  [e setSamplerState:s atIndex:0];
  [e setBuffer:points offset:0 atIndex:0];
  [e setBuffer:out offset:0 atIndex:1];
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) printf("RESULT %s: status %ld\n", name.UTF8String, (long)cb.status);
  return out;
}

static id<MTLTexture> texture(MTLTextureType type, int w, int h, int levels, int layers) {
  MTLTextureDescriptor *d = [MTLTextureDescriptor new];
  d.textureType = type;
  d.pixelFormat = MTLPixelFormatBGR10_XR_sRGB;
  d.width = w;
  d.height = h;
  d.mipmapLevelCount = levels;
  d.arrayLength = layers;
  d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
  d.storageMode = MTLStorageModeShared;
  return [dev newTextureWithDescriptor:d];
}

// Tap `i` of an axis of `n` under `mode`, -1 for the border.
static int tap(int i, int n, MTLSamplerAddressMode mode) {
  if (mode == MTLSamplerAddressModeRepeat) return ((i % n) + n) % n;
  if (mode == MTLSamplerAddressModeMirrorRepeat) {
    int m = ((i % (2 * n)) + 2 * n) % (2 * n);
    return m < n ? m : 2 * n - 1 - m;
  }
  if (mode == MTLSamplerAddressModeClampToEdge) return i < 0 ? 0 : i >= n ? n - 1 : i;
  return i >= 0 && i < n ? i : -1;
}

typedef struct {
  int64_t v[4], w[4];  // a lane's four values in steps, and their weights in 1/65536
} Quad;

// The footprint of level `l` at base-level position `q` (1/256 of a base texel from its first
// texel's centre), lane `c`.
static Quad quad(int layer, int l, const int64_t q[2], MTLSamplerAddressMode mode, int white, const int off[2], int c) {
  int n = SIDE >> l, at[2][2], k[2];
  for (int a = 0; a < 2; a++) {
    // The base position in 1/256 of level l's texels: exact, as the points are whole there.
    int64_t p = (q[a] + 128) >> l;
    p -= 128;
    int64_t i = p >> 8;
    k[a] = (int)(p & 255);
    at[a][0] = tap((int)i + off[a], n, mode);
    at[a][1] = tap((int)i + 1 + off[a], n, mode);
    // One texel under both taps weighs whole.
    if (at[a][0] == at[a][1]) k[a] = 0;
  }
  Quad r;
  for (int t = 0; t < 4; t++) {
    int x = at[0][t & 1], y = at[1][t >> 1];
    int wx = t & 1 ? k[0] : 256 - k[0], wy = t >> 1 ? k[1] : 256 - k[1];
    r.w[t] = (int64_t)wx * wy;
    if (x < 0 || y < 0) r.v[t] = white || (c == 3 && mode == MTLSamplerAddressModeClampToZero) ? 8192 : 0;
    else {
      uint32_t word = texels[layer][l][y * n + x];
      r.v[t] = c == 3 ? 8192 : table[word >> (c == 0 ? 20 : c == 1 ? 10 : 0) & 1023];
    }
  }
  return r;
}

static int64_t exact(Quad f) {
  int64_t s = 0;
  for (int t = 0; t < 4; t++) s += f.v[t] * f.w[t];
  return (s + 32768) >> 16;
}
static int64_t sum512(Quad f) {
  int64_t s = 0;
  for (int t = 0; t < 4; t++) s += f.v[t] * f.w[t] >> 7;
  return s;
}
static int64_t terms(Quad f) { return (sum512(f) + 256) >> 9; }

static float halved(float x, int away, int *tie) {
  if (x == 0.0f) return x;
  float step = ldexpf(1.0f, (int)floorf(log2f(fabsf(x))) - 10);
  float q = x / step, f = floorf(q);
  *tie = q - f == 0.5f;
  if (*tie) return (away ? (x > 0 ? f + 1 : f) : (fmodf(f, 2) == 0 ? f : f + 1)) * step;
  return roundf(q) * step;
}

static void halves(const char *what, const float *f, id<MTLBuffer> half, NSUInteger lanes) {
  const __fp16 *h = half.contents;
  long away = 0, even = 0, ties = 0;
  for (NSUInteger i = 0; i < lanes; i++) {
    int tie = 0;
    away += halved(f[i], 1, &tie) == (float)h[i];
    even += halved(f[i], 0, &tie) == (float)h[i];
    ties += tie;
  }
  printf("RESULT %s half: %lu lanes, %ld ties; away %ld, even %ld\n", what, (unsigned long)lanes, ties, away, even);
}

int main(void) {
  @autoreleasepool {
    dev = MTLCreateSystemDefaultDevice();
    printf("device %s, %s\n", dev.name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    NSError *err = nil;
    MTLCompileOptions *co = [MTLCompileOptions new];
    co.mathMode = MTLMathModeSafe;
    lib = [dev newLibraryWithSource:@(SRC) options:co error:&err];
    if (!lib) {
      printf("library: %s\n", err.description.UTF8String);
      return 1;
    }
    queue = [dev newCommandQueue];

    // Metal's value of every code, and its `half` by a read, a nearest sample and a gather.
    id<MTLTexture> codes = texture(MTLTextureType2D, 1024, 1, 1, 1);
    uint32_t *line = malloc(4096);
    for (uint32_t i = 0; i < 1024; i++) line[i] = i | i << 10 | i << 20 | 3u << 30;
    [codes replaceRegion:MTLRegionMake2D(0, 0, 1024, 1) mipmapLevel:0 withBytes:line bytesPerRow:4096];
    float *pts = calloc(POINTS * 4, sizeof(float));
    for (int i = 0; i < 1024; i++) pts[4 * i] = (float)i;
    id<MTLBuffer> at = [dev newBufferWithBytes:pts length:1024 * 16 options:MTLResourceStorageModeShared];
    for (int i = 0; i < 1024; i++) pts[4 * i] = ((float)i + 0.5f) / 1024.0f, pts[4 * i + 1] = 0.5f;
    id<MTLBuffer> centres = [dev newBufferWithBytes:pts length:1024 * 16 options:MTLResourceStorageModeShared];
    id<MTLSamplerState> nearest = [dev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
    id<MTLBuffer> values = run(@"read_float", codes, nearest, at, 1024);
    long off_grid = 0;
    for (int i = 0; i < 1024; i++) {
      const float *v = (const float *)values.contents + 4 * i;
      table[i] = (int32_t)(v[0] * 8192.0f);
      off_grid += (float)table[i] / 8192.0f != v[0] || v[1] != v[0] || v[2] != v[0] || v[3] != 1.0f;
    }
    printf("RESULT values: %ld of 1024 codes off a step, or unlike between lanes\n", off_grid);
    halves("read", values.contents, run(@"read_half", codes, nearest, at, 1024), 4096);
    halves("nearest", run(@"plain_float", codes, nearest, centres, 1024).contents, run(@"plain_half", codes, nearest, centres, 1024), 4096);
    halves("gather", run(@"gather_float", codes, nearest, centres, 1024).contents, run(@"gather_half", codes, nearest, centres, 1024), 4096);

    id<MTLTexture> flat = texture(MTLTextureType2D, SIDE, SIDE, LEVELS, 1);
    id<MTLTexture> array = texture(MTLTextureType2DArray, SIDE, SIDE, LEVELS, LAYERS);
    for (int layer = 0; layer < LAYERS; layer++)
      for (int l = 0; l < LEVELS; l++) {
        int n = SIDE >> l;
        texels[layer][l] = malloc(4 * n * n);
        for (int i = 0; i < n * n; i++) texels[layer][l][i] = r32();
        MTLRegion region = MTLRegionMake2D(0, 0, n, n);
        if (layer == 0) [flat replaceRegion:region mipmapLevel:l withBytes:texels[0][l] bytesPerRow:4 * n];
        [array replaceRegion:region mipmapLevel:l slice:layer withBytes:texels[layer][l] bytesPerRow:4 * n bytesPerImage:4 * n * n];
      }
    MTLTextureSwizzleChannels turned = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleOne, MTLTextureSwizzleRed, MTLTextureSwizzleGreen);
    id<MTLTexture> view = [flat newTextureViewWithPixelFormat:MTLPixelFormatBGR10_XR_sRGB textureType:MTLTextureType2D levels:NSMakeRange(0, LEVELS) slices:NSMakeRange(0, 1) swizzle:turned];
    int turn[4] = {2, 3, 0, 1};

    struct {
      const char *what;
      MTLSamplerAddressMode mode;
      int white, offset, array, view;
    } cases[] = {
        {"clamp to edge", MTLSamplerAddressModeClampToEdge, 0, 0, 0, 0},
        {"repeat", MTLSamplerAddressModeRepeat, 0, 0, 0, 0},
        {"mirrored repeat", MTLSamplerAddressModeMirrorRepeat, 0, 0, 0, 0},
        {"clamp to zero", MTLSamplerAddressModeClampToZero, 0, 0, 0, 0},
        {"opaque white border", MTLSamplerAddressModeClampToBorderColor, 1, 0, 0, 0},
        {"offset, repeat", MTLSamplerAddressModeRepeat, 0, 1, 0, 0},
        {"offset, opaque white border", MTLSamplerAddressModeClampToBorderColor, 1, 1, 0, 0},
        {"array", MTLSamplerAddressModeClampToEdge, 0, 0, 1, 0},
        {"swizzled view, repeat", MTLSamplerAddressModeRepeat, 0, 0, 0, 1},
    };
    int64_t(*q)[2] = malloc(POINTS * 16);
    int *part = malloc(POINTS * sizeof(int));
    for (unsigned ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
      for (int mip = 0; mip < 2; mip++) {
        for (int i = 0; i < POINTS; i++) {
          // Up to four texels past each edge. Between levels, on a grid that is whole 256ths of a
          // texel of both.
          int l = mip ? (int)(r32() % 4) : 0;
          for (int a = 0; a < 2; a++) {
            int64_t p = (int64_t)(r32() % ((SIDE + 8) * 256)) - 4 * 256;
            if (mip) p &= ~((2ll << l) - 1);
            q[i][a] = p - 128;
            pts[4 * i + a] = (float)p / (SIDE * 256.0f);
          }
          part[i] = mip ? l * 64 + 1 + (int)(r32() % 63) : 0;
          pts[4 * i + 3] = (float)part[i] / 64.0f;
        }
        id<MTLBuffer> points = [dev newBufferWithBytes:pts length:POINTS * 16 options:MTLResourceStorageModeShared];
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.mipFilter = mip ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNotMipmapped;
        sd.sAddressMode = sd.tAddressMode = cases[ci].mode;
        sd.borderColor = cases[ci].white ? MTLSamplerBorderColorOpaqueWhite : MTLSamplerBorderColorTransparentBlack;
        id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:sd];
        NSString *kernel = cases[ci].array ? @"array_" : cases[ci].offset ? @"offset_" : @"plain_";
        id<MTLTexture> t = cases[ci].array ? array : cases[ci].view ? view : flat;
        id<MTLBuffer> f = run([kernel stringByAppendingString:@"float"], t, s, points, POINTS);
        id<MTLBuffer> h = run([kernel stringByAppendingString:@"half"], t, s, points, POINTS);
        const float *x = f.contents;
        int off[2] = {cases[ci].offset ? 3 : 0, cases[ci].offset ? -2 : 0};
        long n[5] = {0}, worst = 0, off_step = 0;
        for (int i = 0; i < POINTS; i++)
          for (int c = 0; c < 4; c++) {
            int lane = cases[ci].view ? turn[c] : c, layer = cases[ci].array ? 1 : 0, l = part[i] / 64, j = part[i] % 64;
            float got = x[4 * i + c] * 8192.0f;
            off_step += got != floorf(got);
            int64_t g = (int64_t)got;
            Quad a = quad(layer, l, q[i], cases[ci].mode, cases[ci].white, off, lane);
            // A view's lane that is alpha reads alpha's one inside; the border's own lane outside.
            if (!mip) {
              n[0] += g == exact(a);
              n[1] += g == terms(a);
              if (labs((long)(g - terms(a))) > worst) worst = labs((long)(g - terms(a)));
            } else {
              Quad b = quad(layer, l + 1, q[i], cases[ci].mode, cases[ci].white, off, lane);
              int64_t steps = (terms(a) * (64 - j) + terms(b) * j + 32) >> 6;
              int64_t sums = ((sum512(a) * (64 - j) >> 6) + (sum512(b) * j >> 6) + 256) >> 9;
              int64_t taps = 0;
              for (int k = 0; k < 4; k++) taps += (a.v[k] * ((a.w[k] * (64 - j) + 32) >> 6) >> 7) + (b.v[k] * ((b.w[k] * j + 32) >> 6) >> 7);
              taps = (taps + 256) >> 9;
              n[2] += g == steps;
              n[3] += g == sums;
              n[4] += g == taps;
              if (labs((long)(g - taps)) > worst) worst = labs((long)(g - taps));
            }
          }
        long lanes = 4l * POINTS;
        if (!mip) printf("RESULT %s, one level: %ld lanes, %ld off a step; exact %ld, terms %ld, the farthest from terms %ld steps\n", cases[ci].what, lanes, off_step, n[0], n[1], worst);
        else printf("RESULT %s, two levels: %ld lanes, %ld off a step; steps %ld, sums %ld, taps %ld, the farthest from taps %ld steps\n", cases[ci].what, lanes, off_step, n[2], n[3], n[4], worst);
        halves(cases[ci].what, x, h, lanes);
      }
    }
  }
  return 0;
}
