// What a store to a packed float pixel type of a buffer writes: `device rg11b10f<T> *p; p[i] = v`
// and `device rgb9e5<T> *p; p[i] = v` (MSL 2.7), `T` being `float3` and `half3`, which Metal's
// compiler makes a call of `air.pack.unorm.rg11b10f` or `air.pack.unorm.rgb9e5`. MSL 8.7.4 bounds
// the first's conversion by half a unit in the last place and takes a value below zero to zero, and
// 8.7.5 gives the second's rule; neither says what a value past an 11-bit or 10-bit float's largest
// finite one, an infinity or a NaN stores in the first.
//
// Four kernels each store 65,536 pixels, built with safe and with fast math, and the words are
// compared with candidate rules computed here: toward zero, nearest even with an overflow to the
// infinity or held at the largest finite value and, for `rgb9e5`, the shared exponent of the largest
// clamped channel with each mantissa rounded (toward zero, to nearest even, half up), a mantissa of
// 512 moving the exponent up. The pixels are the red, green and blue of
// `texture_write_rounding_storage.m`'s texels (zeros, infinities, NaN, negatives, denormals, the
// formats' largest finite values and the values past them, ties, random values). `HASH` lines give
// the FNV-1a hashes of the inputs and of each kernel's words, which `metal2vulkan`'s test
// `packed_float_stores_are_metals` holds its words to; `WORD` lines the named values' words.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o packed_float_stores \
//     packed_float_stores.m
//   /usr/bin/env -u MTL_DEBUG_LAYER ./packed_float_stores
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The pixels, and how many of the first are the named values.
enum { N = 65536, NAMED = 52 };

static const char *SRC =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define STORE(NAME, PIXEL, T)                                                              \\\n"
    "  kernel void NAME(device const vec<T, 4> *src [[buffer(0)]],                              \\\n"
    "      device PIXEL<vec<T, 3>> *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {    \\\n"
    "    out[i] = src[i].xyz;                                                                   \\\n"
    "  }\n"
    "STORE(rg11b10f_float, rg11b10f, float)\n"
    "STORE(rg11b10f_half, rg11b10f, half)\n"
    "STORE(rgb9e5_float, rgb9e5, float)\n"
    "STORE(rgb9e5_half, rgb9e5, half)\n";

enum Round { RTZ, RNE, RHU };
enum Over { INF, SAT };

// `v` as a float of `mb` mantissa and `eb` exponent bits (signed where `sign`), rounded by `r`, a
// value past the largest finite one to the infinity or held at the largest (`o`; toward zero
// always held). A NaN is the quiet NaN of the top mantissa bit; an unsigned format's negative 0.
static uint32_t enc(double v, int mb, int eb, int sign, enum Round r, enum Over o) {
  uint32_t expall = (1u << eb) - 1, bias = (1u << (eb - 1)) - 1, s = 0;
  if (isnan(v)) return (expall << mb) | (1u << (mb - 1));
  if (v < 0 || (v == 0 && signbit(v))) {
    if (!sign) return 0;
    s = 1u << (mb + eb);
    v = -v;
  }
  uint32_t maxfin = ((expall - 1) << mb) | ((1u << mb) - 1);
  if (isinf(v)) return s | (expall << mb);
  if (v == 0) return s;
  int x;
  frexp(v, &x);
  int e = x - 1;
  int denorm = e < 1 - (int)bias;
  double q = denorm ? ldexp(v, (int)bias - 1 + mb) : ldexp(v, mb - e);
  double qi = r == RTZ ? floor(q) : r == RNE ? nearbyint(q) : floor(q + 0.5);
  uint32_t code;
  if (denorm) {
    code = (uint32_t)qi;
  } else {
    if (qi >= ldexp(1, mb + 1)) {
      e += 1;
      qi = ldexp(1, mb);
    }
    if (e + (int)bias >= (int)expall) return s | ((r == RTZ || o == SAT) ? maxfin : (expall << mb));
    code = ((uint32_t)(e + (int)bias) << mb) | ((uint32_t)qi - (1u << mb));
  }
  return s | code;
}

static double clamp9(double v) { return isnan(v) || v < 0 ? 0 : v > 65408 ? 65408 : v; }

// RGB9E5: the shared exponent of the largest clamped channel, each mantissa rounded by `r`; a
// largest mantissa of 512 moves the exponent up where `bump`, else is held at 511.
static uint32_t rgb9e5(const double *c, enum Round r, int bump) {
  double v[3], mx = 0;
  for (int i = 0; i < 3; i++) {
    v[i] = clamp9(c[i]);
    if (v[i] > mx) mx = v[i];
  }
  if (mx == 0) return 0;
  int x;
  frexp(mx, &x);
  int e = (x - 1 < -16 ? -16 : x - 1) + 16;
  for (int pass = 0; pass < 2; pass++) {
    uint32_t m[3], over = 0;
    for (int i = 0; i < 3; i++) {
      double q = ldexp(v[i], 24 - e);
      double qi = r == RTZ ? floor(q) : r == RNE ? nearbyint(q) : floor(q + 0.5);
      if (qi > 511) {
        over = 1;
        qi = 511;
      }
      m[i] = (uint32_t)qi;
    }
    if (over && bump && pass == 0 && e < 31) {
      e += 1;
      continue;
    }
    return ((uint32_t)e << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
  }
  return 0;
}

// The inputs' generator (SplitMix64 from 7), which `metal2vulkan`'s test of the words
// (`lower/arith/tests/color_write.rs`, `probe_texels`) takes again.
static uint64_t sm = 7;

static uint64_t next64(void) {
  uint64_t z = (sm += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static uint32_t r32(void) { return (uint32_t)(next64() >> 32); }

// FNV-1a over `n` bytes, from `h`.
static uint64_t fnv(uint64_t h, const void *p, size_t n) {
  const uint8_t *b = p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

static const uint64_t FNV0 = 0xcbf29ce484222325ull;

static float vals[40000];
static int nv;

static void add(double v) {
  if (nv < 40000) vals[nv++] = (float)v;
}

static void build_values(void) {
  double sp[] = {0, -0.0, -1, -65504, INFINITY, -INFINITY, NAN, 65504, 65505, 65519, 65519.99,
                 65520, 65521, 65536, 1e5, 1e9, 65024, 65040, 65055.99, 65056, 65057, 64512,
                 64528, 64543.99, 64544, 64545, 65408, 65407, 65409, 65416, 65424, 65471, 65472,
                 65473, 1e-10, 1e-40, ldexp(1, -24), ldexp(1, -25), ldexp(3, -26), ldexp(1, -20),
                 ldexp(1, -21), ldexp(3, -22), ldexp(1, -24) * 1.5, ldexp(1, -14), ldexp(1, -15),
                 ldexp(1, -16), ldexp(1, -17), 0.5, 1, 1.5, 2, 3};
  for (unsigned i = 0; i < sizeof sp / sizeof sp[0]; i++) add(sp[i]);
  int widths[] = {10, 9, 8, 6, 5};
  for (int wi = 0; wi < 5; wi++) {
    int mb = widths[wi];
    for (int e = -26; e <= 16; e++) {
      int ks[8] = {0, 1, 2, 3, (1 << mb) - 2, (1 << mb) - 1, 0, 0};
      ks[6] = (int)(r32() % (1u << mb));
      ks[7] = (int)(r32() % (1u << mb));
      for (int k = 0; k < 8; k++) {
        float t = (float)ldexp(1.0 + (ks[k] + 0.5) / ldexp(1, mb), e);
        add(t);
        add(nextafterf(t, INFINITY));
        add(nextafterf(t, -INFINITY));
      }
    }
  }
  while (nv < 12000) {
    int e = (int)(r32() % 44) - 27;
    uint32_t mant = r32() & 0x7fffff;
    double v = ldexp(1.0 + (double)mant / 8388608.0, e);
    int neg = r32() % 16 == 0;
    add(neg ? -v : v);
  }
}

static double urand(void) { return (double)((r32() & 0xffffff) + 1) / 16777216.0; }

static uint32_t rg11b10f(const double *v, enum Round r, enum Over o) {
  return enc(v[0], 6, 5, 0, r, o) | (enc(v[1], 6, 5, 0, r, o) << 11) | (enc(v[2], 5, 5, 0, r, o) << 22);
}

// Whether every 11-bit and 10-bit field of `a` and `b` is the same, two NaNs of any fraction being
// the same.
static int same_but_nans(uint32_t a, uint32_t b) {
  const int at[3] = {0, 11, 22}, mb[3] = {6, 6, 5};
  for (int c = 0; c < 3; c++) {
    uint32_t top = 31u << mb[c], m = (1u << (mb[c] + 5)) - 1, x = (a >> at[c]) & m, y = (b >> at[c]) & m;
    if (x != y && !(x > top && y > top)) return 0;
  }
  return 1;
}

int main(void) {
  @autoreleasepool {
    build_values();
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    printf("device %s, %s\n", dev.name.UTF8String,
           NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    float *ftex = calloc(N * 4, sizeof(float));
    __fp16 *htex = calloc(N * 4, sizeof(__fp16));
    for (int i = 0; i < N; i++) {
      float *t = ftex + 4 * i;
      if (i < nv) {
        t[0] = t[1] = t[2] = t[3] = vals[i];
      } else {
        float r = vals[r32() % (uint32_t)nv];
        t[0] = r;
        t[1] = (float)(r * urand());
        if (r32() % 4 == 0) {
          t[2] = vals[r32() % (uint32_t)nv];
        } else {
          t[2] = (float)(r * urand());
        }
        t[3] = vals[r32() % (uint32_t)nv];
      }
      for (int c = 0; c < 4; c++) htex[4 * i + c] = (__fp16)t[c];
    }
    printf("HASH inputs %016llx halves %016llx values %d\n", (unsigned long long)fnv(FNV0, ftex, N * 16),
           (unsigned long long)fnv(FNV0, htex, N * 8), nv);
    id<MTLBuffer> in[2] = {[dev newBufferWithBytes:ftex length:N * 16 options:MTLResourceStorageModeShared],
                           [dev newBufferWithBytes:htex length:N * 8 options:MTLResourceStorageModeShared]};
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSString *names[4] = {@"rg11b10f_float", @"rg11b10f_half", @"rgb9e5_float", @"rgb9e5_half"};
    for (int fast = 0; fast < 2; fast++) {
      NSError *err = nil;
      MTLCompileOptions *co = [MTLCompileOptions new];
      co.mathMode = fast ? MTLMathModeFast : MTLMathModeSafe;
      id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:co error:&err];
      if (!lib) {
        printf("library: %s\n", err.description.UTF8String);
        return 1;
      }
      for (int k = 0; k < 4; k++) {
        const char *math = fast ? "fast" : "safe", *name = names[k].UTF8String;
        id<MTLComputePipelineState> ps =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:names[k]] error:&err];
        if (!ps) {
          printf("%s %s: pipeline: %s\n", name, math, err.description.UTF8String);
          return 1;
        }
        id<MTLBuffer> out = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        memset(out.contents, 0xA5, N * 4);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:ps];
        [en setBuffer:in[k & 1] offset:0 atIndex:0];
        [en setBuffer:out offset:0 atIndex:1];
        [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [en endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          printf("%s %s: command buffer status %ld\n", name, math, (long)cb.status);
          return 1;
        }
        const uint32_t *w = out.contents;
        printf("HASH %s %s %016llx\n", name, math, (unsigned long long)fnv(FNV0, w, N * 4));
        const char *rules[2][4] = {{"rtz", "rne-inf", "rne-sat", "rtz-sat-inf"}, {"rtz", "rne", "rhu", "rtz-bump"}};
        long hits[4] = {0}, but_nans[4] = {0};
        for (int i = 0; i < N; i++) {
          double v[3];
          for (int c = 0; c < 3; c++) v[c] = (k & 1) ? (double)htex[4 * i + c] : (double)ftex[4 * i + c];
          uint32_t cand[4];
          if (k < 2) {
            double held[3];
            for (int c = 0; c < 3; c++) held[c] = isinf(v[c]) && v[c] > 0 ? 65535.0 : v[c];
            cand[0] = rg11b10f(v, RTZ, SAT);
            cand[1] = rg11b10f(v, RNE, INF);
            cand[2] = rg11b10f(v, RNE, SAT);
            cand[3] = rg11b10f(held, RTZ, SAT);  // the infinity held at the largest too
          } else {
            cand[0] = rgb9e5(v, RTZ, 0);
            cand[1] = rgb9e5(v, RNE, 1);
            cand[2] = rgb9e5(v, RHU, 1);
            cand[3] = rgb9e5(v, RTZ, 1);
          }
          for (int c = 0; c < 4; c++) {
            hits[c] += cand[c] == w[i];
            but_nans[c] += k < 2 ? same_but_nans(cand[c], w[i]) : cand[c] == w[i];
          }
        }
        int best = 0;
        for (int c = 1; c < 4; c++)
          if (but_nans[c] > but_nans[best]) best = c;
        for (int c = 0; c < 4; c++)
          printf("  candidate %-11s %ld of %d, NaN fractions aside %ld\n", rules[k / 2][c], hits[c], N, but_nans[c]);
        // The named values' words, then the first pixels the best candidate misses.
        for (int i = 0; i < NAMED; i++) {
          double v = (k & 1) ? (double)htex[4 * i] : (double)ftex[4 * i];
          printf("WORD %s %s %.9g (%a) %08x: %03x %03x %03x\n", name, math, v, v, w[i], w[i] & 0x7ff,
                 (w[i] >> 11) & 0x7ff, w[i] >> 22);
        }
        int shown = 0;
        for (int i = 0; i < N && shown < 24; i++) {
          double v[3], held[3];
          for (int c = 0; c < 3; c++) {
            v[c] = (k & 1) ? (double)htex[4 * i + c] : (double)ftex[4 * i + c];
            held[c] = isinf(v[c]) && v[c] > 0 ? 65535.0 : v[c];
          }
          uint32_t want = k < 2 ? (best == 3 ? rg11b10f(held, RTZ, SAT)
                                             : rg11b10f(v, best ? RNE : RTZ, best == 1 ? INF : SAT))
                                : rgb9e5(v, best == 1 ? RNE : best == 2 ? RHU : RTZ, best != 0);
          if (k < 2 ? same_but_nans(want, w[i]) : want == w[i]) continue;
          shown++;
          printf("  MISS %s of %s: in (%.9g %.9g %.9g) stored %08x, the rule %08x\n", rules[k / 2][best], name, v[0],
                 v[1], v[2], w[i], want);
        }
      }
    }
  }
  return 0;
}
