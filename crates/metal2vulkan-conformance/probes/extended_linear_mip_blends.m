// How Metal blends an extended-range texture's two levels under a linear mip filter, for the forms
// `metal2vulkan`'s `lower/sampler/extended.rs` does not blend (`ExtendedRange::blends_levels`: the
// padded `R10Unorm_X6`, `RG10Unorm_X12` and their `_sRGB` twins, `RGB10A2Unorm_sRGB`, the bfloat
// formats) and, in 3D, for `BGR10_XR`, `BGRA10_XR` and their twins, against the rule the 2D
// samples of `BGR10_XR` and `BGRA10_XR` take: the two levels' samples blended by `mix` at the level
// fraction truncated onto sixty-fourths.
//
// Each form's texture (2D 16 x 16, or 3D 16 x 16 x 16, five levels, random codes: a padded form's
// low bits 0, a bfloat form's values in [0, 2)) is sampled by a kernel at 4,096 points per filter
// (nearest, linear), coordinates up to 0.15 past the edges and levels between two (a quarter on a
// sixty-fourth, a quarter one `f32` step beside one, the rest random), through a sampler clamping
// to the edge with a linear mip filter, and at the two levels themselves (the level's integer
// below and above) and at the point's own level through the same sampler with a nearest mip
// filter. For each lane the line counts the samples equal to the rule (`mix(a, b, w)` as
// `a * (1 - w) + b * w` in `f32`, no fused multiply-add), within one `f32` step of it, equal to
// the lower or upper level's sample or to the nearest mip filter's at the point's level (where
// the two levels differ), and equal to the blend at the unrounded fraction, and gives the largest
// distance from the rule, absolute and in units of the two samples' difference, after the level
// count of the texture Metal made. A two-plane form (`RGB10A8_2P_XR10` and its twin) is asked
// only whether a texture of five levels is made.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o extended_linear_mip_blends \
//     extended_linear_mip_blends.m
//   /usr/bin/env -u MTL_DEBUG_LAYER ./extended_linear_mip_blends
#pragma STDC FP_CONTRACT OFF
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SIDE = 16, LEVELS = 5, POINTS = 4096 };

static const char *SRC =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void k2(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],\n"
    "    device const float4 *p [[buffer(0)]], device float4 *o [[buffer(1)]],\n"
    "    uint i [[thread_position_in_grid]]) {\n"
    "  o[i] = t.sample(s, p[i].xy, level(p[i].w));\n"
    "}\n"
    "kernel void k3(texture3d<float> t [[texture(0)]], sampler s [[sampler(0)]],\n"
    "    device const float4 *p [[buffer(0)]], device float4 *o [[buffer(1)]],\n"
    "    uint i [[thread_position_in_grid]]) {\n"
    "  o[i] = t.sample(s, p[i].xyz, level(p[i].w));\n"
    "}\n";

static uint64_t sm = 11;

static uint64_t next64(void) {
  uint64_t z = (sm += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static uint32_t r32(void) { return (uint32_t)(next64() >> 32); }

static float unit(void) { return (float)(r32() >> 8) / 16777216.0f; }

// A form: its raw `MTLPixelFormat`, name, bytes per texel and how a random texel's bytes are made
// (0: every bit random, 1: 16-bit words with their low 6 bits 0, 2: 16-bit bfloats in [0, 2),
// 3: a 32-bit word of three 10-bit fields and two bits 0).
typedef struct {
  NSUInteger raw;
  const char *name;
  int bytes, kind, volume;
} Form;

static void texel(const Form *f, uint8_t *out) {
  for (int b = 0; b < f->bytes; b += 2) {
    uint16_t w = (uint16_t)r32();
    if (f->kind == 1) w &= 0xffc0;
    if (f->kind == 2) w = (uint16_t)(0x3b00 + (r32() % 0x500));  // bfloat 2^-9 .. ~2
    memcpy(out + b, &w, 2);
  }
  if (f->kind == 3) {
    uint32_t w = r32() & 0x3fffffff;
    memcpy(out, &w, 4);
  }
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    printf("device %s\n", dev.name.UTF8String);
    NSError *err = nil;
    MTLCompileOptions *co = [MTLCompileOptions new];
    co.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:co error:&err];
    if (!lib) {
      printf("library: %s\n", err.description.UTF8String);
      return 1;
    }
    id<MTLComputePipelineState> k2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k2"] error:&err];
    id<MTLComputePipelineState> k3 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k3"] error:&err];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    Form forms[] = {
        {576, "R10Unorm_X6", 2, 1, 0},       {577, "R10Unorm_X6_sRGB", 2, 1, 0},
        {578, "RG10Unorm_X12", 4, 1, 0},     {579, "RG10Unorm_X12_sRGB", 4, 1, 0},
        {586, "RGB10A2Unorm_sRGB", 4, 0, 0}, {26, "R16Bfloat", 2, 2, 0},
        {66, "RG16Bfloat", 4, 2, 0},         {116, "RGBA16Bfloat", 8, 2, 0},
        {554, "BGR10_XR", 4, 3, 1},          {555, "BGR10_XR_sRGB", 4, 3, 1},
        {552, "BGRA10_XR", 8, 1, 1},         {553, "BGRA10_XR_sRGB", 8, 1, 1},
        {554, "BGR10_XR", 4, 3, 0},          {552, "BGRA10_XR", 8, 1, 0},
    };
    // The two-plane forms: whether a texture of five levels is made.
    for (NSUInteger raw = 550; raw <= 551; raw++) {
      MTLTextureDescriptor *td = [MTLTextureDescriptor new];
      td.pixelFormat = (MTLPixelFormat)raw;
      td.width = td.height = SIDE;
      td.mipmapLevelCount = LEVELS;
      td.usage = MTLTextureUsageShaderRead;
      td.storageMode = MTLStorageModePrivate;
      id<MTLTexture> t = [dev newTextureWithDescriptor:td];
      printf("RESULT two-plane %lu: a texture of %d levels %s\n", (unsigned long)raw, LEVELS,
             t ? "is made" : "is not made");
    }
    for (unsigned fi = 0; fi < sizeof forms / sizeof forms[0]; fi++) {
      Form f = forms[fi];
      MTLTextureDescriptor *td = [MTLTextureDescriptor new];
      td.textureType = f.volume ? MTLTextureType3D : MTLTextureType2D;
      td.pixelFormat = (MTLPixelFormat)f.raw;
      td.width = td.height = SIDE;
      td.depth = f.volume ? SIDE : 1;
      td.mipmapLevelCount = LEVELS;
      td.usage = MTLTextureUsageShaderRead;
      td.storageMode = MTLStorageModePrivate;
      id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
      if (!tex) {
        printf("RESULT %s %s: no texture\n", f.name, f.volume ? "3d" : "2d");
        continue;
      }
      printf("FORM %s %s: a texture of %lu levels\n", f.name, f.volume ? "3d" : "2d",
             (unsigned long)tex.mipmapLevelCount);
      // Each level's random texels, through a buffer.
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      for (int l = 0; l < LEVELS; l++) {
        NSUInteger w = SIDE >> l, d = f.volume ? w : 1, n = w * w * d;
        NSUInteger row = w * (NSUInteger)f.bytes;
        uint8_t *bytes = malloc(n * f.bytes);
        for (NSUInteger t = 0; t < n; t++) texel(&f, bytes + t * f.bytes);
        id<MTLBuffer> src = [dev newBufferWithBytes:bytes length:n * f.bytes options:MTLResourceStorageModeShared];
        free(bytes);
        [bl copyFromBuffer:src
                   sourceOffset:0
              sourceBytesPerRow:row
            sourceBytesPerImage:row * w
                     sourceSize:MTLSizeMake(w, w, d)
                      toTexture:tex
               destinationSlice:0
               destinationLevel:l
              destinationOrigin:MTLOriginMake(0, 0, 0)];
      }
      [bl endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      for (int linear = 0; linear < 2; linear++) {
        // The points, and the same points at the level below and above.
        float *pts = calloc(POINTS * 4 * 4, sizeof(float));
        for (int i = 0; i < POINTS; i++) {
          float *p = pts + 4 * i;
          for (int c = 0; c < 3; c++) p[c] = unit() * 1.3f - 0.15f;
          int l0 = (int)(r32() % 4);
          float frac;
          uint32_t pick = r32() % 4;
          int k = 1 + (int)(r32() % 63);
          if (pick == 0) {
            frac = (float)k / 64.0f;
          } else if (pick == 1) {
            frac = nextafterf((float)k / 64.0f, (r32() & 1) ? 1.0f : 0.0f);
          } else {
            frac = unit();
            if (frac == 0.0f) frac = 0.5f;
          }
          p[3] = (float)l0 + frac;
          memcpy(pts + 4 * (POINTS + i), p, 16);
          memcpy(pts + 4 * (2 * POINTS + i), p, 16);
          memcpy(pts + 4 * (3 * POINTS + i), p, 16);
          pts[4 * (POINTS + i) + 3] = (float)l0;
          pts[4 * (2 * POINTS + i) + 3] = (float)(l0 + 1);
        }
        id<MTLBuffer> pb = [dev newBufferWithBytes:pts length:POINTS * 64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:POINTS * 64 options:MTLResourceStorageModeShared];
        id<MTLSamplerState> ss[2];
        for (int mip = 0; mip < 2; mip++) {
          MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
          sd.minFilter = sd.magFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
          sd.mipFilter = mip ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear;
          sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
          ss[mip] = [dev newSamplerStateWithDescriptor:sd];
        }
        cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:f.volume ? k3 : k2];
        [en setTexture:tex atIndex:0];
        for (int part = 0; part < 4; part++) {
          [en setSamplerState:ss[part == 0 ? 0 : 1] atIndex:0];
          [en setBuffer:pb offset:part * POINTS * 16 atIndex:0];
          [en setBuffer:ob offset:part * POINTS * 16 atIndex:1];
          [en dispatchThreads:MTLSizeMake(POINTS, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [en endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          printf("RESULT %s: command buffer status %ld\n", f.name, (long)cb.status);
          return 1;
        }
        const float *o = ob.contents;
        long lanes = 0, rule = 0, ulp = 0, lower = 0, upper = 0, unrounded = 0, flat = 0, nearest = 0;
        double maxd = 0, maxrel = 0;
        int shown = 0;
        for (int i = 0; i < POINTS; i++) {
          float frac = pts[4 * i + 3] - floorf(pts[4 * i + 3]);
          float w = floorf(frac * 64.0f) / 64.0f;
          for (int c = 0; c < 4; c++) {
            float x = o[4 * i + c], a = o[4 * (POINTS + i) + c], b = o[4 * (2 * POINTS + i) + c];
            nearest += x == o[4 * (3 * POINTS + i) + c] && a != b;
            if (isnan(x) || isnan(a) || isnan(b)) continue;
            lanes++;
            float one = 1.0f - w;
            float pa = a * one;
            float pb2 = b * w;
            float m = pa + pb2;
            float mu = (float)((double)a + ((double)b - (double)a) * (double)frac);
            if (a == b) flat++;
            rule += x == m;
            ulp += fabsf(x - m) <= fabsf(nextafterf(m, INFINITY) - m);
            lower += x == a && a != b;
            upper += x == b && a != b;
            unrounded += x == mu;
            double d = fabs((double)x - (double)m);
            if (d > maxd) maxd = d;
            if (a != b) {
              double rel = d / fabs((double)b - (double)a);
              if (rel > maxrel) maxrel = rel;
            }
            if (x != m && shown < 4) {
              shown++;
              printf("  %s %s point (%.6g %.6g %.6g) level %.9g lane %d: %.9g, rule %.9g (levels %.9g %.9g, w %.6g)\n",
                     f.name, linear ? "linear" : "nearest", pts[4 * i], pts[4 * i + 1], pts[4 * i + 2],
                     pts[4 * i + 3], c, x, m, a, b, w);
            }
          }
        }
        printf("RESULT %s %s %s: %ld lanes (%ld of equal levels); the rule %ld, within an f32 step %ld; "
               "the lower level %ld, the upper %ld, the nearest mip filter's at the level %ld (of unequal levels); "
               "the unrounded fraction %ld; largest distance %.3g (%.4g of the levels' difference)\n",
               f.name, f.volume ? "3d" : "2d", linear ? "linear" : "nearest", lanes, flat, rule, ulp, lower,
               upper, nearest, unrounded, maxd, maxrel);
        free(pts);
      }
    }
  }
  return 0;
}
