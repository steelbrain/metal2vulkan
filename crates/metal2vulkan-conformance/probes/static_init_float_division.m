// What Metal answers for a program-scope constant that a function constant makes a float division by
// zero, a zero over zero, a division by a `half` past its range, or one whose quotient is subnormal
// (`x` 3e38, `n` 15) or the least normal `half` (`n` 14), in fast and in safe maths.
//
// Build: clang -fobjc-arc -O1 -fmodules -o static_init_float_division static_init_float_division.m \
//          -framework Foundation -framework Metal
// Run: MTL_DEBUG_LAYER unset, no argument: every case, in one process.
//
// `x` (a float) and `n` (an integer) are function constants. The program-scope constants are
// `r = 1 / x`, `q = (x - x) / x` and `h = 1 / half(2^n - 1)`. The kernel writes: 0 to 2 the bits of r, q
// and h; 3 and 4 the bits of r and h read a second time through a branch; 5 and 6 the bits of `r * 2`
// and `r + 1`; 7 `isinf(r)`; 8 `isnan(q)`; 9 `r > 1e30`; 10 and 11 the bits of the same two float
// divisions of a value read from a buffer. An unwritten word reads 0xeeeeeeee.
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1): every case completed (status 4). `r` and `h` are
// IEEE 754's in both modes: `r` 0x7f800000 at 0, 0xff800000 at -0 and the subnormal 0x244bfa at 3e38;
// `h` 0x7c00 at `n` 0, 0x400 at 14, the subnormal 0x200 at 15, 0 at 16 and 31. `q` at a zero is the
// canonical NaN 0x7fc00000 in safe maths, and 0 in fast maths, where MSL leaves a NaN undefined. A
// second read has the same bits. Divided at run time, 1 / 3e38 is 0: the device flushes there.
//
// The translator evaluates these constants by IEEE 754 in both modes
// (`canon::fold`, `Folder::static_float_binop`).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static NSString *const SOURCE =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
     "constant float x [[function_constant(0)]];\n"
     "constant uint n [[function_constant(1)]];\n"
     "constant float r = 1.0f / x;\n"
     "constant float q = (x - x) / x;\n"
     "constant half h = 1.0h / half((1u << (n & 31)) - 1u);\n"
     "kernel void k(device uint *out [[buffer(0)]], device const float *in [[buffer(1)]]) {\n"
     "    out[0] = as_type<uint>(r);\n"
     "    out[1] = as_type<uint>(q);\n"
     "    out[2] = as_type<ushort>(h);\n"
     "    if (in[1] > 0.5f) { out[3] = as_type<uint>(r); out[4] = as_type<ushort>(h); }\n"
     "    out[5] = as_type<uint>(r * 2.0f);\n"
     "    out[6] = as_type<uint>(r + 1.0f);\n"
     "    out[7] = isinf(r);\n"
     "    out[8] = isnan(q);\n"
     "    out[9] = r > 1e30f;\n"
     "    out[10] = as_type<uint>(1.0f / in[0]);\n"
     "    out[11] = as_type<uint>((in[0] - in[0]) / in[0]);\n"
     "}\n";

enum { WORDS = 12 };

static void one(id<MTLDevice> D, id<MTLCommandQueue> Q, id<MTLLibrary> lib, const char *mode, float x, uint32_t n) {
  NSError *e = nil;
  MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
  [v setConstantValue:&x type:MTLDataTypeFloat atIndex:0];
  [v setConstantValue:&n type:MTLDataTypeUInt atIndex:1];
  id<MTLFunction> f = [lib newFunctionWithName:@"k" constantValues:v error:&e];
  if (!f) { printf("RESULT %s x=%g n=%u function error %s\n", mode, x, n, e.localizedDescription.UTF8String); return; }
  id<MTLComputePipelineState> ps = [D newComputePipelineStateWithFunction:f error:&e];
  if (!ps) { printf("RESULT %s x=%g n=%u pipeline error %s\n", mode, x, n, e.localizedDescription.UTF8String); return; }
  id<MTLBuffer> out = [D newBufferWithLength:WORDS * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> in = [D newBufferWithLength:8 options:MTLResourceStorageModeShared];
  memset(out.contents, 0xee, WORDS * 4);
  ((float *)in.contents)[0] = x;
  ((float *)in.contents)[1] = 1.0f;
  id<MTLCommandBuffer> cb = [Q commandBuffer];
  id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
  [ce setComputePipelineState:ps];
  [ce setBuffer:out offset:0 atIndex:0];
  [ce setBuffer:in offset:0 atIndex:1];
  [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [ce endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  printf("RESULT %s x=%g n=%u status=%ld:", mode, x, n, (long)cb.status);
  const uint32_t *w = (const uint32_t *)out.contents;
  for (int i = 0; i < WORDS; i++) printf(" %d:0x%x", i, w[i]);
  printf("\n");
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> D = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> Q = [D newCommandQueue];
    printf("RESULT device=%s os=%s\n", D.name.UTF8String,
           NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    for (int safe = 0; safe < 2; safe++) {
      const char *mode = safe ? "safe" : "fast";
      MTLCompileOptions *o = [MTLCompileOptions new];
      o.mathMode = safe ? MTLMathModeSafe : MTLMathModeFast;
      NSError *e = nil;
      id<MTLLibrary> lib = [D newLibraryWithSource:SOURCE options:o error:&e];
      if (!lib) { printf("RESULT %s library error %s\n", mode, e.localizedDescription.UTF8String); continue; }
      const float xs[] = {0.0f, -0.0f, 2.0f, 3e38f, 1.0f};
      const uint32_t ns[] = {0, 14, 15, 16, 31};
      for (int i = 0; i < 5; i++) one(D, Q, lib, mode, xs[i], ns[i]);
    }
  }
  return 0;
}
