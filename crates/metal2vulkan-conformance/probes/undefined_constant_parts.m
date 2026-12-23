// What Metal answers for the parts of a value that a function constant without a value does not
// reach, and for a program-scope float computed from a function constant that is 0.
//
// `float4(c, 0, 0, 1)` with `c` left without a value has one undefined lane; the translator keeps
// the other lanes (`canon::sccp`, `canon::static_init`, `canon::tests::undefined_parts`). A
// program-scope `scale * 2.0f` with `scale` 0 is a zero (`canon::fold`,
// `static_initializer_float_arithmetic_folds_a_zero_operand`).
//
// Build: clang -fobjc-arc -O1 -fmodules -o undefined_constant_parts undefined_constant_parts.m \
//          -framework Foundation -framework Metal
// Run: ./undefined_constant_parts, MTL_DEBUG_LAYER unset. Each case is a library, a kernel and a
// pipeline of its own; its one thread writes the words named beside it. The output buffer starts
// filled with 0xee bytes, so an unwritten word reads 0xeeeeeeee.
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1): every case made its pipeline and completed
// (status 4), and every part with a value was written with it. An undefined part, which is
// whatever Metal happens to give, was 0x0, a neighbour's value or left unwritten:
//   lane 0x0 0x7 0x8 0x9; lane-each 0x7 0x7 0x8 0x9; lane-float 0x0 0x0 0x0 0x3f800000;
//   struct-x 0x5; struct 0x5 0x0; array 0x5 0x5; vector 0x5 0x7 0x8 0xeeeeeeee; vector-x 0x5 0x7;
//   vector-none 0x0 0x7 0x8 0xeeeeeeee;
//   zero 0x0 0x3f000000 0x0 0x80000000 0xbf800000 (the negation of 0 is -0).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WORDS = 12 };

static NSString *const HEAD =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
    @"constant uint a [[function_constant(0)]];\n"
    @"constant uint b [[function_constant(1)]];\n"
    @"constant float z [[function_constant(2)]];\n";

// The kernel `body` over `scope`, with constant 0 (`a`) 5 where `hasA`, constant 1 (`b`) without a
// value, and constant 2 (`z`) 0. Prints its first `words` words.
static void run(id<MTLDevice> D, id<MTLCommandQueue> Q, const char *name, NSString *scope,
                NSString *body, BOOL hasA, int words) {
  @autoreleasepool {
    NSError *e = nil;
    NSString *src = [NSString
        stringWithFormat:@"%@%@\nkernel void k(device uint *out [[buffer(0)]], constant uint &i "
                         @"[[buffer(1)]]) {\n%@\n}\n",
                         HEAD, scope, body];
    id<MTLLibrary> lib = [D newLibraryWithSource:src options:nil error:&e];
    if (!lib) { printf("RESULT %s: library error %s\n", name, e.localizedDescription.UTF8String); return; }
    MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
    uint32_t five = 5;
    float zero = 0;
    if (hasA) [v setConstantValue:&five type:MTLDataTypeUInt atIndex:0];
    [v setConstantValue:&zero type:MTLDataTypeFloat atIndex:2];
    id<MTLFunction> k = [lib newFunctionWithName:@"k" constantValues:v error:&e];
    if (!k) { printf("RESULT %s: function error %s\n", name, e.localizedDescription.UTF8String); return; }
    id<MTLComputePipelineState> ps = [D newComputePipelineStateWithFunction:k error:&e];
    if (!ps) { printf("RESULT %s: pipeline error %s\n", name, e.localizedDescription.UTF8String); return; }
    id<MTLBuffer> out = [D newBufferWithLength:WORDS * 4 options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, WORDS * 4);
    uint32_t index = 0;
    id<MTLCommandBuffer> cb = [Q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setBuffer:out offset:0 atIndex:0];
    [ce setBytes:&index length:4 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const uint32_t *w = (const uint32_t *)out.contents;
    printf("RESULT %s: status %ld:", name, (long)cb.status);
    for (int n = 0; n < words; n++) printf(" 0x%x", w[n]);
    printf("\n");
  }
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> D = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> Q = [D newCommandQueue];
    printf("RESULT device=%s os=%s debug_layer=%s\n", D.name.UTF8String,
           NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String,
           getenv("MTL_DEBUG_LAYER") ? getenv("MTL_DEBUG_LAYER") : "unset");
    // One lane of a vector the entry builds: words 0 to 3 are b, 7, 8, 9.
    run(D, Q, "lane", @"", @"*(device uint4 *)out = uint4(b, 7, 8, 9);", YES, 4);
    // The same lanes stored one at a time.
    run(D, Q, "lane-each", @"",
        @"uint4 v = uint4(b, 7, 8, 9); for (uint n = 0; n < 4; n++) out[n] = v[n];", YES, 4);
    // A float4 with one lane a constant, as a fragment's colour is made: b, 0.0, 0.0, 1.0.
    run(D, Q, "lane-float", @"", @"*(device float4 *)out = float4(as_type<float>(b), 0, 0, 1);",
        YES, 4);
    // Members of a program-scope struct { a, b }: x, then y.
    NSString *pair = @"struct S { uint x, y; };\nconstant S s = { a, b };";
    run(D, Q, "struct-x", pair, @"out[0] = s.x;", YES, 1);
    run(D, Q, "struct", pair, @"out[0] = s.x; out[1] = s.y;", YES, 2);
    // An element of a program-scope array { a, b } at an index the run computes, 0.
    run(D, Q, "array", @"constant uint t[2] = { a, b };", @"out[0] = t[i]; out[1] = t[i + 1];", YES, 2);
    // A program-scope vector (a, 7, 8, b).
    NSString *vec = @"constant uint4 v = uint4(a, 7, 8, b);";
    run(D, Q, "vector", vec, @"*(device uint4 *)out = v;", YES, 4);
    run(D, Q, "vector-x", vec, @"out[0] = v.x; out[1] = v.y;", YES, 2);
    run(D, Q, "vector-none", vec, @"*(device uint4 *)out = v;", NO, 4);
    // Program-scope float arithmetic on z, which is 0: z * 2, z + 0.5, z / 255, -z, z - 1.
    run(D, Q, "zero",
        @"constant float p = z * 2.0f;\nconstant float q = z + 0.5f;\nconstant float r = z / 255.0f;\n"
        @"constant float s = -z;\nconstant float t = z - 1.0f;",
        @"device float *f = (device float *)out; f[0] = p; f[1] = q; f[2] = r; f[3] = s; f[4] = t;",
        YES, 5);
  }
  return 0;
}
