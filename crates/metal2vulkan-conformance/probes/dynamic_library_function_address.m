// Whether Metal makes, and runs, a pipeline whose kernel calls through the address of a function an
// `MTLDynamicLibrary` exports (`canon::link::Stubs::target`, `canon::dynamic_tests`).
//
// Build: clang -fobjc-arc -O1 -fmodules -o dynamic_library_function_address \
//          dynamic_library_function_address.m -framework Foundation -framework Metal
// Run: ./dynamic_library_function_address, MTL_DEBUG_LAYER unset. It writes `libab.metallib` beside
// itself, where the library's install name says it is. `lib_a(x)` is x + 100 and `lib_b(x)` is
// 3x + 1; each of four threads writes one word.
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1): every pipeline was made and completed (status 4).
//   direct, lib_a(tid) + lib_b(tid): 0x65 0x69 0x6d 0x71
//   chosen, the address of lib_a for an odd tid and of lib_b for an even one: 0x1 0x65 0x7 0x67
//   helper, the address of lib_a given to a noinline function that calls it: 0x64 0x65 0x66 0x67
//   own-chosen, the same choice between two functions of the kernel's own library: 0x9 0x6 0xb 0x8
// With the functions' visibility left to the compiler, or the library in no file at its install
// name, the pipeline failed ("Undefined symbols"); which of the two decided it was not asked.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
static void run(id<MTLDevice> D, id<MTLCommandQueue> Q, id<MTLDynamicLibrary> dy, const char *name, NSString *extra, NSString *body) {
  @autoreleasepool {
    NSError *e = nil;
    MTLCompileOptions *o = [MTLCompileOptions new]; o.libraries = @[ dy ];
    NSString *src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nextern uint lib_a(uint);\nextern uint lib_b(uint);\nusing op_t = uint(uint);\n%@\nkernel void k(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n%@\n}\n", extra, body];
    id<MTLLibrary> lib = [D newLibraryWithSource:src options:o error:&e];
    if (!lib) { printf("RESULT %s: library error %s\n", name, e.localizedDescription.UTF8String); return; }
    id<MTLFunction> k = [lib newFunctionWithName:@"k"];
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = k; d.preloadedLibraries = @[ dy ];
    e = nil;
    id<MTLComputePipelineState> ps = [D newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    if (!ps) { printf("RESULT %s: pipeline error %s\n", name, e.localizedDescription.UTF8String); return; }
    id<MTLBuffer> out = [D newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset(out.contents, 0xee, 16);
    id<MTLCommandBuffer> cb = [Q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps]; [ce setBuffer:out offset:0 atIndex:0];
    [ce dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    const uint32_t *w = (const uint32_t *)out.contents;
    printf("RESULT %s: status %ld: 0x%x 0x%x 0x%x 0x%x %s\n", name, (long)cb.status, w[0], w[1], w[2], w[3], cb.error ? cb.error.localizedDescription.UTF8String : "");
  }
}
int main(void) {
  @autoreleasepool {
    id<MTLDevice> D = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> Q = [D newCommandQueue];
    NSError *e = nil;
    MTLCompileOptions *o = [MTLCompileOptions new]; o.libraryType = MTLLibraryTypeDynamic; o.installName = @"@executable_path/libab.metallib";
    id<MTLLibrary> l = [D newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n__attribute__((visibility(\"default\"), noinline)) uint lib_a(uint x) { return x + 100; }\n__attribute__((visibility(\"default\"), noinline)) uint lib_b(uint x) { return x * 3 + 1; }\n" options:o error:&e];
    if (!l) { printf("RESULT dylib library error %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLDynamicLibrary> dy = [D newDynamicLibrary:l error:&e];
    if (!dy) { printf("RESULT dylib error %s\n", e.localizedDescription.UTF8String); return 1; }
    NSURL *u = [[NSBundle.mainBundle.executableURL URLByDeletingLastPathComponent] URLByAppendingPathComponent:@"libab.metallib"];
    printf("RESULT serialized %d %s\n", [dy serializeToURL:u error:&e], e ? e.localizedDescription.UTF8String : "");
    run(D, Q, dy, "direct", @"", @"out[tid] = lib_a(tid) + lib_b(tid);");
    run(D, Q, dy, "chosen", @"", @"op_t *f = (tid & 1) ? lib_a : lib_b; out[tid] = f(tid);");
    run(D, Q, dy, "helper", @"[[gnu::noinline]] static uint apply(op_t *f, uint x) { return f(x); }", @"out[tid] = apply(lib_a, tid);");
    run(D, Q, dy, "own-chosen", @"[[gnu::noinline]] static uint own_a(uint x) { return x + 5; }\n[[gnu::noinline]] static uint own_b(uint x) { return x + 9; }", @"op_t *f = (tid & 1) ? own_a : own_b; out[tid] = f(tid);");
  }
  return 0;
}
