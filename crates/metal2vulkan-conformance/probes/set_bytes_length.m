// How much data plain Metal's compute encoder takes in one `setBytes:length:atIndex:`, whose
// documentation asks for less than 4 KB.
//
// Build (no cargo target needed):
//   clang -fobjc-arc -O2 -o set_bytes_length set_bytes_length.m -framework Foundation \
//     -framework Metal
//
// With no argument it runs itself once for each length, in a process of its own, and prints how
// each ended. With one it binds that many bytes at index 0 and dispatches one thread, which writes
// the first and the last word to a buffer. The words are 0x01010101 times their index, so each is
// its own. One dispatch of one thread, no loop.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>

extern char **environ;

static NSString *const SOURCE =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void ends(constant uint *words [[buffer(0)]], constant uint &last [[buffer(1)]],\n"
     "                 device uint *out [[buffer(2)]]) {\n"
     "  out[0] = words[0]; out[1] = words[last];\n"
     "}\n";

static int one(uint32_t length) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:SOURCE options:nil error:&error];
    id<MTLComputePipelineState> state =
        [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"ends"]
                                              error:&error];
    if (!state) return 2;
    uint32_t count = length / 4, last = count - 1;
    uint32_t *words = malloc(length);
    for (uint32_t i = 0; i < count; i++) words[i] = 0x01010101u * (i + 1);
    id<MTLBuffer> out = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setBytes:words length:length atIndex:0];
    [encoder setBytes:&last length:4 atIndex:1];
    [encoder setBuffer:out offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    uint32_t *got = out.contents;
    BOOL whole = got[0] == words[0] && got[1] == words[last];
    if (commands.status != MTLCommandBufferStatusCompleted) return 3;
    return whole ? 0 : 4;
  }
}

int main(int argc, char **argv) {
  if (argc > 1) return one((uint32_t)strtoul(argv[1], NULL, 10));
  char path[4096];
  uint32_t size = sizeof path;
  if (_NSGetExecutablePath(path, &size)) return 1;
  static const uint32_t LENGTHS[] = {4092,  4096,  4100,  8192,  16384,  32768,
                                     65532, 65536, 65540, 73728, 262144, 1048576};
  for (size_t i = 0; i < sizeof LENGTHS / sizeof *LENGTHS; i++) {
    char length[16];
    snprintf(length, sizeof length, "%u", LENGTHS[i]);
    char *arguments[] = {path, length, NULL};
    pid_t child;
    int status;
    if (posix_spawn(&child, path, NULL, NULL, arguments, environ)) return 1;
    if (waitpid(child, &status, 0) != child) return 1;
    if (WIFSIGNALED(status)) printf("%s bytes: signal %d\n", length, WTERMSIG(status));
    else printf("%s bytes: %s\n", length,
                WEXITSTATUS(status) == 0   ? "taken whole"
                : WEXITSTATUS(status) == 3 ? "the command buffer failed"
                : WEXITSTATUS(status) == 4 ? "read otherwise"
                                           : "no pipeline");
  }
  return 0;
}
