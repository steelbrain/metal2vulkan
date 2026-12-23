// What Metal does with the place in its queue of a command buffer enqueued and then released with
// no commit: whether a command buffer committed behind it on the same queue ever runs.
// `MTLCommandBuffer.h` says of `enqueue` only that it appends the command buffer to its queue, and
// that the queue runs its command buffers in that order.
//
// Build (no GPU needed):
//
//   xcrun clang -O1 -fobjc-arc -fmodules -framework Metal -framework Foundation \
//       -o enqueued_then_released enqueued_then_released.m
//
// Run one arm a process, plainly and with MTL_DEBUG_LAYER=1:
//
//   ./enqueued_then_released held|released|released-empty|released-unretained
//
//   held                 `x` encodes a fill and is enqueued and kept; `y` is committed: the wait
//                        for `y` shows that `x` blocks it. Then `x` is committed.
//   released             the same `x`, its last reference released with no commit.
//   released-empty       `x` with no commands, else as `released`.
//   released-unretained  `x` made with `commandBufferWithUnretainedReferences`, else as
//                        `released`.
//
// Every wait is 3 seconds at most, and the process ends by `_exit` either way. It prints whether
// `x` is still alive once released, whether `y` completed, its status and its word (7 where its
// fill ran), and whether the completed handler `x` was given has run.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static atomic_int gHandled;

static void fill(id<MTLCommandBuffer> cb, id<MTLBuffer> b, uint8_t v) {
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e fillBuffer:b range:NSMakeRange(0, b.length) value:v];
    [e endEncoding];
}

int main(int argc, char **argv) {
    const char *arm = argc > 1 ? argv[1] : "";
    BOOL held = !strcmp(arm, "held"), empty = !strcmp(arm, "released-empty");
    BOOL unretained = !strcmp(arm, "released-unretained");
    if (!held && !empty && !unretained && strcmp(arm, "released")) return 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> a = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTLCommandBuffer> kept = nil;
    __weak id<MTLCommandBuffer> weak = nil;
    @autoreleasepool {
        id<MTLCommandBuffer> x =
            unretained ? [queue commandBufferWithUnretainedReferences] : [queue commandBuffer];
        if (!empty) fill(x, a, 5);
        [x addCompletedHandler:^(id<MTLCommandBuffer> cb) { atomic_fetch_add(&gHandled, 1); }];
        [x enqueue];
        weak = x;
        if (held) kept = x;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> alive = weak;
        printf("%s: x is %s\n", arm, alive ? "alive" : "gone");
    }
    id<MTLCommandBuffer> y = [queue commandBuffer];
    fill(y, b, 7);
    [y addCompletedHandler:^(id<MTLCommandBuffer> cb) { dispatch_semaphore_signal(done); }];
    [y commit];
    dispatch_time_t (^in3)(void) = ^{ return dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC); };
    long late = dispatch_semaphore_wait(done, in3());
    printf("%s: y %s, status %lu, byte %u; x's handler ran %d times; x's byte %u\n", arm,
           late ? "did not complete in 3 s" : "completed", (unsigned long)y.status,
           ((uint8_t *)b.contents)[0], atomic_load(&gHandled), ((uint8_t *)a.contents)[0]);
    if (held) {
        [kept commit];
        late = dispatch_semaphore_wait(done, in3());
        printf("%s: x committed: y %s, status %lu, byte %u\n", arm,
               late ? "did not complete in 3 s" : "completed", (unsigned long)y.status,
               ((uint8_t *)b.contents)[0]);
    }
    printf("DONE\n");
    fflush(stdout);
    _exit(0);
}
