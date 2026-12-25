// What a queue does behind a command buffer that ended with an error: the statuses, errors, handler
// order and what the later command buffers wrote. The one error used is a blit copy out of a memoryless
// texture (MTLCommandBufferErrorInvalidResource); nothing here loops, faults or waits on the GPU.
//
//   clang -fobjc-arc -framework Metal -framework Foundation -o p error_then_next.m && ./p
//
// Apple M3 Max, macOS 27.0.1, three rounds alike. A, X (the error), C and D committed at once on one
// queue: A completed; X, C and D ended with status 5 and code 9, C's and D's GPU time 0, none of
// their fills written, their events not signalled, and their completed handlers ran before A's and
// X's. A blit encoder X ended ahead of the copy's own did run, and what followed the copy did not.
// F, on another queue behind them, completed. E, and G and H behind an X waited for first, completed
// with all they wrote. The validation layer stops the program at the copy.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdatomic.h>
static id<MTLDevice> dev;
@interface Cb : NSObject
@property id<MTLCommandBuffer> cb; @property dispatch_semaphore_t done; @property NSString *name; @property int order; @property id<MTLBuffer> out; @property id<MTLSharedEvent> event;
@end
@implementation Cb
@end
static atomic_int turn;
static Cb *make(id<MTLCommandQueue> q, NSString *name, bool bad, bool split) {
  Cb *m = [Cb new]; m.name = name; m.done = dispatch_semaphore_create(0); m.order = -1; m.event = [dev newSharedEvent];
  m.out = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
  MTLCommandBufferDescriptor *d = [MTLCommandBufferDescriptor new]; d.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
  id<MTLCommandBuffer> c = [q commandBufferWithDescriptor:d]; m.cb = c;
  id<MTLBlitCommandEncoder> e = [c blitCommandEncoder]; e.label = @"before"; [e fillBuffer:m.out range:NSMakeRange(0, 256) value:0x11];
  if (split) { [e endEncoding]; e = [c blitCommandEncoder]; e.label = @"middle"; }
  if (bad) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
    t.usage = MTLTextureUsageRenderTarget; t.storageMode = MTLStorageModeMemoryless; id<MTLTexture> from = [dev newTextureWithDescriptor:t];
    t.storageMode = MTLStorageModePrivate; id<MTLTexture> to = [dev newTextureWithDescriptor:t];
    [e copyFromTexture:from sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(16, 16, 1) toTexture:to destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
  }
  if (split) { [e endEncoding]; e = [c blitCommandEncoder]; e.label = @"after"; }
  [e fillBuffer:m.out range:NSMakeRange(512, 256) value:0x22]; [e endEncoding];
  [c encodeSignalEvent:m.event value:1];
  [c addCompletedHandler:^(id<MTLCommandBuffer> own) { m.order = atomic_fetch_add(&turn, 1); dispatch_semaphore_signal(m.done); }];
  return m;
}
static void settle(Cb *m) {
  long late = dispatch_semaphore_wait(m.done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
  const uint8_t *b = m.out.contents; NSError *e = m.cb.error;
  printf("  %-6s status %lu%s error %s %ld, handler %d, first fill %02x, last fill %02x, event %llu, gpu %.1f us", m.name.UTF8String, (unsigned long)m.cb.status, late ? " (NO END IN 10 s)" : "", e ? e.domain.UTF8String : "none", e ? (long)e.code : 0L, m.order, b[0], b[512], m.event.signaledValue, (m.cb.GPUEndTime - m.cb.GPUStartTime) * 1e6);
  for (id<MTLCommandBufferEncoderInfo> i in e.userInfo[MTLCommandBufferEncoderInfoErrorKey]) printf(" [%s %ld]", i.label.UTF8String, (long)i.errorState);
  printf("\n");
}
int main(void) { @autoreleasepool {
  setvbuf(stdout, NULL, _IOLBF, 0); dev = MTLCreateSystemDefaultDevice();
  for (int round = 0; round < 3; round++) {
    printf("round %d: A, X (error), C, D committed at once on one queue, F on another queue behind them; then E once all ended\n", round);
    atomic_store(&turn, 0); id<MTLCommandQueue> q = [dev newCommandQueue], o = [dev newCommandQueue];
    NSArray<Cb *> *all = @[make(q, @"A", false, false), make(q, @"X", true, round == 2), make(q, @"C", false, false), make(q, @"D", false, false), make(o, @"F", false, false)];
    for (Cb *m in all) [m.cb commit];
    for (Cb *m in all) settle(m);
    Cb *e = make(q, @"E", false, false); [e.cb commit]; settle(e);
    printf("round %d: X alone, waited for, then G, H at once\n", round);
    atomic_store(&turn, 0); q = [dev newCommandQueue]; Cb *x = make(q, @"X", true, false); [x.cb commit]; settle(x);
    NSArray<Cb *> *more = @[make(q, @"G", false, false), make(q, @"H", false, false)]; for (Cb *m in more) [m.cb commit]; for (Cb *m in more) settle(m);
    printf("round %d: X, X, then I at once\n", round);
    atomic_store(&turn, 0); q = [dev newCommandQueue]; more = @[make(q, @"X", true, false), make(q, @"X2", true, false), make(q, @"I", false, false)]; for (Cb *m in more) [m.cb commit]; for (Cb *m in more) settle(m);
  }
} return 0; }
