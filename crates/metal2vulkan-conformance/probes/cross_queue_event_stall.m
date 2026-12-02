// Whether a command buffer that waits for an event on one queue runs once another queue's command
// buffer signals it, or only after that whole command buffer, on Metal.
//
// The runtime submits every queue to one `VkQueue`, so its waiter runs after the signaller's whole
// command buffer (the runtime's README, the queues' known gaps). This probe measures Metal in the
// same two shapes, five rounds each, in one process:
//
//   event  A, on queue A: one short dispatch, a signal of an `MTLEvent` to the round's value, then
//          about 100 ms of dispatches (25 of a kernel that spins about 4 ms, calibrated first,
//          alone). B, on queue B and committed just after A: a wait for that value, then one
//          dispatch of one thread over B's own buffer.
//   host   A: the 25 spins alone. B: a wait for an `MTLSharedEvent`'s round value, then the one
//          thread; the host sets the value just after both commits.
//
// Each round reports A's GPU span, and when B's GPU work started and ended: from A's GPU start
// (event) or from the host's set (host). B's GPU start may include its wait, so the stall beyond
// the event's order is read from B's GPU end, B's one thread being about 0.01 ms: in the event
// shape B's end less A's start less A's short part (one dispatch of one thread and the signal,
// timed alone first); in the host shape B's end less the set. A and B share no resource, so only
// the event orders them. Each round's GPU work is about 0.1 s; nothing can hang: every wait's value
// is signalled in the same round.
//
// WHAT IT MEASURED (MTL_DEBUG_LAYER unset; one spin 4.00 ms at 275,795 iterations, A's short part
// 0.002 ms; job m3-max-79181):
//
//   M3 Max, macOS 27.0.1: event, A ran 99.96-100.00 ms and B's GPU end came 0.01-0.08 ms after
//     A's GPU start; host, A ran 99.95 ms from 0.13-0.14 ms after the set and B's GPU end came
//     0.13-0.15 ms after the set. No command buffer reported an error.
//
// So the M3 runs B once the event reaches its value, beside the rest of A's command buffer.
//
// Run:      cross_queue_event_stall [DEVICE]   (a part of a device's name, or the default device)
// Build:    clang -fobjc-arc -O1 -fmodules -o cross_queue_event_stall cross_queue_event_stall.m \
//             -framework Foundation -framework Metal
//
// Measuring runs keep `MTL_DEBUG_LAYER` OUT of the environment.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void P(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fputs("RESULT ", stdout);
  vfprintf(stdout, fmt, ap);
  fputc('\n', stdout);
  fflush(stdout);
  va_end(ap);
}

/// The host's clock in seconds, the one `GPUStartTime` and `GPUEndTime` answer on.
static double host_seconds(void) {
  static mach_timebase_info_data_t base;
  if (base.denom == 0) {
    mach_timebase_info(&base);
  }
  return (double)mach_absolute_time() * base.numer / base.denom / 1e9;
}

static const int ROUNDS = 5;
static const int SPINS = 25;
static const NSUInteger THREADS = 256;

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void spin(device uint *b [[buffer(0)]],\n"
     "                 constant uint &iters [[buffer(1)]],\n"
     "                 uint gid [[thread_position_in_grid]]) {\n"
     "  uint x = gid * 2654435761u;\n"
     "  for (uint i = 0; i < iters; i++) { x = x * 1664525u + 1013904223u; }\n"
     "  b[gid] = x == 0x12345678u ? 1u : 0xFFFFFFFFu;\n"
     "}\n"
     "kernel void one(device uint *b [[buffer(0)]]) { b[0] = 7u; }\n";

typedef struct {
  id<MTLDevice> device;
  id<MTLComputePipelineState> spin;
  id<MTLComputePipelineState> one;
  id<MTLBuffer> a_words;
  id<MTLBuffer> b_words;
} Probe;

static void encode_spins(Probe *p, id<MTLCommandBuffer> cb, uint32_t iters, int dispatches) {
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:p->spin];
  [e setBuffer:p->a_words offset:0 atIndex:0];
  [e setBytes:&iters length:sizeof iters atIndex:1];
  for (int d = 0; d < dispatches; d++) {
    [e dispatchThreadgroups:MTLSizeMake(THREADS / 64, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }
  [e endEncoding];
}

/// One dispatch of one thread over `buffer`.
static void encode_one(Probe *p, id<MTLCommandBuffer> cb, id<MTLBuffer> buffer) {
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:p->one];
  [e setBuffer:buffer offset:0 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [e endEncoding];
}

static double span_ms(id<MTLCommandBuffer> cb) {
  return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

static const char *status(id<MTLCommandBuffer> cb) {
  return cb.error ? cb.error.localizedDescription.UTF8String : "no error";
}

int main(int argc, char **argv) {
  @autoreleasepool {
    Probe p;
    p.device = MTLCreateSystemDefaultDevice();
    if (argc == 2) {
      p.device = nil;
      for (id<MTLDevice> device in MTLCopyAllDevices()) {
        if (strstr(device.name.UTF8String, argv[1])) {
          p.device = device;
        }
      }
      if (!p.device) {
        P("no device named like %s", argv[1]);
        return 1;
      }
    }
    NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
    P("device %s macOS %ld.%ld.%ld MTL_DEBUG_LAYER=%s", p.device.name.UTF8String,
      (long)v.majorVersion, (long)v.minorVersion, (long)v.patchVersion,
      getenv("MTL_DEBUG_LAYER") ? getenv("MTL_DEBUG_LAYER") : "unset");
    NSError *error = nil;
    id<MTLLibrary> library = [p.device newLibraryWithSource:kSource options:nil error:&error];
    if (!library) {
      P("library: %s", error.localizedDescription.UTF8String);
      return 1;
    }
    p.spin = [p.device newComputePipelineStateWithFunction:[library newFunctionWithName:@"spin"]
                                                     error:&error];
    p.one = [p.device newComputePipelineStateWithFunction:[library newFunctionWithName:@"one"]
                                                    error:&error];
    if (!p.spin || !p.one) {
      P("pipeline: %s", error.localizedDescription.UTF8String);
      return 1;
    }
    p.a_words = [p.device newBufferWithLength:THREADS * 4 options:MTLResourceStorageModePrivate];
    p.b_words = [p.device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> a_one = [p.device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    id<MTLCommandQueue> queue_a = [p.device newCommandQueue];
    id<MTLCommandQueue> queue_b = [p.device newCommandQueue];

    // Calibration on A's queue, alone: one spin of about 4 ms, then A's short part.
    uint32_t iters = 1u << 10;
    double one_ms = 0;
    for (int step = 0; step < 14 && (one_ms < 3.5 || one_ms > 4.5); step++) {
      if (step > 0) {
        double scale = one_ms > 0.1 ? 4.0 / one_ms : 8.0;
        iters = (uint32_t)MIN((double)(1u << 28), MAX(1.0, iters * scale));
      }
      id<MTLCommandBuffer> cb = [queue_a commandBuffer];
      encode_spins(&p, cb, iters, 1);
      [cb commit];
      [cb waitUntilCompleted];
      one_ms = span_ms(cb);
    }
    id<MTLEvent> warm_event = [p.device newEvent];
    double short_ms = 0;
    for (int w = 0; w < 3; w++) {
      id<MTLCommandBuffer> cb = [queue_a commandBuffer];
      encode_one(&p, cb, a_one);
      [cb encodeSignalEvent:warm_event value:(uint64_t)(w + 1)];
      [cb commit];
      [cb waitUntilCompleted];
      short_ms = span_ms(cb);
    }
    P("one spin alone: %u iterations, %.2f ms; the short part (one thread and a signal) %.3f ms; "
      "A's long part %d spins",
      iters, one_ms, short_ms, SPINS);

    id<MTLEvent> event = [p.device newEvent];
    for (int round = 1; round <= ROUNDS; round++) {
      id<MTLCommandBuffer> a = [queue_a commandBuffer];
      encode_one(&p, a, a_one);
      [a encodeSignalEvent:event value:(uint64_t)round];
      encode_spins(&p, a, iters, SPINS);
      id<MTLCommandBuffer> b = [queue_b commandBuffer];
      [b encodeWaitForEvent:event value:(uint64_t)round];
      encode_one(&p, b, p.b_words);
      [a commit];
      [b commit];
      [b waitUntilCompleted];
      [a waitUntilCompleted];
      double ms = 1000.0, a0 = a.GPUStartTime;
      P("event round %d: A %.2f ms; B's GPU start %.2f and end %.2f ms after A's start (A ended "
        "at %.2f); stall beyond the event's order (B's end) %.2f ms; A %s, B %s",
        round, span_ms(a), (b.GPUStartTime - a0) * ms, (b.GPUEndTime - a0) * ms,
        (a.GPUEndTime - a0) * ms, (b.GPUEndTime - a0) * ms - short_ms, status(a), status(b));
    }

    id<MTLSharedEvent> shared = [p.device newSharedEvent];
    for (int round = 1; round <= ROUNDS; round++) {
      id<MTLCommandBuffer> a = [queue_a commandBuffer];
      encode_spins(&p, a, iters, SPINS);
      id<MTLCommandBuffer> b = [queue_b commandBuffer];
      [b encodeWaitForEvent:shared value:(uint64_t)round];
      encode_one(&p, b, p.b_words);
      [a commit];
      [b commit];
      double set = host_seconds();
      shared.signaledValue = (uint64_t)round;
      [b waitUntilCompleted];
      [a waitUntilCompleted];
      double ms = 1000.0;
      P("host round %d: A %.2f ms, its GPU start %.2f ms after the host's set; B's GPU start %.2f "
        "and end %.2f ms after the set (A ended at %.2f); stall beyond the event's order (B's "
        "end) %.2f ms; A %s, B %s",
        round, span_ms(a), (a.GPUStartTime - set) * ms, (b.GPUStartTime - set) * ms,
        (b.GPUEndTime - set) * ms, (a.GPUEndTime - set) * ms, (b.GPUEndTime - set) * ms,
        status(a), status(b));
    }
  }
  return 0;
}
