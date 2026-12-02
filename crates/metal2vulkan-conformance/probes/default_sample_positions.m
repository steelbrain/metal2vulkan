// What plain Metal answers for `-[MTLDevice getDefaultSamplePositions:count:]` at each sample count,
// those the device renders (`supportsTextureSampleCount:`) and those it does not, the reference
// metal2vulkan-runtime's `Device::default_sample_positions` is read against.
//
//   default_sample_positions <count>   one count a process: an assertion ends it.
//   default_sample_positions list      the counts.
//
// Each count prints whether the device renders it, then calls the method into 64 positions first
// set to (-1, -1), and prints every position it changed (index and value, each coordinate to 9
// digits), how many it changed, and an exception it raised, if any. A count Metal's validation
// stops ends the process; run it under MTL_DEBUG_LAYER=1 as well to see what the validation layer
// says (the exit status and the assertion's text on stderr).
//
// Build and run (macOS):
//   clang -O2 -fobjc-arc -framework Metal -framework Foundation -o default_sample_positions \
//     default_sample_positions.m
//   for n in $(./default_sample_positions list); do ./default_sample_positions $n; echo "exit $?"; done
//   for n in $(./default_sample_positions list); do MTL_DEBUG_LAYER=1 ./default_sample_positions $n;
//     echo "exit $?"; done

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const unsigned long kCounts[] = {0, 1, 2, 3, 4, 5, 6, 8, 16, 17, 32, 33};

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      fprintf(stderr, "usage: %s <count> | list\n", argv[0]);
      return 2;
    }
    if (strcmp(argv[1], "list") == 0) {
      for (size_t i = 0; i < sizeof kCounts / sizeof kCounts[0]; i++) printf("%lu\n", kCounts[i]);
      return 0;
    }
    NSUInteger n = (NSUInteger)strtoul(argv[1], NULL, 10);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fprintf(stderr, "no Metal device\n");
      return 3;
    }
    printf("device %s; count %lu; supportsTextureSampleCount %s\n", device.name.UTF8String,
           (unsigned long)n, [device supportsTextureSampleCount:n] ? "YES" : "NO");
    enum { kSlots = 64 };
    MTLSamplePosition pos[kSlots];
    for (int i = 0; i < kSlots; i++) pos[i] = MTLSamplePositionMake(-1.0f, -1.0f);
    fflush(stdout);
    @try {
      [device getDefaultSamplePositions:pos count:n];
    } @catch (NSException *e) {
      printf("count %lu: exception %s: %s\n", (unsigned long)n, e.name.UTF8String,
             e.reason.UTF8String);
    }
    int changed = 0;
    for (int i = 0; i < kSlots; i++) {
      if (pos[i].x == -1.0f && pos[i].y == -1.0f) continue;
      changed++;
      printf("count %lu: position %d (%.9f, %.9f)\n", (unsigned long)n, i, pos[i].x, pos[i].y);
    }
    printf("count %lu: %d of %d positions changed\n", (unsigned long)n, changed, kSlots);
  }
  return 0;
}
