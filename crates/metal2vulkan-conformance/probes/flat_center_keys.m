// What Metal answers for a fragment input whose interpolation keys are `air.center` and
// `air.flat`, in either order: whether the library loads and its render pipeline is made, and
// what a `float` and a `uint` input read across a triangle. MSL has no spelling for the pair (its
// `[[flat]]` writes `air.flat` alone), so the probe rewrites the owned fixture
// `engine/rt6_provoking.air.ll` (compiled from our `rt6_provoking.metal`) and reassembles it.
//
// The fixture's `pv_vertex` writes vertex `vid`'s ID as `smooth_id` (a `float`) and `flat_id` (a
// `uint`); its `pv_flat` reads `smooth_id` under `air.center`, `air.perspective` and `flat_id`
// under `air.flat`, and writes `smooth_id` to colour 1's x and `flat_id` to colour 2's x. Three
// libraries, each the fixture with only those two inputs' keys changed:
//   control       as it is;
//   centre_first  `smooth_id` under `air.center`, `air.flat`; `flat_id` under `air.flat`,
//                 `air.center`;
//   flat_first    `smooth_id` under `air.flat`, `air.center`; `flat_id` under `air.center`,
//                 `air.flat`.
// Each draws one triangle, vertices 1, 2 and 3 (vertex start 1, so no vertex's ID is 0, which an
// input read as zero would show) at clip-space (-1, -1), (3, -1) and (-1, 3), over an 8 x 8
// target, and prints whether its library loaded and its pipeline was made, and each value
// `smooth_id` and `flat_id` read with its count of the 64 texels. A smooth `smooth_id` reads
// values between 1 and 3 across the target; a flat one reads the provoking vertex's ID at every
// texel, 1 for the first vertex and 3 for the last, the ID the control's flat `flat_id` reads.
//
// Build and run (no cargo target needed), with S a scratch directory, from this directory:
//   clang -fobjc-arc -O1 -fmodules -o S/flat_center_keys flat_center_keys.m \
//     -framework Foundation -framework Metal
//   /usr/bin/env -u MTL_DEBUG_LAYER S/flat_center_keys \
//     ../../metal2vulkan-validation/fixtures/public/engine/rt6_provoking.air.ll S
// The probe writes each library's text to S and runs `xcrun metal-as` and `xcrun metallib` on it.
//
// WHAT IT MEASURED (Apple M3 Max, macOS 27.0.1, `metal-as` of Apple LLVM 32023.922.4): every
// library loaded and made its pipeline. The control's `smooth_id` read 22 values between 1.97 and
// 2.41 over the 64 texels and its `flat_id` read 1 at all 64; under both orders of the pair,
// `smooth_id` read 1.0 (3f800000) at all 64 texels and `flat_id` 1 at all 64. Metal reads a
// fragment input keyed `air.center` and `air.flat`, either order, as flat, a `float` one as a
// `uint` one, at the provoking vertex, which for a triangle list is its first vertex.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>

extern char **environ;

enum { SIDE = 8, TEXELS = SIDE * SIDE };

// The fixture's two fragment inputs of `pv_flat`, as its text spells them.
static NSString *const kSmooth =
    @"!\"generated(9smooth_idf)\", !\"air.center\", !\"air.perspective\"";
static NSString *const kFlat = @"!\"generated(7flat_idj)\", !\"air.flat\"";

static NSString *const kCentreFlat = @"!\"air.center\", !\"air.flat\"";
static NSString *const kFlatCentre = @"!\"air.flat\", !\"air.center\"";

// Runs `argv` and returns whether it exited with 0.
static int tool(const char *const argv[]) {
    pid_t pid;
    if (posix_spawnp(&pid, argv[0], NULL, NULL, (char *const *)argv, environ) != 0) {
        printf("%s: not started\n", argv[0]);
        return 0;
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        printf("%s %s: failed (%d)\n", argv[0], argv[1], status);
        return 0;
    }
    return 1;
}

// `text` with its one occurrence of `from` replaced by `to`, or nil where it has not exactly one.
static NSString *rewrite(NSString *text, NSString *from, NSString *to) {
    if ([text componentsSeparatedByString:from].count != 2) {
        printf("the fixture does not spell an input as %s exactly once\n", from.UTF8String);
        return nil;
    }
    return [text stringByReplacingOccurrencesOfString:from withString:to];
}

// The metallib of `text`, written as S/`name`.air.ll and assembled there, or nil.
static NSString *metallib(NSString *text, NSString *dir, NSString *name) {
    NSString *ll = [dir stringByAppendingPathComponent:[name stringByAppendingString:@".air.ll"]];
    NSString *air = [dir stringByAppendingPathComponent:[name stringByAppendingString:@".air"]];
    NSString *lib =
        [dir stringByAppendingPathComponent:[name stringByAppendingString:@".metallib"]];
    NSError *e = nil;
    if (![text writeToFile:ll atomically:NO encoding:NSUTF8StringEncoding error:&e]) {
        printf("%s: not written: %s\n", ll.UTF8String, e.localizedDescription.UTF8String);
        return nil;
    }
    const char *as[] = {"xcrun", "metal-as", ll.UTF8String, "-o", air.UTF8String, NULL};
    const char *pack[] = {"xcrun", "metallib", air.UTF8String, "-o", lib.UTF8String, NULL};
    return tool(as) && tool(pack) ? lib : nil;
}

// Prints each value among the first words of `TEXELS` texels of `stride` words, with its
// count, in the order first seen.
static void counted(const char *what, const uint32_t *words, int stride, int is_float) {
    uint32_t seen[TEXELS];
    int count[TEXELS], kinds = 0;
    for (int t = 0; t < TEXELS; t++) {
        uint32_t w = words[stride * t];
        int k = 0;
        while (k < kinds && seen[k] != w) k++;
        if (k == kinds) {
            seen[kinds] = w;
            count[kinds++] = 0;
        }
        count[k]++;
    }
    printf("  %s: %d value%s:", what, kinds, kinds == 1 ? "" : "s");
    for (int k = 0; k < kinds && k < 8; k++) {
        float f;
        memcpy(&f, &seen[k], 4);
        if (is_float) {
            printf(" %g (%08x) x%d", f, seen[k], count[k]);
        } else {
            printf(" %u x%d", seen[k], count[k]);
        }
    }
    printf("%s\n", kinds > 8 ? " ..." : "");
}

// Prints the lines of `text` that state `pv_flat`'s two inputs.
static void inputs(NSString *name, NSString *text) {
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        if ([line containsString:@"\"air.fragment_input\""] &&
            ([line containsString:@"smooth_idf"] || [line containsString:@"flat_idj"])) {
            printf("%s: %s\n", name.UTF8String, line.UTF8String);
        }
    }
}

static void run(id<MTLDevice> d, id<MTLCommandQueue> q, NSString *name, NSString *path) {
    NSError *e = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    if (!lib) {
        printf("%s: no library: %s\n", name.UTF8String, e.localizedDescription.UTF8String);
        return;
    }
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"pv_vertex"];
    pd.fragmentFunction = [lib newFunctionWithName:@"pv_flat"];
    MTLPixelFormat formats[3] = {MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Float,
                                 MTLPixelFormatRGBA32Uint};
    for (int i = 0; i < 3; i++) pd.colorAttachments[i].pixelFormat = formats[i];
    id<MTLRenderPipelineState> p = [d newRenderPipelineStateWithDescriptor:pd error:&e];
    if (!p) {
        printf("%s: no pipeline: %s\n", name.UTF8String, e.localizedDescription.UTF8String);
        return;
    }
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    id<MTLTexture> targets[3];
    for (int i = 0; i < 3; i++) {
        MTLTextureDescriptor *td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[i]
                                                               width:SIDE
                                                              height:SIDE
                                                           mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        targets[i] = [d newTextureWithDescriptor:td];
        rp.colorAttachments[i].texture = targets[i];
        rp.colorAttachments[i].loadAction = MTLLoadActionClear;
        rp.colorAttachments[i].clearColor = MTLClearColorMake(77777, 77777, 77777, 77777);
        rp.colorAttachments[i].storeAction = MTLStoreActionStore;
    }
    // `pv_vertex` places vertex `vid` at `at[vid]`; vertex 0 is not drawn.
    const float at[4][4] = {{0, 0, 0, 1}, {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:p];
    [enc setVertexBytes:at length:sizeof at atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("%s: status %ld\n", name.UTF8String, (long)cb.status);
        return;
    }
    static uint32_t smooth[4 * TEXELS], flat[4 * TEXELS];
    MTLRegion all = MTLRegionMake2D(0, 0, SIDE, SIDE);
    [targets[1] getBytes:smooth bytesPerRow:16 * SIDE fromRegion:all mipmapLevel:0];
    [targets[2] getBytes:flat bytesPerRow:16 * SIDE fromRegion:all mipmapLevel:0];
    printf("%s: library loaded, pipeline made\n", name.UTF8String);
    counted("smooth_id (float)", smooth, 4, 1);
    counted("flat_id (uint)", flat, 4, 0);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "usage: %s rt6_provoking.air.ll SCRATCH\n", argv[0]);
            return 2;
        }
        NSError *e = nil;
        NSString *text = [NSString stringWithContentsOfFile:@(argv[1])
                                                   encoding:NSUTF8StringEncoding
                                                      error:&e];
        if (!text) {
            fprintf(stderr, "%s: %s\n", argv[1], e.localizedDescription.UTF8String);
            return 1;
        }
        NSString *dir = @(argv[2]);
        NSString *smooth_key = [kSmooth substringToIndex:[kSmooth rangeOfString:@", "].location];
        NSString *flat_key = [kFlat substringToIndex:[kFlat rangeOfString:@", "].location];
        NSString *names[3] = {@"control", @"centre_first", @"flat_first"};
        NSString *texts[3] = {text, nil, nil};
        NSString *centre_first = rewrite(
            text, kSmooth, [NSString stringWithFormat:@"%@, %@", smooth_key, kCentreFlat]);
        texts[1] = rewrite(centre_first, kFlat,
                           [NSString stringWithFormat:@"%@, %@", flat_key, kFlatCentre]);
        NSString *flat_first = rewrite(
            text, kSmooth, [NSString stringWithFormat:@"%@, %@", smooth_key, kFlatCentre]);
        texts[2] = rewrite(flat_first, kFlat,
                           [NSString stringWithFormat:@"%@, %@", flat_key, kCentreFlat]);
        if (!texts[1] || !texts[2]) return 1;
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [d newCommandQueue];
        printf("device: %s\n", d.name.UTF8String);
        for (int i = 0; i < 3; i++) {
            inputs(names[i], texts[i]);
            NSString *path = metallib(texts[i], dir, names[i]);
            if (path) run(d, q, names[i], path);
        }
    }
    return 0;
}
