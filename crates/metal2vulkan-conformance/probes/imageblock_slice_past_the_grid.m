// What an imageblock slice write holds, in a partial threadgroup of a dispatchThreads grid, for
// the cells of the threads past the grid.
//
// The kernel has an explicit imageblock of one float4 per cell. Each thread stores
// (gx, gy, 7, 9) in its cell, gx and gy being its position in the grid, then a threadgroup
// barrier on imageblock memory. Then the thread at local (0, 0) writes the slice of that field
// (the imageblock's whole 8 by 8 extent, set with setImageblockWidth:height:) at its
// threadgroup's origin in an RGBA32Float texture. The grid is 21 by 13 threads in 8 by 8
// threadgroups, so three kinds of edge group are partial: in x (groups (2, 0)), in y ((0, 1)
// and (1, 1)), and in the corner ((2, 1)). The texture is 24 by 16, so every slice lies inside
// it. Before each dispatch every texel is set to a sentinel. Each run makes two dispatches into
// two textures, the first with sentinel (-1, -1, -1, -1) and the second with (-2, -2, -2, -2),
// and prints, for each kind of edge, how many of the cells past the grid hold:
//
//   sentinel  the texel as it was before the dispatch (the cell not written)
//   as-if-ran (gx, gy, 7, 9) for the cell's own position (as if the thread had run)
//   pattern   (x, y, 7, 9) of another grid position (a cell some other thread stored)
//   zero      (0, 0, 0, 0)
//   other     anything else
//
// plus a hash of those texels, so that runs can be compared. It also counts the texels of grid
// threads that do not hold their own (gx, gy, 7, 9).
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation \
//       -o imageblock_slice_past_the_grid imageblock_slice_past_the_grid.m
//   ./imageblock_slice_past_the_grid; ./imageblock_slice_past_the_grid
//
// WHAT IT MEASURED: see the commit that added this probe, with the run it came from.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static NSString *const SOURCE =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Cell { float4 colour; };\n"
     "kernel void slice_past_the_grid(imageblock<Cell, imageblock_layout_explicit> block,\n"
     "                                texture2d<float, access::write> out [[texture(0)]],\n"
     "                                ushort2 lid [[thread_position_in_threadgroup]],\n"
     "                                ushort2 tgp [[threadgroup_position_in_grid]],\n"
     "                                ushort2 gid [[thread_position_in_grid]]) {\n"
     "  threadgroup_imageblock Cell *cell = block.data(lid);\n"
     "  cell->colour = float4(float(gid.x), float(gid.y), 7.0, 9.0);\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);\n"
     "  if (lid.x == 0 && lid.y == 0) {\n"
     "    out.write(block.slice(block.data(ushort2(0))->colour), tgp * ushort2(8));\n"
     "  }\n"
     "}\n";

enum { GRID_W = 21, GRID_H = 13, TEX_W = 24, TEX_H = 16, GROUP = 8 };

static const char *edge_of(int x, int y) {
    BOOL past_x = x >= GRID_W, past_y = y >= GRID_H;
    int gx = x / GROUP, gy = y / GROUP;
    BOOL edge_x = gx == (GRID_W - 1) / GROUP, edge_y = gy == (GRID_H - 1) / GROUP;
    if (!past_x && !past_y) return NULL;
    if (edge_x && edge_y) return "corner";
    return past_x ? "x-edge" : "y-edge";
}

static void report(id<MTLDevice> device, id<MTLComputePipelineState> state,
                   id<MTLCommandQueue> queue, float sentinel) {
    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                           width:TEX_W
                                                          height:TEX_H
                                                       mipmapped:NO];
    d.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:d];
    static float texels[TEX_H][TEX_W][4];
    for (int y = 0; y < TEX_H; y++)
        for (int x = 0; x < TEX_W; x++)
            for (int c = 0; c < 4; c++) texels[y][x][c] = sentinel;
    MTLRegion all = MTLRegionMake2D(0, 0, TEX_W, TEX_H);
    [tex replaceRegion:all mipmapLevel:0 withBytes:texels bytesPerRow:TEX_W * 16];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setTexture:tex atIndex:0];
    [encoder setImageblockWidth:GROUP height:GROUP];
    [encoder dispatchThreads:MTLSizeMake(GRID_W, GRID_H, 1)
        threadsPerThreadgroup:MTLSizeMake(GROUP, GROUP, 1)];
    [encoder endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memset(texels, 0, sizeof texels);
    [tex getBytes:texels bytesPerRow:TEX_W * 16 fromRegion:all mipmapLevel:0];
    const char *edges[3] = {"x-edge", "y-edge", "corner"};
    int wrong_grid = 0;
    for (int y = 0; y < TEX_H; y++)
        for (int x = 0; x < TEX_W; x++) {
            const float *t = texels[y][x];
            if (!edge_of(x, y) &&
                !(t[0] == x && t[1] == y && t[2] == 7.0f && t[3] == 9.0f))
                wrong_grid++;
        }
    printf("sentinel %g, status %ld%s%s, grid texels not their own: %d\n", sentinel,
           (long)cb.status, cb.error ? ", error " : "",
           cb.error ? cb.error.localizedDescription.UTF8String : "", wrong_grid);
    for (int e = 0; e < 3; e++) {
        int cells = 0, kept = 0, ran = 0, pattern = 0, zero = 0, other = 0;
        uint64_t hash = 1469598103934665603ull;
        for (int y = 0; y < TEX_H; y++)
            for (int x = 0; x < TEX_W; x++) {
                const char *edge = edge_of(x, y);
                if (!edge || strcmp(edge, edges[e]) != 0) continue;
                const float *t = texels[y][x];
                cells++;
                if (t[0] == sentinel && t[1] == sentinel && t[2] == sentinel && t[3] == sentinel)
                    kept++;
                else if (t[0] == x && t[1] == y && t[2] == 7.0f && t[3] == 9.0f)
                    ran++;
                else if (t[2] == 7.0f && t[3] == 9.0f && t[0] >= 0 && t[0] < GRID_W &&
                         t[1] >= 0 && t[1] < GRID_H)
                    pattern++;
                else if (t[0] == 0 && t[1] == 0 && t[2] == 0 && t[3] == 0)
                    zero++;
                else
                    other++;
                const unsigned char *b = (const unsigned char *)t;
                for (int i = 0; i < 16; i++) hash = (hash ^ b[i]) * 1099511628211ull;
            }
        printf("  %s: %d cells past the grid: sentinel %d, as-if-ran %d, pattern %d, zero %d, "
               "other %d; hash %016llx\n",
               edges[e], cells, kept, ran, pattern, zero, other, (unsigned long long)hash);
    }
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:SOURCE
                                                      options:[MTLCompileOptions new]
                                                        error:&error];
        if (!library) {
            printf("library: %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        id<MTLComputePipelineState> state = [device
            newComputePipelineStateWithFunction:[library newFunctionWithName:@"slice_past_the_grid"]
                                          error:&error];
        if (!state) {
            printf("state: %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        printf("%s, maxTotalThreadsPerThreadgroup %lu\n", device.name.UTF8String,
               (unsigned long)state.maxTotalThreadsPerThreadgroup);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        report(device, state, queue, -1.0f);
        report(device, state, queue, -2.0f);
    }
    return 0;
}
