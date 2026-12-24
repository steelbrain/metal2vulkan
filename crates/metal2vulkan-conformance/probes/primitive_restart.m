// Whether a Metal render command encoder answers `setPrimitiveRestartEnabled:index:` (SPI), and
// what strips draw under it: the reference of `RenderCommandEncoder::set_primitive_restart`.
//
// It prints the encoder's class, each of its instance methods whose name holds "estart" with its
// type encoding, and, where the encoder answers the selector, the columns that indexed strips and
// lists cover. Vertex `i` of a strip lies on column `4 * (i / 2)` of a 32 by 8 target, at its top
// where `i` is even and at its bottom where it is odd, so that pairs of neighbours tile blocks of
// four columns; the vertex function takes `vertex_id & 15`, so every index reads inside its buffer.
//
// WHAT IT MEASURED, Apple M3 Max, macOS 27.0.1:
//
//   - The encoder answers `setPrimitiveRestartEnabled:` and `setPrimitiveRestartEnabled:index:`
//     (`v20@0:8B16` and `v28@0:8B16Q20`).
//   - After (YES, n) a strip restarts at the lesser of n's low 32 bits and its index type's all
//     ones, and at no other index: the all-ones one is a vertex.
//   - After (NO, n) it restarts at n too. An Intel UHD Graphics 630 restarts at all ones there, so
//     the answer to a NO is the device's.
//   - After the call without an index, with YES or NO, it restarts at all ones, whatever was set
//     before; so does a new encoder's.
//   - A list does not restart. An indirect draw restarts as a direct one. A command of an indirect
//     command buffer restarts at all ones, whatever the encoder that executes it set.
//
// Build it, then run it WITHOUT MTL_DEBUG_LAYER, with the Mac's GPU to itself:
//
//   clang -fobjc-arc -framework Metal -framework Foundation -o primitive_restart \
//     primitive_restart.m
//   /usr/bin/env -u MTL_DEBUG_LAYER ./primitive_restart
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Out { float4 position [[position]]; uint id [[flat]]; };\n"
     "vertex Out place(uint v [[vertex_id]]) {\n"
     "  uint i = v & 15u; Out o;\n"
     "  o.position = float4(float(4u * (i / 2u)) / 16.0 - 1.0, i % 2u == 0u ? 1.0 : -1.0, 0.0, 1.0);\n"
     "  o.id = i; return o;\n"
     "}\n"
     "fragment uint4 shade(Out in [[stage_in]]) { return uint4(in.id + 1u, 0u, 0u, 1u); }\n";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLRenderPipelineState> gState;

typedef struct {
  const char *name;
  int enabled;  // -1 sends nothing; 2 and 3 send the one-argument selector NO and YES
  NSUInteger index;
  MTLPrimitiveType type;
  MTLIndexType width;
  int count;
  uint32_t indices[12];
  enum { kDirect, kIndirect, kCommands, kAfterStrip, kNewEncoder } how;
} Row;

static void restart(id<MTLRenderCommandEncoder> e, BOOL enabled, NSUInteger index) {
  ((void (*)(id, SEL, BOOL, NSUInteger))objc_msgSend)(
      e, sel_registerName("setPrimitiveRestartEnabled:index:"), enabled, index);
}

static void set(id<MTLRenderCommandEncoder> e, const Row *row) {
  if (row->enabled >= 2) {
    ((void (*)(id, SEL, BOOL))objc_msgSend)(e, sel_registerName("setPrimitiveRestartEnabled:"),
                                            row->enabled == 3);
  } else if (row->enabled >= 0) {
    restart(e, row->enabled != 0, row->index);
  }
}

static void draw(const Row *row) {
  MTLTextureDescriptor *td =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                         width:32
                                                        height:8
                                                     mipmapped:NO];
  td.usage = MTLTextureUsageRenderTarget;
  td.storageMode = MTLStorageModeShared;
  id<MTLTexture> target = [gDevice newTextureWithDescriptor:td];
  id<MTLBuffer> indices = [gDevice newBufferWithLength:64 options:MTLResourceStorageModeShared];
  for (int i = 0; i < row->count; i++) {
    if (row->width == MTLIndexTypeUInt16) {
      ((uint16_t *)indices.contents)[i] = (uint16_t)row->indices[i];
    } else {
      ((uint32_t *)indices.contents)[i] = row->indices[i];
    }
  }
  MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLCommandBuffer> cb = [gQueue commandBuffer];
  id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
  [e setRenderPipelineState:gState];
  if (row->how == kAfterStrip) restart(e, YES, 3);
  if (row->how == kNewEncoder) {
    restart(e, YES, 3);
    [e endEncoding];
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:gState];
  }
  set(e, row);
  if (row->how == kIndirect) {
    MTLDrawIndexedPrimitivesIndirectArguments arguments = {(uint32_t)row->count, 1, 0, 0, 0};
    id<MTLBuffer> held = [gDevice newBufferWithBytes:&arguments
                                              length:sizeof arguments
                                             options:MTLResourceStorageModeShared];
    [e drawIndexedPrimitives:row->type
                   indexType:row->width
                 indexBuffer:indices
           indexBufferOffset:0
              indirectBuffer:held
        indirectBufferOffset:0];
  } else if (row->how == kCommands) {
    MTLIndirectCommandBufferDescriptor *cd = [MTLIndirectCommandBufferDescriptor new];
    cd.commandTypes = MTLIndirectCommandTypeDrawIndexed;
    cd.inheritPipelineState = YES;
    cd.inheritBuffers = YES;
    id<MTLIndirectCommandBuffer> commands =
        [gDevice newIndirectCommandBufferWithDescriptor:cd
                                        maxCommandCount:1
                                                options:MTLResourceStorageModeShared];
    [[commands indirectRenderCommandAtIndex:0] drawIndexedPrimitives:row->type
                                                          indexCount:row->count
                                                           indexType:row->width
                                                         indexBuffer:indices
                                                   indexBufferOffset:0
                                                       instanceCount:1
                                                          baseVertex:0
                                                        baseInstance:0];
    [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
    [e executeCommandsInBuffer:commands withRange:NSMakeRange(0, 1)];
  } else {
    [e drawIndexedPrimitives:row->type
                  indexCount:row->count
                   indexType:row->width
                 indexBuffer:indices
           indexBufferOffset:0];
  }
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  uint32_t texels[8][32][4];
  [target getBytes:texels
       bytesPerRow:sizeof texels[0]
        fromRegion:MTLRegionMake2D(0, 0, 32, 8)
       mipmapLevel:0];
  printf("%-28s %s\n", row->name, cb.error ? cb.error.localizedDescription.UTF8String : "");
  for (int y = 1; y < 8; y += 5) {
    printf("    ");
    for (int x = 0; x < 32; x++) printf("%c", texels[y][x][3] ? "0123456789ABCDEF"[texels[y][x][0] - 1] : '.');
    printf("\n");
  }
}

int main(void) {
  @autoreleasepool {
    gDevice = MTLCreateSystemDefaultDevice();
    gQueue = [gDevice newCommandQueue];
    NSError *error = nil;
    id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:nil error:&error];
    if (!library) return fprintf(stderr, "%s\n", error.localizedDescription.UTF8String), 1;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"place"];
    d.fragmentFunction = [library newFunctionWithName:@"shade"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
    d.supportIndirectCommandBuffers = YES;
    gState = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
    if (!gState) return fprintf(stderr, "%s\n", error.localizedDescription.UTF8String), 1;
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                           width:32
                                                          height:8
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = [gDevice newTextureWithDescriptor:td];
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    printf("%s\n", gDevice.name.UTF8String);
    for (Class c = object_getClass(e); c; c = class_getSuperclass(c)) {
      unsigned count = 0;
      Method *methods = class_copyMethodList(c, &count);
      printf("class %s\n", class_getName(c));
      for (unsigned i = 0; i < count; i++) {
        const char *name = sel_getName(method_getName(methods[i]));
        if (strstr(name, "estart"))
          printf("    %s %s\n", name, method_getTypeEncoding(methods[i]));
      }
      free(methods);
    }
    BOOL answers = [(NSObject *)e respondsToSelector:sel_registerName("setPrimitiveRestartEnabled:index:")];
    printf("setPrimitiveRestartEnabled:index: %s\n", answers ? "answered" : "not answered");
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const MTLPrimitiveType strip = MTLPrimitiveTypeTriangleStrip;
    const MTLIndexType narrow = MTLIndexTypeUInt16, wide = MTLIndexTypeUInt32;
#define TEN {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
#define ONES(ones) {0, 1, 2, 3, ones, 12, 13, 14, 11, 10}
    const Row rows[] = {
        {"no call, 16-bit", -1, 0, strip, narrow, 10, TEN},
        {"no call, ones 16-bit", -1, 0, strip, narrow, 10, ONES(0xffff)},
        {"no call, ones 32-bit", -1, 0, strip, wide, 10, ONES(0xffffffff)},
        {"index 3, 16-bit", 1, 3, strip, narrow, 10, TEN},
        {"index 3, 32-bit", 1, 3, strip, wide, 10, TEN},
        {"index 7, ones 16-bit", 1, 7, strip, narrow, 10, ONES(0xffff)},
        {"index 7, ones 32-bit", 1, 7, strip, wide, 10, ONES(0xffffffff)},
        {"index 0x10003, 16-bit", 1, 0x10003, strip, narrow, 10, TEN},
        {"index 0x10003, ones 16-bit", 1, 0x10003, strip, narrow, 10, ONES(0xffff)},
        {"index 2^32 + 3, 32-bit", 1, 0x100000003, strip, wide, 10, TEN},
        {"off at 3, 16-bit", 0, 3, strip, narrow, 10, TEN},
        {"off at 3, ones 16-bit", 0, 3, strip, narrow, 10, ONES(0xffff)},
        {"off at 0, 16-bit", 0, 0, strip, narrow, 10, TEN},
        {"off at 0xffff, ones 16-bit", 0, 0xffff, strip, narrow, 10, ONES(0xffff)},
        {"NO alone, 16-bit", 2, 0, strip, narrow, 10, TEN},
        {"NO alone, ones 16-bit", 2, 0, strip, narrow, 10, ONES(0xffff)},
        {"NO alone, ones 32-bit", 2, 0, strip, wide, 10, ONES(0xffffffff)},
        {"YES alone, 16-bit", 3, 0, strip, narrow, 10, TEN},
        {"YES alone, ones 16-bit", 3, 0, strip, narrow, 10, ONES(0xffff)},
        {"at 3, then NO alone, 16-bit", 2, 0, strip, narrow, 10, TEN, kAfterStrip},
        {"at 3, then NO alone, ones", 2, 0, strip, narrow, 10, ONES(0xffff), kAfterStrip},
        {"at 3, then YES alone, 16-bit", 3, 0, strip, narrow, 10, TEN, kAfterStrip},
        {"at 3, then YES alone, ones", 3, 0, strip, narrow, 10, ONES(0xffff), kAfterStrip},
        {"at 3, then a new encoder", -1, 0, strip, narrow, 10, TEN, kNewEncoder},
        {"at 3, indirect", 1, 3, strip, narrow, 10, TEN, kIndirect},
        {"at 7, indirect, ones", 1, 7, strip, narrow, 10, ONES(0xffff), kIndirect},
        {"no call, commands, ones", -1, 0, strip, narrow, 10, ONES(0xffff), kCommands},
        {"at 3, commands", 1, 3, strip, narrow, 10, TEN, kCommands},
        {"at 7, commands, ones", 1, 7, strip, narrow, 10, ONES(0xffff), kCommands},
        {"index 3, list 16-bit", 1, 3, MTLPrimitiveTypeTriangle, narrow, 9, {0, 1, 2, 3, 4, 5, 6, 7, 8}},
    };
    for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++) {
      if (answers || rows[i].enabled < 0) draw(&rows[i]);
    }
  }
  return 0;
}
