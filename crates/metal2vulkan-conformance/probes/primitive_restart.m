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
//     before; so does a new encoder's. A NO is another thing in a pass in OpenGL mode, below.
//   - In a pass whose descriptor has `setOpenGLModeEnabled:` YES, lists of triangles, of lines and of
//     points restart as strips do: after (YES, n) at the lesser of n's low 32 bits and the index
//     type's all ones, and at all ones after no call and after the call without an index with YES.
//     After (NO, n), and after the call without an index with NO, nothing restarts there, no strip
//     either. Strips are otherwise as in any pass.
//   - In a pass without it no list restarts, whatever is set.
//   - An indirect draw restarts as a direct one. A command of an indirect command buffer does
//     neither with the encoder's restart nor with the pass's mode: its strips restart at all ones and
//     its lists nowhere.
//   - The lists and strips were read with 7 indices and 9, of 16 bits and 32, at 3 and at the all-ones
//     index, through each of 384 ways to the draw: the pass's mode, a pipeline state with its topology
//     class or without, in OpenGL mode (`setOpenGLModeEnabled:`) or not, the draw as a command or not,
//     set before the restart or after it, the long draw call or the short one, a Managed or a Shared
//     index buffer, and `setProvokingVertexMode:` not called, 0 or 1. Of these only the pass's mode and
//     the command change where a draw restarts.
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

// The lists' part. A vertex lies on a circle at the place its index's low four bits give and carries
// a one at that place of sixteen interpolated floats, so the floats a fragment finds past 0 name its
// primitive's vertices; the fragments of a primitive gather them in the word of its flat vertex.
static NSString *const kNamedSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Out { float4 position [[position]]; uint id [[flat]]; float4 a, b, c, d; };\n"
     "struct Sized { float4 position [[position]]; uint id [[flat]]; float4 a, b, c, d;\n"
     "  float size [[point_size]]; };\n"
     "template <typename T> T placed(uint v) {\n"
     "  uint i = v & 15u; float t = 0.392699 * float(i); T o;\n"
     "  o.position = float4(0.9 * cos(t), 0.9 * sin(t), 0.0, 1.0); o.id = i;\n"
     "  uint4 at = uint4(0u, 1u, 2u, 3u);\n"
     "  o.a = float4(at == i); o.b = float4(at + 4u == i); o.c = float4(at + 8u == i);\n"
     "  o.d = float4(at + 12u == i); return o;\n"
     "}\n"
     "vertex Out named(uint v [[vertex_id]]) { return placed<Out>(v); }\n"
     "vertex Sized named_point(uint v [[vertex_id]]) {\n"
     "  Sized o = placed<Sized>(v); o.size = 4.0; return o;\n"
     "}\n"
     "fragment float4 gather(Out in [[stage_in]], device atomic_uint *words [[buffer(0)]]) {\n"
     "  uint4 bits = uint4(1u, 2u, 4u, 8u);\n"
     "  uint4 held = uint4(dot(in.a, float4(in.a > 0.01) / max(in.a, 0.01) * float4(bits)) + 0.5,\n"
     "                     dot(in.b, float4(in.b > 0.01) / max(in.b, 0.01) * float4(bits)) + 0.5,\n"
     "                     dot(in.c, float4(in.c > 0.01) / max(in.c, 0.01) * float4(bits)) + 0.5,\n"
     "                     dot(in.d, float4(in.d > 0.01) / max(in.d, 0.01) * float4(bits)) + 0.5);\n"
     "  uint word = held.x | held.y << 4 | held.z << 8 | held.w << 12;\n"
     "  atomic_fetch_or_explicit(words + in.id, word, memory_order_relaxed);\n"
     "  return 1.0;\n"
     "}\n";

typedef struct {
  const char *name;
  BOOL ones;      // the index at place 3 is the type's all ones and no 3
  int calls;      // 0 none, 1 (NO, at), 2 (YES, at), 3 YES alone, 4 (YES, at) then NO alone,
                  // 5 (YES, at) of any width, 6 NO alone
  uint32_t at;    // but for 5, UINT32_MAX for the type's all ones
} Setting;

// Every list and strip under every setting, each in all the ways an encoder can come to the draw.
// It prints the primitives drawn, each as its vertices' places in hexadecimal digits, first the
// flat one, and the number of ways that drew them, and names the ways where they differ.
static int lists(void) {
  NSError *error = nil;
  id<MTLLibrary> library = [gDevice newLibraryWithSource:kNamedSource options:nil error:&error];
  if (!library) return fprintf(stderr, "%s\n", error.localizedDescription.UTF8String), 1;
  static const struct {
    const char *name;
    MTLPrimitiveType type;
    MTLPrimitiveTopologyClass topology;
  } kinds[] = {
      {"triangles", MTLPrimitiveTypeTriangle, MTLPrimitiveTopologyClassTriangle},
      {"lines", MTLPrimitiveTypeLine, MTLPrimitiveTopologyClassLine},
      {"points", MTLPrimitiveTypePoint, MTLPrimitiveTopologyClassPoint},
      {"triangle strip", MTLPrimitiveTypeTriangleStrip, MTLPrimitiveTopologyClassTriangle},
      {"line strip", MTLPrimitiveTypeLineStrip, MTLPrimitiveTopologyClassLine},
  };
  static const Setting settings[] = {
      {"no call", NO, 0, 0},
      {"(NO, 3)", NO, 1, 3},
      {"(YES, 3)", NO, 2, 3},
      {"YES alone", NO, 3, 0},
      {"(YES, 3), NO alone", NO, 4, 3},
      {"ones: no call", YES, 0, 0},
      {"ones: (NO, ones)", YES, 1, UINT32_MAX},
      {"ones: (YES, ones)", YES, 2, UINT32_MAX},
      {"ones: (YES, 7)", YES, 2, 7},
      {"ones: YES alone", YES, 3, 0},
      {"ones: NO alone", YES, 6, 0},
      {"ones: (YES, 2^32 - 1)", YES, 5, 0xffffffff},
      {"ones: (YES, 0x10003)", YES, 5, 0x10003},
  };
  MTLTextureDescriptor *td =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                         width:64
                                                        height:64
                                                     mipmapped:NO];
  td.usage = MTLTextureUsageRenderTarget;
  td.storageMode = MTLStorageModePrivate;
  id<MTLTexture> target = [gDevice newTextureWithDescriptor:td];
  MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  // The pass in OpenGL mode, where its descriptor takes the word.
  MTLRenderPassDescriptor *opengl = [rp copy];
  const SEL mode = sel_registerName("setOpenGLModeEnabled:");
  printf("a pass descriptor %s setOpenGLModeEnabled:\n",
         [(NSObject *)opengl respondsToSelector:mode] ? "takes" : "does not take");
  if ([(NSObject *)opengl respondsToSelector:mode])
    ((void (*)(id, SEL, BOOL))objc_msgSend)(opengl, mode, YES);
  enum { kWays = 384 };
  id<MTLBuffer> words = [gDevice newBufferWithLength:kWays * 256 options:MTLResourceStorageModeShared];
  for (int k = 0; k < 5; k++) {
    // A state with and without its topology class, of commands too or not, in OpenGL mode or not.
    id<MTLRenderPipelineState> states[8];
    for (int s = 0; s < 8; s++) {
      MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
      BOOL point = kinds[k].type == MTLPrimitiveTypePoint;
      d.vertexFunction = [library newFunctionWithName:point ? @"named_point" : @"named"];
      d.fragmentFunction = [library newFunctionWithName:@"gather"];
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      if (s & 1) d.inputPrimitiveTopology = kinds[k].topology;
      d.supportIndirectCommandBuffers = (s & 2) != 0;
      ((void (*)(id, SEL, BOOL))objc_msgSend)(d, sel_registerName("setOpenGLModeEnabled:"),
                                              (s & 4) != 0);
      states[s] = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
      if (!states[s])
        return fprintf(stderr, "%s: %s\n", kinds[k].name, error.localizedDescription.UTF8String), 1;
    }
    for (int count = 7; count <= 9; count += 2) {
      for (int wide = 0; wide < 2; wide++) {
        const MTLIndexType width = wide ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
        const uint32_t ones = wide ? UINT32_MAX : 0xffff;
        for (size_t s = 0; s < sizeof settings / sizeof settings[0]; s++) {
          const Setting *setting = &settings[s];
          id<MTLBuffer> held[2];
          for (int managed = 0; managed < 2; managed++) {
            held[managed] = [gDevice newBufferWithLength:64
                                                 options:managed ? MTLResourceStorageModeManaged
                                                                 : MTLResourceStorageModeShared];
            for (int i = 0; i < count; i++) {
              uint32_t index = setting->ones && i == 3 ? ones : (uint32_t)i;
              if (wide) ((uint32_t *)held[managed].contents)[i] = index;
              else ((uint16_t *)held[managed].contents)[i] = (uint16_t)index;
            }
            if (managed) [held[managed] didModifyRange:NSMakeRange(0, 64)];
          }
          memset(words.contents, 0, words.length);
          id<MTLCommandBuffer> cb = [gQueue commandBuffer];
          // Bits: the topology class, the draw as a command, the state's OpenGL mode, the long call,
          // a managed buffer, the state set after the restart, the pass's OpenGL mode; then the
          // provoking vertex: no call, 0 or 1.
          for (int way = 0; way < kWays; way++) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:way & 64 ? opengl : rp];
            const BOOL after = (way & 32) != 0;
            if (!after) [e setRenderPipelineState:states[way & 7]];
            const uint32_t at = setting->at == UINT32_MAX ? ones : setting->at;
            if (setting->calls == 1) restart(e, NO, at);
            if (setting->calls == 5) restart(e, YES, setting->at);
            if (setting->calls == 2 || setting->calls == 4) restart(e, YES, at);
            if (setting->calls == 3 || setting->calls == 4 || setting->calls == 6)
              ((void (*)(id, SEL, BOOL))objc_msgSend)(
                  e, sel_registerName("setPrimitiveRestartEnabled:"), setting->calls == 3);
            if (after) [e setRenderPipelineState:states[way & 7]];
            if (way / 128)
              ((void (*)(id, SEL, NSUInteger))objc_msgSend)(
                  e, sel_registerName("setProvokingVertexMode:"), (NSUInteger)(way / 128 - 1));
            [e setFragmentBuffer:words offset:way * 256 atIndex:0];
            id<MTLBuffer> indices = held[(way >> 4) & 1];
            if (way & 2) {
              // The draw as the one command of an indirect command buffer.
              MTLIndirectCommandBufferDescriptor *cd = [MTLIndirectCommandBufferDescriptor new];
              cd.commandTypes = MTLIndirectCommandTypeDrawIndexed;
              cd.inheritPipelineState = YES;
              cd.inheritBuffers = YES;
              id<MTLIndirectCommandBuffer> commands =
                  [gDevice newIndirectCommandBufferWithDescriptor:cd
                                                  maxCommandCount:1
                                                          options:MTLResourceStorageModeShared];
              [[commands indirectRenderCommandAtIndex:0] drawIndexedPrimitives:kinds[k].type
                                                                    indexCount:count
                                                                     indexType:width
                                                                   indexBuffer:indices
                                                             indexBufferOffset:0
                                                                 instanceCount:1
                                                                    baseVertex:0
                                                                  baseInstance:0];
              [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
              [e executeCommandsInBuffer:commands withRange:NSMakeRange(0, 1)];
            } else if (way & 8)
              [e drawIndexedPrimitives:kinds[k].type
                            indexCount:count
                             indexType:width
                           indexBuffer:indices
                     indexBufferOffset:0
                         instanceCount:1
                            baseVertex:0
                          baseInstance:0];
            else
              [e drawIndexedPrimitives:kinds[k].type
                            indexCount:count
                             indexType:width
                           indexBuffer:indices
                     indexBufferOffset:0];
            [e endEncoding];
          }
          [cb commit];
          [cb waitUntilCompleted];
          printf("%s, %d of %d bits, %s%s\n", kinds[k].name, count, wide ? 32 : 16, setting->name,
                 cb.error ? cb.error.localizedDescription.UTF8String : "");
          char drawn[kWays][128];
          for (int way = 0; way < kWays; way++) {
            const uint32_t *of = (const uint32_t *)((const char *)words.contents + way * 256);
            char *to = drawn[way];
            for (int first = 0; first < 16; first++) {
              if (!of[first]) continue;
              *to++ = "0123456789abcdef"[first];
              *to++ = ':';
              for (int place = 0; place < 16; place++)
                if (of[first] >> place & 1) *to++ = "0123456789abcdef"[place];
              *to++ = ' ';
            }
            *to = 0;
          }
          for (int way = 0; way < kWays; way++) {
            int like = 0, before = 0;
            for (int other = 0; other < kWays; other++) {
              const BOOL same = !strcmp(drawn[way], drawn[other]);
              like += same;
              before += same && other < way;
            }
            if (before) continue;
            printf("    %-44s %d ways", drawn[way], like);
            if (like < kWays) {
              // What every way of these has in common, a bit each, and the vertex modes.
              int all = 127, none = 127, modes = 0;
              for (int other = 0; other < kWays; other++) {
                if (strcmp(drawn[way], drawn[other])) continue;
                all &= other & 127;
                none &= ~other & 127;
                modes |= 1 << (other / 128);
              }
              printf(", bits set in all %d, clear in all %d, vertex modes %d", all, none, modes);
            }
            printf("\n");
          }
        }
      }
    }
  }
  return 0;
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
    return answers ? lists() : 0;
  }
  return 0;
}
