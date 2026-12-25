// What Metal's validation layer says to calls the runtime refuses, a process each.
//
// The refusals' words in scripts/refusal-surface/held.tsv rest on it. Each row runs in a process of
// its own under MTL_DEBUG_LAYER=1, since the layer ends the process at an error; the parent prints
// how the row ended and the layer's sentence. Nothing reaches the GPU but in a row that names a
// commit, and there a draw of three vertices.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o p refusals_metal_makes.m && ./p
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <signal.h>

static NSString *const SOURCE =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct V { float4 at [[position]]; };\n"
     "vertex V plain_vertex(uint i [[vertex_id]]) { return {float4(i & 1, i >> 1, 0.5, 1)}; }\n"
     "using M = mesh<V, void, 3, 1, topology::triangle>;\n"
     "[[mesh]] void plain_mesh(M out) {\n"
     "  out.set_primitive_count(1);\n"
     "  for (uint i = 0; i < 3; i++) { out.set_vertex(i, {float4(i & 1, i >> 1, 0.5, 1)});\n"
     "    out.set_index(i, uchar(i)); } }\n"
     "fragment float4 plain_fragment() { return float4(1); }\n";

static id<MTLDevice> device;
static id<MTLLibrary> library;

static id<MTLTexture> target(NSUInteger samples) {
  MTLTextureDescriptor *d =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                         width:8
                                                        height:8
                                                     mipmapped:NO];
  d.usage = MTLTextureUsageRenderTarget;
  d.storageMode = MTLStorageModePrivate;
  if (samples > 1) {
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = samples;
  }
  return [device newTextureWithDescriptor:d];
}

static id<MTLRenderPipelineState> state(NSUInteger samples, BOOL commands) {
  MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = [library newFunctionWithName:@"plain_vertex"];
  d.fragmentFunction = [library newFunctionWithName:@"plain_fragment"];
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
  d.rasterSampleCount = samples;
  d.supportIndirectCommandBuffers = commands;
  NSError *error = nil;
  id<MTLRenderPipelineState> made = [device newRenderPipelineStateWithDescriptor:d error:&error];
  if (!made) printf("answers nil: %s\n", error.localizedDescription.UTF8String);
  return made;
}

static id<MTLRenderPipelineState> mesh_state(void) {
  MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
  d.meshFunction = [library newFunctionWithName:@"plain_mesh"];
  d.fragmentFunction = [library newFunctionWithName:@"plain_fragment"];
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
  return [device newRenderPipelineStateWithMeshDescriptor:d
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:nil];
}

static id<MTLRenderCommandEncoder> pass(id<MTLCommandBuffer> buffer, NSArray<id<MTLTexture>> *into) {
  MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor new];
  for (NSUInteger i = 0; i < into.count; i++) {
    d.colorAttachments[i].texture = into[i];
    d.colorAttachments[i].loadAction = MTLLoadActionClear;
    d.colorAttachments[i].storeAction = MTLStoreActionStore;
  }
  return [buffer renderCommandEncoderWithDescriptor:d];
}

static id<MTLIndirectCommandBuffer> commands(NSUInteger count, NSUInteger buffers) {
  MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
  d.commandTypes = MTLIndirectCommandTypeDraw;
  d.inheritPipelineState = NO;
  d.inheritBuffers = NO;
  d.maxVertexBufferBindCount = buffers;
  return [device newIndirectCommandBufferWithDescriptor:d
                                        maxCommandCount:count
                                                options:MTLResourceStorageModePrivate];
}

typedef struct {
  const char *name;
  void (^run)(void);
} Row;

int main(int argc, char **argv) {
  @autoreleasepool {
    setvbuf(stdout, NULL, _IONBF, 0);
    device = MTLCreateSystemDefaultDevice();
    library = [device newLibraryWithSource:SOURCE options:nil error:nil];
    id<MTLCommandBuffer> buffer = [[device newCommandQueue] commandBuffer];
    const Row rows[] = {
        {"a vertex draw with a mesh state",
         ^{
           id<MTLRenderCommandEncoder> e = pass(buffer, @[ target(1) ]);
           [e setRenderPipelineState:mesh_state()];
           [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
         }},
        {"a mesh draw with a vertex state",
         ^{
           id<MTLRenderCommandEncoder> e = pass(buffer, @[ target(1) ]);
           [e setRenderPipelineState:state(1, NO)];
           [e drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
               threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                 threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
         }},
        {"an indirect command given a state made without supportIndirectCommandBuffers",
         ^{
           id<MTLIndirectCommandBuffer> held = commands(1, 1);
           [[held indirectRenderCommandAtIndex:0] setRenderPipelineState:state(1, NO)];
         }},
        {"an execution under a state made without supportIndirectCommandBuffers",
         ^{
           MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
           d.commandTypes = MTLIndirectCommandTypeDraw;
           d.inheritPipelineState = YES;
           d.maxVertexBufferBindCount = 1;
           id<MTLIndirectCommandBuffer> held =
               [device newIndirectCommandBufferWithDescriptor:d
                                              maxCommandCount:1
                                                      options:MTLResourceStorageModePrivate];
           id<MTLRenderCommandEncoder> e = pass(buffer, @[ target(1) ]);
           [e setRenderPipelineState:state(1, NO)];
           [e executeCommandsInBuffer:held withRange:NSMakeRange(0, 1)];
         }},
        {"an indirect command buffer of 0 commands", ^{ printf("%s\n", commands(0, 1) ? "made" : "answers nil"); }},
        {"an indirect command buffer of 1048577 commands",
         ^{ printf("%s\n", commands(1048577, 0) ? "made" : "answers nil"); }},
        {"an indirect command buffer of 32 vertex buffers a command",
         ^{ printf("%s\n", commands(1, 32) ? "made" : "answers nil"); }},
        {"a pipeline of 3 raster samples", ^{ (void)state(3, NO); }},
        {"a pass of attachments of 1 and of 4 samples",
         ^{ (void)pass(buffer, @[ target(1), target(4) ]); }},
        {"17 viewports",
         ^{
           id<MTLRenderCommandEncoder> e = pass(buffer, @[ target(1) ]);
           MTLViewport all[17];
           for (int i = 0; i < 17; i++) all[i] = (MTLViewport){0, 0, 8, 8, 0, 1};
           [e setViewports:all count:17];
         }},
        {"no viewport",
         ^{
           id<MTLRenderCommandEncoder> e = pass(buffer, @[ target(1) ]);
           MTLViewport one = {0, 0, 8, 8, 0, 1};
           [e setViewports:&one count:0];
         }},
        {"a depth plane option of a colour format",
         ^{
           id<MTLBlitCommandEncoder> e = [buffer blitCommandEncoder];
           MTLTextureDescriptor *d =
               [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                  width:8
                                                                 height:8
                                                              mipmapped:NO];
           d.storageMode = MTLStorageModePrivate;
           d.usage = MTLTextureUsageRenderTarget;
           [e copyFromTexture:[device newTextureWithDescriptor:d]
                            sourceSlice:0
                            sourceLevel:0
                           sourceOrigin:MTLOriginMake(0, 0, 0)
                             sourceSize:MTLSizeMake(8, 8, 1)
                               toBuffer:[device newBufferWithLength:4096 options:0]
                      destinationOffset:0
                 destinationBytesPerRow:256
               destinationBytesPerImage:2048
                                options:MTLBlitOptionStencilFromDepthStencil];
         }},
    };
    const int count = sizeof rows / sizeof *rows;
    if (argc > 1) {
      rows[atoi(argv[1])].run();
      printf("goes on\n");
      return 0;
    }
    printf("%s, %s\n", device.name.UTF8String,
           NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    for (int i = 0; i < count; i++) {
      NSTask *task = [NSTask new];
      task.executableURL = [NSURL fileURLWithPath:@(argv[0])];
      task.arguments = @[ [NSString stringWithFormat:@"%d", i] ];
      NSMutableDictionary *environment = [NSProcessInfo.processInfo.environment mutableCopy];
      environment[@"MTL_DEBUG_LAYER"] = @"1";
      task.environment = environment;
      NSPipe *pipe = [NSPipe pipe];
      task.standardOutput = pipe;
      task.standardError = pipe;
      [task launchAndReturnError:nil];
      NSData *said = [pipe.fileHandleForReading readDataToEndOfFile];
      [task waitUntilExit];
      NSString *text = [[NSString alloc] initWithData:said encoding:NSUTF8StringEncoding];
      printf("\n%s: %s %d\n", rows[i].name,
             task.terminationReason == NSTaskTerminationReasonExit ? "exit" : "signal",
             task.terminationStatus);
      for (NSString *line in [text componentsSeparatedByString:@"\n"])
        if (line.length && ![line containsString:@"Metal API Validation Enabled"])
          printf("  %s\n", line.UTF8String);
    }
  }
  return 0;
}
