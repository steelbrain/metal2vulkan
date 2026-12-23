// Whether Metal links a mesh render pipeline whose fragment input differs from what its mesh
// function writes, and what such an input reads where it does, beside the same inputs behind a
// vertex function.
//
// The translator's link refuses a fragment input no output writes, or whose output differs in type,
// on what the conformance case `unmatched-varyings` measured behind a vertex function. This asks the
// same of a mesh function's vertex and primitive data.
//
// Both functions emit one triangle over a 32 by 32 `RGBA32Float` target cleared to -7. The vertex
// data declares `a` (a float), which is never written, `b` = 0.1h, `c` = (0.5, 0.75) and `d` = 9 (an
// int); the mesh function's primitive data declares `u` (a float), never written, and `w` = 3. The
// fragment functions read, all without interpolation:
//
//   written    `b`, `c` and `d` as they are declared, the control
//   unwritten  `a`, declared and never written
//   undeclared a name the producer does not declare
//   half-float `b` as a float
//   fewer      `c` as a float
//   more       `c` as a float3
//   class      `d` as a float
//   primitive  `w` as it is declared (mesh alone)
//   primitive-unwritten  `u` (mesh alone)
//
//   VARY <language> <stage> <row> <texel (16, 16) as four words, or `nil:` and the error's text>
//
// Each under the language versions 3.0 and the compiler's default, since a module compiled for a
// newer one may allow what an older one does not.
//
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation \
//       -o mesh_varyings mesh_varyings.m
//   ./mesh_varyings; MTL_DEBUG_LAYER=1 ./mesh_varyings
//
// It prints `DEVICE <name> / RELEASE <os>`, the `VARY` lines and `DONE`.
//
// WHAT IT MEASURED: an Apple M3 Max, macOS 27.0.1 (26A434), 2026-12-23, twice alike and once under
// the validation layer.
//
// The same under either language version. Behind the vertex function every input that differs is
// refused: "Fragment input(s) `user(vb)` mismatching vertex shader output type(s) or not written by
// vertex shader". Behind the mesh function the undeclared one alone is refused, and the others read the
// bits the mesh function wrote:
//
//   half-float   2e662e66, the bits of 0.1h in both halves
//   fewer        0.5, the first of the two
//   more         0.5, 0, 0x8080: nothing of the declared 0.75
//   class        00000009, the int's bits
//
// An input no function writes, of a vertex or of a primitive, reads 0 behind either.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

enum { SIDE = 32, PITCH = 512 };

static NSString *const kSource = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 p [[position]]; float a [[user(va), flat]]; half b [[user(vb), flat]];\n"
    "           float2 c [[user(vc), flat]]; int d [[user(vd), flat]]; };\n"
    "struct P { float u [[user(pu), flat]]; float w [[user(pw), flat]]; };\n"
    "static V corner(uint i) { V v;\n"
    "  v.p = float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0.5, 1);\n"
    "  v.b = 0.1h; v.c = float2(0.5, 0.75); v.d = 9; return v; }\n"
    "vertex V producer_vertex(uint i [[vertex_id]]) { return corner(i); }\n"
    "[[mesh]] void producer_mesh(metal::mesh<V, P, 3, 1, topology::triangle> out,\n"
    "                            uint i [[thread_index_in_threadgroup]]) {\n"
    "  if (i < 3) { out.set_vertex(i, corner(i)); out.set_index(i, i); }\n"
    "  if (i == 0) { P p; p.w = 3; out.set_primitive(0, p); out.set_primitive_count(1); } }\n"
    "struct F_written { half b [[user(vb), flat]]; float2 c [[user(vc), flat]];\n"
    "                   int d [[user(vd), flat]]; };\n"
    "fragment float4 read_written(F_written in [[stage_in]]) {\n"
    "  return float4(in.b, in.c, in.d); }\n"
    "struct F_unwritten { float a [[user(va), flat]]; };\n"
    "fragment float4 read_unwritten(F_unwritten in [[stage_in]]) { return float4(in.a, 1, 1, 1); }\n"
    "struct F_undeclared { float z [[user(vz), flat]]; };\n"
    "fragment float4 read_undeclared(F_undeclared in [[stage_in]]) {\n"
    "  return float4(in.z, 1, 1, 1); }\n"
    "struct F_half { float b [[user(vb), flat]]; };\n"
    "fragment float4 read_half_float(F_half in [[stage_in]]) { return float4(in.b, 1, 1, 1); }\n"
    "struct F_fewer { float c [[user(vc), flat]]; };\n"
    "fragment float4 read_fewer(F_fewer in [[stage_in]]) { return float4(in.c, 1, 1, 1); }\n"
    "struct F_more { float3 c [[user(vc), flat]]; };\n"
    "fragment float4 read_more(F_more in [[stage_in]]) { return float4(in.c, 1); }\n"
    "struct F_class { float d [[user(vd), flat]]; };\n"
    "fragment float4 read_class(F_class in [[stage_in]]) { return float4(in.d, 1, 1, 1); }\n"
    "struct F_primitive { float w [[user(pw), flat]]; };\n"
    "fragment float4 read_primitive(F_primitive in [[stage_in]]) { return float4(in.w, 1, 1, 1); }\n"
    "struct F_primitive_unwritten { float u [[user(pu), flat]]; };\n"
    "fragment float4 read_primitive_unwritten(F_primitive_unwritten in [[stage_in]]) {\n"
    "  return float4(in.u, 1, 1, 1); }\n";

static const char *const kRows[][2] = {
    {"written", "read_written"},       {"unwritten", "read_unwritten"},
    {"undeclared", "read_undeclared"}, {"half-float", "read_half_float"},
    {"fewer", "read_fewer"},           {"more", "read_more"},
    {"class", "read_class"},           {"primitive", "read_primitive"},
    {"primitive-unwritten", "read_primitive_unwritten"},
};

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;

static void row(id<MTLLibrary> library, const char *language, BOOL mesh, const char *const row[2]) {
    @autoreleasepool {
        const char *stage = mesh ? "mesh" : "vertex";
        NSError *error = nil;
        id<MTLFunction> reads = [library newFunctionWithName:@(row[1])];
        id<MTLRenderPipelineState> state;
        if (mesh) {
            MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
            d.meshFunction = [library newFunctionWithName:@"producer_mesh"];
            d.fragmentFunction = reads;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
            state = [gDevice newRenderPipelineStateWithMeshDescriptor:d
                                                              options:MTLPipelineOptionNone
                                                           reflection:nil
                                                                error:&error];
        } else {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library newFunctionWithName:@"producer_vertex"];
            d.fragmentFunction = reads;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
            state = [gDevice newRenderPipelineStateWithDescriptor:d error:&error];
        }
        if (!state) {
            NSString *why = [error.localizedDescription stringByReplacingOccurrencesOfString:@"\n"
                                                                                  withString:@" / "];
            printf("VARY %s %s %s nil: %s\n", language, stage, row[0], why.UTF8String);
            return;
        }
        MTLTextureDescriptor *t =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                               width:SIDE
                                                              height:SIDE
                                                           mipmapped:NO];
        t.usage = MTLTextureUsageRenderTarget;
        t.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [gDevice newTextureWithDescriptor:t];
        id<MTLBuffer> bytes = [gDevice newBufferWithLength:PITCH
                                                   options:MTLResourceStorageModeShared];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(-7, -7, -7, -7);
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:state];
        if (mesh)
            [e drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                  threadsPerMeshThreadgroup:MTLSizeMake(3, 1, 1)];
        else
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:target
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(SIDE / 2, SIDE / 2, 0)
                          sourceSize:MTLSizeMake(1, 1, 1)
                            toBuffer:bytes
                   destinationOffset:0
              destinationBytesPerRow:PITCH
            destinationBytesPerImage:PITCH];
        [b endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            printf("VARY %s %s %s status %ld error %s\n", language, stage, row[0], (long)cb.status,
                   cb.error ? cb.error.localizedDescription.UTF8String : "none");
            return;
        }
        uint32_t w[4];
        float v[4];
        memcpy(w, bytes.contents, sizeof w);
        memcpy(v, bytes.contents, sizeof v);
        printf("VARY %s %s %s %08x %08x %08x %08x (%g %g %g %g)\n", language, stage, row[0], w[0],
               w[1], w[2], w[3], v[0], v[1], v[2], v[3]);
    }
}

int main(void) {
    @autoreleasepool {
        gDevice = MTLCreateSystemDefaultDevice();
        gQueue = [gDevice newCommandQueue];
        printf("DEVICE %s / RELEASE %s\n", gDevice.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        for (int newest = 0; newest < 2; newest++) {
            const char *language = newest ? "default" : "3.0";
            MTLCompileOptions *options = [MTLCompileOptions new];
            if (!newest) options.languageVersion = MTLLanguageVersion3_0;
            NSError *error = nil;
            id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource
                                                           options:options
                                                             error:&error];
            if (!library) {
                printf("VARY %s library %s\n", language, error.localizedDescription.UTF8String);
                continue;
            }
            for (int mesh = 0; mesh < 2; mesh++)
                for (int i = 0; i < (mesh ? 9 : 7); i++) row(library, language, mesh, kRows[i]);
        }
        printf("DONE\n");
    }
    return 0;
}
