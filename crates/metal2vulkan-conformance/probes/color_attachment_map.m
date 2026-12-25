// What `setColorAttachmentMap:` changes of a render pass, for a pipeline of `MTLRenderPipelineDescriptor`
// and for one `MTL4Compiler` makes with each `colorAttachmentMappingState`.
//
// ONE CASE PER PROCESS, chosen on the command line, so a call Metal stops shows as that process's end.
// Each case draws one triangle over three 2 x 2 RGBA8Unorm targets cleared to 0.2, 0.4 and 0.6 in red,
// through a fragment function that writes (1, 0, 0, 1) to color 0 and (0, 1, 0, 1) to color 1, and prints
// each target's first texel.
//
//   CASE = PIPELINE-SUPPORT-MAP
//   PIPELINE  mtl3, id (MTL4 Identity), inh (MTL4 Inherited), fetch (mtl3, color 0 = [[color(1)]] read),
//             ifetch (the same, Inherited), r32 (Inherited, whose color 1 is of R32Float where target 2 is)
//   SUPPORT   on, off: MTLRenderPassDescriptor.supportColorAttachmentMapping
//   MAP       none (no call), nil, fresh (a new map), swap (0 to 1, 1 to 0), up (0 to 1, 1 to 2),
//             same (0 and 1 to 2), far (1 to 7), late (one draw, then swap and a draw), back (swap, then nil)
//
// Measured on an Apple M3 Max under macOS 27.0.1, with and without MTL_DEBUG_LAYER=1, which stops
// none of it: a pipeline of MTLRenderPipelineDescriptor and one of Identity draw as if no map were
// set, whatever the map and the property. One of Inherited sends each output, in its attachment's own
// format, to the attachment the map names, and reads [[color(n)]] there, with the property off too; of
// two outputs sent to one attachment the first is kept, and one sent to an attachment the pass lacks is
// dropped. A map takes effect at the next draw, and nil sets it back.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o color_attachment_map color_attachment_map.m

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static NSString *const SOURCE = @"#include <metal_stdlib>\nusing namespace metal;\n"
"vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0); }\n"
"struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };\n"
"fragment Two f() { return { float4(1, 0, 0, 1), float4(0, 1, 0, 1) }; }\n"
"struct One { float4 a [[color(0)]]; };\n"
"fragment One g(float4 was [[color(1)]]) { return { float4(was.r, 1, 1, 1) }; }\n"
"struct Mixed { float4 a [[color(0)]]; float b [[color(1)]]; };\n"
"fragment Mixed h() { return { float4(1, 0, 0, 1), 5.0 }; }\n";

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSArray<NSString *> *parts = [@(argv[1]) componentsSeparatedByString:@"-"];
        if ([parts[0] isEqual:@"device"]) {
            MTLLogicalToPhysicalColorAttachmentMap *map = [MTLLogicalToPhysicalColorAttachmentMap new];
            printf("Mac2 %d Apple7 %d Metal3 %d Metal4 %d; a new map:", [device supportsFamily:MTLGPUFamilyMac2],
                   [device supportsFamily:MTLGPUFamilyApple7], [device supportsFamily:MTLGPUFamilyMetal3],
                   [device supportsFamily:MTLGPUFamilyMetal4]);
            for (NSUInteger at = 0; at < 8; at++) printf(" %lu", (unsigned long)[map getPhysicalIndexForLogicalIndex:at]);
            printf("; a new pass supports it: %d\n", [MTLRenderPassDescriptor new].supportColorAttachmentMapping);
            return 0;
        }
        NSString *kind = parts[0], *how = parts[2];
        BOOL r32 = [kind isEqual:@"r32"], fetch = [kind hasSuffix:@"fetch"], four = ![@[ @"mtl3", @"fetch" ] containsObject:kind];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:SOURCE options:nil error:&error];
        if (!library) { printf("library: %s\n", error.description.UTF8String); return 1; }
        NSString *name = fetch ? @"g" : r32 ? @"h" : @"f";
        id<MTLRenderPipelineState> state;
        if (four) {
            id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
            if (!compiler) { printf("no compiler: %s\n", error.description.UTF8String); return 1; }
            MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
            MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new], *ff = [MTL4LibraryFunctionDescriptor new];
            vf.library = library; vf.name = @"v"; ff.library = library; ff.name = name;
            d.vertexFunctionDescriptor = vf; d.fragmentFunctionDescriptor = ff;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.colorAttachments[1].pixelFormat = r32 ? MTLPixelFormatR32Float : MTLPixelFormatRGBA8Unorm;
            if (!r32) d.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.colorAttachmentMappingState = [kind isEqual:@"id"] ? MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity
                                                                 : MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
            state = [compiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&error];
        } else {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library newFunctionWithName:@"v"];
            d.fragmentFunction = [library newFunctionWithName:name];
            for (int at = 0; at < 3; at++) d.colorAttachments[at].pixelFormat = MTLPixelFormatRGBA8Unorm;
            state = [device newRenderPipelineStateWithDescriptor:d error:&error];
        }
        if (!state) { printf("no pipeline: %s\n", error.description.UTF8String); return 1; }
        id<MTLTexture> targets[3];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
        for (int at = 0; at < 3; at++) {
            MTLPixelFormat format = r32 && at == 2 ? MTLPixelFormatR32Float : MTLPixelFormatRGBA8Unorm;
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:2 height:2 mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget; d.storageMode = MTLStorageModeShared;
            targets[at] = [device newTextureWithDescriptor:d];
            pass.colorAttachments[at].texture = targets[at];
            pass.colorAttachments[at].loadAction = MTLLoadActionClear;
            pass.colorAttachments[at].storeAction = MTLStoreActionStore;
            pass.colorAttachments[at].clearColor = MTLClearColorMake(0.2 * (at + 1), 0, 0, 0);
        }
        pass.supportColorAttachmentMapping = [parts[1] isEqual:@"on"];
        MTLLogicalToPhysicalColorAttachmentMap *map = [MTLLogicalToPhysicalColorAttachmentMap new];
        if ([@[ @"swap", @"late", @"back" ] containsObject:how]) { [map setPhysicalIndex:1 forLogicalIndex:0]; [map setPhysicalIndex:0 forLogicalIndex:1]; }
        if ([how isEqual:@"up"]) { [map setPhysicalIndex:1 forLogicalIndex:0]; [map setPhysicalIndex:2 forLogicalIndex:1]; }
        if ([how isEqual:@"same"]) { [map setPhysicalIndex:2 forLogicalIndex:0]; [map setPhysicalIndex:2 forLogicalIndex:1]; }
        if ([how isEqual:@"far"]) [map setPhysicalIndex:7 forLogicalIndex:1];
        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:state];
        if ([how isEqual:@"late"]) {
            [encoder setScissorRect:(MTLScissorRect){1, 0, 1, 2}];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder setScissorRect:(MTLScissorRect){0, 0, 1, 2}];
        }
        if ([how isEqual:@"nil"]) [encoder setColorAttachmentMap:nil];
        else if (![how isEqual:@"none"]) [encoder setColorAttachmentMap:map];
        if ([how isEqual:@"back"]) [encoder setColorAttachmentMap:nil];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        printf("status %lu", (unsigned long)commands.status);
        for (int at = 0; at < 3; at++) {
            uint8_t texels[8];
            [targets[at] getBytes:texels bytesPerRow:8 fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0];
            printf("; target %d: %02x%02x%02x%02x", at, texels[0], texels[1], texels[2], texels[3]);
            if ([how isEqual:@"late"]) printf(" then %02x%02x%02x%02x", texels[4], texels[5], texels[6], texels[7]);
        }
        printf("\n");
        return 0;
    }
}
