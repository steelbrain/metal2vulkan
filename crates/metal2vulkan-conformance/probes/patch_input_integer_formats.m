// What a post-tessellation vertex function reads from a `float4` attribute whose vertex format is
// an unnormalized integer, beside what a plain vertex function reads from the same bytes.
//
// `fetch::ClassMatch` records a vertex function's answer: an 8- or 16-bit integer format converts
// each component to its value, missing ones to (0, 0, 0, 1), and a 32-bit one is refused with the
// pipeline. This asks the same of a control point (`perPatchControlPoint`) and of a patch input
// (`perPatch`), one format at a time: whether the pipeline is made, and the colour a one-pixel
// `RGBA32Float` target holds after one patch, or one triangle, over it. The bytes are 1, 2, 3, ...
// with the top bit of the first set, so a signed format's sign shows. `UChar4Normalized` and
// `Float4` are the controls, whose class is the attribute's own.
//
// clang -fobjc-arc -framework Metal -framework Foundation \
//     -o patch_input_integer_formats patch_input_integer_formats.m

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Out { float4 p [[position]]; float4 c [[flat]]; };\n"
     "static float4 cover(uint i) {\n"
     "    return float4(4.0 * float(i & 1u) - 1.0, 4.0 * float(i >> 1) - 1.0, 0.0, 1.0);\n"
     "}\n"
     "struct V { float4 c [[attribute(0)]]; };\n"
     "vertex Out plain(V in [[stage_in]], uint i [[vertex_id]]) { return Out { cover(i), in.c }; }\n"
     "struct CP { float4 c [[attribute(0)]]; };\n"
     "struct Points { patch_control_point<CP> points; };\n"
     "[[patch(triangle, 3)]] vertex Out point(Points in [[stage_in]],\n"
     "                                        float3 at [[position_in_patch]]) {\n"
     "    return Out { cover(0) * at.x + cover(1) * at.y + cover(2) * at.z, in.points[0].c };\n"
     "}\n"
     "struct Patch { float4 c [[attribute(0)]]; };\n"
     "[[patch(triangle, 3)]] vertex Out whole(Patch in [[stage_in]],\n"
     "                                        float3 at [[position_in_patch]]) {\n"
     "    return Out { cover(0) * at.x + cover(1) * at.y + cover(2) * at.z, in.c };\n"
     "}\n"
     "fragment float4 colour(Out in [[stage_in]]) { return in.c; }\n";

struct Format {
	const char *name;
	MTLVertexFormat format;
};

static const struct Format kFormats[] = {
    {"UChar", MTLVertexFormatUChar},       {"UChar2", MTLVertexFormatUChar2},
    {"UChar4", MTLVertexFormatUChar4},     {"Char4", MTLVertexFormatChar4},
    {"UShort", MTLVertexFormatUShort},     {"UShort4", MTLVertexFormatUShort4},
    {"Short2", MTLVertexFormatShort2},     {"UInt", MTLVertexFormatUInt},
    {"Int4", MTLVertexFormatInt4},         {"UChar4Normalized", MTLVertexFormatUChar4Normalized},
    {"Float4", MTLVertexFormatFloat4},
};

int main(void) {
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		printf("%s, %s\n", device.name.UTF8String,
		       [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String);
		NSError *error = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
		if (!library) {
			printf("library: %s\n", error.description.UTF8String);
			return 1;
		}
		id<MTLCommandQueue> queue = [device newCommandQueue];
		uint8_t bytes[256];
		for (int i = 0; i < 256; i++) {
			bytes[i] = (uint8_t)(i % 16 + 1);
		}
		bytes[0] |= 0x80;
		bytes[1] |= 0x80;
		bytes[3] |= 0x80;
		id<MTLBuffer> source = [device newBufferWithBytes:bytes
		                                           length:sizeof(bytes)
		                                          options:MTLResourceStorageModeShared];
		MTLTriangleTessellationFactorsHalf ones = {{0x3c00, 0x3c00, 0x3c00}, 0x3c00};
		id<MTLBuffer> factors = [device newBufferWithBytes:&ones
		                                            length:sizeof(ones)
		                                           options:MTLResourceStorageModeShared];
		for (NSString *name in @[ @"plain", @"point", @"whole" ]) {
			for (size_t k = 0; k < sizeof(kFormats) / sizeof(kFormats[0]); k++) {
				BOOL patches = ![name isEqualToString:@"plain"];
				MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
				d.vertexFunction = [library newFunctionWithName:name];
				d.fragmentFunction = [library newFunctionWithName:@"colour"];
				d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
				MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
				v.attributes[0].format = kFormats[k].format;
				v.attributes[0].bufferIndex = 0;
				v.layouts[0].stride = 16;
				v.layouts[0].stepFunction = !patches ? MTLVertexStepFunctionPerInstance
				    : [name isEqualToString:@"point"] ? MTLVertexStepFunctionPerPatchControlPoint
				                                      : MTLVertexStepFunctionPerPatch;
				d.vertexDescriptor = v;
				id<MTLRenderPipelineState> state =
				    [device newRenderPipelineStateWithDescriptor:d error:&error];
				if (!state) {
					printf("%s %s: refused: %s\n", name.UTF8String, kFormats[k].name,
					       error.localizedDescription.UTF8String);
					continue;
				}
				MTLTextureDescriptor *td = [MTLTextureDescriptor
				    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
				                                 width:1
				                                height:1
				                             mipmapped:NO];
				td.usage = MTLTextureUsageRenderTarget;
				td.storageMode = MTLStorageModeShared;
				id<MTLTexture> target = [device newTextureWithDescriptor:td];
				MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
				pass.colorAttachments[0].texture = target;
				pass.colorAttachments[0].loadAction = MTLLoadActionClear;
				pass.colorAttachments[0].clearColor = MTLClearColorMake(-77, -77, -77, -77);
				pass.colorAttachments[0].storeAction = MTLStoreActionStore;
				id<MTLCommandBuffer> commands = [queue commandBuffer];
				id<MTLRenderCommandEncoder> e =
				    [commands renderCommandEncoderWithDescriptor:pass];
				[e setRenderPipelineState:state];
				[e setVertexBuffer:source offset:0 atIndex:0];
				if (patches) {
					[e setTessellationFactorBuffer:factors offset:0 instanceStride:0];
					[e drawPatches:3
					         patchStart:0
					         patchCount:1
					   patchIndexBuffer:nil
					    patchIndexBufferOffset:0
					          instanceCount:1
					           baseInstance:0];
				} else {
					[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
				}
				[e endEncoding];
				[commands commit];
				[commands waitUntilCompleted];
				float c[4];
				[target getBytes:c
				     bytesPerRow:16
				      fromRegion:MTLRegionMake2D(0, 0, 1, 1)
				     mipmapLevel:0];
				printf("%s %s: status %ld (%g, %g, %g, %g)\n", name.UTF8String, kFormats[k].name,
				       (long)commands.status, c[0], c[1], c[2], c[3]);
			}
		}
	}
	return 0;
}
