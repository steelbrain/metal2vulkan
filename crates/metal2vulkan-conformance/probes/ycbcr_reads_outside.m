// What `read()` answers outside a texture whose texel Metal decodes from more than one stored
// texel: a 4:2:2 chroma-pair texture and a two-plane one.
//
// MSL gives an out-of-bounds read zero in each component the format has and the default (alpha 1)
// in each it has not. A device's own out-of-bounds fetch hands zeros to every stored texel a
// decode reads, which is not a zero texel once the decode has clamped a chroma column into the
// image or converted the codes, so this reads the answer itself: each format over an IOSurface of
// noise, 16 x 8 texels, one level, at coordinates just past each edge, far past both, at both
// parities, and inside at level 1. The texel (15, 7) at level 0 is the control: inside, not zero.
// Every read goes through a texture argument and through an argument buffer's texture.
//
// clang -fobjc-arc -framework Metal -framework Foundation -framework IOSurface \
//     -o ycbcr_reads_outside ycbcr_reads_outside.m

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

enum { W = 16, H = 8, ROW = 64, CHROMA = ROW * H, LENGTH = 2 * ROW * H };

struct Shape {
	const char *name;
	NSUInteger format;
	uint32_t fourcc;
	size_t unit;   // bytes a code (a pair element of a one-plane surface is two codes)
	size_t planes; // 1 or 2
	size_t cw, ch; // the chroma plane's extent
};

static const struct Shape kShapes[] = {
    {"GBGR422", 240, 'yuvs', 1, 1, 0, 0},
    {"BGRG422", 241, '2vuy', 1, 1, 0, 0},
    {"YCBCR8_420_2P video", 500, '420v', 1, 2, W / 2, H / 2},
    {"YCBCR8_420_2P full", 500, '420f', 1, 2, W / 2, H / 2},
    {"YCBCR8_422_2P", 502, '422v', 1, 2, W / 2, H},
    {"YCBCR8_444_2P", 503, '444v', 1, 2, W, H},
    {"YCBCR10_420_2P", 505, 'x420', 2, 2, W / 2, H / 2},
    {"RGB8_420_2P", 540, '420v', 1, 2, W / 2, H / 2},
    {"RGB10_420_2P", 543, 'x420', 2, 2, W / 2, H / 2},
};

static const uint32_t kAt[][3] = {
    {15, 7, 0},  {16, 0, 0},  {17, 0, 0}, {16, 7, 0},          {17, 7, 0},          {19, 3, 0},
    {0, 8, 0},   {1, 8, 0},   {1, 9, 0},  {15, 8, 0},          {80, 72, 0},         {81, 73, 0},
    {1000, 0, 0}, {65535, 65535, 0}, {0xffffffff, 0, 0}, {0, 0xffffffff, 0}, {0xffffffff, 0xffffffff, 0},
    {0, 0, 1},   {3, 3, 1},   {16, 0, 1},
};
enum { N = sizeof(kAt) / sizeof(kAt[0]) };

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Held { texture2d<float> t [[id(0)]]; };\n"
     "kernel void direct(texture2d<float> t [[texture(0)]], device const packed_uint3 *at [[buffer(0)]],\n"
     "                   device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
     "    out[i] = t.read(uint2(at[i][0], at[i][1]), at[i][2]);\n"
     "}\n"
     "kernel void held(constant Held &h [[buffer(2)]], device const packed_uint3 *at [[buffer(0)]],\n"
     "                 device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
     "    out[i] = h.t.read(uint2(at[i][0], at[i][1]), at[i][2]);\n"
     "}\n";

static NSDictionary *plane(size_t w, size_t h, size_t offset, size_t element) {
	return @{
		(__bridge NSString *)kIOSurfacePlaneWidth : @(w),
		(__bridge NSString *)kIOSurfacePlaneHeight : @(h),
		(__bridge NSString *)kIOSurfacePlaneBytesPerRow : @(ROW),
		(__bridge NSString *)kIOSurfacePlaneOffset : @(offset),
		(__bridge NSString *)kIOSurfacePlaneSize : @(ROW * h),
		(__bridge NSString *)kIOSurfacePlaneBytesPerElement : @(element),
	};
}

static IOSurfaceRef makeSurface(const struct Shape *s) {
	NSMutableDictionary *p = [@{
		(__bridge NSString *)kIOSurfaceWidth : @(W),
		(__bridge NSString *)kIOSurfaceHeight : @(H),
		(__bridge NSString *)kIOSurfacePixelFormat : @(s->fourcc),
		(__bridge NSString *)kIOSurfaceAllocSize : @(LENGTH),
	} mutableCopy];
	if (s->planes == 1) {
		p[(__bridge NSString *)kIOSurfaceBytesPerElement] = @2;
		p[(__bridge NSString *)kIOSurfaceBytesPerRow] = @(ROW);
	} else {
		p[(__bridge NSString *)kIOSurfacePlaneInfo] =
		    @[ plane(W, H, 0, s->unit), plane(s->cw, s->ch, CHROMA, 2 * s->unit) ];
	}
	IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)p);
	if (surface) {
		IOSurfaceLock(surface, 0, NULL);
		uint8_t *bytes = IOSurfaceGetBaseAddress(surface);
		uint64_t state = 7;
		for (size_t i = 0; i < IOSurfaceGetAllocSize(surface); i++) {
			state = state * 6364136223846793005ull + 1442695040888963407ull;
			bytes[i] = (uint8_t)(state >> 33) | 0x40;
		}
		IOSurfaceUnlock(surface, 0, NULL);
	}
	return surface;
}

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
		id<MTLBuffer> at = [device newBufferWithBytes:kAt
		                                       length:sizeof(kAt)
		                                      options:MTLResourceStorageModeShared];
		for (size_t k = 0; k < sizeof(kShapes) / sizeof(kShapes[0]); k++) {
			const struct Shape *s = &kShapes[k];
			IOSurfaceRef surface = makeSurface(s);
			if (!surface) {
				printf("%s: no surface\n", s->name);
				continue;
			}
			MTLTextureDescriptor *d = [MTLTextureDescriptor new];
			d.textureType = MTLTextureType2D;
			d.pixelFormat = (MTLPixelFormat)s->format;
			d.width = W;
			d.height = H;
			d.usage = MTLTextureUsageShaderRead;
			d.storageMode = MTLStorageModeShared;
			id<MTLTexture> t = [device newTextureWithDescriptor:d iosurface:surface plane:0];
			if (!t) {
				printf("%s: no texture\n", s->name);
				CFRelease(surface);
				continue;
			}
			for (NSString *name in @[ @"direct", @"held" ]) {
				id<MTLFunction> f = [library newFunctionWithName:name];
				id<MTLComputePipelineState> state =
				    [device newComputePipelineStateWithFunction:f error:&error];
				id<MTLBuffer> out = [device newBufferWithLength:16 * N
				                                        options:MTLResourceStorageModeShared];
				memset(out.contents, 0xee, 16 * N);
				id<MTLCommandBuffer> commands = [queue commandBuffer];
				id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
				[e setComputePipelineState:state];
				[e setBuffer:at offset:0 atIndex:0];
				[e setBuffer:out offset:0 atIndex:1];
				if ([name isEqualToString:@"direct"]) {
					[e setTexture:t atIndex:0];
				} else {
					id<MTLArgumentEncoder> a = [f newArgumentEncoderWithBufferIndex:2];
					id<MTLBuffer> args = [device newBufferWithLength:a.encodedLength
					                                         options:MTLResourceStorageModeShared];
					[a setArgumentBuffer:args offset:0];
					[a setTexture:t atIndex:0];
					[e setBuffer:args offset:0 atIndex:2];
					[e useResource:t usage:MTLResourceUsageRead];
				}
				[e dispatchThreads:MTLSizeMake(N, 1, 1)
				    threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
				[e endEncoding];
				[commands commit];
				[commands waitUntilCompleted];
				const float(*v)[4] = out.contents;
				size_t opaque = 0;
				for (size_t i = 0; i < N; i++) {
					BOOL black = v[i][0] == 0 && v[i][1] == 0 && v[i][2] == 0 && v[i][3] == 1;
					opaque += i > 0 && black;
					if (i == 0 || !black) {
						printf("  %s %s (%u, %u) level %u: (%g, %g, %g, %g)\n", s->name,
						       name.UTF8String, kAt[i][0], kAt[i][1], kAt[i][2], v[i][0], v[i][1],
						       v[i][2], v[i][3]);
					}
				}
				printf("%s %s: status %ld, %zu of %d reads outside are (0, 0, 0, 1)\n", s->name,
				       name.UTF8String, (long)commands.status, opaque, N - 1);
			}
			CFRelease(surface);
		}
	}
	return 0;
}
