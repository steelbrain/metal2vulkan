// How Metal's OpenCL mode binds a kernel of many arguments: which arguments keep a buffer index of
// their own and which it packs into one buffer. Our own OpenCL C kernels; run by
// opencl_arguments.sh, one process per kernel, which also disassembles the AIR.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -framework OpenCL \
//       -o opencl_arguments opencl_arguments.m
//   ./opencl_arguments KERNEL [api]
//
// KERNEL lists the arguments in order, each kind with how many of it follow (`G20I3F1`):
//   G  __global int *            C  __constant int *        U  __global int *, unused
//   I  int      F  float4        V  float3    D  long       H  char     W  short     B  short3
//   T  struct { char a; int b; } by value     Q  struct { char a; long b; float4 c; } by value
//   X  int, unused               M  image2d_t P  sampler_t  L  __local int *
// Argument 0 is `G` where the kernel is to be dispatched: it takes the sum of what the others hold,
// each times its argument number plus 1 (a `__global` one also gets `2 * word 0 + number` in its
// word 1).
//
// The kernel is made a Metal library of OpenCL C (`setSourceLanguage:` 1) and its entry a pipeline
// with `openCLModeEnabled`, whose reflection is printed. Then a dispatch: each argument bound at its
// own index where the reflection names it, and where the arguments are packed, a buffer that holds
// at each reflected member's offset the next pointer argument's address (`useResource:usage:` for
// each) or the next value. No dispatch where the members are not as many as the arguments, so no
// pointer the kernel reads is anything but a buffer's address. With `api`, OpenCL.framework builds
// and makes the kernel too, and the pipeline it makes is reflected.
//
// WHAT IT MEASURED (M3 Max, macOS 27.0.1, 26A434; 62 kernels, each dispatched one right, and no
// command buffer ended with an error; no other GPU family was asked):
//   The AIR gives every buffer-indexed argument (a `__global` or `__constant` pointer, or an
//   argument passed by value, an unused one included) its own index, 0 up. The pipeline packs them
//   by their count alone:
//   - 25 or fewer: each a plain buffer, 3 past its own index.
//   - 26 or more: every pointer in one buffer at index 3 and every value in one buffer at the next
//     index (4, or 3 where the kernel has no pointer).
//     Two or more pointers: an argument buffer, read-only, 8 bytes a pointer in argument order
//     (`argumentIndex` k at offset 8 k, alignment 8), each member a pointer with its own pointee
//     and access. Two or more values: a structure of them in order, each at its own type's
//     alignment (a `float3` is 16 bytes), its size rounded up to the largest alignment (27 chars:
//     27 bytes, the binding's alignment 4). A kind of one argument alone is not wrapped: a plain
//     buffer of its own type at its kind's index.
//   Images, samplers and `__local` arguments neither count nor move. In a packed pipeline an unmoved argument
//   reflects as `forwarded_<i>`, a packed buffer or a moved lone argument as `anonymous_<n>`, and members as
//   `anonymous_0` up. A kernel of 36 `__local` arguments makes no pipeline; one of 31 does.
//   OpenCL.framework's own pipeline reflected the same for the five kernels compared.
#define CL_SILENCE_DEPRECATION
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <OpenCL/opencl.h>
#include <objc/message.h>
#include <objc/runtime.h>

static const char *oneLine(NSError *e)
{
	if (e == nil)
		return "(none)";
	return [[e.description componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]
	           componentsJoinedByString:@" "]
	    .UTF8String;
}

enum { kMax = 600 };
static char gKinds[kMax];
static int gCount;

static bool pointer(char k) { return strchr("GCU", k) != NULL; }
static bool value(char k) { return strchr("IFVDHWBTQX", k) != NULL; }

// What argument k holds, small enough for a char.
static int given(int k) { return 1 + k % 100; }

static NSString *source(const char *spec)
{
	for (const char *s = spec; *s;) {
		char kind = *s++;
		int n = (int)strtol(s, (char **)&s, 10);
		while (n-- > 0 && gCount < kMax)
			gKinds[gCount++] = kind;
	}
	int image = -1;
	for (int k = 0; k < gCount && image < 0; k++)
		if (gKinds[k] == 'M')
			image = k;
	NSMutableString *args = [NSMutableString string], *body = [NSMutableString string];
	for (int k = 0; k < gCount; k++) {
		NSString *type = nil, *read = nil;
		switch (gKinds[k]) {
		case 'G': type = @"__global int *"; read = [NSString stringWithFormat:@"a%d[0]", k]; break;
		case 'C': type = @"__constant int *"; read = [NSString stringWithFormat:@"a%d[0]", k]; break;
		case 'U': type = @"__global int *"; break;
		case 'X': type = @"int "; break;
		case 'I': type = @"int "; read = [NSString stringWithFormat:@"a%d", k]; break;
		case 'F': type = @"float4 "; read = [NSString stringWithFormat:@"(int)a%d.w", k]; break;
		case 'V': type = @"float3 "; read = [NSString stringWithFormat:@"(int)a%d.z", k]; break;
		case 'D': type = @"long "; read = [NSString stringWithFormat:@"(int)(a%d >> 32)", k]; break;
		case 'H': type = @"char "; read = [NSString stringWithFormat:@"a%d", k]; break;
		case 'W': type = @"short "; read = [NSString stringWithFormat:@"a%d", k]; break;
		case 'B': type = @"short3 "; read = [NSString stringWithFormat:@"a%d.z", k]; break;
		case 'T': type = @"struct T "; read = [NSString stringWithFormat:@"a%d.b", k]; break;
		case 'Q': type = @"struct Q "; read = [NSString stringWithFormat:@"((int)(a%d.b >> 32) + (int)a%d.c.w)", k, k]; break;
		case 'M': type = @"__read_only image2d_t "; read = [NSString stringWithFormat:@"read_imagei(a%d, (int2)(0, 0)).x", k]; break;
		case 'P': type = @"sampler_t "; read = [NSString stringWithFormat:@"read_imagei(a%d, a%d, (int2)(0, 0)).x", image, k]; break;
		case 'L': type = @"__local int *"; [body appendFormat:@"  a%d[0] = %d;\n", k, given(k)]; read = [NSString stringWithFormat:@"a%d[0]", k]; break;
		default: fprintf(stderr, "no kind %c\n", gKinds[k]); exit(2);
		}
		[args appendFormat:@"%s%@a%d", k ? ", " : "", type, k];
		if (read)
			[body appendFormat:@"  s += %@ * %d;\n", read, k + 1];
		if (gKinds[k] == 'G')
			[body appendFormat:@"  a%d[1] = a%d[0] * 2 + %d;\n", k, k, k];
	}
	if (gKinds[0] == 'G')
		[body appendString:@"  a0[2] = s;\n"];
	return [NSString stringWithFormat:@"struct T { char a; int b; };\nstruct Q { char a; long b; float4 c; };\n"
	                                  @"__kernel void k(%@) {\n  int s = 0;\n%@}\n",
	                                  args, body];
}

static int expectedSum(void)
{
	int s = 0, image = 0;
	for (int k = 0; k < gCount; k++)
		if (gKinds[k] == 'M' && !image)
			image = given(k);
	for (int k = 0; k < gCount; k++) {
		int v = given(k);
		if (strchr("UX", gKinds[k]))
			v = 0;
		else if (gKinds[k] == 'P')
			v = image;
		else if (gKinds[k] == 'Q')
			v *= 2;
		s += v * (k + 1);
	}
	return s;
}

// Argument k's bytes, a value's or a buffer's first.
static NSData *bytesOf(int k)
{
	int v = given(k);
	union {
		int i[12];
		float f[12];
		long d[6];
		char c[48];
		short s[24];
	} u;
	memset(&u, 0xa5, sizeof u);
	size_t n = 16;
	switch (gKinds[k]) {
	case 'I': case 'X': u.i[0] = v; n = 4; break;
	case 'F': u.f[3] = v; break;
	case 'V': u.f[2] = v; break;
	case 'D': u.d[0] = (long)v << 32 | 0x5a5a5a5a; n = 8; break;
	case 'H': u.c[0] = v; n = 1; break;
	case 'W': u.s[0] = v; n = 2; break;
	case 'B': u.s[2] = v; n = 8; break;
	case 'T': u.i[1] = v; n = 8; break;
	case 'Q': u.d[1] = (long)v << 32 | 0x5a5a5a5a; u.f[7] = v; n = 32; break;
	default: u.i[0] = v; u.i[1] = u.i[2] = u.i[3] = -1; break;
	}
	return [NSData dataWithBytes:&u length:n];
}

static void structure(MTLStructType *t)
{
	printf(" [");
	for (MTLStructMember *m in t.members) {
		printf("%s%s@%lu:%lu#%lu", m == t.members.firstObject ? "" : " ", m.name.UTF8String, (unsigned long)m.offset,
		       (unsigned long)m.dataType, (unsigned long)m.argumentIndex);
		MTLPointerType *p = m.pointerType;
		if (p)
			printf("(element=%lu access=%lu align=%lu size=%lu argument_buffer=%d)", (unsigned long)p.elementType,
			       (unsigned long)p.access, (unsigned long)p.alignment, (unsigned long)p.dataSize, p.elementIsArgumentBuffer);
		if (m.structType)
			structure(m.structType);
	}
	printf("]");
}

static void reflection(const char *part, MTLComputePipelineReflection *r)
{
	for (id<MTLBinding> b in r.bindings) {
		printf("%s binding name=%s type=%ld index=%lu access=%lu used=%d argument=%d", part, b.name.UTF8String,
		       (long)b.type, (unsigned long)b.index, (unsigned long)b.access, b.used, b.argument);
		if ([(id)b conformsToProtocol:@protocol(MTLBufferBinding)]) {
			id<MTLBufferBinding> u = (id<MTLBufferBinding>)b;
			printf(" data_type=%lu data_size=%lu align=%lu members=%lu pointer=%s", (unsigned long)u.bufferDataType,
			       (unsigned long)u.bufferDataSize, (unsigned long)u.bufferAlignment,
			       (unsigned long)u.bufferStructType.members.count, u.bufferPointerType ? "yes" : "no");
			if (u.bufferPointerType)
				printf("(element=%lu access=%lu align=%lu size=%lu argument_buffer=%d)", (unsigned long)u.bufferPointerType.elementType,
				       (unsigned long)u.bufferPointerType.access, (unsigned long)u.bufferPointerType.alignment,
				       (unsigned long)u.bufferPointerType.dataSize, u.bufferPointerType.elementIsArgumentBuffer);
			if (u.bufferStructType)
				structure(u.bufferStructType);
		}
		printf("\n");
	}
}

static void writeBytes(const char *tag, const char *spec, const void *bytes, size_t n)
{
	NSString *path = [NSString stringWithFormat:@"%s-%s.bin", tag, spec];
	[[NSData dataWithBytes:bytes length:n] writeToFile:path atomically:NO];
	printf("wrote %s bytes=%zu\n", path.UTF8String, n);
}

// --- a pipeline of OpenCL mode ---------------------------------------------------------------------

static int metalPart(id<MTLDevice> d, const char *spec, NSString *text)
{
	NSError *error = nil;
	MTLCompileOptions *o = [MTLCompileOptions new];
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(o, sel_registerName("setLanguageVersion:"), 0x20002);
	((void (*)(id, SEL, NSInteger))objc_msgSend)(o, sel_registerName("setSourceLanguage:"), 1);
	((void (*)(id, SEL, id))objc_msgSend)(
	    o, sel_registerName("setAdditionalCompilerArguments:"),
	    @"-cl-single-precision-constant -fapplecl-lax-vector-conversions -fapplecl-functional-casts "
	    @"-fapplecl-inline-definitions -cl-std=CL1.2");
	id<MTLLibrary> lib = [d newLibraryWithSource:text options:o error:&error];
	printf("device=%s library=%s error=%s\n", d.name.UTF8String, lib ? "yes" : "no", oneLine(error));
	if (lib == nil)
		return 1;
	id<MTLFunction> fn = [lib newFunctionWithName:@"__entry_k"];
	SEL data = sel_registerName("bitcodeData");
	if ([fn respondsToSelector:data]) {
		NSData *bytes = ((id(*)(id, SEL))objc_msgSend)(fn, data);
		if ([bytes isKindOfClass:NSData.class] && bytes.length)
			writeBytes("mtl", spec, bytes.bytes, bytes.length);
	}
	uint8_t pd[32] = {2};
	SEL plugin = sel_registerName("newFunctionWithPluginData:bitcodeType:");
	id variant = fn ? ((id(*)(id, SEL, NSData *, NSUInteger))objc_msgSend)(fn, plugin, [NSData dataWithBytes:pd length:32], 2) : nil;
	if (variant == nil) {
		printf("variant=nil\n");
		return 1;
	}
	MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
	desc.computeFunction = variant;
	((void (*)(id, SEL, BOOL))objc_msgSend)(desc, sel_registerName("setOpenCLModeEnabled:"), YES);
	MTLComputePipelineReflection *r = nil;
	id<MTLComputePipelineState> p =
	    [d newComputePipelineStateWithDescriptor:desc
	                                     options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
	                                  reflection:&r
	                                       error:&error];
	printf("kernel=%s pipeline=%s error=%s\n", spec, p ? "yes" : "no", oneLine(p ? nil : error));
	if (p == nil)
		return 1;
	reflection("metal", r);
	if (gKinds[0] != 'G')
		return 0;

	// The arguments' objects, and which arguments no binding names.
	id<MTLBuffer> bufs[kMax] = {0};
	bool named[kMax] = {0};
	for (id<MTLBinding> b in r.bindings)
		if (b.name.length > 1 && [b.name characterAtIndex:0] == 'a' && isdigit([b.name characterAtIndex:1]))
			named[atoi(b.name.UTF8String + 1)] = true;
	bool packed = false;
	for (id<MTLBinding> b in r.bindings)
		packed |= [b.name hasPrefix:@"anonymous_"];
	id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:p];
	uint32_t zeros[256] = {0, 0, 0, 1};
	NSString *why = nil;
	// Of a packed kernel, the unpacked arguments in order by their binding type.
	int next[4] = {0};
	for (id<MTLBinding> b in r.bindings) {
		id<MTLBufferBinding> u = b.type == MTLBindingTypeBuffer ? (id<MTLBufferBinding>)b : nil;
		if (u && b.index < 3) {
			[e setBuffer:[d newBufferWithBytes:zeros length:sizeof zeros options:0] offset:0 atIndex:b.index];
			continue;
		}
		if (u && [b.name hasPrefix:@"anonymous_"]) {
			NSArray<MTLStructMember *> *members = u.bufferStructType.members;
			bool pointers = members.firstObject.dataType == MTLDataTypePointer;
			int want = 0, at = 0;
			for (int k = 0; k < gCount; k++)
				want += pointers ? pointer(gKinds[k]) : value(gKinds[k]);
			if (want != (int)members.count) {
				why = [NSString stringWithFormat:@"%d members of %d arguments", (int)members.count, want];
				break;
			}
			id<MTLBuffer> whole = [d newBufferWithLength:MAX(u.bufferDataSize, 16) options:0];
			for (MTLStructMember *m in members) {
				if ((m.dataType == MTLDataTypePointer) != pointers) {
					why = @"pointers and values in one buffer";
					break;
				}
				while (!(pointers ? pointer(gKinds[at]) : value(gKinds[at])))
					at++;
				NSData *bytes = bytesOf(at);
				if (pointers) {
					bufs[at] = [d newBufferWithBytes:bytes.bytes length:bytes.length options:0];
					uint64_t address = bufs[at].gpuAddress;
					memcpy((char *)whole.contents + m.offset, &address, 8);
					[e useResource:bufs[at] usage:MTLResourceUsageRead | MTLResourceUsageWrite];
				} else if (m.offset + bytes.length <= whole.length)
					memcpy((char *)whole.contents + m.offset, bytes.bytes, bytes.length);
				else
					why = @"a value past its buffer";
				at++;
			}
			[e setBuffer:whole offset:0 atIndex:b.index];
			continue;
		}
		// An argument at an index of its own: by name, or in a packed kernel the next of its kind.
		int k = -1;
		if (!packed)
			k = [b.name hasPrefix:@"a"] ? atoi(b.name.UTF8String + 1) : -1;
		else {
			int kind = (int)b.type;
			for (k = next[kind]; k < gCount; k++) {
				char c = gKinds[k];
				if (kind == MTLBindingTypeBuffer ? pointer(c) || value(c)
				    : kind == MTLBindingTypeTexture ? c == 'M'
				    : kind == MTLBindingTypeSampler ? c == 'P' : c == 'L')
					break;
			}
			next[kind] = k + 1;
		}
		if (k < 0 || k >= gCount) {
			why = [NSString stringWithFormat:@"binding %@ of no argument", b.name];
			break;
		}
		NSData *bytes = bytesOf(k);
		if (b.type == MTLBindingTypeThreadgroupMemory)
			[e setThreadgroupMemoryLength:16 atIndex:b.index];
		else if (b.type == MTLBindingTypeTexture) {
			MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Sint width:1 height:1 mipmapped:NO];
			t.storageMode = MTLStorageModeShared;
			id<MTLTexture> x = [d newTextureWithDescriptor:t];
			[x replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:bytes.bytes bytesPerRow:16];
			[e setTexture:x atIndex:b.index];
		} else if (b.type == MTLBindingTypeSampler) {
			MTLSamplerDescriptor *s = [MTLSamplerDescriptor new];
			s.normalizedCoordinates = NO;
			[e setSamplerState:[d newSamplerStateWithDescriptor:s] atIndex:b.index];
		} else if (b.index > 30) {
			why = @"an index past 30";
			break;
		} else {
			bufs[k] = [d newBufferWithBytes:bytes.bytes length:bytes.length options:0];
			[e setBuffer:bufs[k] offset:0 atIndex:b.index];
			if (packed)
				printf("unpacked argument=%d kind=%c index=%lu size=%lu\n", k, gKinds[k], (unsigned long)b.index,
				       (unsigned long)u.bufferDataSize);
		}
	}
	// A kernel of one class packed leaves the other's arguments at indices the loop above gave the
	// first arguments of any class; where both classes have one unpacked that mapping may be wrong.
	int plain = 0, classes = 0;
	if (packed) {
		for (id<MTLBinding> b in r.bindings)
			plain += b.type == MTLBindingTypeBuffer && b.index >= 3 && ![b.name hasPrefix:@"anonymous_"];
		for (int k = 0; k < gCount; k++)
			classes += !pointer(gKinds[k]) && !value(gKinds[k]) ? 0 : bufs[k] == nil && pointer(gKinds[k]);
	}
	if (packed && plain && classes)
		why = @"a pointer argument no binding took";
	if (why) {
		[e endEncoding];
		printf("kernel=%s dispatch=none (%s)\n", spec, why.UTF8String);
		return 0;
	}
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	int bad = cb.status != MTLCommandBufferStatusCompleted;
	for (int k = 0; k < gCount; k++) {
		if (gKinds[k] != 'G' || bufs[k] == nil)
			continue;
		const int *w = bufs[k].contents;
		if (w[1] != 2 * given(k) + k || (k == 0 && w[2] != expectedSum())) {
			printf("argument=%d words=%d,%d,%d WRONG (sum %d)\n", k, w[0], w[1], w[2], expectedSum());
			bad++;
		}
	}
	printf("kernel=%s status=%ld error=%s answers=%s\n", spec, (long)cb.status, oneLine(cb.error), bad ? "WRONG" : "right");
	return bad;
}

// --- OpenCL.framework's pipeline -------------------------------------------------------------------

static IMP oPipeline;

static id tPipeline(id self, SEL cmd, MTLComputePipelineDescriptor *d, NSUInteger options, void **refl, void **error)
{
	void *r = NULL;
	void *p = ((void *(*)(id, SEL, id, NSUInteger, void **, void **))oPipeline)(self, cmd, d, options | 3, &r, error);
	printf("api newComputePipelineState function=%s options=%lu made=%d\n", d.computeFunction.name.UTF8String,
	       (unsigned long)options, p != NULL);
	if (r)
		reflection("api", (__bridge MTLComputePipelineReflection *)r);
	if (refl)
		*refl = r;
	return (__bridge_transfer id)p;
}

static int apiPart(id<MTLDevice> d, const char *spec, NSString *text)
{
	SEL sel = @selector(newComputePipelineStateWithDescriptor:options:reflection:error:);
	Method method = class_getInstanceMethod(object_getClass(d), sel);
	oPipeline = method_setImplementation(method, (IMP)tPipeline);
	cl_platform_id platform;
	cl_device_id dev;
	cl_int err = clGetPlatformIDs(1, &platform, NULL);
	if (err == CL_SUCCESS)
		err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
	if (err != CL_SUCCESS)
		return 1;
	cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
	const char *s = text.UTF8String;
	cl_program prog = clCreateProgramWithSource(ctx, 1, &s, NULL, &err);
	err = clBuildProgram(prog, 1, &dev, "-cl-std=CL1.2", NULL, NULL);
	size_t size = 0;
	clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof size, &size, NULL);
	printf("api build=%d binary=%zu\n", err, size);
	if (err == CL_SUCCESS && size > 0) {
		unsigned char *binary = malloc(size), *binaries[1] = {binary};
		if (clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof binaries, binaries, NULL) == CL_SUCCESS)
			writeBytes("cl", spec, binary, size);
		free(binary);
	}
	cl_kernel k = clCreateKernel(prog, "k", &err);
	size_t group = 0;
	if (k)
		clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof group, &group, NULL);
	printf("api kernel=%d group=%zu\n", err, group);
	method_setImplementation(method, oPipeline);
	return err;
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		if (argc < 2) {
			fprintf(stderr, "usage: opencl_arguments KERNEL [api]\n");
			return 2;
		}
		NSString *text = source(argv[1]);
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		return argc > 2 ? apiPart(d, argv[1], text) : metalPart(d, argv[1], text);
	}
}
