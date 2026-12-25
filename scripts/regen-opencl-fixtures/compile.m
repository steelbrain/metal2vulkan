// Compiles the OpenCL C files named on the command line as Metal does for Apple's OpenCL
// (`newLibraryWithSource:options:error:` with the compile options' `sourceLanguage` 1), and writes
// the bitcode Metal answers of each file's kernel, `__entry_<name>`, to `<out>/<name>.bc`. It makes
// no pipeline and runs nothing on the GPU.
//
//   compile OUT FILE.cl...
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/message.h>

static id send(id to, const char *selector)
{
	SEL named = sel_registerName(selector);
	return [to respondsToSelector:named] ? ((id (*)(id, SEL))objc_msgSend)(to, named) : nil;
}

// The options of `crates/metal2vulkan-conformance/src/metal_side/open_cl.rs`, which compiles the
// same files for a case.
static MTLCompileOptions *options(void)
{
	MTLCompileOptions *made = [MTLCompileOptions new];
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(made, sel_registerName("setLanguageVersion:"), 0x20002);
	((void (*)(id, SEL, NSInteger))objc_msgSend)(made, sel_registerName("setSourceLanguage:"), 1);
	((void (*)(id, SEL, id))objc_msgSend)(
	    made, sel_registerName("setAdditionalCompilerArguments:"),
	    @"-cl-single-precision-constant -fapplecl-lax-vector-conversions -fapplecl-functional-casts "
	    @"-fapplecl-inline-definitions -cl-std=CL1.2");
	return made;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		if (argc < 3) {
			fprintf(stderr, "usage: compile OUT FILE.cl...\n");
			return 2;
		}
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (device == nil) {
			fprintf(stderr, "no Metal device\n");
			return 1;
		}
		for (int k = 2; k < argc; k++) {
			NSString *path = @(argv[k]);
			NSString *name = path.lastPathComponent.stringByDeletingPathExtension;
			NSError *error = nil;
			NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
			id<MTLLibrary> library =
			    source == nil ? nil : [device newLibraryWithSource:source options:options() error:&error];
			id<MTLFunction> kernel = [library newFunctionWithName:[@"__entry_" stringByAppendingString:name]];
			id bitcode = send(kernel, "bitcodeData");
			NSString *to = [[@(argv[1]) stringByAppendingPathComponent:name] stringByAppendingPathExtension:@"bc"];
			if (![bitcode isKindOfClass:[NSData class]] || ![(NSData *)bitcode writeToFile:to atomically:YES]) {
				fprintf(stderr, "%s: %s\n", name.UTF8String,
				        error != nil ? error.description.UTF8String : "no kernel or no bitcode");
				return 1;
			}
			printf("%s: %s, %lu bytes\n", name.UTF8String,
			       [library.functionNames componentsJoinedByString:@" "].UTF8String,
			       (unsigned long)((NSData *)bitcode).length);
		}
	}
	return 0;
}
