// What `newFunctionWithDescriptor:error:` answers for a function that needs function constants where
// the descriptor's `constantValues` is nil, against an empty `MTLFunctionConstantValues`, the values
// themselves, and the calls that take no descriptor: a function or nil, the error's domain and code,
// and, where there is a function, what a compute pipeline of it answers. A function made by name of
// one that declares a constant is not made into a pipeline: Metal ends the process at that. No GPU
// work.
//   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation -o p nil_constants.m && ./p
//
// WHAT IT MEASURED: an Apple M3 Max, macOS 27.0.1 (26A434), 2026-12-23. A function that declares no
// constant, or asks `is_function_constant_defined` first, is made with nil values, with none set and
// with the constant set, under the validation layer too, and its pipeline is made. A function that
// reads its constant without asking is made without a value where the layer is off, and so is its
// pipeline; under the layer the call answers nil, `MTLLibraryErrorDomain` 3, "Constant needed (0)
// value is required by function needs". A specialized name changes none of it. The function made
// lists no constants; `newFunctionWithName:` lists the one declared.
#import <Metal/Metal.h>
#include <stdio.h>

static const char *SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant uint needed [[function_constant(0)]];\n"
    "constant uint maybe [[function_constant(1)]];\n"
    "constant uint chosen = is_function_constant_defined(maybe) ? maybe : 7;\n"
    "kernel void needs(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = needed; }\n"
    "kernel void may(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = chosen; }\n"
    "kernel void none(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }\n";

static void told(const char *what, NSError *error) {
    if (!error) { printf(" %s: no error", what); return; }
    NSString *text = [error.localizedDescription stringByReplacingOccurrencesOfString:@"\n" withString:@" / "];
    printf(" %s: %s %ld \"%s\"", what, error.domain.UTF8String, (long)error.code, text.UTF8String);
}

static void answer(id<MTLDevice> device, const char *name, const char *how, id<MTLFunction> f, NSError *error, BOOL make) {
    printf("%s, %s: %s;", name, how, f ? "a function" : "nil");
    told("its error", error);
    if (f) {
        printf("; it lists %lu constants;", (unsigned long)f.functionConstantsDictionary.count);
        fflush(stdout);
    }
    if (f && make) {
        NSError *made = nil;
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:f error:&made];
        printf(" pipeline %s;", state ? "made" : "nil");
        told("its error", made);
    }
    printf("\n");
    fflush(stdout);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(SOURCE) options:nil error:&error];
        if (!library) { told("library", error); printf("\n"); return 1; }
        for (NSString *name in @[ @"none", @"may", @"needs" ]) {
            const char *n = name.UTF8String;
            for (int how = 0; how < 4; how++) {
                MTLFunctionDescriptor *d = [MTLFunctionDescriptor functionDescriptor];
                d.name = name;
                const char *text = "descriptor, constantValues nil";
                if (how == 1) { d.constantValues = [MTLFunctionConstantValues new]; text = "descriptor, no value set"; }
                if (how == 2) {
                    uint32_t v = 3;
                    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
                    [values setConstantValue:&v type:MTLDataTypeUInt atIndex:0];
                    d.constantValues = values;
                    text = "descriptor, constant 0 set";
                }
                if (how == 3) { d.specializedName = @"renamed"; text = "descriptor, constantValues nil, a specialized name"; }
                NSError *e = nil;
                @try {
                    id<MTLFunction> f = [library newFunctionWithDescriptor:d error:&e];
                    answer(device, n, text, f, e, YES);
                } @catch (NSException *x) { printf("%s, %s: exception %s: %s\n", n, text, x.name.UTF8String, x.reason.UTF8String); }
            }
            @try {
                answer(device, n, "newFunctionWithName:", [library newFunctionWithName:name], nil, NO);
            } @catch (NSException *x) { printf("%s, newFunctionWithName:: exception %s: %s\n", n, x.name.UTF8String, x.reason.UTF8String); }
        }
    }
    return 0;
}
