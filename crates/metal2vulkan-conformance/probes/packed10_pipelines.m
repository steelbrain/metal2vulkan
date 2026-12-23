// Which fragment outputs Metal takes for a render pipeline whose colour attachment 0 is
// `MTLPixelFormatR10Unorm_PACKED` or `MTLPixelFormatRG10Unorm_PACKED`, beside `R16Float` and
// `RG16Float` as controls: outputs of `float`, `float2`, `half4`, `float4` and `uint4`, and a
// fragment function with no colour output, each with blending off and on and with the write mask
// full and none.
//
// It makes pipeline states and nothing else: no texture, no encoder and no command buffer. A
// render pass into `R10Unorm_PACKED` over a buffer hangs the GPU (`metal::format::packed_codes`),
// so none may be added here.
//
// clang -fobjc-arc -framework Metal -framework Foundation -o packed10_pipelines packed10_pipelines.m
// for run in 1 2 3; do ./packed10_pipelines; done

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "vertex float4 corner(uint i [[vertex_id]]) {\n"
     "    return float4(float(i & 1) * 4 - 1, float(i & 2) * 2 - 1, 0, 1);\n"
     "}\n"
     "fragment float of_float() { return 0.5f; }\n"
     "fragment float2 of_float2() { return 0.5f; }\n"
     "fragment half4 of_half4() { return 0.5h; }\n"
     "fragment float4 of_float4() { return 0.5f; }\n"
     "fragment uint4 of_uint4() { return 1; }\n"
     "fragment void of_none() {}\n";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (library == nil) {
            fprintf(stderr, "packed10_pipelines: %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        printf("device=%s os=%s\n", device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        const struct {
            const char *name;
            NSUInteger value;
        } formats[] = {{"R10Unorm_PACKED", 588},
                       {"R16Float", MTLPixelFormatR16Float},
                       {"RG10Unorm_PACKED", 589},
                       {"RG16Float", MTLPixelFormatRG16Float}};
        for (size_t f = 0; f < sizeof formats / sizeof *formats; f++) {
            for (NSString *output in @[ @"float", @"float2", @"half4", @"float4", @"uint4", @"none" ]) {
                printf("%-16s output %-6s", formats[f].name, output.UTF8String);
                for (int mask = 1; mask >= 0; mask--) {
                    for (int blending = 0; blending < 2; blending++) {
                        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                        d.vertexFunction = [library newFunctionWithName:@"corner"];
                        d.fragmentFunction = [library
                            newFunctionWithName:[@"of_" stringByAppendingString:output]];
                        d.colorAttachments[0].pixelFormat = (MTLPixelFormat)formats[f].value;
                        d.colorAttachments[0].blendingEnabled = blending;
                        d.colorAttachments[0].writeMask =
                            mask ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
                        error = nil;
                        id<MTLRenderPipelineState> made =
                            [device newRenderPipelineStateWithDescriptor:d error:&error];
                        printf("  mask-%s/blend-%s=", mask ? "all" : "none", blending ? "on" : "off");
                        if (made != nil) {
                            printf("made");
                        } else {
                            printf("nil(%ld)", (long)error.code);
                        }
                    }
                }
                printf("\n");
            }
        }
    }
    return 0;
}
