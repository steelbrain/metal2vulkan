// Which pipeline states Metal does not make: for each descriptor below, whether the creation answers a
// state, nil with an error (its domain, code and first line), or ends the process.
//
// Each creation runs in a process of its own, whose abort is caught, so one that ends the process ends
// nothing else. Nothing is encoded and no GPU work is committed. Owned source.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o p pipeline_creations_that_answer_nil.m && ./p
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

static NSString *const text = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct V { float4 p [[position]]; float2 uv; };\n"
"struct P { float4 p [[position]]; float s [[point_size]]; float2 uv; };\n"
"struct L { float4 p [[position]]; uint layer [[render_target_array_index]]; };\n"
"struct A { float2 at [[attribute(0)]]; float2 uv [[attribute(1)]]; };\n"
"struct I { uint2 at [[attribute(0)]]; };\n"
"struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };\n"
"struct Dual { float4 a [[color(0), index(0)]]; float4 b [[color(0), index(1)]]; };\n"
"struct Far { float4 a [[color(0)]]; float4 b [[color(3)]]; };\n"
"struct D { float4 a [[color(0)]]; float d [[depth(any)]]; };\n"
"struct S { float4 a [[color(0)]]; uint s [[stencil]]; };\n"
"struct Mask { float4 a [[color(0)]]; uint m [[sample_mask]]; };\n"
"constant bool wanted [[function_constant(0)]];\n"
"vertex V v(uint i [[vertex_id]]) { return {float4(i & 1, i >> 1, 0, 1), float2(i & 1, i >> 1)}; }\n"
"vertex P vp(uint i [[vertex_id]]) { return {float4(i & 1, i >> 1, 0, 1), 1, float2(i & 1, i >> 1)}; }\n"
"vertex L vl(uint i [[vertex_id]]) { return {float4(i & 1, i >> 1, 0, 1), 0}; }\n"
"vertex V va(A a [[stage_in]]) { return {float4(a.at, 0, 1), a.uv}; }\n"
"vertex V vi(I a [[stage_in]]) { return {float4(float2(a.at), 0, 1), float2(0)}; }\n"
"vertex void vv(uint i [[vertex_id]], device uint *o [[buffer(0)]]) { o[i & 3] = i; }\n"
"fragment float4 f() { return 1; }\n"
"fragment uint4 fu() { return 1; }\n"
"fragment int4 fi() { return 1; }\n"
"fragment float f1() { return 1; }\n"
"fragment float2 f2() { return 1; }\n"
"fragment Two ftwo() { return {1, 1}; }\n"
"fragment Dual fdual() { return {1, 1}; }\n"
"fragment Far ffar() { return {1, 1}; }\n"
"fragment D fd() { return {1, 0.5f}; }\n"
"fragment S fs() { return {1, 1}; }\n"
"fragment Mask fm() { return {1, 1}; }\n"
"fragment void fv() {}\n"
"fragment float4 fread(float4 c [[color(0)]]) { return c; }\n"
"fragment uint4 freadu(uint4 c [[color(0)]]) { return c; }\n"
"fragment float4 fuv(V v [[stage_in]]) { return v.uv.xyxy; }\n"
"kernel void k(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }\n"
"kernel void ka(A a [[stage_in]], device float2 *o [[buffer(30)]], uint i [[thread_position_in_grid]]) { o[i] = a.at + a.uv; }\n"
"kernel void kt(threadgroup uint *t [[threadgroup(0)]], device uint *o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) { t[i] = i; o[i] = t[i]; }\n"
"kernel void kbig(device uint *o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) { threadgroup uint t[12000]; t[i] = i; threadgroup_barrier(mem_flags::mem_threadgroup); o[i] = t[(i * 7) % 12000]; }\n"
"[[max_total_threads_per_threadgroup(2048)]] kernel void kmany(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }\n"
"kernel void kc(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = wanted ? i : 0; }\n";

typedef MTLRenderPipelineDescriptor *R;
typedef void (^Change)(R d, id<MTLLibrary> l);
typedef struct { const char *name, *vertex, *fragment; MTLPixelFormat color; Change change; } Row;

static MTLVertexDescriptor *attributes(MTLVertexFormat a, NSUInteger second, NSUInteger stride) {
    MTLVertexDescriptor *d = [MTLVertexDescriptor vertexDescriptor];
    d.attributes[0].format = a;
    if (second != NSNotFound) { d.attributes[1].format = MTLVertexFormatFloat2; d.attributes[1].offset = second; }
    d.layouts[0].stride = stride;
    return d;
}

static void answer(id state, NSError *e) {
    if (state) printf("a state%s\n", e ? " and an error" : "");
    else printf("nil, %s %ld: %s\n", e.domain.UTF8String ?: "no error", (long)e.code,
                [[e.localizedDescription componentsSeparatedByString:@"\n"][0] UTF8String] ?: "");
}

static void ended(int s) { printf("ends the process\n"); fflush(stdout); _exit(0); }

int main(int argc, char **argv) { @autoreleasepool {
    const MTLPixelFormat rgba = MTLPixelFormatRGBA8Unorm;
    const Row rows[] = {
        {"plain", "v", "f", rgba, nil},
        {"no-vertex-function", NULL, "f", rgba, nil},
        {"fragment-as-vertex", "f", "f", rgba, nil},
        {"kernel-as-vertex", "k", "f", rgba, nil},
        {"vertex-as-fragment", "v", "v", rgba, nil},
        {"float-output-into-uint", "v", "f", MTLPixelFormatRGBA8Uint, nil},
        {"uint-output-into-unorm", "v", "fu", rgba, nil},
        {"uint-output-into-sint", "v", "fu", MTLPixelFormatRGBA8Sint, nil},
        {"int-output-into-uint", "v", "fi", MTLPixelFormatRGBA8Uint, nil},
        {"one-channel-into-four", "v", "f1", rgba, nil},
        {"two-channels-into-four", "v", "f2", rgba, nil},
        {"four-channels-into-one", "v", "f", MTLPixelFormatR8Unorm, nil},
        {"output-with-no-attachment", "v", "ftwo", rgba, nil},
        {"output-past-the-attachments", "v", "ffar", rgba, nil},
        {"attachment-with-no-output", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.colorAttachments[1].pixelFormat = rgba; }},
        {"void-fragment", "v", "fv", rgba, nil},
        {"no-attachment-at-all", "v", "f", MTLPixelFormatInvalid, nil},
        {"no-fragment-no-attachment", "v", NULL, MTLPixelFormatInvalid, nil},
        {"no-fragment-with-a-color", "v", NULL, rgba, nil},
        {"void-vertex", "vv", "f", rgba, nil},
        {"void-vertex-unrasterized", "vv", NULL, MTLPixelFormatInvalid, ^(R d, id<MTLLibrary> l) { d.rasterizationEnabled = NO; }},
        {"void-vertex-no-fragment", "vv", NULL, MTLPixelFormatInvalid, nil},
        {"unrasterized-with-a-fragment", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.rasterizationEnabled = NO; }},
        {"depth-output-no-depth-format", "v", "fd", rgba, nil},
        {"stencil-output-no-stencil-format", "v", "fs", rgba, nil},
        {"sample-mask-one-sample", "v", "fm", rgba, nil},
        {"color-format-as-depth", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.depthAttachmentPixelFormat = rgba; }},
        {"depth-format-as-color", "v", "f", MTLPixelFormatDepth32Float, nil},
        {"depth-format-as-stencil", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float; }},
        {"stencil-format-as-depth", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.depthAttachmentPixelFormat = MTLPixelFormatStencil8; }},
        {"combined-depth-alone", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8; }},
        {"combined-with-another-stencil", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float; d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8; }},
        {"compressed-as-color", "v", "f", MTLPixelFormatBC1_RGBA, nil},
        {"shared-exponent-as-color", "v", "f", MTLPixelFormatRGB9E5Float, nil},
        {"422-as-color", "v", "f", MTLPixelFormatGBGR422, nil},
        {"blended-uint", "v", "fu", MTLPixelFormatRGBA8Uint, ^(R d, id<MTLLibrary> l) { d.colorAttachments[0].blendingEnabled = YES; d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne; }},
        {"alpha-to-coverage-uint", "v", "fu", MTLPixelFormatRGBA8Uint, ^(R d, id<MTLLibrary> l) { d.alphaToCoverageEnabled = YES; }},
        {"alpha-to-coverage-one-sample", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.alphaToCoverageEnabled = YES; }},
        {"three-samples", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.rasterSampleCount = 3; }},
        {"no-samples", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.rasterSampleCount = 0; }},
        {"sixteen-samples", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.rasterSampleCount = 16; }},
        {"second-source-with-no-second-output", "v", "f", rgba, ^(R d, id<MTLLibrary> l) { d.colorAttachments[0].blendingEnabled = YES; d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorSource1Color; }},
        {"second-output-unused", "v", "fdual", rgba, nil},
        {"second-source-and-two-attachments", "v", "fdual", rgba, ^(R d, id<MTLLibrary> l) { d.colorAttachments[0].blendingEnabled = YES; d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorSource1Color; d.colorAttachments[1].pixelFormat = rgba; }},
        {"fetch-with-no-attachment", "v", "fread", MTLPixelFormatInvalid, ^(R d, id<MTLLibrary> l) { d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float; }},
        {"fetch-uint-of-unorm", "v", "freadu", rgba, nil},
        {"stage-in-with-no-descriptor", "va", "fuv", rgba, nil},
        {"stage-in-with-an-attribute-missing", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat2, NSNotFound, 16); }},
        {"attribute-uint-read-as-float", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatUInt2, 8, 16); }},
        {"attribute-float-read-as-uint", "vi", "f", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat2, NSNotFound, 16); }},
        {"attribute-one-channel-read-as-two", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat, 8, 16); }},
        {"attribute-past-its-stride", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat2, 12, 16); }},
        {"attribute-stride-zero", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat2, 8, 0); }},
        {"attribute-stride-off-four", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat2, 8, 18); }},
        {"attribute-offset-off-four", "va", "fuv", rgba, ^(R d, id<MTLLibrary> l) { d.vertexDescriptor = attributes(MTLVertexFormatFloat2, 9, 20); }},
        {"layered-with-no-topology", "vl", "f", rgba, nil},
        {"point-size-of-triangles", "vp", "f", rgba, ^(R d, id<MTLLibrary> l) { d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle; }},
        {"eight-wide-attachments", "v", "f", MTLPixelFormatRGBA32Float, ^(R d, id<MTLLibrary> l) { for (int i = 1; i < 8; i++) d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA32Float; }},
        {"eight-wide-attachments-eight-samples", "v", "f", MTLPixelFormatRGBA32Float, ^(R d, id<MTLLibrary> l) { d.rasterSampleCount = 8; for (int i = 1; i < 8; i++) d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA32Float; }},
    };
    const int renders = sizeof rows / sizeof *rows;
    static const char *const kernels[] = {"kernel", "kernel-of-a-vertex-function", "kernel-of-no-function", "kernel-stage-in-with-no-descriptor",
        "kernel-35-kib-of-threadgroup-memory", "kernel-2048-threads-in-its-text", "kernel-2048-threads-in-its-descriptor", "kernel-of-an-unset-constant",
        "kernel-width-not-a-multiple-of-its-simd-groups", "kernel-stage-in-with-an-attribute-missing"};
    const int count = renders + 10;
    if (argc < 2) {
        char path[4096]; uint32_t size = sizeof path; _NSGetExecutablePath(path, &size);
        printf("%s, %s\n", MTLCreateSystemDefaultDevice().name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        for (int i = 0; i < count; i++) {
            printf("%s: ", i < renders ? rows[i].name : kernels[i - renders]); fflush(stdout);
            char at[16]; snprintf(at, sizeof at, "%d", i);
            char *arguments[] = {path, at, NULL}; extern char **environ; pid_t child; int status = 0;
            posix_spawn(&child, path, NULL, NULL, arguments, environ); waitpid(child, &status, 0);
            if (status) printf("status %d\n", status);
        }
        return 0;
    }
    int at = atoi(argv[1]); freopen("/dev/null", "w", stderr); signal(SIGABRT, ended); signal(SIGSEGV, ended); signal(SIGTRAP, ended); signal(SIGILL, ended);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice(); NSError *e = nil;
    MTLCompileOptions *options = [MTLCompileOptions new]; options.languageVersion = MTLLanguageVersion3_2;
    id<MTLLibrary> library = [device newLibraryWithSource:text options:options error:&e];
    if (!library) { printf("no library: %s\n", e.localizedDescription.UTF8String); return 1; }
    e = nil;
    if (at < renders) {
        Row row = rows[at]; R d = [MTLRenderPipelineDescriptor new];
        if (row.vertex) d.vertexFunction = [library newFunctionWithName:@(row.vertex)];
        if (row.fragment) d.fragmentFunction = [library newFunctionWithName:@(row.fragment)];
        d.colorAttachments[0].pixelFormat = row.color;
        if (row.change) row.change(d, library);
        id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&e];
        answer(state, e); return 0;
    }
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    NSString *const names[] = {@"k", @"v", nil, @"ka", @"kbig", @"kmany", @"k", @"kc", @"kt", @"ka"}; int k = at - renders;
    if (names[k]) d.computeFunction = [library newFunctionWithName:names[k]];
    if (k == 6) d.maxTotalThreadsPerThreadgroup = 2048;
    if (k == 8) { d.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES; d.maxTotalThreadsPerThreadgroup = 7; }
    if (k == 9) { MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor]; in.attributes[0].format = MTLAttributeFormatFloat2; in.layouts[0].stride = 16; in.layouts[0].stepFunction = MTLStepFunctionThreadPositionInGridX; d.stageInputDescriptor = in; }
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    answer(state, e);
    return 0;
} }
