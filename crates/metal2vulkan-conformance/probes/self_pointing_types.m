// What Metal answers for structs that point to their own type: which pointers of a function's
// reflection say `elementIsArgumentBuffer`, seven levels down, where one struct is reached along
// several paths; and what the argument encoder of such a struct is: its length, its alignment, and
// whether `newArgumentEncoderForBufferAtIndex:` answers an encoder for the member that points back.
// Our own shader source; every walk is bounded.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource = @
"#include <metal_stdlib>\nusing namespace metal;\n"
"struct Link { const device Link *next; uint value; };\n"
"struct Odd; struct Even { const device Odd *odd; uint value; };\n"
"struct Odd { const device Even *even; uint value; };\n"
"struct Web { const device Even *even; const device Odd *odd; const device Web *web; uint value; };\n"
"struct Late { const device Odd *odd; const device Even *even; uint value; };\n"
"struct Resource { texture2d<uint> texel; const device Resource *next; const device Link *link; };\n"
"struct Plain { uint a; uint b; };\n"
"struct Beside { const device Beside *next; const device Plain *plain; const device Link *link; device uint *words; };\n"
// A kernel over `In` itself is left out: Metal's reflection of it ends the process (an M3 Max).
"struct Out; struct In { const device In *same; const device Out *back; uint value; };\n"
"struct Out { In held; uint value; };\n"
"kernel void outer(device uint *out [[buffer(0)]], const device Out &o [[buffer(1)]]) { out[0] = o.value; }\n"
"kernel void web(device uint *out [[buffer(0)]], const device Web &w [[buffer(1)]]) { out[0] = w.value; }\n"
"kernel void late(device uint *out [[buffer(0)]], const device Late &w [[buffer(1)]]) { out[0] = w.value; }\n"
"kernel void both(device uint *out [[buffer(0)]], const device Even &e [[buffer(1)]], const device Odd &o [[buffer(2)]]) { out[0] = e.value + o.value; }\n"
"kernel void resource(device uint *out [[buffer(0)]], const device Resource &r [[buffer(1)]]) { out[0] = r.texel.read(uint2(0)).x; }\n"
"kernel void beside(device uint *out [[buffer(0)]], const device Beside &b [[buffer(1)]]) { out[0] = b.plain->a; }\n"
"kernel void link(device uint *out [[buffer(0)]], const device Link &l [[buffer(1)]]) { out[0] = l.value; }\n";

static void walk(MTLStructType *type, NSString *path, int depth) {
    for (MTLStructMember *member in type.members) {
        NSString *at = [NSString stringWithFormat:@"%@.%@", path, member.name];
        if (member.structType && depth > 0) walk(member.structType, at, depth - 1);
        MTLPointerType *pointer = member.pointerType;
        if (!pointer) continue;
        printf("%s argument-buffer=%d struct=%d\n", at.UTF8String, pointer.elementIsArgumentBuffer,
               pointer.elementStructType != nil);
        if (depth > 0 && pointer.elementStructType) walk(pointer.elementStructType, at, depth - 1);
    }
}

static void nested(id<MTLArgumentEncoder> encoder, NSString *path, int depth) {
    printf("%s length=%lu alignment=%lu\n", path.UTF8String, (unsigned long)encoder.encodedLength,
           (unsigned long)encoder.alignment);
    if (depth == 0) return;
    for (NSUInteger index = 0; index < 4; index++) {
        id<MTLArgumentEncoder> inner = [encoder newArgumentEncoderForBufferAtIndex:index];
        NSString *at = [NSString stringWithFormat:@"%@[%lu]", path, (unsigned long)index];
        if (inner) nested(inner, at, depth - 1);
        else printf("%s nil\n", at.UTF8String);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) { printf("no library: %s\n", error.localizedDescription.UTF8String); return 1; }
        for (NSString *name in @[ @"web", @"late", @"both", @"resource", @"beside", @"link", @"outer" ]) {
            printf("%s\n", name.UTF8String);
            id<MTLFunction> function = [library newFunctionWithName:name];
            MTLComputePipelineReflection *reflection = nil;
            id<MTLComputePipelineState> state = [device
                newComputePipelineStateWithFunction:function
                                            options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                         reflection:&reflection
                                              error:&error];
            if (!state) { printf("%s: no pipeline\n", name.UTF8String); continue; }
            for (id<MTLBinding> binding in reflection.bindings) {
                MTLStructType *type = ((id<MTLBufferBinding>)binding).bufferStructType;
                if (type) walk(type, [NSString stringWithFormat:@"%@/%@", name, binding.name], 4);
            }
            for (NSUInteger index = 1; index < ([name isEqual:@"both"] ? 3 : 2); index++) {
                id<MTLArgumentEncoder> encoder = [function newArgumentEncoderWithBufferIndex:index];
                NSString *at = [NSString stringWithFormat:@"%@ encoder %lu", name, (unsigned long)index];
                if (encoder) nested(encoder, at, 3);
                else printf("%s nil\n", at.UTF8String);
            }
        }
    }
    return 0;
}
