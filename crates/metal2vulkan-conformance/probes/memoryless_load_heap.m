// What plain Metal does with a memoryless attachment's `Load` across render encoders, and with a
// memoryless texture made in a heap.
//
// The runtime makes a memoryless texture as a Private one and stores it at every end of a
// rendering, so a later encoder's `Load` reads what the texture last held. `MTLResource.h` says
// of memoryless storage that "The contents of the on-chip storage is undefined and does not
// persist"; this probe reads what an Apple GPU answers instead, and grades each command buffer.
// `MTLHeap.h` lets a heap make a texture of `MTLStorageModeMemoryless` whatever the heap's own
// mode; the heap cases read what such a texture is and what it takes of its heap.
//
// Measured on an Apple M3 Max under macOS 27.0.1 (26A434), `MTL_DEBUG_LAYER` out of the
// environment, one case a process (job m3-max-88417); every command buffer Completed with no
// error, and every canary ran:
//  - load-across and load-first copy 00000000 over the whole target; load-across-private and
//    load-within copy ff0000ff (red).
//  - heap-auto and heap-auto-shared make the memoryless texture: storage 3, heapOffset 0,
//    aliasable 0, allocatedSize 0, the heap's used size 0 after it; the twin of the heap's mode
//    takes 16512 bytes of it.
//  - heap-place: size-and-align 16384/128 memoryless, 16512/128 Private; the memoryless texture is
//    made at 0 and at the heap's size (heapOffset 0, aliasable 1, allocatedSize 0), and the
//    Private one at the heap's size is nil.
//
// Build (no cargo target needed):
//   clang -fobjc-arc -O1 -fmodules -o memoryless_load_heap \
//     memoryless_load_heap.m -framework Foundation -framework Metal
//
// Run each case in its own process, `MTL_DEBUG_LAYER` out of the environment.
//
// Cases:
//  load-across          encoder 1 clears a memoryless colour attachment to red and stores
//                       DontCare; encoder 2 loads it (`Load`) and a draw copies it, through the
//                       fragment's `[[color(0)]]`, into a Shared attachment read back after.
//  load-across-private  the same with a Private attachment stored by encoder 1 (control: red).
//  load-within          one encoder clears the memoryless attachment and the draw copies it
//                       (control: red).
//  load-first           the memoryless attachment's first encoder loads it (`Load`, never
//                       written).
//  heap-auto            an automatic Private heap of 1 MiB makes a memoryless 64 x 64 RGBA8Unorm
//                       render target: the texture, its storage mode, heap offset, aliasable
//                       answer and allocated size, and the heap's used and current sizes before
//                       and after.
//  heap-auto-shared     the same in an automatic Shared heap.
//  heap-place           a placement Private heap of 1 MiB makes it at offset 0 and at the heap's
//                       size (past its end), and a Private twin at the heap's size; the
//                       size-and-align answers of both modes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>
static void P(const char *fmt, ...) { va_list ap; va_start(ap,fmt);
  fputs("RESULT ",stdout); vfprintf(stdout,fmt,ap); fputc('\n',stdout); fflush(stdout); va_end(ap); }
static id<MTLDevice> D; static id<MTLCommandQueue> Q; static id<MTLLibrary> L;
static const char *SRC =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct VOut { float4 pos [[position]]; };\n"
"struct FOut { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };\n"
"vertex VOut vfull(uint vid [[vertex_id]]){\n"
"  float2 p[3]={float2(-1.0,-1.0),float2(3.0,-1.0),float2(-1.0,3.0)};\n"
"  VOut o; o.pos=float4(p[vid],0.5,1.0); return o; }\n"
"fragment FOut fcopy(VOut in [[stage_in]], float4 c0 [[color(0)]]){\n"
"  FOut o; o.c0=c0; o.c1=c0; return o; }\n";
static const char *STATUS[]={"NotEnqueued","Enqueued","Committed","Scheduled","Completed","Error"};
static void finish(id<MTLCommandBuffer> cb, const char *tag){
  dispatch_semaphore_t s=dispatch_semaphore_create(0);
  [cb addCompletedHandler:^(id<MTLCommandBuffer> c){ (void)c; dispatch_semaphore_signal(s); }];
  [cb commit];
  long r=dispatch_semaphore_wait(s,dispatch_time(DISPATCH_TIME_NOW,(int64_t)(10*NSEC_PER_SEC)));
  if(r!=0){ P("%s: TIMEOUT status=%s",tag,((unsigned)cb.status<6)?STATUS[cb.status]:"?"); return; }
  NSError *err=cb.error;
  P("%s: status=%s error=%s",tag,((unsigned)cb.status<6)?STATUS[cb.status]:"?",
    err?[[NSString stringWithFormat:@"code=%ld desc=%@",(long)err.code,err.localizedDescription] UTF8String]:"none"); }
static id<MTLTexture> tex(MTLStorageMode mode, NSUInteger side){
  MTLTextureDescriptor *x=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:side height:side mipmapped:NO];
  x.storageMode=mode; x.usage=MTLTextureUsageRenderTarget; return [D newTextureWithDescriptor:x]; }
static MTLTextureDescriptor *desc(MTLStorageMode mode){
  MTLTextureDescriptor *x=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
  x.storageMode=mode; x.usage=MTLTextureUsageRenderTarget; return x; }
static void about(const char *tag, id<MTLTexture> t){
  if(!t){ P("%s: nil",tag); return; }
  P("%s: made storage=%lu heapOffset=%lu aliasable=%d allocatedSize=%lu",tag,(unsigned long)t.storageMode,
    (unsigned long)t.heapOffset,[t isAliasable]?1:0,(unsigned long)t.allocatedSize); }
int main(int argc,char**argv){ if(argc<2){fprintf(stderr,"usage: probe <case>\n");return 2;}
 const char *c=argv[1];
 @autoreleasepool {
 #define IS(s) (strcmp(c,s)==0)
 P("case=%s MTL_DEBUG_LAYER=%s",c,getenv("MTL_DEBUG_LAYER")?:"unset");
 D=MTLCreateSystemDefaultDevice(); Q=[D newCommandQueue];
 P("device=%s",[[D name] UTF8String]);
 if(strncmp(c,"load-",5)==0){
   NSError *e=nil; L=[D newLibraryWithSource:[NSString stringWithUTF8String:SRC] options:nil error:&e];
   if(!L){P("fatal=library %s",[[e description] UTF8String]);return 3;}
   MTLRenderPipelineDescriptor *pd=[[MTLRenderPipelineDescriptor alloc] init];
   pd.vertexFunction=[L newFunctionWithName:@"vfull"]; pd.fragmentFunction=[L newFunctionWithName:@"fcopy"];
   pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm; pd.colorAttachments[1].pixelFormat=MTLPixelFormatRGBA8Unorm;
   id<MTLRenderPipelineState> ps=[D newRenderPipelineStateWithDescriptor:pd error:&e];
   if(!ps){P("fatal=pipeline %s",[[e description] UTF8String]);return 3;}
   id<MTLTexture> m=tex(IS("load-across-private")?MTLStorageModePrivate:MTLStorageModeMemoryless,16);
   id<MTLTexture> s=tex(MTLStorageModeShared,16);
   P("attachment: made=%d storage=%lu",m?1:0,(unsigned long)m.storageMode);
   id<MTLCommandBuffer> cb=[Q commandBuffer];
   MTLClearColor red=MTLClearColorMake(1.0,0.0,0.0,1.0), grey=MTLClearColorMake(0.5,0.5,0.5,1.0);
   if(IS("load-across")||IS("load-across-private")){
     MTLRenderPassDescriptor *r1=[MTLRenderPassDescriptor renderPassDescriptor];
     r1.colorAttachments[0].texture=m; r1.colorAttachments[0].loadAction=MTLLoadActionClear; r1.colorAttachments[0].clearColor=red;
     r1.colorAttachments[0].storeAction=IS("load-across-private")?MTLStoreActionStore:MTLStoreActionDontCare;
     id<MTLRenderCommandEncoder> e1=[cb renderCommandEncoderWithDescriptor:r1]; [e1 endEncoding]; P("encoder 1 ended");
   }
   MTLRenderPassDescriptor *r2=[MTLRenderPassDescriptor renderPassDescriptor];
   r2.colorAttachments[0].texture=m; r2.colorAttachments[0].storeAction=MTLStoreActionDontCare;
   if(IS("load-within")){ r2.colorAttachments[0].loadAction=MTLLoadActionClear; r2.colorAttachments[0].clearColor=red; }
   else r2.colorAttachments[0].loadAction=MTLLoadActionLoad;
   r2.colorAttachments[1].texture=s; r2.colorAttachments[1].loadAction=MTLLoadActionClear; r2.colorAttachments[1].clearColor=grey;
   r2.colorAttachments[1].storeAction=MTLStoreActionStore;
   id<MTLRenderCommandEncoder> e2=[cb renderCommandEncoderWithDescriptor:r2];
   [e2 setRenderPipelineState:ps]; [e2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [e2 endEncoding];
   P("encoder 2 ended");
   finish(cb,"passes");
   unsigned char px[16*16*4]; [s getBytes:px bytesPerRow:64 fromRegion:MTLRegionMake2D(0,0,16,16) mipmapLevel:0];
   int same=1; for(int i=4;i<16*16*4;i++) if(px[i]!=px[i%4]) same=0;
   P("copy: texel0=%02x%02x%02x%02x texel(8,8)=%02x%02x%02x%02x uniform=%d",px[0],px[1],px[2],px[3],
     px[(8*16+8)*4],px[(8*16+8)*4+1],px[(8*16+8)*4+2],px[(8*16+8)*4+3],same);
 } else if(IS("heap-auto")||IS("heap-auto-shared")){
   MTLHeapDescriptor *hd=[[MTLHeapDescriptor alloc] init]; hd.size=1<<20;
   hd.storageMode=IS("heap-auto")?MTLStorageModePrivate:MTLStorageModeShared; hd.type=MTLHeapTypeAutomatic;
   id<MTLHeap> h=[D newHeapWithDescriptor:hd];
   P("heap: made=%d size=%lu used=%lu current=%lu",h?1:0,(unsigned long)h.size,(unsigned long)h.usedSize,(unsigned long)h.currentAllocatedSize);
   if(!h) return 4;
   id<MTLTexture> t=[h newTextureWithDescriptor:desc(MTLStorageModeMemoryless)];
   about("memoryless",t);
   P("heap after: used=%lu current=%lu maxAvailable=%lu",(unsigned long)h.usedSize,(unsigned long)h.currentAllocatedSize,
     (unsigned long)[h maxAvailableSizeWithAlignment:256]);
   id<MTLTexture> twin=[h newTextureWithDescriptor:desc(hd.storageMode)];
   about("twin",twin);
   P("heap after twin: used=%lu",(unsigned long)h.usedSize);
 } else if(IS("heap-place")){
   MTLSizeAndAlign ms=[D heapTextureSizeAndAlignWithDescriptor:desc(MTLStorageModeMemoryless)];
   MTLSizeAndAlign ps=[D heapTextureSizeAndAlignWithDescriptor:desc(MTLStorageModePrivate)];
   P("size-and-align: memoryless=%lu/%lu private=%lu/%lu",(unsigned long)ms.size,(unsigned long)ms.align,(unsigned long)ps.size,(unsigned long)ps.align);
   MTLHeapDescriptor *hd=[[MTLHeapDescriptor alloc] init]; hd.size=1<<20;
   hd.storageMode=MTLStorageModePrivate; hd.type=MTLHeapTypePlacement;
   id<MTLHeap> h=[D newHeapWithDescriptor:hd];
   P("heap: made=%d size=%lu",h?1:0,(unsigned long)h.size);
   if(!h) return 4;
   about("memoryless at 0",[h newTextureWithDescriptor:desc(MTLStorageModeMemoryless) offset:0]);
   about("memoryless past the end",[h newTextureWithDescriptor:desc(MTLStorageModeMemoryless) offset:h.size]);
   about("private past the end",[h newTextureWithDescriptor:desc(MTLStorageModePrivate) offset:h.size]);
 } else { P("fatal=unknown case"); return 2; }
 // Canary: does the queue still work?
 id<MTLBuffer> out=[D newBufferWithLength:64 options:MTLResourceStorageModeShared];
 id<MTLCommandBuffer> cb2=[Q commandBuffer]; id<MTLBlitCommandEncoder> be=[cb2 blitCommandEncoder];
 [be fillBuffer:out range:NSMakeRange(0,64) value:7]; [be endEncoding]; finish(cb2,"canary");
 P("canary: byte0=%u",((unsigned char*)out.contents)[0]);
 }
 return 0; }
