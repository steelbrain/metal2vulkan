// Which texture types plain Metal takes a depth or stencil pixel format in: each ask in a process
// of its own, since a refusal is a failed assertion that ends the process.
//
//   xcrun clang -fobjc-arc -framework Metal -framework Foundation -o p depth_stencil_texture_types.m && ./p
//
// Each line: the ask (`device` and `heap`, `newTextureWithDescriptor:` of each; `size`,
// `heapTextureSizeAndAlignWithDescriptor:`; `buffer`, `newTextureWithDescriptor:offset:bytesPerRow:`;
// `view`, a view of the type of a 2D texture), the format, the type, then `made`, the bytes, or the
// assertion.
#import <Metal/Metal.h>
#include <sys/wait.h>
#include <unistd.h>

static const struct { const char *name; MTLPixelFormat format; } FORMATS[] = {
    {"Depth16Unorm", MTLPixelFormatDepth16Unorm}, {"Depth32Float", MTLPixelFormatDepth32Float},
    {"Stencil8", MTLPixelFormatStencil8}, {"Depth32Float_Stencil8", MTLPixelFormatDepth32Float_Stencil8},
    {"R32Float", MTLPixelFormatR32Float}};
static const struct { const char *name; MTLTextureType type; NSUInteger height, depth, length, samples; } TYPES[] = {
    {"1D", MTLTextureType1D, 1, 1, 1, 1}, {"1DArray", MTLTextureType1DArray, 1, 1, 2, 1},
    {"2D", MTLTextureType2D, 16, 1, 1, 1}, {"2DArray", MTLTextureType2DArray, 16, 1, 2, 1},
    {"2DMultisample", MTLTextureType2DMultisample, 16, 1, 1, 4},
    {"2DMultisampleArray", MTLTextureType2DMultisampleArray, 16, 1, 2, 4},
    {"Cube", MTLTextureTypeCube, 16, 1, 1, 1}, {"CubeArray", MTLTextureTypeCubeArray, 16, 1, 2, 1},
    {"3D", MTLTextureType3D, 16, 6, 1, 1}, {"3D of depth 1", MTLTextureType3D, 16, 1, 1, 1},
    {"TextureBuffer", MTLTextureTypeTextureBuffer, 1, 1, 1, 1}};
static const char *ASKS[] = {"device", "heap", "size", "buffer", "view"};

static void ask(int which, int format, int type) {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  MTLTextureDescriptor *d = [MTLTextureDescriptor new];
  BOOL view = which == 4;
  d.textureType = view ? MTLTextureType2D : TYPES[type].type;
  d.pixelFormat = FORMATS[format].format;
  d.width = 16;
  d.height = view ? 16 : TYPES[type].height;
  d.depth = view ? 1 : TYPES[type].depth;
  d.arrayLength = view ? 1 : TYPES[type].length;
  d.sampleCount = view ? 1 : TYPES[type].samples;
  d.storageMode = which == 3 ? MTLStorageModeShared : MTLStorageModePrivate;
  d.usage = MTLTextureUsageShaderRead;
  id<MTLTexture> made = nil;
  if (which == 0) {
    made = [device newTextureWithDescriptor:d];
  } else if (which == 1) {
    MTLHeapDescriptor *h = [MTLHeapDescriptor new];
    h.size = 1 << 22;
    h.storageMode = MTLStorageModePrivate;
    made = [[device newHeapWithDescriptor:h] newTextureWithDescriptor:d];
  } else if (which == 2) {
    printf("%lu bytes", (unsigned long)[device heapTextureSizeAndAlignWithDescriptor:d].size);
    return;
  } else if (which == 3) {
    id<MTLBuffer> buffer = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    made = [buffer newTextureWithDescriptor:d offset:0 bytesPerRow:256];
  } else {
    made = [[device newTextureWithDescriptor:d] newTextureViewWithPixelFormat:d.pixelFormat
                                                                  textureType:TYPES[type].type
                                                                       levels:NSMakeRange(0, 1)
                                                                       slices:NSMakeRange(0, 1)];
  }
  printf(made ? "made" : "nil");
}

int main(void) {
  for (int which = 0; which < 5; which++)
    for (int format = 0; format < 5; format++)
      for (int type = 0; type < 11; type++) {
        printf("%-6s %-21s %-18s ", ASKS[which], FORMATS[format].name, TYPES[type].name);
        fflush(stdout);
        int ends[2];
        pipe(ends);
        pid_t child = fork();
        if (child == 0) {
          dup2(ends[1], 2);
          @autoreleasepool { ask(which, format, type); }
          fflush(stdout);
          _exit(0);
        }
        close(ends[1]);
        char said[1024];
        ssize_t length = 0, got;
        while (length < 1023 && (got = read(ends[0], said + length, 1023 - length)) > 0) length += got;
        said[length] = 0;
        close(ends[0]);
        int status;
        waitpid(child, &status, 0);
        if (WIFSIGNALED(status)) {
          char *words = strstr(said, "assertion");
          words = words ? words : said;
          for (char *at = words; *at; at++) if (*at == '\n') *at = ' ';
          printf("ends the process: %s", words);
        }
        printf("\n");
        fflush(stdout);
      }
}
