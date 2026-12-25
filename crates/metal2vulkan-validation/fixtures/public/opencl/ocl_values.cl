// Owned OpenCL C: arguments of every kind passed by value (integers of each width, a half, vectors,
// a structure that holds another, a union) and a structure behind a `__constant` pointer. The
// kernel stores each one's bits. The conformance suite's `opencl-values` runs it.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef struct {
    float scale;
    short count;
    uchar tail[3];
} Inner;

typedef struct {
    Inner first;
    float4 lanes;
    char last;
} Outer;

typedef union {
    float number;
    uint bits;
} Either;

__kernel void ocl_values(__global uint *out, char a, ushort b, long c, half d, float3 e, uchar4 f,
                         Outer g, Either h, __constant Outer *held, short8 i, uint16 j) {
    out[0] = (uint)a;
    out[1] = b;
    out[2] = (uint)c;
    out[3] = (uint)(c >> 32);
    out[4] = as_ushort(d);
    vstore3(as_uint3(e), 0, out + 5);
    out[8] = as_uint(f);
    out[9] = as_uint(g.first.scale);
    out[10] = (uint)g.first.count;
    out[11] = g.first.tail[0] | g.first.tail[1] << 8 | g.first.tail[2] << 16;
    vstore4(as_uint4(g.lanes), 0, out + 12);
    out[16] = (uint)g.last;
    out[17] = h.bits;
    out[18] = as_uint(held[1].first.scale);
    out[19] = as_uint(held[1].lanes.w);
    out[20] = (uint)held[1].last;
    vstore4(as_uint4(i), 0, out + 21);
    vstore16(j, 0, out + 25);
}
