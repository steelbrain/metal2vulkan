// Owned fixture: a row of `float`s written four at a time from a `float4`, its tail guarded.
// Thread `gid` reads `in[gid]` and writes it to `out` at element `row * w + col`, where `row` is
// `gid / d` and `col` is `(gid % d) * 4`: the first lane unconditionally, then the other three
// where `col | 3` is inside the row, else the next two, else the next one. `sst_split` holds the
// first store in one block and the three others in the block its branch takes when all four fit;
// `sst_block` writes the four in one block. The element's byte offset is a multiple of 16 only
// where `w` is a multiple of 4 or the row is even with `w` 2 mod 4.
#include <metal_stdlib>
using namespace metal;

struct sst_args {
    uint w;
    uint d;
};

kernel void sst_split(device const float4 *in [[buffer(0)]],
                      device float *out [[buffer(1)]],
                      constant sst_args &a [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    uint row = gid / a.d;
    uint col = (gid % a.d) << 2;
    if (col >= a.w) {
        return;
    }
    float4 v = in[gid];
    uint i = row * a.w + col;
    out[i] = v.x;
    if ((col | 3) < a.w) {
        out[i + 1] = v.y;
        out[i + 2] = v.z;
        out[i + 3] = v.w;
    } else if ((col | 2) < a.w) {
        out[i + 1] = v.y;
        out[i + 2] = v.z;
    } else if ((col | 1) < a.w) {
        out[i + 1] = v.y;
    }
}

kernel void sst_block(device const float4 *in [[buffer(0)]],
                      device float *out [[buffer(1)]],
                      constant sst_args &a [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    uint row = gid / a.d;
    uint col = (gid % a.d) << 2;
    if ((col | 3) >= a.w) {
        return;
    }
    float4 v = in[gid];
    uint i = row * a.w + col;
    out[i] = v.x;
    out[i + 1] = v.y;
    out[i + 2] = v.z;
    out[i + 3] = v.w;
}
