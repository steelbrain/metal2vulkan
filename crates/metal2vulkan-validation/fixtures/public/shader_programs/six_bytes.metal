// Owned fixture: six bytes as three shorts, as three halves and as themselves. Metal's compiler casts
// a vector of three to one of six. Read by the conformance suite's `shader_words` family. Written
// for this repository.
#include <metal_stdlib>
using namespace metal;

union Six { ushort3 v; half3 h; packed_char3 p[2]; uchar b[8]; };

// Bytes of three shorts, one of them picked by the run.
kernel void sb_split(device const uint4 *in [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]])
{
    Six s;
    s.v = ushort3(in[i].xyz);
    s.v += s.v.zxy;
    out[i * 3] = uint(int(s.p[0].z));
    out[i * 3 + 1] = uint(int(s.p[1].x));
    out[i * 3 + 2] = s.b[(in[i].w & 3u) + 1u];
}

// Three shorts and three halves of six bytes.
kernel void sb_join(device const uint4 *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]])
{
    Six s;
    s.v = ushort3(in[i].xyz);
    packed_char3 low = s.p[0];
    s.p[0] = s.p[1];
    s.p[1] = low.zyx;
    out[i * 4] = s.v.x;
    out[i * 4 + 1] = s.v.y;
    out[i * 4 + 2] = s.v.z;
    s.h = half3(float3(in[i].xyz & 63u));
    out[i * 4 + 3] = uint(s.b[1]) << 16 | uint(s.b[2]) << 8 | s.b[5];
}
