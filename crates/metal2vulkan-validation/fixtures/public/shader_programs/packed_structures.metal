// metal-std: metal4.0
// Owned fixture: structures without padding, whose numbers of 16, 32 and 64 bits lie at odd bytes, in
// device, threadgroup and thread memory, copied whole, in lists, nested, and written member by member.
// Thread t takes four words of the input (`words`), writes four words from 4t on, and the 40 bytes from
// 40t on of the bytes.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

#pragma pack(push, 1)
struct Inner {
    uchar a;
    ushort b;
};
struct Odd {
    uchar tag;
    uint word;
    ushort half_;
    packed_float3 place;
    Inner inner[2];
    ulong wide;
    uchar4 bytes;
    char last;
};
#pragma pack(pop)
static_assert(sizeof(Odd) == 38, "no padding");

static Odd filled(uint4 w) {
    Odd odd;
    odd.tag = uchar(w.x);
    odd.word = w.y;
    odd.half_ = ushort(w.z);
    odd.place = packed_float3(float3(w.xyz & 1023));
    odd.inner[0] = {uchar(w.w), ushort(w.x >> 8)};
    odd.inner[1] = {uchar(w.z >> 24), ushort(w.y >> 16)};
    odd.wide = ulong(w.x) << 32 | w.w;
    odd.bytes = as_type<uchar4>(w.y ^ w.z);
    odd.last = char(w.w >> 3);
    return odd;
}

template <typename P> static uint summed(P odd) {
    uint s = odd->tag;
    s = s * 31 + odd->word;
    s = s * 31 + odd->half_;
    s = s * 31 + uint(odd->place[0] + odd->place[1] * 2 + odd->place[2] * 4);
    s = s * 31 + odd->inner[0].a + odd->inner[1].b;
    s = s * 31 + uint(odd->wide >> 32) + uint(odd->wide);
    s = s * 31 + odd->bytes.z;
    return s * 31 + uint(int(odd->last));
}

kernel void pk_device(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      device uchar *bytes [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    device Odd *odd = reinterpret_cast<device Odd *>(bytes + 40 * t);
    *odd = filled(w);
    odd->word += 1;
    odd->inner[w.x & 1].b ^= 0x0f0f;
    odd->place[w.y % 3] = 5;
    odd->wide *= 3;
    tell(out, t, summed(odd), odd->word, odd->half_);
}

kernel void pk_threadgroup(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                           device uchar *bytes [[buffer(2)]], threadgroup Odd *shared [[threadgroup(0)]],
                           uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    shared[t] = filled(w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Odd next = shared[(t + 1) & 31];
    uint across = summed(&shared[(t + 5) & 31]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    shared[t].word ^= next.word;
    shared[t].inner[1] = next.inner[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device Odd *>(bytes + 40 * t) = shared[(t + 2) & 31];
    tell(out, t, summed(&next), across, shared[t].word);
}

kernel void pk_thread(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      device uchar *bytes [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    Odd list[3] = {filled(w), filled(w.yzwx), filled(w.zwxy)};
    thread Odd &one = list[w.x % 3];
    one.word = 7;
    one.wide += w.z;
    list[w.y % 3].inner[w.z & 1] = {9, 1000};
    thread uint *word = nullptr;
    uint own = w.w;
    word = &own;
    *word += list[2].half_;
    Odd kept = list[w.z % 3];
    *reinterpret_cast<device Odd *>(bytes + 40 * t) = kept;
    tell(out, t, summed(&list[0]) ^ summed(&list[1]), summed(&list[2]), own);
}

struct __attribute__((packed)) Row {
    uchar kind;
    uint list[3];
    float2 pair;
};

kernel void pk_lists(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     device uchar *bytes [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    device Row *row = reinterpret_cast<device Row *>(bytes + 40 * t + 1);
    row->kind = uchar(sizeof(Row));
    for (uint i = 0; i < 3; ++i) row->list[i] = w[i];
    row->list[w.w % 3] += 3;
    row->pair = float2(w.xy & 4095);
    row->pair.y += 1;
    Row kept = *row;
    kept.list[w.x % 3] ^= 0xff;
    tell(out, t, kept.list[0] * 3 + kept.list[1] * 5 + kept.list[2] * 7, uint(kept.pair.x * 2 + kept.pair.y),
         kept.kind);
}
