// metal-optimize: off
// Owned fixture: what a fragment function keeps in thread memory, compiled without optimization, so
// every local is an object there and every read and write of one an access. Nothing is indexed at
// run time.
//
// - ftm_objects: twelve objects of one struct type of 32 KiB, `FtmLevel13`, which is two of
//   `FtmLevel12`, and so on down to two words. Each object's first and last word are written, each
//   again on one side of a branch, so no word has one writer. It returns the pixel's index, the
//   sums of the first words and of the last, and 1.
// - ftm_choices: one struct of five in a buffer, by the pixel's index, each way copied member by
//   member through an object of its own, as `i < 1 ? items[0] : i < 2 ? items[1] : ...` is; then a
//   loop whose sum depends on what was chosen. It returns the sum and the members, each as one
//   word.
//
// The target is `RGBA32Uint`, 16 texels a row.
#include <metal_stdlib>
using namespace metal;

struct FtmVaryings {
    float4 position [[position]];
};

vertex FtmVaryings ftm_vertex(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    FtmVaryings out;
    out.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return out;
}

struct FtmLevel1 {
    uint a, b;
};
struct FtmLevel2 {
    FtmLevel1 a, b;
};
struct FtmLevel3 {
    FtmLevel2 a, b;
};
struct FtmLevel4 {
    FtmLevel3 a, b;
};
struct FtmLevel5 {
    FtmLevel4 a, b;
};
struct FtmLevel6 {
    FtmLevel5 a, b;
};
struct FtmLevel7 {
    FtmLevel6 a, b;
};
struct FtmLevel8 {
    FtmLevel7 a, b;
};
struct FtmLevel9 {
    FtmLevel8 a, b;
};
struct FtmLevel10 {
    FtmLevel9 a, b;
};
struct FtmLevel11 {
    FtmLevel10 a, b;
};
struct FtmLevel12 {
    FtmLevel11 a, b;
};
struct FtmLevel13 {
    FtmLevel12 a, b;
};

__attribute__((always_inline)) static void ftm_put(thread FtmLevel13 &object, uint value) {
    object.a.a.a.a.a.a.a.a.a.a.a.a.a = value;
    object.b.b.b.b.b.b.b.b.b.b.b.b.b = value + 1u;
    if ((value & 1u) != 0u) {
        object.a.a.a.a.a.a.a.a.a.a.a.a.a = value * 3u;
        object.b.b.b.b.b.b.b.b.b.b.b.b.b = value * 5u;
    }
}

__attribute__((always_inline)) static uint2 ftm_words(thread const FtmLevel13 &object) {
    return uint2(object.a.a.a.a.a.a.a.a.a.a.a.a.a, object.b.b.b.b.b.b.b.b.b.b.b.b.b);
}

fragment uint4 ftm_objects(FtmVaryings in [[stage_in]], constant uint &add [[buffer(0)]]) {
    uint2 p = uint2(in.position.xy);
    uint at = p.y * 16u + p.x;
    FtmLevel13 o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11;
    ftm_put(o0, at + add * 0u);
    ftm_put(o1, at + add * 1u);
    ftm_put(o2, at + add * 2u);
    ftm_put(o3, at + add * 3u);
    ftm_put(o4, at + add * 4u);
    ftm_put(o5, at + add * 5u);
    ftm_put(o6, at + add * 6u);
    ftm_put(o7, at + add * 7u);
    ftm_put(o8, at + add * 8u);
    ftm_put(o9, at + add * 9u);
    ftm_put(o10, at + add * 10u);
    ftm_put(o11, at + add * 11u);
    uint2 sum = ftm_words(o0) + ftm_words(o1) + ftm_words(o2) + ftm_words(o3) + ftm_words(o4) +
                ftm_words(o5) + ftm_words(o6) + ftm_words(o7) + ftm_words(o8) + ftm_words(o9) +
                ftm_words(o10) + ftm_words(o11);
    return uint4(at, sum, 1u);
}

struct FtmItem {
    uint a;
    float b;
    uint2 c;
    float3 d;
};

__attribute__((always_inline)) static void ftm_take(thread FtmItem &to, constant FtmItem &from) {
    to.a = from.a;
    to.b = from.b;
    to.c = from.c;
    to.d = from.d;
}

__attribute__((always_inline)) static void ftm_move(thread FtmItem &to,
                                                    thread const FtmItem &from) {
    to.a = from.a;
    to.b = from.b;
    to.c = from.c;
    to.d = from.d;
}

fragment uint4 ftm_choices(FtmVaryings in [[stage_in]], constant FtmItem *items [[buffer(0)]]) {
    uint2 p = uint2(in.position.xy);
    uint at = p.y * 16u + p.x;
    uint i = at % 7u;
    FtmItem item;
    if (i < 2u) {
        FtmItem low;
        if (i < 1u) {
            ftm_take(low, items[0]);
        } else {
            ftm_take(low, items[3]);
        }
        ftm_move(item, low);
    } else {
        FtmItem high;
        if (i < 3u) {
            ftm_take(high, items[1]);
        } else {
            FtmItem last;
            if (i < 5u) {
                ftm_take(last, items[4]);
            } else {
                ftm_take(last, items[2]);
            }
            ftm_move(high, last);
        }
        ftm_move(item, high);
    }
    uint sum = at;
    for (uint k = 0u; k <= at % 5u; k++) {
        sum = sum * 3u + item.a;
        if ((sum & 1u) != 0u) {
            sum += items[k].c.y;
        }
    }
    return uint4(sum, uint(item.b), item.c.x * 1000u + item.c.y,
                 uint(item.d.x * 10000.0f + item.d.y * 100.0f + item.d.z));
}
