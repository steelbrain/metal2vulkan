// Pointers that are themselves volatile: in a buffer, behind another pointer and in a thread's array.
#include <metal_stdlib>
using namespace metal;

struct Named {
    device uint *first;
    device uint *second;
};

struct Outer {
    volatile device Named *named;
};

kernel void vp_kept(volatile device Named *named [[buffer(0)]],
                    device const Outer &outer [[buffer(1)]], device uint *out [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    device uint *volatile kept[2] = {named[i & 1].first, outer.named[i & 1].second};
    device uint *first = kept[0];
    device uint *second = kept[1];
    out[i] = first[i] * 3 + second[7 - i];
    second[i + 8] = first[7 - i];
}
