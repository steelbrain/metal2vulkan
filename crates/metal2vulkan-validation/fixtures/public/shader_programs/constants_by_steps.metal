// Owned fixture: program-scope constants that functions work out of a function constant by a loop, a
// branch or a switch, built without optimization, so that each keeps its variables in thread memory and
// none is folded. Written for this repository; no third-party source.
// metal-optimize: off
#include <metal_stdlib>
using namespace metal;

constant int by_count [[function_constant(0)]];

static int steps(int count) {
    int sum = 1;
    for (int i = 0; i < count; i++) {
        sum = sum * 3 + i;
    }
    return sum;
}
constant int counted = steps(by_count);

static int twelve(int x) {
    int sum = 0;
    for (int i = 0; i < 12; i++) {
        sum = sum * 5 + (i ^ x);
    }
    return sum;
}
constant int stepped = twelve(by_count);

static int by_branch(int x) {
    int y = x;
    if (x > 2) {
        y = x * 7;
    }
    return y + 1;
}
constant int branched = by_branch(by_count);

static int by_switch(int x) {
    switch (x) {
    case 0: return 11;
    case 3: return 13;
    default: return x * 2;
    }
}
constant int switched = by_switch(by_count);

struct Four {
    int at[4];
};
static Four filled(int x) {
    Four four;
    for (int i = 0; i < 4; i++) {
        four.at[i] = x * i + 5;
    }
    return four;
}
constant Four table = filled(by_count);

static float4 lanes(int x) {
    float4 made = float4(0.5f);
    for (int i = 0; i < 4; i++) {
        made[i] += float(x + i);
    }
    return made;
}
constant float4 vector_of = lanes(by_count);

kernel void by_counted(device int *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = counted + int(tid);
}

kernel void by_stepped(device int *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = stepped + int(tid);
}

kernel void by_branched(device int *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = branched + int(tid);
}

kernel void by_switched(device int *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = switched + int(tid);
}

kernel void by_table(device int *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = table.at[tid & 3u];
}

kernel void by_vector(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = vector_of[tid & 3u];
}

kernel void by_none(device int *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = by_count + int(tid);
}
