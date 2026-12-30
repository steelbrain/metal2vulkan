// Buffers, threadgroup memory and members of an argument buffer declared as references to arrays,
// of a known length, of none and of arrays, and as pointers to arrays. The compiler states one
// element's size and members of each, whatever the length of the array its pointer has for a type,
// so a stride or a member read off the wrong one of the two shows in the numbers: every element
// holds numbers of its own. The `.air` beside the text is kept because only its pointers have types.
// metal-dies-with: -g: the compiler ends by a signal on the file, and takes each function alone
#include <metal_stdlib>
using namespace metal;

struct Cell {
    uint key;
    uint load;
};

struct Nest {
    uint head;
    Cell pair[2];
    Cell own;
};

struct Held {
    constant Cell *cells;
    uint at;
};

struct Listed {
    constant Cell (&open)[];
    constant Cell (&four)[4];
    constant Cell (*rows)[4];
    device uint (&sums)[];
};

static uint of(Cell cell) {
    return cell.key * 10000 + cell.load;
}

kernel void reads_records(constant Cell (&open [[buffer(0)]])[],
                          constant Cell (&one [[buffer(1)]])[1],
                          constant Cell (&four [[buffer(2)]])[4],
                          const device Cell (&shown [[buffer(3)]])[],
                          const device Cell (&known [[buffer(4)]])[4],
                          constant uint *at [[buffer(5)]],
                          device uint4 *out [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[2 * i] = uint4(of(open[k + i]), of(open[3]), of(one[0]), of(four[k]));
    out[2 * i + 1] = uint4(four[2].load, of(shown[k + 2]), of(known[k]), known[1].key);
}

kernel void writes_records(device Cell (&open [[buffer(0)]])[],
                           device Cell (&four [[buffer(1)]])[4],
                           constant uint *at [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    open[k + 1].load = open[k + 1].key + i;
    four[k] = Cell{open[k].key * 2, four[k].load + 1000 * i};
}

kernel void reads_nested(constant Nest (&open [[buffer(0)]])[],
                         const device Nest (&two [[buffer(1)]])[2],
                         constant uint *at [[buffer(2)]],
                         device uint4 *out [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint k = at[i] & 1;
    out[2 * i] = uint4(open[i].head, of(open[i].pair[k]), of(open[i].own), open[2].pair[1].load);
    out[2 * i + 1] = uint4(two[k].head, of(two[k].pair[i & 1]), of(two[1].own), of(two[0].pair[k]));
}

kernel void reads_rows(constant Cell (&open [[buffer(0)]])[][3],
                       constant Cell (&known [[buffer(1)]])[2][3],
                       constant Cell (*rows [[buffer(2)]])[4],
                       constant uint3 (&lanes [[buffer(3)]])[][2],
                       constant uint *at [[buffer(4)]],
                       device uint4 *out [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[2 * i] = uint4(of(open[i][k % 3]), of(open[1][2]), of(known[i & 1][k % 3]), of(known[1][0]));
    out[2 * i + 1] = uint4(of(rows[1][2]), of(rows[i & 1][k]), lanes[i][k & 1].y, lanes[1][0].z);
}

kernel void reads_numbers(constant uint3 (&open [[buffer(0)]])[],
                          constant float4x4 (&turns [[buffer(1)]])[],
                          const device float4x4 (&two [[buffer(2)]])[2],
                          constant packed_float3 (&points [[buffer(3)]])[4],
                          constant ushort (&words [[buffer(4)]])[],
                          constant uint *at [[buffer(5)]],
                          device uint4 *out [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[2 * i] = uint4(open[k].x, open[i].z, uint(turns[k & 1][i][k]), uint(turns[1][2][3]));
    out[2 * i + 1] = uint4(uint(two[i & 1][k][1]), uint(points[k].y), uint(points[3][i % 3]), words[k + i]);
}

kernel void shares_arrays(threadgroup Cell (&open [[threadgroup(0)]])[],
                          threadgroup Cell (&four [[threadgroup(1)]])[4],
                          threadgroup uint (&words [[threadgroup(2)]])[4],
                          threadgroup uint3 (&lanes [[threadgroup(3)]])[],
                          threadgroup float4x4 (&turns [[threadgroup(4)]])[],
                          threadgroup packed_float3 (&points [[threadgroup(5)]])[4],
                          threadgroup Cell (&rows [[threadgroup(6)]])[][2],
                          device uint4 *out [[buffer(0)]],
                          uint i [[thread_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]],
                          uint g [[threadgroup_position_in_grid]]) {
    uint own = 100 * g + 10 * t;
    open[2 * t] = Cell{own + 1, own + 2};
    open[2 * t + 1] = Cell{own + 3, own + 4};
    four[t] = Cell{own + 5, own + 6};
    words[t] = own + 7;
    lanes[t] = uint3(own + 1, own + 8, own + 9);
    turns[t] = float4x4(float4(own), float4(own + 1), float4(own + 2, own + 3, own + 4, own + 5), float4(own + 6));
    points[t] = packed_float3(own + 2, own + 5, own + 9);
    rows[t][0] = Cell{own + 2, own + 7};
    rows[t][1] = Cell{own + 4, own + 8};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = (t + 1) & 3;
    out[3 * i] = uint4(of(open[2 * n + 1]), of(four[n]), words[n], lanes[n].y);
    out[3 * i + 1] = uint4(uint(turns[n][2][1]), uint(turns[t][3][0]), uint(points[n].z), of(rows[n][1]));
    out[3 * i + 2] = uint4(of(rows[1][0]), of(four[3]), uint(points[2][t % 3]), lanes[3].z);
}

kernel void follows_pointers(constant Held (&each [[buffer(0)]])[],
                             device uint2 *out [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    out[i] = uint2(of(each[i].cells[each[i].at]), of(each[1].cells[i]));
}

kernel void reads_members(constant Listed &held [[buffer(0)]],
                          constant uint *at [[buffer(1)]],
                          device uint4 *out [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[i] = uint4(of(held.open[k + 2]), of(held.four[k]), of(held.rows[1][2]), of(held.rows[i & 1][k]));
    held.sums[k] += held.open[i].load;
}

struct Corner {
    float2 at;
    uint tag;
};

struct Placed {
    float4 position [[position]];
    uint tag [[flat]];
};

vertex Placed places_corners(constant Corner (&corners [[buffer(0)]])[],
                             constant Cell (&cells [[buffer(1)]])[4],
                             uint v [[vertex_id]],
                             uint n [[instance_id]]) {
    Placed out;
    out.position = float4(corners[3 * n + v].at, 0, 1);
    out.tag = corners[3 * n].tag + of(cells[n + 1]);
    return out;
}

fragment uint4 shows_cells(Placed in [[stage_in]],
                           constant Cell (&open [[buffer(0)]])[],
                           const device Cell (&four [[buffer(1)]])[4]) {
    uint2 at = uint2(in.position.xy);
    return uint4(in.tag, of(open[at.x + at.y]), of(four[at.y]), open[3].load + four[at.x].key);
}

// As many references as a function of a real program holds, in the constant and the device space.
kernel void takes_many(constant Cell (&open0 [[buffer(0)]])[],
                       const device Cell (&shown1 [[buffer(1)]])[],
                       constant Cell (&four2 [[buffer(2)]])[4],
                       constant Nest (&nest3 [[buffer(3)]])[],
                       const device Cell (&known4 [[buffer(4)]])[4],
                       constant Cell (&open5 [[buffer(5)]])[],
                       const device Cell (&shown6 [[buffer(6)]])[],
                       constant Cell (&four7 [[buffer(7)]])[4],
                       constant Nest (&nest8 [[buffer(8)]])[],
                       const device Cell (&known9 [[buffer(9)]])[4],
                       constant Cell (&open10 [[buffer(10)]])[],
                       const device Cell (&shown11 [[buffer(11)]])[],
                       constant Cell (&four12 [[buffer(12)]])[4],
                       constant Nest (&nest13 [[buffer(13)]])[],
                       const device Cell (&known14 [[buffer(14)]])[4],
                       constant Cell (&open15 [[buffer(15)]])[],
                       const device Cell (&shown16 [[buffer(16)]])[],
                       constant Cell (&four17 [[buffer(17)]])[4],
                       constant Nest (&nest18 [[buffer(18)]])[],
                       const device Cell (&known19 [[buffer(19)]])[4],
                       constant Cell (&open20 [[buffer(20)]])[],
                       const device Cell (&shown21 [[buffer(21)]])[],
                       constant Cell (&four22 [[buffer(22)]])[4],
                       constant Nest (&nest23 [[buffer(23)]])[],
                       const device Cell (&known24 [[buffer(24)]])[4],
                       device uint (&out [[buffer(25)]])[],
                       uint i [[thread_position_in_grid]]) {
    out[25 * i + 0] = of(open0[i]);
    out[25 * i + 1] = of(shown1[3 - i]);
    out[25 * i + 2] = of(four2[i]);
    out[25 * i + 3] = of(nest3[3 - i].own);
    out[25 * i + 4] = of(known4[i]);
    out[25 * i + 5] = of(open5[3 - i]);
    out[25 * i + 6] = of(shown6[i]);
    out[25 * i + 7] = of(four7[3 - i]);
    out[25 * i + 8] = of(nest8[i].own);
    out[25 * i + 9] = of(known9[3 - i]);
    out[25 * i + 10] = of(open10[i]);
    out[25 * i + 11] = of(shown11[3 - i]);
    out[25 * i + 12] = of(four12[i]);
    out[25 * i + 13] = of(nest13[3 - i].own);
    out[25 * i + 14] = of(known14[i]);
    out[25 * i + 15] = of(open15[3 - i]);
    out[25 * i + 16] = of(shown16[i]);
    out[25 * i + 17] = of(four17[3 - i]);
    out[25 * i + 18] = of(nest18[i].own);
    out[25 * i + 19] = of(known19[3 - i]);
    out[25 * i + 20] = of(open20[i]);
    out[25 * i + 21] = of(shown21[3 - i]);
    out[25 * i + 22] = of(four22[i]);
    out[25 * i + 23] = of(nest23[3 - i].own);
    out[25 * i + 24] = of(known24[i]);
}

vertex Placed places_many(constant Cell (&first [[buffer(3)]])[],
                          const device Cell (&second [[buffer(11)]])[4],
                          constant Nest (&third [[buffer(24)]])[],
                          constant Corner (&corners [[buffer(25)]])[],
                          uint v [[vertex_id]]) {
    Placed out;
    out.position = float4(corners[v].at, 0, 1);
    out.tag = of(first[corners[0].tag]) + second[3].load + third[1].pair[1].key;
    return out;
}

// A target holds four of the twenty-eight words, and a pixel's column and row say which and of
// which element.
fragment uint4 shows_many(Placed in [[stage_in]],
                          constant Cell (&open0 [[buffer(0)]])[],
                          const device Cell (&shown1 [[buffer(1)]])[],
                          constant Cell (&four2 [[buffer(2)]])[4],
                          constant Nest (&nest3 [[buffer(3)]])[],
                          const device Cell (&known4 [[buffer(4)]])[4],
                          constant Cell (&open5 [[buffer(5)]])[],
                          const device Cell (&shown6 [[buffer(6)]])[],
                          constant Cell (&four7 [[buffer(7)]])[4],
                          constant Nest (&nest8 [[buffer(8)]])[],
                          const device Cell (&known9 [[buffer(9)]])[4],
                          constant Cell (&open10 [[buffer(10)]])[],
                          const device Cell (&shown11 [[buffer(11)]])[],
                          constant Cell (&four12 [[buffer(12)]])[4],
                          constant Nest (&nest13 [[buffer(13)]])[],
                          const device Cell (&known14 [[buffer(14)]])[4],
                          constant Cell (&open15 [[buffer(15)]])[],
                          const device Cell (&shown16 [[buffer(16)]])[],
                          constant Cell (&four17 [[buffer(17)]])[4],
                          constant Nest (&nest18 [[buffer(18)]])[],
                          const device Cell (&known19 [[buffer(19)]])[4],
                          constant Cell (&open20 [[buffer(20)]])[],
                          const device Cell (&shown21 [[buffer(21)]])[],
                          constant Cell (&four22 [[buffer(22)]])[4],
                          constant Nest (&nest23 [[buffer(23)]])[],
                          const device Cell (&known24 [[buffer(24)]])[4]) {
    uint2 at = uint2(in.position.xy);
    uint i = at.y & 3;
    uint words[28] = {
        of(open0[i]),
        of(shown1[i]),
        of(four2[i]),
        of(nest3[i].own),
        of(known4[i]),
        of(open5[i]),
        of(shown6[i]),
        of(four7[i]),
        of(nest8[i].own),
        of(known9[i]),
        of(open10[i]),
        of(shown11[i]),
        of(four12[i]),
        of(nest13[i].own),
        of(known14[i]),
        of(open15[i]),
        of(shown16[i]),
        of(four17[i]),
        of(nest18[i].own),
        of(known19[i]),
        of(open20[i]),
        of(shown21[i]),
        of(four22[i]),
        of(nest23[i].own),
        of(known24[i]),
        in.tag,
        at.x,
        at.y,
    };
    uint from = 4 * (at.x % 7);
    return uint4(words[from], words[from + 1], words[from + 2], words[from + 3]);
}
