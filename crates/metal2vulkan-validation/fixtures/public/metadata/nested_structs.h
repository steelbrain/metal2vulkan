#include <metal_stdlib>
using namespace metal;

struct Leaf { ushort2 narrow; uint word; };
struct Twig { Leaf leaves[2]; float3 along; Leaf last; };
struct Branch { uchar4 bytes; Twig twig; Twig twigs[2]; packed_float3 packed; };
struct Tree { Branch branch; Branch branches[2]; float2x3 matrix; uint count; };

struct Shell { Tree tree; };

// Reads a word of each struct at each depth, by the thread's number where an array holds it.
template <typename T>
static void walk(device uint *row, T tree, uint at) {
    row[0] = tree.branch.twig.leaves[at].word;
    row[1] = tree.branch.twigs[at].last.narrow.y;
    row[2] = tree.branches[at].twigs[1 - at].leaves[at].narrow.x;
    row[3] = tree.branches[1].twig.last.word;
    row[4] = as_type<uint>(tree.branches[at].twigs[at].along.z);
    row[5] = as_type<uint>(tree.branches[at].packed[2]);
    row[6] = as_type<uint>(tree.matrix[at].y);
    row[7] = tree.count + tree.branches[at].bytes[at];
}

kernel void nested_plain(device uint *out [[buffer(0)]],
                         constant Tree &one [[buffer(1)]],
                         constant Shell *several [[buffer(2)]],
                         const device Tree *reads [[buffer(3)]],
                         device Tree *writtens [[buffer(4)]],
                         uint at [[thread_position_in_grid]]) {
    device uint *rows = out + 32 * at;
    walk<constant Tree &>(rows, one, at);
    walk<constant Tree &>(rows + 8, several[1].tree, at);
    walk<const device Tree &>(rows + 16, reads[at], at);
    walk<device Tree &>(rows + 24, writtens[1], at);
    writtens[0].branches[at].twigs[at].leaves[at].word = 0xabc0 + at;
}

struct Slots { constant uint *words [[id(0)]]; uint plain [[id(1)]]; };
struct Shelf { Slots slots[2]; texture2d<float> picture [[id(8)]]; float4 tint [[id(9)]]; };
struct Case { Shelf shelf; device uint *written [[id(20)]]; };
struct Room { Case one; constant Tree *tree [[id(24)]]; constant Slots *more [[id(25)]]; };

// Argument buffers of structs two, three and four deep.
kernel void nested_arguments(device uint *out [[buffer(0)]],
                             constant Room &room [[buffer(1)]],
                             uint at [[thread_position_in_grid]]) {
    device uint *row = out + 8 * at;
    row[0] = room.one.shelf.slots[0].words[at];
    row[1] = room.one.shelf.slots[1].words[at] + room.one.shelf.slots[at].plain;
    row[2] = uint(room.one.shelf.picture.read(uint2(at, 0)).x);
    row[3] = uint(room.one.shelf.tint[at]);
    row[4] = room.tree->branches[at].twigs[at].leaves[at].word;
    row[5] = room.more[at].plain;
    room.one.written[at] = 0xdef0 + at;
    row[6] = at;
    row[7] = 7;
}
