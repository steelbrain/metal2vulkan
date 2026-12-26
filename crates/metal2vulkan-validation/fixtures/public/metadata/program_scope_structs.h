#include <metal_stdlib>
using namespace metal;

struct Inner { uint word; float weight; };
struct Row { float4 row; Inner inners[2]; };
struct Held { constant Row *rows; device uint *words; uint plain; };

// Buffers a program names at its own scope, each by reference: of a struct, of a word, one it
// writes, and an argument buffer.
constant Row &constant shared_row [[buffer(3)]];
constant uint &constant shared_word [[buffer(4)]];
device Row &constant written_row [[buffer(5)]];
constant Held &constant shared_held [[buffer(6)]];

kernel void scope_structs(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]]) {
    out[at] = shared_row.inners[at].word + shared_word;
    written_row.inners[at].word = 0x100 + at;
    out[2 + at] = shared_held.rows[1].inners[at].word + shared_held.words[at] + shared_held.plain;
}
