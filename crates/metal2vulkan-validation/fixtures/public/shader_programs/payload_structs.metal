// Owned fixture: a payload's structs copied and passed by value, and its words read through
// pointers that move. Each of `payload_structs_object`'s 4 threads makes a `Cell` of its word of
// object buffer 0, stores it whole into the payload, and writes one word through each of two
// pointers chosen between the payload's arrays; thread 0 launches one mesh threadgroup, whose
// 4 threads write two words each into its buffer 0. `payload_structs_mesh` writes a `Cell` folded
// by a function that takes it by value, and a member of the copy another function makes;
// `payload_words_mesh` three words a pointer walks from the array its thread chooses, and the word
// it then stands at. Nothing is drawn. The one loop has 3 rounds and calls nothing, and every index
// is masked. The object function calls no function of its own, as Metal's compiler ends on one that
// does in a library without optimization.
#include <metal_stdlib>
using namespace metal;

struct Cell {
    uint key;
    uchar4 marks;
    uint pair[2];
};

struct PayloadStructs {
    Cell cells[4];
    uint low[4];
    uint high[4];
};

struct PayloadStructsVertex {
    float4 position [[position]];
};

using PayloadStructsMesh = metal::mesh<PayloadStructsVertex, void, 3, 1, topology::triangle>;

static void hold(const object_data PayloadStructs& payload, uint at, thread Cell& cell) {
    cell = payload.cells[at & 3u];
}

static uint folded(Cell cell, uint at) {
    uint sum = cell.key * 3u + cell.pair[at & 1u];
    sum += uint(cell.marks.x) + (uint(cell.marks.y) << 8) + (uint(cell.marks.z) << 16);
    return sum ^ (cell.pair[(at + 1u) & 1u] >> 1);
}

[[object, max_total_threads_per_threadgroup(4)]]
void payload_structs_object(object_data PayloadStructs& payload [[payload]],
                            mesh_grid_properties grid,
                            const device uint* input [[buffer(0)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint at = tid & 3u;
    uint word = input[at];
    Cell cell;
    cell.key = word * 7u + at;
    cell.marks = uchar4(word & 255u, at + 3u, (word >> 8) & 255u, 9u);
    cell.pair[0] = word ^ 0x5a5a5a5au;
    cell.pair[1] = word + 1000u * at;
    payload.cells[at] = cell;
    object_data uint* one = payload.low;
    object_data uint* other = payload.high;
    if (word & 1u) {
        one = payload.high;
        other = payload.low;
    }
    one[at] = word + 11u;
    other[at] = word * 13u;
    if (at == 0u) {
        grid.set_threadgroups_per_grid(uint3(1, 1, 1));
    }
}

[[mesh, max_total_threads_per_threadgroup(4)]]
void payload_structs_mesh(PayloadStructsMesh out,
                          const object_data PayloadStructs& payload [[payload]],
                          device uint* words [[buffer(0)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint at = tid & 3u;
    Cell copy;
    hold(payload, at + 1u, copy);
    words[at * 2u] = folded(payload.cells[at], at);
    words[at * 2u + 1u] = copy.pair[at & 1u] + copy.marks.w;
    if (tid == 0u) {
        out.set_primitive_count(0);
    }
}

[[mesh, max_total_threads_per_threadgroup(4)]]
void payload_words_mesh(PayloadStructsMesh out,
                        const object_data PayloadStructs& payload [[payload]],
                        device uint* words [[buffer(0)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    uint at = tid & 3u;
    const object_data uint* walk = payload.low;
    if (at & 1u) {
        walk = payload.high;
    }
    uint sum = 0u;
    for (uint i = 0u; i < 3u; i++) {
        sum = sum * 31u + *walk++;
    }
    words[at * 2u] = sum;
    words[at * 2u + 1u] = *walk;
    if (tid == 0u) {
        out.set_primitive_count(0);
    }
}
