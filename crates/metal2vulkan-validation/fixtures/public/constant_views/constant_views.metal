// Owned fixture: kernels that read constant-space buffer arguments at constant offsets from the
// argument's address, at an index known only at run time, and before the argument's address, the
// shapes that decide whether a device that binds constant-space arguments as uniform buffers
// (`DeviceProfile::binds_constant_buffers`) reads one through its uniform view. Written for this
// repository; no third-party source. `scripts/regen-air-fixtures/regen-air-fixtures.sh --dir
// constant_views` compiles it; no translator sweep reads this directory.
//
// - `cv_fields`: eight `uint4` entries of `table`, each at a constant index (0, 1, 2, 3, 67, 256,
//   511 and 1023, all in its first 16 KiB, Vulkan's least `maxUniformBufferRange`), folded into one
//   word a thread, from the thread's index: `folded = (folded ^ e.x ^ e.y) + (e.z ^ e.w)` for each
//   entry in that order. Loop-free.
// - `cv_taps`: the shape of a convolution along one axis: `taps` weights of `weights` applied to
//   as many `float4`s of `source` from the thread's index, the weights read at the loop's index
//   and `taps` at a constant offset.
// - `cv_mixed`: one argument read at a constant index and at an index made from the thread's.
// - `cv_before`: one argument read at the entry before its address and at its first.
// - `cv_before_pointer`: a pointer read in the entry before the argument's address, and a word of
//   its first entry.
// - `cv_guarded`: a `constant` reference read only behind the bounds branch (`if (index >= count)
//   return;`), at constant offsets: the load the translator makes in the entry block, speculative.
// - `cv_select`: one entry of `table` chosen by the thread's index between two constant indices
//   (Metal's compiler makes the pointer select a select of the two indices).
// - `cv_copy`: a `constant` struct of 160 `uint4`s copied whole into threadgroup memory by one
//   thread, a copy longer than the translator unrolls.
// - `cv_narrow`: fields of 16 and 8 bits, signed and not, one of them the high half of its word, two
//   `half` vectors and a `bool`, beside a word, of one `constant` struct, and two entries of a
//   `constant ushort` table, which holds nothing wider.
#include <metal_stdlib>
using namespace metal;

static uint fold(uint folded, uint4 e) {
    return (folded ^ e.x ^ e.y) + (e.z ^ e.w);
}

kernel void cv_fields(constant uint4 *table [[buffer(0)]],
                      device uint *destination [[buffer(1)]],
                      uint index [[thread_position_in_grid]]) {
    uint folded = index;
    folded = fold(folded, table[0]);
    folded = fold(folded, table[1]);
    folded = fold(folded, table[2]);
    folded = fold(folded, table[3]);
    folded = fold(folded, table[67]);
    folded = fold(folded, table[256]);
    folded = fold(folded, table[511]);
    folded = fold(folded, table[1023]);
    destination[index] = folded;
}

kernel void cv_taps(device const float4 *source [[buffer(0)]],
                    device float4 *destination [[buffer(1)]],
                    constant float4 *weights [[buffer(2)]],
                    constant uint &taps [[buffer(3)]],
                    uint index [[thread_position_in_grid]]) {
    float4 sum = 0.0f;
    for (uint i = 0; i < taps; ++i) {
        sum += source[index + i] * weights[i];
    }
    destination[index] = sum;
}

kernel void cv_mixed(constant uint4 *table [[buffer(0)]],
                     device uint *destination [[buffer(1)]],
                     uint index [[thread_position_in_grid]]) {
    uint4 head = table[0];
    uint4 entry = table[(index ^ head.x) & 4095];
    destination[index] = (head.y ^ entry.x) + (entry.y ^ entry.z ^ entry.w);
}

kernel void cv_before(constant uint4 *table [[buffer(0)]],
                      device uint *destination [[buffer(1)]],
                      uint index [[thread_position_in_grid]]) {
    uint4 before = table[-1];
    uint4 first = table[0];
    destination[index] = fold(index ^ before.x, first);
}

struct Node {
    device const uint *words;
    uint count;
    uint pad;
};

kernel void cv_before_pointer(constant Node *nodes [[buffer(0)]],
                              device uint *destination [[buffer(1)]],
                              uint index [[thread_position_in_grid]]) {
    destination[index] = nodes[-1].words[index] + nodes[0].count;
}

struct Scale {
    uint mul;
    uint add;
};

kernel void cv_guarded(constant uint &count [[buffer(0)]],
                       constant Scale &scale [[buffer(1)]],
                       device uint *destination [[buffer(2)]],
                       uint index [[thread_position_in_grid]]) {
    if (index >= count) {
        return;
    }
    destination[index] = index * scale.mul + scale.add;
}

kernel void cv_select(constant uint4 *table [[buffer(0)]],
                      device uint *destination [[buffer(1)]],
                      uint index [[thread_position_in_grid]]) {
    constant uint4 *chosen = (index & 1) != 0 ? &table[3] : &table[7];
    uint4 e = *chosen;
    destination[index] = fold(index, e);
}

struct Big {
    uint4 v[160];
};

kernel void cv_copy(constant Big &big [[buffer(0)]],
                    device uint *destination [[buffer(1)]],
                    uint index [[thread_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Big shared;
    if (lane == 0) {
        shared = big;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 e = shared.v[index % 160];
    destination[index] = fold(index, e);
}

struct Narrow {
    half scale;
    ushort step;
    uint word;
    uchar byte;
    char low;
    short offset;
    bool flip;
    half2 pair;
    half3 lanes;
};

kernel void cv_narrow(constant Narrow &fields [[buffer(0)]],
                      constant ushort *table [[buffer(1)]],
                      device uint *destination [[buffer(2)]],
                      uint index [[thread_position_in_grid]]) {
    uint folded = index * uint(fields.step) + fields.word;
    folded = (folded ^ uint(fields.byte)) + uint(int(fields.low));
    folded = (folded ^ uint(int(fields.offset))) + uint(table[1]);
    folded = (folded ^ uint(table[4])) + uint(float(fields.scale) * 8.0f);
    folded = (folded ^ as_type<uint>(fields.pair)) + as_type<uint>(fields.lanes.xy);
    folded += uint(float(fields.lanes.z) * 8.0f);
    destination[index] = fields.flip ? ~folded : folded;
}
