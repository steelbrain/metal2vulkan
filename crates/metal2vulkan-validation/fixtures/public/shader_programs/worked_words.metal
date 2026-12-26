// Words a kernel works out of function constants, stores through pointers it chooses, and reads
// behind barriers and beside an object of an argument buffer.
#include <metal_stdlib>
using namespace metal;

constant uint mask [[function_constant(0)]];
constant int low [[function_constant(1)]];
constant ushort few [[function_constant(2)]];
constant float part [[function_constant(3)]];

kernel void ww_constants(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[0] = popcount(mask);
    out[1] = reverse_bits(mask);
    out[2] = clz(mask);
    out[3] = ctz(mask);
    out[4] = uint(max(low, -3) - min(low, 9));
    out[5] = max(mask, 77u) ^ min(mask, 12345u);
    out[6] = uint(popcount(few)) | uint(reverse_bits(few)) << 16;
    out[7] = uint(abs(low)) + uint(absdiff(low, 40));
    out[8] = extract_bits(mask, 5, 11);
    out[9] = insert_bits(mask, uint(few), 8, 10);
    out[10] = rotate(mask, 7u);
    out[11] = as_type<uint>(floor(part) + fract(part) * 2);
    out[12] = as_type<uint>(clamp(part, -1.0f, 1.0f));
    out[13] = uint(mulhi(mask, 0x10001u)) + uint(low >> 2);
    out[14] = part > 1 ? select(1u, 2u, low < 0) : mask % 7;
    out[15] = i;
}

kernel void ww_stores(constant float *x [[buffer(0)]], constant uint *at [[buffer(1)]],
                      device float4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float parts[4] = {9, 9, 9, 9};
    int powers[4] = {9, 9, 9, 9};
    float cosines[4] = {9, 9, 9, 9};
    uint k = at[i] & 3;
    float left = modf(x[i], parts[k]);
    float half_of = frexp(x[i], powers[k]);
    float sine = sincos(x[8 + i], cosines[k]);
    out[4 * i] = float4(parts[0], parts[1], parts[2], parts[3]);
    out[4 * i + 1] = float4(powers[0], powers[1], powers[2], powers[3]);
    out[4 * i + 2] = float4(cosines[0], cosines[1], cosines[2], cosines[3]);
    out[4 * i + 3] = float4(left, half_of, sine, k);
}

kernel void ww_waits(constant uint &which [[buffer(0)]], constant uint &turns [[buffer(1)]],
                     device uint *out [[buffer(2)]], threadgroup uint *held [[threadgroup(0)]],
                     uint i [[thread_index_in_threadgroup]],
                     uint count [[threads_per_threadgroup]]) {
    uint sum = i;
    for (uint turn = 0; turn < turns; ++turn) {
        held[i] = sum;
        switch (which + turn) {
        case 0:
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sum += held[(i + 1) % count];
            break;
        case 1:
            held[i] *= 3;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sum ^= held[(i + 2) % count];
            break;
        case 2:
        case 5:
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sum += held[count - 1 - i] << 4;
            break;
        case 9:
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sum = held[i ^ 1];
            break;
        default:
            sum += 100;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[i] = sum;
}

struct Table {
    uint before[4];
    compute_pipeline_state held;
    uint after[4];
};

kernel void ww_beside(constant Table &table [[buffer(0)]], constant uint *at [[buffer(1)]],
                      device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint k = at[i] & 3;
    out[2 * i] = table.before[k];
    out[2 * i + 1] = table.after[k];
}

kernel void ww_either(constant Table &table [[buffer(0)]], constant uint *at [[buffer(1)]],
                      device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    constant uint *words = i & 1 ? table.after : table.before;
    out[i] = words[at[i] & 3];
}
