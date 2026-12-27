// Owned fixture: lanes of packed vectors of 8- and 16-bit numbers that the run picks, written,
// changed in place and read back, in device memory, in threadgroup memory and in a variable of the
// function's own. Metal's compiler states the whole vector's alignment on the access of each lane.
// Read by the conformance suite's `shader_words` family. Written for this repository.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

// Each packed vector starts at a multiple of 4.
struct Packed {
    uint head;
    packed_uchar4 bytes;
    packed_short2 shorts;
    packed_half4 halves;
    packed_char3 three;
    uchar alone;
    packed_ushort4 whole;
    packed_uchar2 last;
    uchar2 after;
};

// One lane of each packed vector, by the number `i`.
template <typename Place>
static void put(Place p, uint i, uint value) {
    p->bytes[i & 3] = uchar(value);
    p->shorts[i & 1] = short(value * 3);
    p->halves[i & 3] = half(value);
    p->three[i % 3] = char(value + 1);
    p->whole[i & 3] = ushort(value * 5);
    p->last[i & 1] = uchar(value + 2);
}

template <typename Place>
static void change(Place p, uint i, uint value) {
    p->bytes[i & 3] += uchar(value);
    p->shorts[i & 1] -= short(value);
    p->halves[i & 3] *= half(2);
    p->three[i % 3] ^= char(value);
    p->whole[i & 3] |= ushort(value);
    p->last[i & 1]++;
}

// Each thread has a record of its own.
kernel void pl_device(device Packed *records [[buffer(0)]], device uint *seen [[buffer(1)]],
                      constant uint *values [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device Packed *p = records + i;
    uint lane = values[i] & 3;
    put(p, lane, values[i]);
    change(p, lane, values[i + 1]);
    seen[i] = p->bytes[lane] + 256 * uint(p->whole[lane]);
}

// Four threads have a record, and each a lane of its vectors: they write into one word at once.
kernel void pl_threadgroup(device Packed *records [[buffer(0)]], constant uint *values [[buffer(2)]],
                           threadgroup Packed *held [[threadgroup(0)]],
                           uint i [[thread_index_in_threadgroup]]) {
    threadgroup uint *words = (threadgroup uint *)held;
    for (uint w = i; w < 4 * sizeof(Packed) / 4; w += 16) {
        words[w] = 0x01010101 * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup Packed *p = held + i / 4;
    p->bytes[i & 3] = uchar(values[i]);
    p->halves[i & 3] = half(values[i]);
    p->whole[i & 3] = ushort(values[i] * 5);
    if ((i & 3) < 2) {
        p->shorts[i & 1] = short(values[i] * 3);
        p->last[i & 1] = uchar(values[i] + 2);
    }
    if ((i & 3) < 3) {
        p->three[i & 3] = char(values[i] + 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p->bytes[i & 3] += uchar(i);
    p->halves[i & 3] *= half(2);
    p->whole[i & 3] |= ushort(i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *out = (device uint *)records;
    for (uint w = i; w < 4 * sizeof(Packed) / 4; w += 16) {
        out[w] = words[w];
    }
}

kernel void pl_own(device Packed *records [[buffer(0)]], constant uint *values [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    Packed own = {};
    for (uint n = 0; n < 4; n++) {
        put(&own, values[i + n] + n, values[i + n]);
        change(&own, values[i + n + 1], values[i + n]);
    }
    records[i] = own;
}
