// Owned fixture: the bits of a thread pointer as an integer that passes through device memory, where
// `pooled_cells`' `pooled_spill` puts them back untouched. Eight threads in one threadgroup, over
// `in[i] = i + 0.5`; `spill` holds four ulongs a thread, written and read back as volatile.
//
// `thread_bits_moved`: vals[k] = in[t] + k, and s = t & 1. Words [0] the float at the bits of
// &vals[s] plus 4, vals[s + 1]; [1] vals[s + 1] after a write of +100 through that pointer; [2] 1
// where it equals &vals[s + 1]; [3] the bits of &vals[3] less those of &vals[0], 12; [4] 1 where the
// bits of a float4 variable's address are a multiple of 16; [5] 1 where the bits of a pointer that is
// null for t < 4 are 0; [6] what that pointer, made again from its bits, reads: vals[2], or -1 where
// it is null; [7] vals[s].
//
// `thread_bits_wild`: a thread pointer made of whatever `wild[t]` holds, read (word [0]) and then
// written with 7, beside vals (words [1..4], after the write), whose address went to `spill`. Metal
// defines no such pointer, so this kernel is for our own check alone that no value reaches past the
// thread's own memory: it never runs on Metal.
//
// Each array is declared ahead of its switch's only label (on t >> 31, zero for every thread), so
// every path into the switch bypasses its declaration and Clang emits no lifetime markers for it
// (as in generic_pointers.metal).
#include <metal_stdlib>
using namespace metal;

static ulong bits_of(thread const void *p) {
    return reinterpret_cast<ulong>(p);
}

kernel void thread_bits_moved(device float *out [[buffer(0)]],
                              device const float *in [[buffer(1)]],
                              volatile device ulong *spill [[buffer(2)]],
                              uint t [[thread_position_in_grid]]) {
    switch (t >> 31) {
        float vals[4];
        float4 wide[2];
    default:
        for (int k = 0; k < 4; k++)
            vals[k] = in[t] + float(k);
        wide[0] = float4(in[t]);
        wide[1] = float4(in[t + 1]);
        volatile device ulong *s = spill + 4 * t;
        device float *o = out + 8 * t;
        uint n = t & 1;
        bool none = in[t] < 4.0f;
        s[0] = bits_of(&vals[n]) + 4;
        s[1] = bits_of(&vals[3]) - bits_of(&vals[0]);
        s[2] = bits_of(&wide[n]);
        s[3] = bits_of(none ? nullptr : &vals[2]);
        thread float *p = reinterpret_cast<thread float *>(s[0]);
        o[0] = *p;
        *p += 100.0f;
        o[1] = vals[n + 1];
        o[2] = p == &vals[n + 1] ? 1.0f : 0.0f;
        o[3] = float(uint(s[1]));
        o[4] = (s[2] & 15) == 0 ? 1.0f : 0.0f;
        ulong last = s[3];
        o[5] = last == 0 ? 1.0f : 0.0f;
        thread float *q = reinterpret_cast<thread float *>(last);
        o[6] = q == nullptr ? -1.0f : *q;
        o[7] = vals[n] + wide[n].x - wide[n].y;
    }
}

kernel void thread_bits_wild(device float *out [[buffer(0)]],
                             device const float *in [[buffer(1)]],
                             volatile device ulong *spill [[buffer(2)]],
                             device const ulong *wild [[buffer(3)]],
                             uint t [[thread_position_in_grid]]) {
    switch (t >> 31) {
        float vals[4];
    default:
        for (int k = 0; k < 4; k++)
            vals[k] = in[t] + float(k);
        spill[4 * t] = bits_of(&vals[t & 3]);
        thread float *p = reinterpret_cast<thread float *>(wild[t]);
        device float *o = out + 8 * t;
        o[0] = *p;
        *p = 7.0f;
        for (int k = 0; k < 4; k++)
            o[k + 1] = vals[k];
    }
}
