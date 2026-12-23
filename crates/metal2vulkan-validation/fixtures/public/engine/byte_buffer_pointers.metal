// Owned fixture: pointers kept in a buffer of bytes, whose argument's alignment is 1, so it may be
// bound at any offset: the pointer at byte 6 of the argument is aligned to 8 where the buffer is
// bound at 2 past a multiple of 8. Each kernel also reaches the buffer by a single byte.
// - `byte_buffer_pointer_load`: out[i] is word i of the buffer whose address the bytes at 6 hold,
//   plus byte 0 of the argument.
// - `byte_buffer_pointer_store`: writes the address `held.p` holds, a pointer loaded from memory,
//   at byte 6 of the argument, and byte 0 of the argument.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct HeldPointer {
    device uint *p;
};

kernel void byte_buffer_pointer_load(device const uchar *blob [[buffer(0)]],
                                     device uint *out [[buffer(1)]],
                                     uint i [[thread_position_in_grid]]) {
    device const uint *words = *reinterpret_cast<device const uint *device const *>(blob + 6);
    out[i] = words[i] + blob[0];
}

kernel void byte_buffer_pointer_store(device uchar *blob [[buffer(0)]],
                                      device const HeldPointer &held [[buffer(1)]],
                                      uint i [[thread_position_in_grid]]) {
    *reinterpret_cast<device uint *device *>(blob + 6) = held.p + i;
    blob[0] = 0x5A;
}
