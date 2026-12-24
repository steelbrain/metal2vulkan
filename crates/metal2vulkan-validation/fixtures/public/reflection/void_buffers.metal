// Owned fixture: buffers of no pointee type (`void`), whose reflection Metal answers: a device and
// a constant one, and the same with an array of device ones as members of an argument buffer. MSL
// takes no array of buffers as an argument of its own. Written for this repository; no third-party
// source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct VoidMembers {
    device void *writes [[id(0)]];
    constant void *reads [[id(1)]];
    array<device void *, 2> pair [[id(2)]];
};

kernel void reflection_void_buffers(device void *writes [[buffer(0)]],
                                    constant void *reads [[buffer(1)]],
                                    constant VoidMembers &args [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]]) {
    device uint *out = static_cast<device uint *>(writes);
    constant uint *in = static_cast<constant uint *>(reads);
    out[tid] = in[tid] + static_cast<constant uint *>(args.reads)[tid];
    static_cast<device uint *>(args.writes)[tid] = tid;
    static_cast<device uint *>(args.pair[1])[tid] = tid;
}
