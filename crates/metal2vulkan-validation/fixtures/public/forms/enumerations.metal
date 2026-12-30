// Enumerations as the element of a buffer and of threadgroup memory, as a member and as a struct's
// array: the module and its metadata state the number each is made of, never the enumeration.
#include <metal_stdlib>
using namespace metal;

enum Mode : uint { stays, turns, ends };

enum class Small : uchar { low = 3, high = 200 };

struct Step {
    Mode mode;
    Small small;
    Small last[3];
    uint own;
};

kernel void enumerations_read(constant Mode *modes [[buffer(0)]],
                              const device Small (&smalls [[buffer(1)]])[],
                              constant Step *steps [[buffer(2)]],
                              device uint4 *out [[buffer(3)]],
                              threadgroup Mode *shared [[threadgroup(0)]],
                              threadgroup Small (&bytes [[threadgroup(1)]])[4],
                              uint i [[thread_position_in_threadgroup]]) {
    shared[i] = modes[i] == turns ? ends : modes[i];
    bytes[i] = smalls[i] == Small::high ? Small::low : smalls[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = (i + 1) & 3;
    out[i] = uint4(shared[n] * 1000 + uint(bytes[n]), steps[i].mode, uint(steps[i].small) * 1000 + uint(steps[i].last[i % 3]), steps[i].own);
}
