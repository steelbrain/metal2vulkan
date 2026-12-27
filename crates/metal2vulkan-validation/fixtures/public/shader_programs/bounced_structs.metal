// Owned fixture: visible functions that return structures, called through a table and by reference, in a
// library with two structures of the same members under two names. Read by the conformance suite's
// `linked_functions` family. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Ray {
    uint3 at;
    uint far;
};

struct Hit {
    uint3 at;
    uint far;
};

using Bounce = Hit(Ray);

[[visible]] Ray rs_aimed(uint a, uint b) { return Ray{uint3(a, b, a + b), a * b + 1}; }
[[visible]] Hit rs_twice(Ray ray) { return Hit{ray.at * 2, ray.far + 5}; }
[[visible]] Hit rs_thrice(Ray ray) { return Hit{ray.at.zxy * 3, ray.far + ray.at.x}; }

// Entries 0 and 1 of the table take a ray and return a hit.
kernel void bounced_structs(device uint *out [[buffer(0)]],
                             visible_function_table<Bounce> table [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    Ray ray = rs_aimed(tid + 1, 7);
    Hit hit = table[tid & 1](ray);
    hit = table[(tid >> 1) & 1](Ray{hit.at + 1, hit.far});
    ray = rs_aimed(hit.at.z, hit.far);
    out[tid] = hit.at.x + 100 * hit.at.y + 10000 * hit.at.z + 1000000 * (hit.far + ray.at.z);
}
