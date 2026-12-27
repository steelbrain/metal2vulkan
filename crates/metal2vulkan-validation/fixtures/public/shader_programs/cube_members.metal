// Owned fixture: cubes and cube arrays of an argument buffer written, read and written, and read, each
// texel by its face. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <access A> struct Boxes {
    texturecube<uint, A> one;
    texturecube_array<uint, A> two;
};

// Every texel of the cube and of the two cubes of the array, each its own number.
kernel void faces_written(constant Boxes<access::write> &boxes [[buffer(1)]], uint3 at [[thread_position_in_grid]]) {
    uint number = at.x + 8 * at.y + 64 * at.z;
    boxes.two.write(uint4(1000 + number), at.xy, at.z % 6, at.z / 6);
    if (at.z < 6) boxes.one.write(uint4(number), at.xy, at.z);
}

// Each texel changed where it is.
kernel void faces_changed(constant Boxes<access::read_write> &boxes [[buffer(1)]], uint3 at [[thread_position_in_grid]]) {
    uint2 xy = at.xy;
    uint face = at.z % 6;
    boxes.two.write(boxes.two.read(xy, face, at.z / 6) * 2 + 1, xy, face, at.z / 6);
    if (at.z < 6) boxes.one.write(boxes.one.read(xy, face) * 3, xy, face);
}

// Each texel read through a cube a program may only read.
kernel void faces_read(constant Boxes<access::read> &boxes [[buffer(1)]], device uint *out [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
    uint number = at.x + 8 * at.y + 64 * at.z;
    out[number] = boxes.two.read(at.xy, at.z % 6, at.z / 6).x;
    if (at.z < 6) out[768 + number] = boxes.one.read(at.xy, at.z).x;
}
