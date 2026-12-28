// Owned fixture: kernels that write and read a box of texels of one level of one slice, face or plane
// of a texture of whole numbers, whatever view of whichever format is bound. Read by the conformance
// suite's `views_by_lot` family. Written for this repository.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

struct Box {
    uint2 origin;
    uint layer;
    uint level;
    // Of a write: the number its texels follow from, and the bits a channel holds. Of a read: the
    // words from one row to the next.
    uint number;
    uint mask;
};

static uint4 texel(constant Box &box, uint2 at) {
    uint4 lanes = uint4(0, 1, 2, 3);
    return ((box.number ^ (at.x * 0x9e3779b1)) + at.y * 40503 + lanes * 977) & box.mask;
}

static uint word(uint4 texel) { return texel.x + 31 * texel.y + 961 * texel.z + 29791 * texel.w; }

#define WRITES(name, type, ...)                                                                    \
    kernel void name(type<uint, access::write> to [[texture(0)]],                                  \
                     constant Box &box [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {      \
        uint2 place = box.origin + at;                                                             \
        to.write(texel(box, at), __VA_ARGS__);                                                     \
    }

#define READS(name, type, ...)                                                                     \
    kernel void name(type<uint, access::read> from [[texture(0)]],                                 \
                     constant Box &box [[buffer(0)]], device uint *into [[buffer(1)]],             \
                     uint2 at [[thread_position_in_grid]]) {                                       \
        uint2 place = box.origin + at;                                                             \
        into[at.y * box.number + at.x] = word(from.read(__VA_ARGS__));                             \
    }

WRITES(vl_write_image, texture2d, place, box.level)
WRITES(vl_write_array, texture2d_array, place, box.layer, box.level)
WRITES(vl_write_cube, texturecube, place, box.layer, box.level)
WRITES(vl_write_volume, texture3d, uint3(place, box.layer), box.level)
READS(vl_read_image, texture2d, place, box.level)
READS(vl_read_array, texture2d_array, place, box.layer, box.level)
READS(vl_read_cube, texturecube, place, box.layer, box.level)
READS(vl_read_volume, texture3d, uint3(place, box.layer), box.level)
