// Owned fixture: atomics, reads and level counts of textures an argument buffer holds, and a
// nearest pixel sampler's run-time offsets. Read by the conformance suite's `shader_programs`
// family. Written for this repository; no third-party source.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

struct Updated {
    texture2d_array<uint, access::read_write> stacked;
    texture2d_array<int, access::read_write> stacked_signed;
    texture_buffer<uint, access::read_write> line;
};

// Four threads meet at each texel of slice 1, whose minimum and maximum no order moves. Slice 0
// takes each texel's own plus one from the first 16 threads.
kernel void th_least(constant Updated &r [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint2 at = uint2(i & 3, i >> 2 & 3);
    r.stacked.atomic_fetch_min(at, 1, uint4(i * 0x9e3779b1u));
    r.stacked_signed.atomic_fetch_max(at, 1, int4(int(i * 0x9e3779b1u)));
    if (i < 16) {
        uint4 held = r.stacked.read(at, 0);
        r.stacked.write(held + 1, at, 0);
    }
}

// Every texel of both textures.
kernel void th_read_back(constant Updated &r [[buffer(0)]], device uint2 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < 32) {
        uint2 at = uint2(i & 3, i >> 2 & 3);
        out[i] = uint2(r.stacked.read(at, i >> 4).x, uint(r.stacked_signed.read(at, i >> 4).x));
    }
}

// A texel read, changed by an atomic and read again by one thread.
kernel void th_read_again(constant Updated &r [[buffer(0)]], device uint2 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    uint before = r.line.read(i & 31).x;
    if (i < 32) {
        r.line.atomic_fetch_add(i, uint4(1));
        r.line.fence();
    }
    out[i] = uint2(before, r.line.read(i & 31).x);
}

struct Counted {
    texture2d<uint, access::read_write> flat_one;
    texture2d_array<uint, access::read_write> stacked;
    texture3d<uint, access::read_write> deep;
};

kernel void th_levels(constant Counted &r [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[0] = r.flat_one.get_num_mip_levels();
    out[1] = r.stacked.get_num_mip_levels();
    out[2] = r.deep.get_num_mip_levels();
}

// Texels around a position by an offset only the run knows, past the texture's edges too.
kernel void th_offsets(texture2d<float> t [[texture(0)]], constant int2 *offsets [[buffer(0)]],
                       device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler s(coord::pixel, filter::nearest, address::clamp_to_zero);
    float4 sum = 0.0f;
    for (int y = offsets[0].y; y < offsets[1].y; ++y) {
        for (int x = offsets[0].x; x < offsets[1].x; ++x) {
            sum = sum * 2.0f + t.sample(s, float2(float(i & 3) - 0.25f, float(i >> 2) + 0.5f), int2(x, y));
        }
    }
    out[i] = sum;
}
