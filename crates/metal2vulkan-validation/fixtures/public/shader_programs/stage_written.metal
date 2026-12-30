// metal-std: metal4.0
//
// Owned fixture: draws and kernels that write, read back and count in textures, drawn by lot by
// scripts/drawn-programs/stage_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The two triangles that cover a target.
vertex float4 covers(uint v [[vertex_id]]) {
    return float4(float(v & 1u) * 2.0f - 1.0f, float(v >> 1u) * 2.0f - 1.0f, 0.0f, 1.0f);
}

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

struct written_0_0_held {
    array<texture2d_array<uint, access::read_write>, 2> t0;
};

fragment void written_0_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_0_0_held &held [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 29881u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[6] & 1u].write(uint4(uint(mix(h + 951u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    held.t0[0].fence();
    held.t0[1].fence();
    {
    uint owner = i, h = mix(owner * 29881u + in[1]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[5] & 1u].read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 25682u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[2] & 1u].write(uint4(uint(mix(h + 2642u)), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
}

struct written_0_1_held {
    array<texture2d_array<uint, access::read_write>, 2> t0;
};

fragment void written_0_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_0_1_held &held [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 29881u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[3] & 1u].read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 17589u + in[4]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[2] & 1u].read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 29881u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[7] & 1u].read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 29881u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[6] & 1u].read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 29881u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[1] & 1u].read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 64472u + in[3]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[3] & 1u].read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = group * 16u + (lane + 7u) % 16u, h = mix(owner * 56737u + in[1]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[2] & 1u].read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_0_seen_held {
    array<texture2d_array<uint, access::read>, 2> t0;
};

kernel void written_0_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_0_seen_held &held [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t0[0].read(uint2(at.xy), at.z);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = held.t0[1].read(uint2(at.xy), at.z, 0u);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
}

[[gnu::noinline]] static void written_1_f0(texture_buffer<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2894u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_1_f1(texture_buffer<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 4069u) % 4095u) - 2047), float(int(mix(h + 4070u) % 4095u) - 2047), float(int(mix(h + 4071u) % 4095u) - 2047), float(int(mix(h + 4072u) % 4095u) - 2047)), at.x);
}

static void written_1_f2(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2285u) % 65536u), uint(mix(h + 2286u) % 65536u), uint(mix(h + 2287u) % 65536u), uint(mix(h + 2288u) % 65536u)), uint3(at.xyz), 0u);
}

[[gnu::noinline]] static void written_1_f3(texture_buffer<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1327u) % 4095u) - 2047), float(int(mix(h + 1328u) % 4095u) - 2047), float(int(mix(h + 1329u) % 4095u) - 2047), float(int(mix(h + 1330u) % 4095u) - 2047)), at.x);
}

fragment void written_1_0(constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read_write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    texture_buffer<float, access::read_write> t2 [[texture(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 47894u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f0(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 54055u + in[4]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 644u) % 65536u), uint(mix(h + 645u) % 65536u), uint(mix(h + 646u) % 65536u), uint(mix(h + 647u) % 65536u)), ushort3(at.xyz), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 44179u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f1(t2, at, h, 0u); }
    }
}

fragment void written_1_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read_write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 53743u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2806u) >> 16;
    if (p < many) { t0.atomic_fetch_and(at.x, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 54055u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint3(at.xyz), lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
}

kernel void written_1_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    texture_buffer<float, access::read_write> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 29788u + in[7]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f2(t1, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 44179u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 1u] = word;
    }
}

fragment void written_1_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read_write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    texture_buffer<float, access::read_write> t2 [[texture(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 40054u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f3(t2, at, h, 0u); }
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 44179u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 53743u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 38920u + in[6]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(int(mix(h + 1319u) % 4095u) - 2047), float(int(mix(h + 1320u) % 4095u) - 2047), float(int(mix(h + 1321u) % 4095u) - 2047), float(int(mix(h + 1322u) % 4095u) - 2047)), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 17195u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2039u)), 0, 0, 0), at.x); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 47894u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 29788u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort3(at.xyz), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 65067u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 886u)), 0, 0, 0), at.x); }
    }
}

kernel void written_1_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read_write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 53743u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 54055u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort3(at.xyz), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_1_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read> t0 [[texture(0)]],
    texture3d<uint, access::read> t1 [[texture(1)]],
    texture_buffer<float, access::read> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = t0.read(at.x);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 240u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t1.read(ushort3(at.xyz), ushort(0u));
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 24u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 3u, p / 12u);
        auto got = t1.read(ushort3(at.xyz), ushort(1u));
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 128u, p / 128u % 1u, p / 128u);
        auto got = t2.read(at.x);
        hash2 = ((((hash2) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[640u + i] = hash2;
}

static void written_2_f0(texture1d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2483u)), 0, 0, 0), uint(at.x), at.z);
}

[[gnu::noinline]] static void written_2_f1(texture1d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2131u)), 0, 0, 0), ushort(at.x), ushort(at.z));
}

fragment void written_2_0(constant uint *in [[buffer(1)]],
    texture2d_array<int, access::read_write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 40501u + in[4]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(int4(int(int(mix(h + 81u) % 180001u) - 90000), int(int(mix(h + 82u) % 180001u) - 90000), int(int(mix(h + 83u) % 180001u) - 90000), int(int(mix(h + 84u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 23603u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f0(t1, at, h, 0u); }
    }
}

fragment void written_2_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::read_write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 43102u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 1627u) >> 16;
    if (p < many) { t1.atomic_fetch_max(at.x, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 40501u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z), ushort(lod));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 40501u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z), ushort(lod));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 38450u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z, lod);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 2u] = word;
    }
}

fragment void written_2_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::read_write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 18000u + in[3]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 3952u) >> 16;
    if (p < many) { t1.atomic_fetch_and(at.x, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 40501u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z), ushort(lod));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 3u] = word;
    }
}

fragment void written_2_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 18000u + in[3]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
}

fragment void written_2_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::read_write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 41290u + in[7]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 855u)), 0, 0, 0), ushort(at.x), ushort(at.z)); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 17362u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 1292u)), 0, 0, 0), uint(at.x), at.z); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 5455u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 3780u)), 0, 0, 0), uint(at.x), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 49829u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(int4(int(int(mix(h + 2169u) % 180001u) - 90000), int(int(mix(h + 2170u) % 180001u) - 90000), int(int(mix(h + 2171u) % 180001u) - 90000), int(int(mix(h + 2172u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(lod)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 15027u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(int4(int(int(mix(h + 3111u) % 180001u) - 90000), int(int(mix(h + 3112u) % 180001u) - 90000), int(int(mix(h + 3113u) % 180001u) - 90000), int(int(mix(h + 3114u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(lod)); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 29906u + in[7]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 60248u + in[3]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f1(t1, at, h, 0u); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 23603u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
}

fragment void written_2_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 40501u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z, lod);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_2_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::read> t0 [[texture(0)]],
    texture1d_array<uint, access::read> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t0.read(ushort2(at.xy), ushort(at.z), ushort(0u));
        hash0 = ((((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t0.read(uint2(at.xy), at.z, 1u);
        hash0 = ((((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 32u, p / 32u % 1u, p / 32u);
        auto got = t1.read(uint(at.x), at.z);
        hash1 = (hash1) * 31u + uint(got.x);
    }
    out[576u + i] = hash1;
}

[[gnu::noinline]] static void written_3_f0(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 3023u) % 256u) / 255.0f), half(float(mix(h + 3024u) % 256u) / 255.0f), half(float(mix(h + 3025u) % 256u) / 255.0f), half(float(mix(h + 3026u) % 256u) / 255.0f)), uint2(at.xy));
}

static void written_3_f1(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 2066u) % 256u) / 255.0f), half(float(mix(h + 2067u) % 256u) / 255.0f), half(float(mix(h + 2068u) % 256u) / 255.0f), half(float(mix(h + 2069u) % 256u) / 255.0f)), uint2(at.xy));
}

static void written_3_f2(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 182u) % 256u) / 255.0f), half(float(mix(h + 183u) % 256u) / 255.0f), half(float(mix(h + 184u) % 256u) / 255.0f), half(float(mix(h + 185u) % 256u) / 255.0f)), ushort2(at.xy), ushort(0u));
}

struct written_3_0_held {
    texture2d<float, access::read_write> t1;
    texture2d_array<uint, access::read_write> t2;
};

vertex void written_3_0(constant uint *in [[buffer(1)]],
    constant written_3_0_held &held [[buffer(2)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t3 [[texture(1)]],
    uint i [[vertex_id]]) {
    {
    uint owner = i, h = mix(owner * 48070u + in[6]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(mix(h + 365u) % 256u) / 255.0f), half(float(mix(h + 366u) % 256u) / 255.0f), half(float(mix(h + 367u) % 256u) / 255.0f), half(float(mix(h + 368u) % 256u) / 255.0f)), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 30956u + in[1]);
    uint3 size = uint3(16u, 12u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(float4(float(mix(h + 484u) % 256u) / 255.0f, float(mix(h + 485u) % 256u) / 255.0f, float(mix(h + 486u) % 256u) / 255.0f, float(mix(h + 487u) % 256u) / 255.0f), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 26799u + in[5]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(uint4(uint(mix(h + 692u)), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 16169u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 2177u)), 0, 0, 0), ushort(at.x), ushort(at.z)); }
    }
}

struct written_3_1_held {
    texture2d<float, access::read_write> t1;
    texture2d_array<uint, access::read_write> t2;
};

fragment void written_3_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_3_1_held &held [[buffer(2)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 26799u + in[5]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 14162u + in[5]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_3_f0(t0, at, h, 0u); }
    }
}

vertex void written_3_2(constant uint *in [[buffer(1)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    uint i [[vertex_id]]) {
    {
    uint owner = i, h = mix(owner * 51462u + in[0]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(mix(h + 3698u) % 256u) / 255.0f), half(float(mix(h + 3699u) % 256u) / 255.0f), half(float(mix(h + 3700u) % 256u) / 255.0f), half(float(mix(h + 3701u) % 256u) / 255.0f)), ushort2(at.xy), ushort(0u)); }
    }
}

fragment void written_3_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t3 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 55776u + in[7]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(mix(h + 281u) % 256u) / 255.0f), half(float(mix(h + 282u) % 256u) / 255.0f), half(float(mix(h + 283u) % 256u) / 255.0f), half(float(mix(h + 284u) % 256u) / 255.0f)), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 30725u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 30725u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
}

struct written_3_4_held {
    texture2d<float, access::read_write> t1;
    texture2d_array<uint, access::read_write> t2;
};

fragment void written_3_4(constant uint *in [[buffer(1)]],
    constant written_3_4_held &held [[buffer(2)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 19589u + in[2]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(mix(h + 544u) % 256u) / 255.0f), half(float(mix(h + 545u) % 256u) / 255.0f), half(float(mix(h + 546u) % 256u) / 255.0f), half(float(mix(h + 547u) % 256u) / 255.0f)), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 64740u + in[5]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(uint4(uint(mix(h + 2768u)), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
}

struct written_3_5_held {
    texture2d<float, access::read_write> t1;
    texture2d_array<uint, access::read_write> t2;
};

fragment void written_3_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_3_5_held &held [[buffer(2)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t3 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 16051u + in[1]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 16169u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 30956u + in[1]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(ushort2(at.xy), ushort(1u));
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 5393u + in[2]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_3_f1(t0, at, h, 0u); }
    }
}

struct written_3_6_held {
    texture2d<float, access::read_write> t1;
    texture2d_array<uint, access::read_write> t2;
};

kernel void written_3_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_3_6_held &held [[buffer(2)]],
    texture2d<half, access::write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t3 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 423u + in[4]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_3_f2(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 27655u + in[1]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(uint4(uint(mix(h + 3470u)), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 30956u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(uint2(at.xy), lod);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 30725u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_3_seen_held {
    texture2d<float, access::read> t1;
    texture2d_array<uint, access::read> t2;
};

kernel void written_3_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_3_seen_held &held [[buffer(2)]],
    texture2d<half, access::read> t0 [[texture(0)]],
    texture1d_array<uint, access::read> t3 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 90u; p += 64u) {
        uint3 at = uint3(p % 10u, p / 10u % 9u, p / 90u);
        auto got = t0.read(uint2(at.xy), 0u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 12u, p / 192u);
        auto got = held.t1.read(uint2(at.xy), 0u);
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = held.t1.read(uint2(at.xy), 1u);
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t2.read(ushort2(at.xy), ushort(at.z));
        hash2 = (hash2) * 31u + uint(got.x);
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 32u, p / 32u % 1u, p / 32u);
        auto got = t3.read(ushort(at.x), ushort(at.z));
        hash3 = (hash3) * 31u + uint(got.x);
    }
    out[704u + i] = hash3;
}

static void written_4_f0(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1236u) % 128u), float(mix(h + 1237u) % 128u), float(mix(h + 1238u) % 64u), 0), ushort2(at.xy));
}

[[gnu::noinline]] static void written_4_f1(texture_buffer<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2931u)), 0, 0, 0), at.x);
}

struct written_4_0_held {
    texture_buffer<uint, access::read_write> t2;
};

fragment void written_4_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_4_0_held &held [[buffer(2)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture2d<float, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 3504u + in[1]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_4_f0(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 20407u + in[2]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1574u) % 256u) / 255.0f, float(mix(h + 1575u) % 256u) / 255.0f, float(mix(h + 1576u) % 256u) / 255.0f, float(mix(h + 1577u) % 256u) / 255.0f), ushort2(at.xy), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 44799u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_4_f1(held.t2, at, h, 0u); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 20407u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), lod);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 0u] = word;
    }
    held.t2.fence();
    {
    uint owner = i, h = mix(owner * 44799u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 54022u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
}

struct written_4_1_held {
    texture_buffer<uint, access::read_write> t2;
};

fragment void written_4_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_4_1_held &held [[buffer(2)]],
    texture2d<float, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 4644u + in[1]);
    uint3 size = uint3(16u, 12u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), 0u);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 31198u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(uint4(uint(mix(h + 1429u)), 0, 0, 0), at.x); }
    }
    held.t2.fence();
    {
    uint owner = i, h = mix(owner * 22112u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(uint4(uint(mix(h + 576u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 4644u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), lod);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 4u] = word;
    }
    held.t2.fence();
    {
    uint owner = i, h = mix(owner * 44799u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
}

struct written_4_2_held {
    texture_buffer<uint, access::read_write> t2;
};

fragment void written_4_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_4_2_held &held [[buffer(2)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture2d<float, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 3354u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 648u) >> 16;
    if (p < many) { held.t2.atomic_fetch_min(at.x, uint4(more)); }
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 8922u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 699u) >> 16;
    if (p < many) { held.t2.atomic_fetch_min(at.x, uint4(more)); }
    }
    {
    uint owner = i, h = mix(owner * 32949u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 2144u) % 128u), float(mix(h + 2145u) % 128u), float(mix(h + 2146u) % 64u), 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 4644u + in[1]);
    uint3 size = uint3(16u, 12u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), 0u);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 6u] = word;
    }
}

fragment void written_4_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture2d<float, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 37562u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 1609u) % 128u), float(mix(h + 1610u) % 128u), float(mix(h + 1611u) % 64u), 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 4644u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), lod);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_4_seen_held {
    texture_buffer<uint, access::read> t2;
};

kernel void written_4_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_4_seen_held &held [[buffer(2)]],
    texture2d<float, access::read> t0 [[texture(0)]],
    texture2d<float, access::read> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t0.read(uint2(at.xy), 0u);
        hash0 = (((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 12u, p / 192u);
        auto got = t1.read(uint2(at.xy), 0u);
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t1.read(ushort2(at.xy), ushort(1u));
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = held.t2.read(at.x);
        hash2 = (hash2) * 31u + uint(got.x);
    }
    out[640u + i] = hash2;
}

[[gnu::noinline]] static void written_5_f0(texture3d<int, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 1855u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(lod));
}

static void written_5_f1(texturecube_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3980u) % 4095u) - 2047)), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u));
}

[[gnu::noinline]] static void written_5_f2(texturecube_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3092u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u);
}

vertex void written_5_0(constant uint *in [[buffer(1)]],
    texturecube_array<half, access::write> t0 [[texture(0)]],
    texture3d<int, access::read_write> t1 [[texture(1)]],
    texture1d_array<uint, access::read_write> t2 [[texture(2)]],
    texture_buffer<half, access::read_write> t3 [[texture(3)]],
    uint i [[vertex_id]]) {
    {
    uint owner = i, h = mix(owner * 21302u + in[5]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 889u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 59633u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f0(t1, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 29742u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3781u)), 0, 0, 0), uint(at.x), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 7419u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(half4(half(float(int(mix(h + 2789u) % 4095u) - 2047)), half(float(int(mix(h + 2790u) % 4095u) - 2047)), half(float(int(mix(h + 2791u) % 4095u) - 2047)), half(float(int(mix(h + 2792u) % 4095u) - 2047))), at.x); }
    }
}

fragment void written_5_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::write> t0 [[texture(0)]],
    texture3d<int, access::read_write> t1 [[texture(1)]],
    texture1d_array<uint, access::read_write> t2 [[texture(2)]],
    texture_buffer<half, access::read_write> t3 [[texture(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 13044u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 749u) >> 16;
    if (p < many) { t2.atomic_fetch_or(at.x, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 4u) % 16u, h = mix(owner * 7419u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 59633u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort3(at.xyz), ushort(lod));
        word = uint(int(got.x));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 59039u + in[6]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f1(t0, at, h, 0u); }
    }
}

fragment void written_5_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::write> t0 [[texture(0)]],
    texture3d<int, access::read_write> t1 [[texture(1)]],
    texture1d_array<uint, access::read_write> t2 [[texture(2)]],
    texture_buffer<half, access::read_write> t3 [[texture(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 29193u + in[2]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 52u) % 4095u) - 2047)), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 59633u + in[1]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint3(at.xyz), 0u);
        word = uint(int(got.x));
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 27737u + in[7]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 1913u) >> 16;
    if (p < many) { t2.atomic_fetch_xor(at.x, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 59633u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort3(at.xyz), ushort(lod));
        word = uint(int(got.x));
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 17186u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(half4(half(float(int(mix(h + 3258u) % 4095u) - 2047)), half(float(int(mix(h + 3259u) % 4095u) - 2047)), half(float(int(mix(h + 3260u) % 4095u) - 2047)), half(float(int(mix(h + 3261u) % 4095u) - 2047))), at.x); }
    }
}

kernel void written_5_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::write> t0 [[texture(0)]],
    texture3d<int, access::read_write> t1 [[texture(1)]],
    texture1d_array<uint, access::read_write> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 29742u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 52157u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2528u) >> 16;
    if (p < many && lod == 0) { t1.atomic_fetch_sub(ushort3(at.xyz), int4(int(more) - 32768)); }
    }
    {
    uint owner = i, h = mix(owner * 31990u + in[7]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 2204u) % 4095u) - 2047)), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
}

kernel void written_5_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t2 [[texture(2)]],
    texture_buffer<half, access::read_write> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 29466u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f2(t0, at, h, 0u); }
    }
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 36857u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 3933u) >> 16;
    if (p < many) { t2.atomic_fetch_max(at.x, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 65120u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
}

fragment void written_5_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::write> t0 [[texture(0)]],
    texture3d<int, access::read_write> t1 [[texture(1)]],
    texture1d_array<uint, access::read_write> t2 [[texture(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 29742u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 41917u + in[7]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 3520u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 59633u + in[1]);
    uint3 size = uint3(4u, 4u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint3(at.xyz), 1u);
        word = uint(int(got.x));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_5_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::read> t0 [[texture(0)]],
    texture3d<int, access::read> t1 [[texture(1)]],
    texture1d_array<uint, access::read> t2 [[texture(2)]],
    texture_buffer<half, access::read> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t0.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u));
        hash0 = (hash0) * 31u + uint(int(got.x));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t1.read(uint3(at.xyz), 0u);
        hash1 = (hash1) * 31u + uint(int(got.x));
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t1.read(uint3(at.xyz), 1u);
        hash1 = (hash1) * 31u + uint(int(got.x));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 32u, p / 32u % 1u, p / 32u);
        auto got = t2.read(ushort(at.x), ushort(at.z));
        hash2 = (hash2) * 31u + uint(got.x);
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 128u, p / 128u % 1u, p / 128u);
        auto got = t3.read(at.x);
        hash3 = ((((hash3) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[704u + i] = hash3;
}

static void written_6_f0(texture1d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2521u)), 0, 0, 0), uint(at.x), at.z);
}

fragment void written_6_0(constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 771u + in[5]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3115u)), 0, 0, 0), uint(at.x), at.z); }
    }
}

fragment void written_6_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 771u + in[5]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = group * 16u + (lane + 4u) % 16u, h = mix(owner * 771u + in[5]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
}

fragment void written_6_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 48253u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_6_f0(t0, at, h, 0u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 13664u + in[7]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
}

fragment void written_6_3(constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 45281u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 3421u) >> 16;
    if (p < many) { t0.atomic_fetch_sub(at.x, at.z, uint4(more)); }
    }
}

fragment void written_6_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 45281u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 45281u + in[4]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
}

fragment void written_6_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 13189u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2312u)), 0, 0, 0), ushort(at.x), ushort(at.z)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 29383u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
}

fragment void written_6_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 48253u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 13664u + in[7]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_6_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<uint, access::read> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 32u, p / 32u % 1u, p / 32u);
        auto got = t0.read(uint(at.x), at.z);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
}

[[gnu::noinline]] static void written_7_f0(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 4042u) % 65536u) / 65535.0f, float(mix(h + 4043u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy));
}

static void written_7_f1(texturecube_array<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 620u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u);
}

[[gnu::noinline]] static void written_7_f2(texturecube_array<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 2618u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u);
}

static void written_7_f3(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2862u) % 65536u) / 65535.0f, float(mix(h + 2863u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy));
}

static void written_7_f4(texturecube_array<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 88u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u);
}

[[gnu::noinline]] static void written_7_f5(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2950u) % 65536u) / 65535.0f, float(mix(h + 2951u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy));
}

vertex void written_7_0(constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texturecube<uint, access::read_write> t1 [[texture(1)]],
    texturecube_array<half, access::read_write> t2 [[texture(2)]],
    uint i [[vertex_id]]) {
    {
    uint owner = i, h = mix(owner * 7743u + in[0]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f0(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 13863u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 1659u) % 256u), uint(mix(h + 1660u) % 256u), uint(mix(h + 1661u) % 256u), uint(mix(h + 1662u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    {
    uint owner = i, h = mix(owner * 19467u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f1(t2, at, h, 0u); }
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 39762u + in[7]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f2(t2, at, h, 0u); }
    }
}

vertex void written_7_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube_array<half, access::read_write> t2 [[texture(2)]],
    uint i [[vertex_id]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 35516u + in[7]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u), ushort(0u));
        word = uint(int(got.x));
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 19467u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z % 6u, at.z / 6u, 0u);
        word = uint(int(got.x));
    }
    out[i * 8u + 1u] = word;
    }
}

fragment void written_7_2(constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texturecube_array<half, access::read_write> t2 [[texture(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 265u + in[5]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(half4(half(float(int(mix(h + 2982u) % 4095u) - 2047)), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
    {
    uint owner = i, h = mix(owner * 47806u + in[3]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 272u) % 65536u) / 65535.0f, float(mix(h + 273u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
}

fragment void written_7_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texturecube<uint, access::read_write> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 10217u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 3319u) % 65536u) / 65535.0f, float(mix(h + 3320u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 13863u + in[6]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 2u] = word;
    }
}

fragment void written_7_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texturecube_array<half, access::read_write> t2 [[texture(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 42173u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f3(t0, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 19467u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u), ushort(0u));
        word = uint(int(got.x));
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 975u + in[2]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 265u + in[5]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 5u] = word;
    }
}

kernel void written_7_5(constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texturecube<uint, access::read_write> t1 [[texture(1)]],
    texturecube_array<half, access::read_write> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 64447u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(half4(half(float(int(mix(h + 446u) % 4095u) - 2047)), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
    {
    uint owner = i, h = mix(owner * 5625u + in[6]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 609u) % 256u), uint(mix(h + 610u) % 256u), uint(mix(h + 611u) % 256u), uint(mix(h + 612u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 16605u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 1321u) % 65536u) / 65535.0f, float(mix(h + 1322u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
}

fragment void written_7_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texturecube<uint, access::read_write> t1 [[texture(1)]],
    texturecube_array<half, access::read_write> t2 [[texture(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 13863u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 51538u + in[1]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f4(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 28692u + in[1]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f5(t0, at, h, 0u); }
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 19467u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u));
        word = uint(int(got.x));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_7_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::read> t0 [[texture(0)]],
    texturecube<uint, access::read> t1 [[texture(1)]],
    texturecube_array<half, access::read> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 9u, p / 72u);
        auto got = t0.read(uint2(at.xy));
        hash0 = ((hash0) * 31u + uint(int(round(float(got.x) * 65535.0f)))) * 31u + uint(int(round(float(got.y) * 65535.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 384u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t1.read(uint2(at.xy), at.z % 6u, 0u);
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t1.read(uint2(at.xy), at.z % 6u, 1u);
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t2.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    out[640u + i] = hash2;
}

static void written_8_f0(texturecube<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3818u) % 256u), uint(mix(h + 3819u) % 256u), uint(mix(h + 3820u) % 256u), uint(mix(h + 3821u) % 256u)), uint2(at.xy), at.z % 6u, lod);
}

[[gnu::noinline]] static void written_8_f1(texturecube<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1278u) % 256u), uint(mix(h + 1279u) % 256u), uint(mix(h + 1280u) % 256u), uint(mix(h + 1281u) % 256u)), uint2(at.xy), at.z % 6u, lod);
}

fragment void written_8_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 54921u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2203u) % 256u), uint(mix(h + 2204u) % 256u), uint(mix(h + 2205u) % 256u), uint(mix(h + 2206u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 33792u + in[3]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z % 6u), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
}

fragment void written_8_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 54921u + in[7]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z % 6u, 0u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 1u] = word;
    }
}

fragment void written_8_2(constant uint *in [[buffer(1)]],
    texturecube<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 17818u + in[5]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3906u) % 256u), uint(mix(h + 3907u) % 256u), uint(mix(h + 3908u) % 256u), uint(mix(h + 3909u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(0u)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 15166u + in[4]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 1510u) % 256u), uint(mix(h + 1511u) % 256u), uint(mix(h + 1512u) % 256u), uint(mix(h + 1513u) % 256u)), uint2(at.xy), at.z % 6u, 1u); }
    }
}

fragment void written_8_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 54921u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 54921u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 27722u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z % 6u, lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 4u] = word;
    }
}

fragment void written_8_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 54145u + in[2]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 1669u) % 256u), uint(mix(h + 1670u) % 256u), uint(mix(h + 1671u) % 256u), uint(mix(h + 1672u) % 256u)), uint2(at.xy), at.z % 6u, 0u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 4918u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f0(t0, at, h, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 40203u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3355u) % 256u), uint(mix(h + 3356u) % 256u), uint(mix(h + 3357u) % 256u), uint(mix(h + 3358u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 65176u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2198u) % 256u), uint(mix(h + 2199u) % 256u), uint(mix(h + 2200u) % 256u), uint(mix(h + 2201u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 4918u + in[4]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z % 6u, 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 4088u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f1(t0, at, h, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 54145u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z % 6u, lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 15166u + in[4]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z % 6u, 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_8_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texturecube<uint, access::read> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 384u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t0.read(ushort2(at.xy), ushort(at.z % 6u), ushort(0u));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t0.read(ushort2(at.xy), ushort(at.z % 6u), ushort(1u));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[512u + i] = hash0;
}

[[gnu::noinline]] static void written_9_f0(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 194u) % 256u), 0, 0, 0), uint2(at.xy), at.z, 0u);
}

[[gnu::noinline]] static void written_9_f1(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 2928u) % 4095u) - 2047)), half(float(int(mix(h + 2929u) % 4095u) - 2047)), half(float(int(mix(h + 2930u) % 4095u) - 2047)), half(float(int(mix(h + 2931u) % 4095u) - 2047))), ushort2(at.xy));
}

vertex void written_9_0(constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    texture2d<half, access::read_write> t2 [[texture(2)]],
    array<texture2d_array<uint, access::read_write>, 2> t3 [[texture(3)]],
    uint i [[vertex_id]]) {
    {
    uint owner = i, h = mix(owner * 31095u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 534u) % 1024u) / 1023.0f, float(mix(h + 535u) % 1024u) / 1023.0f, float(mix(h + 536u) % 1024u) / 1023.0f, float(mix(h + 537u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 12834u + in[6]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 678u) % 65536u), uint(mix(h + 679u) % 65536u), uint(mix(h + 680u) % 65536u), uint(mix(h + 681u) % 65536u)), uint3(at.xyz), 1u); }
    }
    {
    uint owner = i, h = mix(owner * 1088u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(half4(half(float(int(mix(h + 3594u) % 4095u) - 2047)), half(float(int(mix(h + 3595u) % 4095u) - 2047)), half(float(int(mix(h + 3596u) % 4095u) - 2047)), half(float(int(mix(h + 3597u) % 4095u) - 2047))), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 18652u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_9_f0(t3[in[4] & 1u], at, h, 0u); }
    }
}

kernel void written_9_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 12834u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint3(at.xyz), lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 12834u + in[6]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort3(at.xyz), ushort(0u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 1u] = word;
    }
}

kernel void written_9_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    texture2d<half, access::read_write> t2 [[texture(2)]],
    array<texture2d_array<uint, access::read_write>, 2> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 30778u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 3506u) % 65536u), uint(mix(h + 3507u) % 65536u), uint(mix(h + 3508u) % 65536u), uint(mix(h + 3509u) % 65536u)), uint3(at.xyz), lod); }
    }
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 18652u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3[in[4] & 1u].read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 18652u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3[in[7] & 1u].read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 41078u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 1477u) % 1024u) / 1023.0f, float(mix(h + 1478u) % 1024u) / 1023.0f, float(mix(h + 1479u) % 1024u) / 1023.0f, float(mix(h + 1480u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 30509u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 12669u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_9_f1(t2, at, h, 0u); }
    }
}

kernel void written_9_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture3d<uint, access::read_write> t1 [[texture(1)]],
    texture2d<half, access::read_write> t2 [[texture(2)]],
    array<texture2d_array<uint, access::read_write>, 2> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 12669u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 12834u + in[6]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint3(at.xyz), 0u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 58891u + in[6]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 2378u) % 1024u) / 1023.0f, float(mix(h + 2379u) % 1024u) / 1023.0f, float(mix(h + 2380u) % 1024u) / 1023.0f, float(mix(h + 2381u) % 4u) / 3.0f), uint2(at.xy), 1u); }
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 171u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3[in[3] & 1u].read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_9_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::read> t0 [[texture(0)]],
    texture3d<uint, access::read> t1 [[texture(1)]],
    texture2d<half, access::read> t2 [[texture(2)]],
    array<texture2d_array<uint, access::read>, 2> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t0.read(uint2(at.xy), 0u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 30u; p += 64u) {
        uint3 at = uint3(p % 6u, p / 6u % 5u, p / 30u);
        auto got = t0.read(uint2(at.xy), 1u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 240u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t1.read(ushort3(at.xyz), ushort(0u));
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 24u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 3u, p / 12u);
        auto got = t1.read(uint3(at.xyz), 1u);
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 9u, p / 9u % 8u, p / 72u);
        auto got = t2.read(uint2(at.xy));
        hash2 = ((((hash2) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t3[0].read(uint2(at.xy), at.z);
        hash3 = (hash3) * 31u + uint(got.x);
    }
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t3[1].read(ushort2(at.xy), ushort(at.z));
        hash3 = (hash3) * 31u + uint(got.x);
    }
    out[704u + i] = hash3;
}

static void written_10_f0(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3756u) % 65536u), uint(mix(h + 3757u) % 65536u), uint(mix(h + 3758u) % 65536u), uint(mix(h + 3759u) % 65536u)), uint3(at.xyz), lod);
}

fragment void written_10_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 45402u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 927u) % 65536u), uint(mix(h + 928u) % 65536u), uint(mix(h + 929u) % 65536u), uint(mix(h + 930u) % 65536u)), uint3(at.xyz), lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 45402u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 50099u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2671u) % 65536u), uint(mix(h + 2672u) % 65536u), uint(mix(h + 2673u) % 65536u), uint(mix(h + 2674u) % 65536u)), ushort3(at.xyz), ushort(lod)); }
    }
}

fragment void written_10_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 45402u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint3(at.xyz), 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 50099u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint3(at.xyz), lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 50099u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint3(at.xyz), lod);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 3u] = word;
    }
}

fragment void written_10_2(constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 5698u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 1865u) % 65536u), uint(mix(h + 1866u) % 65536u), uint(mix(h + 1867u) % 65536u), uint(mix(h + 1868u) % 65536u)), uint3(at.xyz), lod); }
    }
}

fragment void written_10_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 38074u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 4u] = word;
    }
}

fragment void written_10_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 37339u + in[4]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3594u) % 65536u), uint(mix(h + 3595u) % 65536u), uint(mix(h + 3596u) % 65536u), uint(mix(h + 3597u) % 65536u)), ushort3(at.xyz), ushort(0u)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 45402u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 29649u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_10_f0(t0, at, h, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 41976u + in[6]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3452u) % 65536u), uint(mix(h + 3453u) % 65536u), uint(mix(h + 3454u) % 65536u), uint(mix(h + 3455u) % 65536u)), ushort3(at.xyz), ushort(1u)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 24077u + in[3]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2506u) % 65536u), uint(mix(h + 2507u) % 65536u), uint(mix(h + 2508u) % 65536u), uint(mix(h + 2509u) % 65536u)), uint3(at.xyz), 0u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 49066u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 77u) % 65536u), uint(mix(h + 78u) % 65536u), uint(mix(h + 79u) % 65536u), uint(mix(h + 80u) % 65536u)), uint3(at.xyz), lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 45402u + in[3]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint3(at.xyz), 0u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 37206u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2898u) % 65536u), uint(mix(h + 2899u) % 65536u), uint(mix(h + 2900u) % 65536u), uint(mix(h + 2901u) % 65536u)), uint3(at.xyz), lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 5698u + in[0]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(0u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_10_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 240u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t0.read(ushort3(at.xyz), ushort(0u));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 24u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 3u, p / 12u);
        auto got = t0.read(uint3(at.xyz), 1u);
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[512u + i] = hash0;
}

static void written_11_f0(texture2d<int, access::write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 2546u) % 65536u) - 32768), 0, 0, 0), uint2(at.xy), lod);
}

static void written_11_f1(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 348u) % 65536u), uint(mix(h + 349u) % 65536u), uint(mix(h + 350u) % 65536u), uint(mix(h + 351u) % 65536u)), ushort3(at.xyz), ushort(lod));
}

static void written_11_f2(texture_buffer<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3708u) % 4095u) - 2047)), half(float(int(mix(h + 3709u) % 4095u) - 2047)), half(float(int(mix(h + 3710u) % 4095u) - 2047)), half(float(int(mix(h + 3711u) % 4095u) - 2047))), at.x);
}

static void written_11_f3(texture2d<int, access::write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 356u) % 65536u) - 32768), 0, 0, 0), uint2(at.xy), 0u);
}

struct written_11_0_held {
    array<texture2d<float, access::write>, 2> t0;
    texture3d<uint, access::read_write> t3;
};

vertex void written_11_0(constant uint *in [[buffer(1)]],
    constant written_11_0_held &held [[buffer(2)]],
    texture_buffer<half, access::read_write> t1 [[texture(0)]],
    texture2d<int, access::write> t2 [[texture(1)]],
    uint i [[vertex_id]]) {
    {
    uint owner = i, h = mix(owner * 27431u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[1] & 1u].write(float4(float(mix(h + 2473u) % 1024u) / 1023.0f, float(mix(h + 2474u) % 1024u) / 1023.0f, float(mix(h + 2475u) % 1024u) / 1023.0f, float(mix(h + 2476u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 764u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 2687u) % 4095u) - 2047)), half(float(int(mix(h + 2688u) % 4095u) - 2047)), half(float(int(mix(h + 2689u) % 4095u) - 2047)), half(float(int(mix(h + 2690u) % 4095u) - 2047))), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 29249u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f0(t2, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 4219u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f1(held.t3, at, h, lod); }
    }
}

struct written_11_1_held {
    array<texture2d<float, access::write>, 2> t0;
    texture3d<uint, access::read_write> t3;
};

fragment void written_11_1(constant uint *in [[buffer(1)]],
    constant written_11_1_held &held [[buffer(2)]],
    texture2d<int, access::write> t2 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
    uint owner = i, h = mix(owner * 8754u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[2] & 1u].write(float4(float(mix(h + 1262u) % 128u), float(mix(h + 1263u) % 128u), float(mix(h + 1264u) % 64u), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 45612u + in[0]);
    uint3 size = uint3(8u, 4u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(int4(int(int(mix(h + 2928u) % 65536u) - 32768), 0, 0, 0), uint2(at.xy), 1u); }
    }
}

struct written_11_2_held {
    array<texture2d<float, access::write>, 2> t0;
    texture3d<uint, access::read_write> t3;
};

fragment void written_11_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_11_2_held &held [[buffer(2)]],
    texture_buffer<half, access::read_write> t1 [[texture(0)]],
    texture2d<int, access::write> t2 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 58176u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[3] & 1u].write(float4(float(mix(h + 1763u) % 1024u) / 1023.0f, float(mix(h + 1764u) % 1024u) / 1023.0f, float(mix(h + 1765u) % 1024u) / 1023.0f, float(mix(h + 1766u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 764u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 64412u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(int4(int(int(mix(h + 1160u) % 65536u) - 32768), 0, 0, 0), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 4219u + in[3]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t3.read(uint3(at.xyz), 0u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 4219u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t3.read(ushort3(at.xyz), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 47747u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f2(t1, at, h, 0u); }
    }
}

struct written_11_3_held {
    array<texture2d<float, access::write>, 2> t0;
    texture3d<uint, access::read_write> t3;
};

fragment void written_11_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_11_3_held &held [[buffer(2)]],
    texture_buffer<half, access::read_write> t1 [[texture(0)]],
    texture2d<int, access::write> t2 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    uint lane = i % 16u;
    uint group = i / 16u;
    {
    uint owner = i, h = mix(owner * 62634u + in[3]);
    uint3 size = uint3(16u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f3(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 4219u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t3.read(ushort3(at.xyz), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 4219u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t3.read(ushort3(at.xyz), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 764u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 4219u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t3.read(ushort3(at.xyz), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 47747u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_11_seen_held {
    array<texture2d<float, access::read>, 2> t0;
    texture3d<uint, access::read> t3;
};

kernel void written_11_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_11_seen_held &held [[buffer(2)]],
    texture_buffer<half, access::read> t1 [[texture(0)]],
    texture2d<int, access::read> t2 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = held.t0[0].read(uint2(at.xy));
        hash0 = (((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = held.t0[1].read(uint2(at.xy), 0u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 30u; p += 64u) {
        uint3 at = uint3(p % 6u, p / 6u % 5u, p / 30u);
        auto got = held.t0[1].read(ushort2(at.xy), ushort(1u));
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 128u, p / 128u % 1u, p / 128u);
        auto got = t1.read(at.x);
        hash1 = ((((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 8u, p / 128u);
        auto got = t2.read(uint2(at.xy), 0u);
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t2.read(ushort2(at.xy), ushort(1u));
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 240u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = held.t3.read(uint3(at.xyz), 0u);
        hash3 = ((((hash3) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 24u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 3u, p / 12u);
        auto got = held.t3.read(uint3(at.xyz), 1u);
        hash3 = ((((hash3) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[704u + i] = hash3;
}
