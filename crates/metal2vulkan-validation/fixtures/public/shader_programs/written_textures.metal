// metal-std: metal4.0
//
// Owned fixture: kernels that write, read back and count in textures, drawn by lot by
// scripts/drawn-programs/written_textures.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

static void written_0_f0(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2489u) % 1024u), uint(mix(h + 2490u) % 1024u), uint(mix(h + 2491u) % 1024u), uint(mix(h + 2492u) % 4u)), uint2(at.xy));
}

struct written_0_held {
    texture2d<half, access::write> t1;
};

kernel void written_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_0_held &held [[buffer(2)]],
    array<texture2d<uint, access::write>, 2> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 58545u + in[6]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_0_f0(t0[in[0] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 38742u + in[1]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(mix(h + 126u) % 256u) / 255.0f), half(float(mix(h + 127u) % 256u) / 255.0f), half(float(mix(h + 128u) % 256u) / 255.0f), half(float(mix(h + 129u) % 256u) / 255.0f)), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 34579u + in[3]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[0] & 1u].write(uint4(uint(mix(h + 3847u) % 1024u), uint(mix(h + 3848u) % 1024u), uint(mix(h + 3849u) % 1024u), uint(mix(h + 3850u) % 4u)), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 60720u + in[0]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[4] & 1u].write(uint4(uint(mix(h + 3431u) % 1024u), uint(mix(h + 3432u) % 1024u), uint(mix(h + 3433u) % 1024u), uint(mix(h + 3434u) % 4u)), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 7923u + in[5]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(mix(h + 2080u) % 256u) / 255.0f), half(float(mix(h + 2081u) % 256u) / 255.0f), half(float(mix(h + 2082u) % 256u) / 255.0f), half(float(mix(h + 2083u) % 256u) / 255.0f)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 33115u + in[6]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(mix(h + 1968u) % 256u) / 255.0f), half(float(mix(h + 1969u) % 256u) / 255.0f), half(float(mix(h + 1970u) % 256u) / 255.0f), half(float(mix(h + 1971u) % 256u) / 255.0f)), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 35967u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[5] & 1u].write(uint4(uint(mix(h + 1798u)), uint(mix(h + 1799u)), 0, 0), uint2(at.xy)); }
    }
    out[i] = i;
}

struct written_0_seen_held {
    texture2d<half, access::read> t1;
};

kernel void written_0_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_0_seen_held &held [[buffer(2)]],
    array<texture2d<uint, access::read>, 2> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 64u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t0[0].read(ushort2(at.xy));
        hash0 = ((hash0) * 31u + uint(got.x)) * 31u + uint(got.y);
    }
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 8u, p / 96u);
        auto got = t0[1].read(uint2(at.xy));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 90u; p += 64u) {
        uint3 at = uint3(p % 10u, p / 10u % 9u, p / 90u);
        auto got = held.t1.read(ushort2(at.xy));
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[576u + i] = hash1;
}

static void written_1_f0(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1987u)), uint(mix(h + 1988u)), 0, 0), ushort2(at.xy));
}

static void written_1_f1(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3271u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_1_f2(texture2d<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1863u) % 140001u) - 70000), float(int(mix(h + 1864u) % 140001u) - 70000), float(int(mix(h + 1865u) % 140001u) - 70000), float(int(mix(h + 1866u) % 140001u) - 70000)), ushort2(at.xy));
}

[[gnu::noinline]] static void written_1_f3(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3021u)), 0, 0, 0), at.x);
}

static void written_1_f4(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3942u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_1_f5(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3686u)), 0, 0, 0), at.x);
}

static void written_1_f6(texture2d<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 2972u) % 1024u), ushort(mix(h + 2973u) % 1024u), ushort(mix(h + 2974u) % 1024u), ushort(mix(h + 2975u) % 4u)), uint2(at.xy), 0u);
}

static void written_1_f7(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1508u)), uint(mix(h + 1509u)), 0, 0), ushort2(at.xy));
}

static void written_1_f8(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 161u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_1_f9(texture2d<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 3674u) % 1024u), ushort(mix(h + 3675u) % 1024u), ushort(mix(h + 3676u) % 1024u), ushort(mix(h + 3677u) % 4u)), ushort2(at.xy), ushort(0u));
}

[[gnu::noinline]] static void written_1_f10(texture2d<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 316u) % 256u) / 255.0f, float(mix(h + 317u) % 256u) / 255.0f, float(mix(h + 318u) % 256u) / 255.0f, float(mix(h + 319u) % 256u) / 255.0f), uint2(at.xy), lod);
}

static void written_1_f11(texture2d<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 2509u) % 1024u), ushort(mix(h + 2510u) % 1024u), ushort(mix(h + 2511u) % 1024u), ushort(mix(h + 2512u) % 4u)), uint2(at.xy), 0u);
}

[[gnu::noinline]] static void written_1_f12(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2706u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_1_f13(texture2d<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 3422u) % 256u) / 255.0f, float(mix(h + 3423u) % 256u) / 255.0f, float(mix(h + 3424u) % 256u) / 255.0f, float(mix(h + 3425u) % 256u) / 255.0f), ushort2(at.xy), ushort(lod));
}

struct written_1_held {
    texture2d<uint, access::write> t1;
};

kernel void written_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_1_held &held [[buffer(2)]],
    array<texture2d<float, access::read_write>, 2> t0 [[texture(0)]],
    texture2d<ushort, access::write> t2 [[texture(2)]],
    texture_buffer<uint, access::write> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 33993u + in[3]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[2] & 1u].write(float4(float(int(mix(h + 3891u) % 140001u) - 70000), float(int(mix(h + 3892u) % 140001u) - 70000), float(int(mix(h + 3893u) % 140001u) - 70000), float(int(mix(h + 3894u) % 140001u) - 70000)), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 36334u + in[3]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f0(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 51541u + in[5]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 2458u) % 1024u), ushort(mix(h + 2459u) % 1024u), ushort(mix(h + 2460u) % 1024u), ushort(mix(h + 2461u) % 4u)), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 36095u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f1(t3, at, h, 0u); }
    }
    t0[0].fence();
    t0[1].fence();
    {
    uint owner = i, h = mix(owner * 955u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[7] & 1u].write(float4(float(mix(h + 3266u) % 256u) / 255.0f, float(mix(h + 3267u) % 256u) / 255.0f, float(mix(h + 3268u) % 256u) / 255.0f, float(mix(h + 3269u) % 256u) / 255.0f), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 43035u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f2(t0[in[2] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 52180u + in[3]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 446u) % 1024u), ushort(mix(h + 447u) % 1024u), ushort(mix(h + 448u) % 1024u), ushort(mix(h + 449u) % 4u)), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 53546u + in[0]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 74u)), uint(mix(h + 75u)), 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 44445u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 4002u)), uint(mix(h + 4003u)), 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 43243u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f3(t3, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 33993u + in[3]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[4] & 1u].read(uint2(at.xy), 1u);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 36748u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f4(t3, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 4u) % 16u, h = mix(owner * 955u + in[4]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[6] & 1u].read(uint2(at.xy), 1u);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 1u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 1128u + in[5]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f5(t3, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 22223u + in[6]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 1092u) % 1024u), ushort(mix(h + 1093u) % 1024u), ushort(mix(h + 1094u) % 1024u), ushort(mix(h + 1095u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 34900u + in[3]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f6(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 49750u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f7(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 38009u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f8(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 40317u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 2338u)), uint(mix(h + 2339u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 36992u + in[1]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f9(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 7544u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[6] & 1u].write(float4(float(mix(h + 664u) % 256u) / 255.0f, float(mix(h + 665u) % 256u) / 255.0f, float(mix(h + 666u) % 256u) / 255.0f, float(mix(h + 667u) % 256u) / 255.0f), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 6740u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 3304u)), uint(mix(h + 3305u)), 0, 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 13607u + in[5]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 112u) % 1024u), ushort(mix(h + 113u) % 1024u), ushort(mix(h + 114u) % 1024u), ushort(mix(h + 115u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 26120u + in[1]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 3742u) % 1024u), ushort(mix(h + 3743u) % 1024u), ushort(mix(h + 3744u) % 1024u), ushort(mix(h + 3745u) % 4u)), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 955u + in[4]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[7] & 1u].read(uint2(at.xy), 1u);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 13056u + in[3]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 334u)), uint(mix(h + 335u)), 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 955u + in[4]);
    uint3 size = uint3(16u, 12u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[6] & 1u].read(ushort2(at.xy), ushort(0u));
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 37946u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 1370u)), uint(mix(h + 1371u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 1336u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[3] & 1u].write(float4(float(mix(h + 2258u) % 256u) / 255.0f, float(mix(h + 2259u) % 256u) / 255.0f, float(mix(h + 2260u) % 256u) / 255.0f, float(mix(h + 2261u) % 256u) / 255.0f), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 30726u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f10(t0[in[7] & 1u], at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 20030u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 518u)), uint(mix(h + 519u)), 0, 0), uint2(at.xy), 0u); }
    }
    t0[0].fence();
    t0[1].fence();
    {
    uint owner = i, h = mix(owner * 1336u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[3] & 1u].read(uint2(at.xy), lod);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 50973u + in[1]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[4] & 1u].write(float4(float(mix(h + 3311u) % 256u) / 255.0f, float(mix(h + 3312u) % 256u) / 255.0f, float(mix(h + 3313u) % 256u) / 255.0f, float(mix(h + 3314u) % 256u) / 255.0f), ushort2(at.xy), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 713u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 703u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 23262u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 568u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 36968u + in[6]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f11(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 32446u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 2920u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 3159u + in[1]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 654u) % 1024u), ushort(mix(h + 655u) % 1024u), ushort(mix(h + 656u) % 1024u), ushort(mix(h + 657u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 48262u + in[7]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(ushort4(ushort(mix(h + 3508u) % 1024u), ushort(mix(h + 3509u) % 1024u), ushort(mix(h + 3510u) % 1024u), ushort(mix(h + 3511u) % 4u)), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 10210u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 892u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 55409u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 2148u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 955u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[2] & 1u].read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 61604u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 675u)), uint(mix(h + 676u)), 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 39367u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f12(t3, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 37951u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_1_f13(t0[in[7] & 1u], at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 20391u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 3241u)), uint(mix(h + 3242u)), 0, 0), uint2(at.xy)); }
    }
    t0[0].fence();
    t0[1].fence();
    {
    uint owner = i, h = mix(owner * 13424u + in[4]);
    uint3 size = uint3(16u, 12u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[6] & 1u].write(float4(float(mix(h + 484u) % 256u) / 255.0f, float(mix(h + 485u) % 256u) / 255.0f, float(mix(h + 486u) % 256u) / 255.0f, float(mix(h + 487u) % 256u) / 255.0f), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 37525u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(uint4(uint(mix(h + 2061u)), uint(mix(h + 2062u)), 0, 0), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 955u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[6] & 1u].read(uint2(at.xy), lod);
        word = (((uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 13364u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 2604u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 46671u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 1841u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 955u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[5] & 1u].read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_1_seen_held {
    texture2d<uint, access::read> t1;
};

kernel void written_1_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_1_seen_held &held [[buffer(2)]],
    array<texture2d<float, access::read>, 2> t0 [[texture(0)]],
    texture2d<ushort, access::read> t2 [[texture(2)]],
    texture_buffer<uint, access::read> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 64u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t0[0].read(uint2(at.xy));
        hash0 = ((((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 12u, p / 192u);
        auto got = t0[1].read(ushort2(at.xy), ushort(0u));
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t0[1].read(uint2(at.xy), 1u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 64u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t1.read(ushort2(at.xy));
        hash1 = ((hash1) * 31u + uint(got.x)) * 31u + uint(got.y);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 8u, p / 96u);
        auto got = t2.read(uint2(at.xy));
        hash2 = ((((hash2) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = t3.read(at.x);
        hash3 = (hash3) * 31u + uint(got.x);
    }
    out[704u + i] = hash3;
}

[[gnu::noinline]] static void written_2_f0(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3051u) % 65536u), uint(mix(h + 3052u) % 65536u), uint(mix(h + 3053u) % 65536u), uint(mix(h + 3054u) % 65536u)), ushort3(at.xyz), ushort(lod));
}

static void written_2_f1(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 3804u) % 128u)), half(float(mix(h + 3805u) % 128u)), half(float(mix(h + 3806u) % 64u)), 0), uint2(at.xy));
}

static void written_2_f2(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1403u) % 65536u), uint(mix(h + 1404u) % 65536u), uint(mix(h + 1405u) % 65536u), uint(mix(h + 1406u) % 65536u)), ushort3(at.xyz), ushort(lod));
}

[[gnu::noinline]] static void written_2_f3(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 3501u) % 128u)), half(float(mix(h + 3502u) % 128u)), half(float(mix(h + 3503u) % 64u)), 0), ushort2(at.xy));
}

[[gnu::noinline]] static void written_2_f4(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 519u) % 128u)), half(float(mix(h + 520u) % 128u)), half(float(mix(h + 521u) % 64u)), 0), uint2(at.xy));
}

[[gnu::noinline]] static void written_2_f5(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 1517u) % 128u)), half(float(mix(h + 1518u) % 128u)), half(float(mix(h + 1519u) % 64u)), 0), ushort2(at.xy));
}

[[gnu::noinline]] static void written_2_f6(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 2348u) % 256u) / 255.0f), half(float(mix(h + 2349u) % 256u) / 255.0f), half(float(mix(h + 2350u) % 256u) / 255.0f), half(float(mix(h + 2351u) % 256u) / 255.0f)), uint2(at.xy));
}

[[gnu::noinline]] static void written_2_f7(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2096u) % 65536u), uint(mix(h + 2097u) % 65536u), uint(mix(h + 2098u) % 65536u), uint(mix(h + 2099u) % 65536u)), ushort3(at.xyz), ushort(0u));
}

static void written_2_f8(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 3335u) % 128u)), half(float(mix(h + 3336u) % 128u)), half(float(mix(h + 3337u) % 64u)), 0), ushort2(at.xy));
}

kernel void written_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    texturecube_array<half, access::read_write> t1 [[texture(1)]],
    array<texture2d<half, access::write>, 2> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 30613u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f0(t0, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 28999u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 2078u) % 4095u) - 2047)), 0, 0, 0), uint2(at.xy), at.z % 6u, at.z / 6u); }
    }
    {
    uint owner = i, h = mix(owner * 39649u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[4] & 1u].write(half4(half(float(mix(h + 2164u) % 128u)), half(float(mix(h + 2165u) % 128u)), half(float(mix(h + 2166u) % 64u)), 0), uint2(at.xy), 0u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 59661u + in[5]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 691u) % 65536u), uint(mix(h + 692u) % 65536u), uint(mix(h + 693u) % 65536u), uint(mix(h + 694u) % 65536u)), ushort3(at.xyz), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 25727u + in[6]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[3] & 1u].write(half4(half(float(mix(h + 1981u) % 128u)), half(float(mix(h + 1982u) % 128u)), half(float(mix(h + 1983u) % 64u)), 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 46314u + in[3]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(0u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 28999u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 46314u + in[3]);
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
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 58581u + in[7]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[2] & 1u].write(half4(half(float(mix(h + 1269u) % 256u) / 255.0f), half(float(mix(h + 1270u) % 256u) / 255.0f), half(float(mix(h + 1271u) % 256u) / 255.0f), half(float(mix(h + 1272u) % 256u) / 255.0f)), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 26019u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f1(t2[in[3] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 44781u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f2(t0, at, h, lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 24766u + in[2]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3360u) % 65536u), uint(mix(h + 3361u) % 65536u), uint(mix(h + 3362u) % 65536u), uint(mix(h + 3363u) % 65536u)), ushort3(at.xyz), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 29603u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[3] & 1u].write(half4(half(float(mix(h + 2033u) % 128u)), half(float(mix(h + 2034u) % 128u)), half(float(mix(h + 2035u) % 64u)), 0), uint2(at.xy)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 56203u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3474u) % 65536u), uint(mix(h + 3475u) % 65536u), uint(mix(h + 3476u) % 65536u), uint(mix(h + 3477u) % 65536u)), ushort3(at.xyz), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 57674u + in[2]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 63u) % 4095u) - 2047)), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 24766u + in[2]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint3(at.xyz), 0u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 2806u + in[4]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[2] & 1u].write(half4(half(float(mix(h + 1772u) % 256u) / 255.0f), half(float(mix(h + 1773u) % 256u) / 255.0f), half(float(mix(h + 1774u) % 256u) / 255.0f), half(float(mix(h + 1775u) % 256u) / 255.0f)), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 46314u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 4u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 16085u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[3] & 1u].write(half4(half(float(mix(h + 1433u) % 128u)), half(float(mix(h + 1434u) % 128u)), half(float(mix(h + 1435u) % 64u)), 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 35265u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[6] & 1u].write(half4(half(float(mix(h + 3768u) % 128u)), half(float(mix(h + 3769u) % 128u)), half(float(mix(h + 3770u) % 64u)), 0), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 9897u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f3(t2[in[1] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 64533u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f4(t2[in[1] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 5923u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[4] & 1u].write(half4(half(float(mix(h + 352u) % 128u)), half(float(mix(h + 353u) % 128u)), half(float(mix(h + 354u) % 64u)), 0), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 17060u + in[6]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[2] & 1u].write(half4(half(float(mix(h + 3506u) % 256u) / 255.0f), half(float(mix(h + 3507u) % 256u) / 255.0f), half(float(mix(h + 3508u) % 256u) / 255.0f), half(float(mix(h + 3509u) % 256u) / 255.0f)), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 33379u + in[6]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[5] & 1u].write(half4(half(float(mix(h + 429u) % 256u) / 255.0f), half(float(mix(h + 430u) % 256u) / 255.0f), half(float(mix(h + 431u) % 256u) / 255.0f), half(float(mix(h + 432u) % 256u) / 255.0f)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 48705u + in[2]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f5(t2[in[4] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 27368u + in[4]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[5] & 1u].write(half4(half(float(mix(h + 1445u) % 256u) / 255.0f), half(float(mix(h + 1446u) % 256u) / 255.0f), half(float(mix(h + 1447u) % 256u) / 255.0f), half(float(mix(h + 1448u) % 256u) / 255.0f)), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 20783u + in[5]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f6(t2[in[2] & 1u], at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 5123u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 23697u + in[5]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[5] & 1u].write(half4(half(float(mix(h + 1260u) % 256u) / 255.0f), half(float(mix(h + 1261u) % 256u) / 255.0f), half(float(mix(h + 1262u) % 256u) / 255.0f), half(float(mix(h + 1263u) % 256u) / 255.0f)), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 45040u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[4] & 1u].write(half4(half(float(mix(h + 3715u) % 128u)), half(float(mix(h + 3716u) % 128u)), half(float(mix(h + 3717u) % 64u)), 0), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 46836u + in[1]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[4] & 1u].write(half4(half(float(mix(h + 1072u) % 128u)), half(float(mix(h + 1073u) % 128u)), half(float(mix(h + 1074u) % 64u)), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 52050u + in[3]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f7(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 28999u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 6u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 52309u + in[7]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_2_f8(t2[in[3] & 1u], at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 5123u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_2_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read> t0 [[texture(0)]],
    texturecube_array<half, access::read> t1 [[texture(1)]],
    array<texture2d<half, access::read>, 2> t2 [[texture(2)]],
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
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        hash1 = (hash1) * 31u + uint(int(got.x));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 90u; p += 64u) {
        uint3 at = uint3(p % 10u, p / 10u % 9u, p / 90u);
        auto got = t2[0].read(uint2(at.xy));
        hash2 = ((((hash2) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t2[1].read(ushort2(at.xy));
        hash2 = (((hash2) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    out[640u + i] = hash2;
}

[[gnu::noinline]] static void written_3_f0(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1869u) % 256u) / 255.0f, float(mix(h + 1870u) % 256u) / 255.0f, float(mix(h + 1871u) % 256u) / 255.0f, float(mix(h + 1872u) % 256u) / 255.0f), uint2(at.xy));
}

static void written_3_f1(texture2d_array<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3514u)), 0, 0, 0), uint2(at.xy), at.z);
}

static void written_3_f2(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2934u) % 65536u) / 65535.0f, float(mix(h + 2935u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u));
}

kernel void written_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<uint, access::write> t0 [[texture(0)]],
    texture2d<float, access::write> t1 [[texture(1)]],
    array<texture2d<float, access::write>, 2> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 36045u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2608u)), 0, 0, 0), uint2(at.xy), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 37088u + in[0]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1724u) % 65536u) / 65535.0f, float(mix(h + 1725u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 58901u + in[1]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2[in[0] & 1u].write(float4(float(mix(h + 3467u) % 256u) / 255.0f, float(mix(h + 3468u) % 256u) / 255.0f, float(mix(h + 3469u) % 256u) / 255.0f, float(mix(h + 3470u) % 256u) / 255.0f), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 50374u + in[5]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_3_f0(t2[in[7] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 53350u + in[4]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_3_f1(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 61542u + in[4]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 2832u) % 65536u) / 65535.0f, float(mix(h + 2833u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 54371u + in[7]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_3_f2(t1, at, h, 0u); }
    }
    out[i] = i;
}

kernel void written_3_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<uint, access::read> t0 [[texture(0)]],
    texture2d<float, access::read> t1 [[texture(1)]],
    array<texture2d<float, access::read>, 2> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t0.read(uint2(at.xy), at.z);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 9u, p / 72u);
        auto got = t1.read(uint2(at.xy), 0u);
        hash1 = ((hash1) * 31u + uint(int(round(float(got.x) * 65535.0f)))) * 31u + uint(int(round(float(got.y) * 65535.0f)));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t2[0].read(ushort2(at.xy), ushort(0u));
        hash2 = ((((hash2) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 30u; p += 64u) {
        uint3 at = uint3(p % 6u, p / 6u % 5u, p / 30u);
        auto got = t2[0].read(uint2(at.xy), 1u);
        hash2 = ((((hash2) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 90u; p += 64u) {
        uint3 at = uint3(p % 10u, p / 10u % 9u, p / 90u);
        auto got = t2[1].read(ushort2(at.xy));
        hash2 = ((((hash2) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    out[640u + i] = hash2;
}

struct written_4_held {
    texture2d<float, access::write> t1;
};

kernel void written_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_4_held &held [[buffer(2)]],
    texture2d<uint, access::write> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 63544u + in[1]);
    uint3 size = uint3(4u, 2u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 1719u)), 0, 0, 0), uint2(at.xy), 2u); }
    }
    {
    uint owner = i, h = mix(owner * 44863u + in[4]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(float4(float(int(mix(h + 1965u) % 4095u) - 2047), float(int(mix(h + 1966u) % 4095u) - 2047), float(int(mix(h + 1967u) % 4095u) - 2047), float(int(mix(h + 1968u) % 4095u) - 2047)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 29314u + in[4]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(float4(float(int(mix(h + 3708u) % 4095u) - 2047), float(int(mix(h + 3709u) % 4095u) - 2047), float(int(mix(h + 3710u) % 4095u) - 2047), float(int(mix(h + 3711u) % 4095u) - 2047)), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 9774u + in[6]);
    uint3 size = uint3(4u, 2u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 825u)), 0, 0, 0), uint2(at.xy), 2u); }
    }
    out[i] = i;
}

struct written_4_seen_held {
    texture2d<float, access::read> t1;
};

kernel void written_4_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_4_seen_held &held [[buffer(2)]],
    texture2d<uint, access::read> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 8u, p / 128u);
        auto got = t0.read(ushort2(at.xy), ushort(0u));
        hash0 = (hash0) * 31u + uint(got.x);
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t0.read(ushort2(at.xy), ushort(1u));
        hash0 = (hash0) * 31u + uint(got.x);
    }
    for (uint p = i; p < 8u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 2u, p / 8u);
        auto got = t0.read(ushort2(at.xy), ushort(2u));
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 9u, p / 9u % 8u, p / 72u);
        auto got = held.t1.read(uint2(at.xy));
        hash1 = ((((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[576u + i] = hash1;
}

[[gnu::noinline]] static void written_5_f0(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 3875u) % 255u) - 127) / 127.0f, float(int(mix(h + 3876u) % 255u) - 127) / 127.0f, float(int(mix(h + 3877u) % 255u) - 127) / 127.0f, float(int(mix(h + 3878u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z));
}

[[gnu::noinline]] static void written_5_f1(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1352u) % 256u) / 255.0f, float(mix(h + 1353u) % 256u) / 255.0f, float(mix(h + 1354u) % 256u) / 255.0f, float(mix(h + 1355u) % 256u) / 255.0f), uint2(at.xy), 0u);
}

[[gnu::noinline]] static void written_5_f2(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1730u) % 65536u) / 65535.0f, float(mix(h + 1731u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u));
}

static void written_5_f3(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 572u) % 255u) - 127) / 127.0f, float(int(mix(h + 573u) % 255u) - 127) / 127.0f, float(int(mix(h + 574u) % 255u) - 127) / 127.0f, float(int(mix(h + 575u) % 255u) - 127) / 127.0f), uint(at.x), at.z);
}

static void written_5_f4(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2237u)), 0, 0, 0), uint2(at.xy), at.z, 0u);
}

[[gnu::noinline]] static void written_5_f5(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3448u)), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

[[gnu::noinline]] static void written_5_f6(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1664u) % 255u) - 127) / 127.0f, float(int(mix(h + 1665u) % 255u) - 127) / 127.0f, float(int(mix(h + 1666u) % 255u) - 127) / 127.0f, float(int(mix(h + 1667u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z));
}

static void written_5_f7(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1731u) % 255u) - 127) / 127.0f, float(int(mix(h + 1732u) % 255u) - 127) / 127.0f, float(int(mix(h + 1733u) % 255u) - 127) / 127.0f, float(int(mix(h + 1734u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z));
}

[[gnu::noinline]] static void written_5_f8(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1570u)), 0, 0, 0), uint2(at.xy), at.z);
}

static void written_5_f9(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 4007u) % 65536u) / 65535.0f, float(mix(h + 4008u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy));
}

[[gnu::noinline]] static void written_5_f10(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 3802u) % 255u) - 127) / 127.0f, float(int(mix(h + 3803u) % 255u) - 127) / 127.0f, float(int(mix(h + 3804u) % 255u) - 127) / 127.0f, float(int(mix(h + 3805u) % 255u) - 127) / 127.0f), uint(at.x), at.z);
}

[[gnu::noinline]] static void written_5_f11(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1045u) % 256u) / 255.0f, float(mix(h + 1046u) % 256u) / 255.0f, float(mix(h + 1047u) % 256u) / 255.0f, float(mix(h + 1048u) % 256u) / 255.0f), ushort2(at.xy));
}

[[gnu::noinline]] static void written_5_f12(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2225u) % 65536u) / 65535.0f, float(mix(h + 2226u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy));
}

static void written_5_f13(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 2562u) % 255u) - 127) / 127.0f, float(int(mix(h + 2563u) % 255u) - 127) / 127.0f, float(int(mix(h + 2564u) % 255u) - 127) / 127.0f, float(int(mix(h + 2565u) % 255u) - 127) / 127.0f), uint(at.x), at.z);
}

[[gnu::noinline]] static void written_5_f14(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 3799u) % 256u) / 255.0f, float(mix(h + 3800u) % 256u) / 255.0f, float(mix(h + 3801u) % 256u) / 255.0f, float(mix(h + 3802u) % 256u) / 255.0f), uint2(at.xy));
}

[[gnu::noinline]] static void written_5_f15(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 2107u) % 255u) - 127) / 127.0f, float(int(mix(h + 2108u) % 255u) - 127) / 127.0f, float(int(mix(h + 2109u) % 255u) - 127) / 127.0f, float(int(mix(h + 2110u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z));
}

static void written_5_f16(texture1d_array<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 2533u) % 255u) - 127) / 127.0f, float(int(mix(h + 2534u) % 255u) - 127) / 127.0f, float(int(mix(h + 2535u) % 255u) - 127) / 127.0f, float(int(mix(h + 2536u) % 255u) - 127) / 127.0f), uint(at.x), at.z);
}

static void written_5_f17(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 774u) % 65536u) / 65535.0f, float(mix(h + 775u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy));
}

kernel void written_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<float, access::write>, 2> t0 [[texture(0)]],
    texture1d_array<float, access::write> t1 [[texture(2)]],
    texture2d_array<uint, access::read_write> t2 [[texture(3)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 17717u + in[3]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[4] & 1u].write(float4(float(mix(h + 608u) % 65536u) / 65535.0f, float(mix(h + 609u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 41290u + in[0]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f0(t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 20041u + in[4]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 879u)), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 11876u + in[7]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 239u) % 255u) - 127) / 127.0f, float(int(mix(h + 240u) % 255u) - 127) / 127.0f, float(int(mix(h + 241u) % 255u) - 127) / 127.0f, float(int(mix(h + 242u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 40800u + in[7]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f1(t0[in[5] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 14828u + in[3]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f2(t0[in[1] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 5543u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2789u)), 0, 0, 0), ushort2(at.xy), ushort(at.z), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 7973u + in[5]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f3(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 20041u + in[4]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 5133u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1524u)), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 23093u + in[2]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[1] & 1u].write(float4(float(mix(h + 1660u) % 65536u) / 65535.0f, float(mix(h + 1661u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 19733u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 14092u + in[6]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f4(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 26430u + in[1]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 283u) % 255u) - 127) / 127.0f, float(int(mix(h + 284u) % 255u) - 127) / 127.0f, float(int(mix(h + 285u) % 255u) - 127) / 127.0f, float(int(mix(h + 286u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 5133u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 54189u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f5(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 26585u + in[1]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 1105u) % 255u) - 127) / 127.0f, float(int(mix(h + 1106u) % 255u) - 127) / 127.0f, float(int(mix(h + 1107u) % 255u) - 127) / 127.0f, float(int(mix(h + 1108u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 60273u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 18093u + in[5]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f6(t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 54511u + in[1]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[0] & 1u].write(float4(float(mix(h + 2173u) % 65536u) / 65535.0f, float(mix(h + 2174u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 60787u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2304u) >> 16;
    if (p < many) { t2.atomic_fetch_or(at.xy, at.z, uint4(more)); }
    }
    {
    uint owner = i, h = mix(owner * 7629u + in[0]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f7(t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 24662u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[6] & 1u].write(float4(float(mix(h + 3089u) % 65536u) / 65535.0f, float(mix(h + 3090u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 5543u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 1420u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f8(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 51415u + in[7]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 1514u) % 255u) - 127) / 127.0f, float(int(mix(h + 1515u) % 255u) - 127) / 127.0f, float(int(mix(h + 1516u) % 255u) - 127) / 127.0f, float(int(mix(h + 1517u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 7892u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 3440u) >> 16;
    if (p < many) { t2.atomic_fetch_or(at.xy, at.z, uint4(more)); }
    }
    {
    uint owner = i, h = mix(owner * 24650u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[0] & 1u].write(float4(float(mix(h + 3273u) % 65536u) / 65535.0f, float(mix(h + 3274u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 43728u + in[4]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 632u) % 255u) - 127) / 127.0f, float(int(mix(h + 633u) % 255u) - 127) / 127.0f, float(int(mix(h + 634u) % 255u) - 127) / 127.0f, float(int(mix(h + 635u) % 255u) - 127) / 127.0f), uint(at.x), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 35241u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[3] & 1u].write(float4(float(mix(h + 2229u) % 65536u) / 65535.0f, float(mix(h + 2230u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 22445u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3175u)), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 52062u + in[0]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2869u)), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 42038u + in[7]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f9(t0[in[1] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 47379u + in[6]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 2437u) % 255u) - 127) / 127.0f, float(int(mix(h + 2438u) % 255u) - 127) / 127.0f, float(int(mix(h + 2439u) % 255u) - 127) / 127.0f, float(int(mix(h + 2440u) % 255u) - 127) / 127.0f), uint(at.x), at.z); }
    }
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 29406u + in[6]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2863u) >> 16;
    if (p < many) { t2.atomic_fetch_xor(at.xy, at.z, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 32467u + in[4]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f10(t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 22028u + in[2]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f11(t0[in[5] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 12879u + in[1]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f12(t0[in[3] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 46631u + in[3]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f13(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38733u + in[2]);
    uint3 size = uint3(10u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f14(t0[in[2] & 1u], at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 14092u + in[6]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 35086u + in[4]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f15(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 49464u + in[7]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f16(t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 7374u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[1] & 1u].write(float4(float(mix(h + 3051u) % 65536u) / 65535.0f, float(mix(h + 3052u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 53693u + in[6]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3334u)), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 17542u + in[0]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[3] & 1u].write(float4(float(mix(h + 2751u) % 65536u) / 65535.0f, float(mix(h + 2752u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 7u) % 16u, h = mix(owner * 5133u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 32012u + in[3]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3371u) % 255u) - 127) / 127.0f, float(int(mix(h + 3372u) % 255u) - 127) / 127.0f, float(int(mix(h + 3373u) % 255u) - 127) / 127.0f, float(int(mix(h + 3374u) % 255u) - 127) / 127.0f), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 55470u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_5_f17(t0[in[0] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 1420u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_5_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<float, access::read>, 2> t0 [[texture(0)]],
    texture1d_array<float, access::read> t1 [[texture(2)]],
    texture2d_array<uint, access::read> t2 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 90u; p += 64u) {
        uint3 at = uint3(p % 10u, p / 10u % 9u, p / 90u);
        auto got = t0[0].read(ushort2(at.xy), ushort(0u));
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 9u, p / 72u);
        auto got = t0[1].read(uint2(at.xy));
        hash0 = ((hash0) * 31u + uint(int(round(float(got.x) * 65535.0f)))) * 31u + uint(int(round(float(got.y) * 65535.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 64u, p / 64u % 1u, p / 64u);
        auto got = t1.read(ushort(at.x), ushort(at.z));
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 127.0f)))) * 31u + uint(int(round(float(got.y) * 127.0f)))) * 31u + uint(int(round(float(got.z) * 127.0f)))) * 31u + uint(int(round(float(got.w) * 127.0f)));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t2.read(ushort2(at.xy), ushort(at.z), ushort(0u));
        hash2 = (hash2) * 31u + uint(got.x);
    }
    out[640u + i] = hash2;
}

kernel void written_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<uint, access::write>, 2> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 25847u + in[4]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[4] & 1u].write(uint4(uint(mix(h + 1928u) % 1024u), uint(mix(h + 1929u) % 1024u), uint(mix(h + 1930u) % 1024u), uint(mix(h + 1931u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 52116u + in[2]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[5] & 1u].write(uint4(uint(mix(h + 270u)), uint(mix(h + 271u)), 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 2421u + in[0]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[1] & 1u].write(uint4(uint(mix(h + 3696u) % 1024u), uint(mix(h + 3697u) % 1024u), uint(mix(h + 3698u) % 1024u), uint(mix(h + 3699u) % 4u)), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 31781u + in[1]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[1] & 1u].write(uint4(uint(mix(h + 1371u) % 1024u), uint(mix(h + 1372u) % 1024u), uint(mix(h + 1373u) % 1024u), uint(mix(h + 1374u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38640u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[2] & 1u].write(uint4(uint(mix(h + 1300u)), uint(mix(h + 1301u)), 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 46593u + in[1]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[0] & 1u].write(uint4(uint(mix(h + 3359u) % 1024u), uint(mix(h + 3360u) % 1024u), uint(mix(h + 3361u) % 1024u), uint(mix(h + 3362u) % 4u)), ushort2(at.xy)); }
    }
    out[i] = i;
}

kernel void written_6_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<uint, access::read>, 2> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 64u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t0[0].read(ushort2(at.xy));
        hash0 = ((hash0) * 31u + uint(got.x)) * 31u + uint(got.y);
    }
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 8u, p / 96u);
        auto got = t0[1].read(uint2(at.xy), 0u);
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[512u + i] = hash0;
}

static void written_7_f0(texture_buffer<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3986u) % 4095u) - 2047)), half(float(int(mix(h + 3987u) % 4095u) - 2047)), half(float(int(mix(h + 3988u) % 4095u) - 2047)), half(float(int(mix(h + 3989u) % 4095u) - 2047))), at.x);
}

[[gnu::noinline]] static void written_7_f1(texture_buffer<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 4021u) % 4095u) - 2047)), half(float(int(mix(h + 4022u) % 4095u) - 2047)), half(float(int(mix(h + 4023u) % 4095u) - 2047)), half(float(int(mix(h + 4024u) % 4095u) - 2047))), at.x);
}

[[gnu::noinline]] static void written_7_f2(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 144u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 145u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 146u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 147u) % 255u) - 127) / 127.0f)), uint(at.x), at.z);
}

static void written_7_f3(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 304u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 305u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 306u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 307u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z));
}

[[gnu::noinline]] static void written_7_f4(texture_buffer<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 2488u) % 4095u) - 2047)), half(float(int(mix(h + 2489u) % 4095u) - 2047)), half(float(int(mix(h + 2490u) % 4095u) - 2047)), half(float(int(mix(h + 2491u) % 4095u) - 2047))), at.x);
}

[[gnu::noinline]] static void written_7_f5(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 2081u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2082u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2083u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2084u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z));
}

static void written_7_f6(texture_buffer<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3570u) % 4095u) - 2047)), half(float(int(mix(h + 3571u) % 4095u) - 2047)), half(float(int(mix(h + 3572u) % 4095u) - 2047)), half(float(int(mix(h + 3573u) % 4095u) - 2047))), at.x);
}

static void written_7_f7(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3047u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3048u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3049u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3050u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z));
}

static void written_7_f8(texture_buffer<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 1527u) % 4095u) - 2047)), half(float(int(mix(h + 1528u) % 4095u) - 2047)), half(float(int(mix(h + 1529u) % 4095u) - 2047)), half(float(int(mix(h + 1530u) % 4095u) - 2047))), at.x);
}

static void written_7_f9(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 895u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 896u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 897u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 898u) % 255u) - 127) / 127.0f)), uint(at.x), at.z);
}

[[gnu::noinline]] static void written_7_f10(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3412u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3413u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3414u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3415u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z));
}

struct written_7_held {
    texture1d_array<half, access::write> t0;
    texture_buffer<half, access::read_write> t1;
};

kernel void written_7(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_7_held &held [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 47298u + in[7]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 3022u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3023u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3024u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3025u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 53137u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(int(mix(h + 2256u) % 4095u) - 2047)), half(float(int(mix(h + 2257u) % 4095u) - 2047)), half(float(int(mix(h + 2258u) % 4095u) - 2047)), half(float(int(mix(h + 2259u) % 4095u) - 2047))), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 52367u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 2663u + in[6]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f0(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 30038u + in[3]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 1480u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1481u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1482u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1483u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    held.t1.fence();
    {
    uint owner = i, h = mix(owner * 41642u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f1(held.t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 58155u + in[1]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f2(held.t0, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 53137u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 1u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38094u + in[6]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 1489u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1490u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1491u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1492u) % 255u) - 127) / 127.0f)), uint(at.x), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38155u + in[5]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f3(held.t0, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 53137u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 44279u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f4(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 29986u + in[5]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f5(held.t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 42071u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f6(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 24821u + in[0]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 1386u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1387u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1388u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1389u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 21538u + in[1]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 526u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 527u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 528u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 529u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 1784u + in[2]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(int(mix(h + 1240u) % 4095u) - 2047)), half(float(int(mix(h + 1241u) % 4095u) - 2047)), half(float(int(mix(h + 1242u) % 4095u) - 2047)), half(float(int(mix(h + 1243u) % 4095u) - 2047))), at.x); }
    }
    held.t1.fence();
    {
    uint owner = i, h = mix(owner * 26720u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(int(mix(h + 2530u) % 4095u) - 2047)), half(float(int(mix(h + 2531u) % 4095u) - 2047)), half(float(int(mix(h + 2532u) % 4095u) - 2047)), half(float(int(mix(h + 2533u) % 4095u) - 2047))), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 40756u + in[2]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f7(held.t0, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 2663u + in[6]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 33634u + in[7]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 53137u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 57031u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f8(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 19141u + in[0]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 894u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 895u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 896u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 897u) % 255u) - 127) / 127.0f)), uint(at.x), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 35255u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1.write(half4(half(float(int(mix(h + 3216u) % 4095u) - 2047)), half(float(int(mix(h + 3217u) % 4095u) - 2047)), half(float(int(mix(h + 3218u) % 4095u) - 2047)), half(float(int(mix(h + 3219u) % 4095u) - 2047))), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 13115u + in[4]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 2383u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2384u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2385u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2386u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 3918u + in[3]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 145u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 146u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 147u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 148u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 33136u + in[1]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f9(held.t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 57545u + in[2]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_7_f10(held.t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 52367u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 6u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 13263u + in[0]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(half4(half(float(int(mix(h + 359u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 360u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 361u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 362u) % 255u) - 127) / 127.0f)), uint(at.x), at.z); }
    }
    {
    uint owner = group * 16u + (lane + 7u) % 16u, h = mix(owner * 47356u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_7_seen_held {
    texture1d_array<half, access::read> t0;
    texture_buffer<half, access::read> t1;
};

kernel void written_7_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_7_seen_held &held [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 64u, p / 64u % 1u, p / 64u);
        auto got = held.t0.read(ushort(at.x), ushort(at.z));
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 127.0f)))) * 31u + uint(int(round(float(got.y) * 127.0f)))) * 31u + uint(int(round(float(got.z) * 127.0f)))) * 31u + uint(int(round(float(got.w) * 127.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 128u, p / 128u % 1u, p / 128u);
        auto got = held.t1.read(at.x);
        hash1 = ((((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[576u + i] = hash1;
}

static void written_8_f0(texture_buffer<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 522u) % 4095u) - 2047), float(int(mix(h + 523u) % 4095u) - 2047), float(int(mix(h + 524u) % 4095u) - 2047), float(int(mix(h + 525u) % 4095u) - 2047)), at.x);
}

static void written_8_f1(texture_buffer<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 327u) % 4095u) - 2047), float(int(mix(h + 328u) % 4095u) - 2047), float(int(mix(h + 329u) % 4095u) - 2047), float(int(mix(h + 330u) % 4095u) - 2047)), at.x);
}

[[gnu::noinline]] static void written_8_f2(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1402u) % 1024u) / 1023.0f, float(mix(h + 1403u) % 1024u) / 1023.0f, float(mix(h + 1404u) % 1024u) / 1023.0f, float(mix(h + 1405u) % 4u) / 3.0f), uint2(at.xy), 1u);
}

[[gnu::noinline]] static void written_8_f3(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 79u) % 128u), float(mix(h + 80u) % 128u), float(mix(h + 81u) % 64u), 0), uint2(at.xy));
}

[[gnu::noinline]] static void written_8_f4(texture_buffer<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1622u) % 4095u) - 2047), float(int(mix(h + 1623u) % 4095u) - 2047), float(int(mix(h + 1624u) % 4095u) - 2047), float(int(mix(h + 1625u) % 4095u) - 2047)), at.x);
}

static void written_8_f5(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1810u) % 128u), float(mix(h + 1811u) % 128u), float(mix(h + 1812u) % 64u), 0), ushort2(at.xy), ushort(0u));
}

static void written_8_f6(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 3300u) % 1024u) / 1023.0f, float(mix(h + 3301u) % 1024u) / 1023.0f, float(mix(h + 3302u) % 1024u) / 1023.0f, float(mix(h + 3303u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod));
}

[[gnu::noinline]] static void written_8_f7(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 835u) % 128u), float(mix(h + 836u) % 128u), float(mix(h + 837u) % 64u), 0), ushort2(at.xy), ushort(0u));
}

kernel void written_8(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::write> t0 [[texture(0)]],
    texture2d<float, access::write> t1 [[texture(1)]],
    texture_buffer<float, access::read_write> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 4737u + in[6]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 3772u) % 1024u) / 1023.0f, float(mix(h + 3773u) % 1024u) / 1023.0f, float(mix(h + 3774u) % 1024u) / 1023.0f, float(mix(h + 3775u) % 4u) / 3.0f), ushort2(at.xy), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 24285u + in[6]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1493u) % 128u), float(mix(h + 1494u) % 128u), float(mix(h + 1495u) % 64u), 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 33505u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f0(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 9978u + in[2]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f1(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 56093u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 631u) % 1024u) / 1023.0f, float(mix(h + 632u) % 1024u) / 1023.0f, float(mix(h + 633u) % 1024u) / 1023.0f, float(mix(h + 634u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 4535u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 4036u) % 1024u) / 1023.0f, float(mix(h + 4037u) % 1024u) / 1023.0f, float(mix(h + 4038u) % 1024u) / 1023.0f, float(mix(h + 4039u) % 4u) / 3.0f), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 23992u + in[5]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f2(t0, at, h, 1u); }
    }
    {
    uint owner = i, h = mix(owner * 4089u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1340u) % 128u), float(mix(h + 1341u) % 128u), float(mix(h + 1342u) % 64u), 0), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 448u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 913u) % 1024u) / 1023.0f, float(mix(h + 914u) % 1024u) / 1023.0f, float(mix(h + 915u) % 1024u) / 1023.0f, float(mix(h + 916u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 10642u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1276u) % 128u), float(mix(h + 1277u) % 128u), float(mix(h + 1278u) % 64u), 0), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 9978u + in[2]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 50004u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 87u) % 1024u) / 1023.0f, float(mix(h + 88u) % 1024u) / 1023.0f, float(mix(h + 89u) % 1024u) / 1023.0f, float(mix(h + 90u) % 4u) / 3.0f), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 5405u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 357u) % 1024u) / 1023.0f, float(mix(h + 358u) % 1024u) / 1023.0f, float(mix(h + 359u) % 1024u) / 1023.0f, float(mix(h + 360u) % 4u) / 3.0f), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 45312u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 2262u) % 1024u) / 1023.0f, float(mix(h + 2263u) % 1024u) / 1023.0f, float(mix(h + 2264u) % 1024u) / 1023.0f, float(mix(h + 2265u) % 4u) / 3.0f), uint2(at.xy), lod); }
    }
    {
    uint owner = i, h = mix(owner * 36646u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 2000u) % 128u), float(mix(h + 2001u) % 128u), float(mix(h + 2002u) % 64u), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 9978u + in[2]);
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
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 17176u + in[1]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f3(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 27261u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 666u) % 128u), float(mix(h + 667u) % 128u), float(mix(h + 668u) % 64u), 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 18240u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(int(mix(h + 2360u) % 4095u) - 2047), float(int(mix(h + 2361u) % 4095u) - 2047), float(int(mix(h + 2362u) % 4095u) - 2047), float(int(mix(h + 2363u) % 4095u) - 2047)), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 26019u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f4(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 5177u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(int(mix(h + 2128u) % 4095u) - 2047), float(int(mix(h + 2129u) % 4095u) - 2047), float(int(mix(h + 2130u) % 4095u) - 2047), float(int(mix(h + 2131u) % 4095u) - 2047)), at.x); }
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 18240u + in[5]);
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
    uint owner = i, h = mix(owner * 36220u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 212u) % 1024u) / 1023.0f, float(mix(h + 213u) % 1024u) / 1023.0f, float(mix(h + 214u) % 1024u) / 1023.0f, float(mix(h + 215u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 45069u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f5(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 63561u + in[2]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 35u) % 1024u) / 1023.0f, float(mix(h + 36u) % 1024u) / 1023.0f, float(mix(h + 37u) % 1024u) / 1023.0f, float(mix(h + 38u) % 4u) / 3.0f), uint2(at.xy), 1u); }
    }
    {
    uint owner = i, h = mix(owner * 29106u + in[2]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(int(mix(h + 4046u) % 4095u) - 2047), float(int(mix(h + 4047u) % 4095u) - 2047), float(int(mix(h + 4048u) % 4095u) - 2047), float(int(mix(h + 4049u) % 4095u) - 2047)), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 64974u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f6(t0, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 33453u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 2130u) % 128u), float(mix(h + 2131u) % 128u), float(mix(h + 2132u) % 64u), 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 53309u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1743u) % 128u), float(mix(h + 1744u) % 128u), float(mix(h + 1745u) % 64u), 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 29453u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 222u) % 1024u) / 1023.0f, float(mix(h + 223u) % 1024u) / 1023.0f, float(mix(h + 224u) % 1024u) / 1023.0f, float(mix(h + 225u) % 4u) / 3.0f), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 26029u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 2405u) % 1024u) / 1023.0f, float(mix(h + 2406u) % 1024u) / 1023.0f, float(mix(h + 2407u) % 1024u) / 1023.0f, float(mix(h + 2408u) % 4u) / 3.0f), uint2(at.xy), lod); }
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 26019u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 52337u + in[1]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 1826u) % 1024u) / 1023.0f, float(mix(h + 1827u) % 1024u) / 1023.0f, float(mix(h + 1828u) % 1024u) / 1023.0f, float(mix(h + 1829u) % 4u) / 3.0f), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 25450u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(int(mix(h + 1140u) % 4095u) - 2047), float(int(mix(h + 1141u) % 4095u) - 2047), float(int(mix(h + 1142u) % 4095u) - 2047), float(int(mix(h + 1143u) % 4095u) - 2047)), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 27998u + in[7]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(int(mix(h + 1309u) % 4095u) - 2047), float(int(mix(h + 1310u) % 4095u) - 2047), float(int(mix(h + 1311u) % 4095u) - 2047), float(int(mix(h + 1312u) % 4095u) - 2047)), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 14744u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 424u) % 1024u) / 1023.0f, float(mix(h + 425u) % 1024u) / 1023.0f, float(mix(h + 426u) % 1024u) / 1023.0f, float(mix(h + 427u) % 4u) / 3.0f), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 64839u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 3841u) % 128u), float(mix(h + 3842u) % 128u), float(mix(h + 3843u) % 64u), 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 26019u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 6575u + in[7]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 1826u) % 128u), float(mix(h + 1827u) % 128u), float(mix(h + 1828u) % 64u), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 18240u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 18240u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 35164u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 212u) % 1024u) / 1023.0f, float(mix(h + 213u) % 1024u) / 1023.0f, float(mix(h + 214u) % 1024u) / 1023.0f, float(mix(h + 215u) % 4u) / 3.0f), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 1948u + in[5]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(float4(float(mix(h + 857u) % 1024u) / 1023.0f, float(mix(h + 858u) % 1024u) / 1023.0f, float(mix(h + 859u) % 1024u) / 1023.0f, float(mix(h + 860u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 65239u + in[6]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 35u) % 128u), float(mix(h + 36u) % 128u), float(mix(h + 37u) % 64u), 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 53928u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_8_f7(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 51830u + in[2]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(mix(h + 591u) % 128u), float(mix(h + 592u) % 128u), float(mix(h + 593u) % 64u), 0), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 13669u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(at.x);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_8_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<float, access::read> t0 [[texture(0)]],
    texture2d<float, access::read> t1 [[texture(1)]],
    texture_buffer<float, access::read> t2 [[texture(2)]],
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
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t1.read(uint2(at.xy));
        hash1 = (((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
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

static void written_9_f0(texture2d_array<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 857u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

static void written_9_f1(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3358u)), 0, 0, 0), uint2(at.xy), at.z, 0u);
}

[[gnu::noinline]] static void written_9_f2(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2413u)), 0, 0, 0), uint2(at.xy), at.z, 0u);
}

static void written_9_f3(texture2d_array<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 664u) % 256u), 0, 0, 0), uint2(at.xy), at.z, 0u);
}

struct written_9_held {
    texture3d<int, access::read_write> t2;
};

kernel void written_9(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_9_held &held [[buffer(2)]],
    texture2d_array<ushort, access::read_write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    texture2d_array<uint, access::read_write> t3 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 34924u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_9_f0(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 64434u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 1947u)), 0, 0, 0), uint(at.x), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 58146u + in[3]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 2823u) % 80001u) - 40000), 0, 0, 0), uint3(at.xyz), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 19925u + in[0]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_9_f1(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 34924u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 63294u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 975u) >> 16;
    if (p < many && lod == 0) { held.t2.atomic_fetch_or(uint3(at.xyz), int4(int(more) - 32768)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 29935u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 222u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 51494u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 544u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 33182u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2822u) >> 16;
    if (p < many) { t3.atomic_fetch_min(at.xy, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 58146u + in[3]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(ushort3(at.xyz), ushort(0u));
        word = uint(int(got.x));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 18889u + in[0]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2613u) >> 16;
    if (p < many) { t1.atomic_fetch_sub(at.x, at.z, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 38642u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 44173u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 991u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 4408u + in[3]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(uint4(uint(mix(h + 428u)), 0, 0, 0), uint2(at.xy), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 45197u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 2099u)), 0, 0, 0), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 37584u + in[6]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 1606u)), 0, 0, 0), uint(at.x), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 31349u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 34998u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 3053u) >> 16;
    if (p < many && lod == 0) { held.t2.atomic_fetch_or(ushort3(at.xyz), int4(int(more) - 32768)); }
    }
    {
    uint owner = i, h = mix(owner * 19925u + in[0]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 14463u + in[4]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 259u) >> 16;
    if (p < many) { t3.atomic_fetch_or(at.xy, at.z, uint4(more)); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 54201u + in[5]);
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
    uint owner = i, h = mix(owner * 7002u + in[2]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 1826u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 35241u + in[3]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t2.read(ushort3(at.xyz), ushort(0u));
        word = uint(int(got.x));
    }
    out[i * 8u + 6u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 47506u + in[0]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 401u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 40043u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_9_f2(t3, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 36379u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_9_f3(t0, at, h, 0u); }
    }
    t3.fence();
    {
    uint owner = i, h = mix(owner * 33182u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_9_seen_held {
    texture3d<int, access::read> t2;
};

kernel void written_9_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_9_seen_held &held [[buffer(2)]],
    texture2d_array<ushort, access::read> t0 [[texture(0)]],
    texture1d_array<uint, access::read> t1 [[texture(1)]],
    texture2d_array<uint, access::read> t3 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t0.read(uint2(at.xy), at.z);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 32u, p / 32u % 1u, p / 32u);
        auto got = t1.read(ushort(at.x), ushort(at.z));
        hash1 = (hash1) * 31u + uint(got.x);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t2.read(ushort3(at.xyz), ushort(0u));
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = held.t2.read(ushort3(at.xyz), ushort(1u));
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t3.read(ushort2(at.xy), ushort(at.z));
        hash3 = (hash3) * 31u + uint(got.x);
    }
    out[704u + i] = hash3;
}

[[gnu::noinline]] static void written_10_f0(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1319u) % 65536u), uint(mix(h + 1320u) % 65536u), uint(mix(h + 1321u) % 65536u), uint(mix(h + 1322u) % 65536u)), uint3(at.xyz), lod);
}

static void written_10_f1(texture3d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1873u) % 65536u), uint(mix(h + 1874u) % 65536u), uint(mix(h + 1875u) % 65536u), uint(mix(h + 1876u) % 65536u)), uint3(at.xyz), 1u);
}

kernel void written_10(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<uint, access::read_write> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 41730u + in[6]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 1454u) % 65536u), uint(mix(h + 1455u) % 65536u), uint(mix(h + 1456u) % 65536u), uint(mix(h + 1457u) % 65536u)), ushort3(at.xyz), ushort(1u)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 15038u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_10_f0(t0, at, h, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 47990u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 3181u) % 65536u), uint(mix(h + 3182u) % 65536u), uint(mix(h + 3183u) % 65536u), uint(mix(h + 3184u) % 65536u)), ushort3(at.xyz), ushort(lod)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 24940u + in[0]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_10_f1(t0, at, h, 1u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 47990u + in[0]);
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
    uint owner = i, h = mix(owner * 32537u + in[5]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 1640u) % 65536u), uint(mix(h + 1641u) % 65536u), uint(mix(h + 1642u) % 65536u), uint(mix(h + 1643u) % 65536u)), ushort3(at.xyz), ushort(1u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 41730u + in[6]);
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
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 24940u + in[0]);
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
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 47990u + in[0]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint3(at.xyz), 0u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 47990u + in[0]);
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
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 47106u + in[2]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2016u) % 65536u), uint(mix(h + 2017u) % 65536u), uint(mix(h + 2018u) % 65536u), uint(mix(h + 2019u) % 65536u)), uint3(at.xyz), 1u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 5508u + in[3]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 344u) % 65536u), uint(mix(h + 345u) % 65536u), uint(mix(h + 346u) % 65536u), uint(mix(h + 347u) % 65536u)), ushort3(at.xyz), ushort(1u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38319u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2202u) % 65536u), uint(mix(h + 2203u) % 65536u), uint(mix(h + 2204u) % 65536u), uint(mix(h + 2205u) % 65536u)), ushort3(at.xyz), ushort(lod)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 23278u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 4048u) % 65536u), uint(mix(h + 4049u) % 65536u), uint(mix(h + 4050u) % 65536u), uint(mix(h + 4051u) % 65536u)), uint3(at.xyz), lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 47990u + in[0]);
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
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 51441u + in[3]);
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
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 47990u + in[0]);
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

static void written_11_f0(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3771u) % 4095u) - 2047)), half(float(int(mix(h + 3772u) % 4095u) - 2047)), half(float(int(mix(h + 3773u) % 4095u) - 2047)), half(float(int(mix(h + 3774u) % 4095u) - 2047))), ushort2(at.xy), ushort(0u));
}

static void written_11_f1(texture_buffer<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1853u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_11_f2(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 2425u) % 256u) / 255.0f), half(float(mix(h + 2426u) % 256u) / 255.0f), half(float(mix(h + 2427u) % 256u) / 255.0f), half(float(mix(h + 2428u) % 256u) / 255.0f)), uint2(at.xy), 1u);
}

static void written_11_f3(texture_buffer<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2562u)), 0, 0, 0), at.x);
}

kernel void written_11(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<half, access::read_write>, 2> t0 [[texture(0)]],
    texture_buffer<uint, access::read_write> t1 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 22053u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[7] & 1u].write(half4(half(float(int(mix(h + 289u) % 4095u) - 2047)), half(float(int(mix(h + 290u) % 4095u) - 2047)), half(float(int(mix(h + 291u) % 4095u) - 2047)), half(float(int(mix(h + 292u) % 4095u) - 2047))), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 54266u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 2462u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 59552u + in[4]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f0(t0[in[4] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 13520u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f1(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 40841u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[2] & 1u].write(half4(half(float(mix(h + 2292u) % 256u) / 255.0f), half(float(mix(h + 2293u) % 256u) / 255.0f), half(float(mix(h + 2294u) % 256u) / 255.0f), half(float(mix(h + 2295u) % 256u) / 255.0f)), uint2(at.xy), lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 1u) % 16u, h = mix(owner * 22053u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[0] & 1u].read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 22053u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[0] & 1u].read(ushort2(at.xy), ushort(0u));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 30505u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 738u) >> 16;
    if (p < many) { t1.atomic_fetch_xor(at.x, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 30505u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 26012u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 2983u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 36397u + in[6]);
    uint3 size = uint3(8u, 6u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f2(t0[in[2] & 1u], at, h, 1u); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 26012u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 43115u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[0] & 1u].write(half4(half(float(int(mix(h + 61u) % 4095u) - 2047)), half(float(int(mix(h + 62u) % 4095u) - 2047)), half(float(int(mix(h + 63u) % 4095u) - 2047)), half(float(int(mix(h + 64u) % 4095u) - 2047))), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 37114u + in[7]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[3] & 1u].read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 32351u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[7] & 1u].write(half4(half(float(int(mix(h + 3347u) % 4095u) - 2047)), half(float(int(mix(h + 3348u) % 4095u) - 2047)), half(float(int(mix(h + 3349u) % 4095u) - 2047)), half(float(int(mix(h + 3350u) % 4095u) - 2047))), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 26012u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
    t0[0].fence();
    t0[1].fence();
    {
    uint owner = i, h = mix(owner * 4961u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(12u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0[in[5] & 1u].write(half4(half(float(mix(h + 250u) % 256u) / 255.0f), half(float(mix(h + 251u) % 256u) / 255.0f), half(float(mix(h + 252u) % 256u) / 255.0f), half(float(mix(h + 253u) % 256u) / 255.0f)), ushort2(at.xy), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 18134u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[0] & 1u].read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 49145u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 3934u) >> 16;
    if (p < many) { t1.atomic_fetch_sub(at.x, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 1626u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_11_f3(t1, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 37114u + in[7]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0[in[7] & 1u].read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_11_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<half, access::read>, 2> t0 [[texture(0)]],
    texture_buffer<uint, access::read> t1 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 12u, p / 192u);
        auto got = t0[0].read(uint2(at.xy), 0u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t0[0].read(uint2(at.xy), 1u);
        hash0 = ((((hash0) * 31u + uint(int(round(float(got.x) * 255.0f)))) * 31u + uint(int(round(float(got.y) * 255.0f)))) * 31u + uint(int(round(float(got.z) * 255.0f)))) * 31u + uint(int(round(float(got.w) * 255.0f)));
    }
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 9u, p / 9u % 8u, p / 72u);
        auto got = t0[1].read(uint2(at.xy), 0u);
        hash0 = ((((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = t1.read(at.x);
        hash1 = (hash1) * 31u + uint(got.x);
    }
    out[576u + i] = hash1;
}

static void written_12_f0(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3431u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_12_f1(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1633u)), 0, 0, 0), at.x);
}

[[gnu::noinline]] static void written_12_f2(texture3d<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 657u) % 65536u), ushort(mix(h + 658u) % 65536u), ushort(mix(h + 659u) % 65536u), ushort(mix(h + 660u) % 65536u)), uint3(at.xyz), lod);
}

[[gnu::noinline]] static void written_12_f3(texture2d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3362u)), 0, 0, 0), ushort2(at.xy), ushort(lod));
}

[[gnu::noinline]] static void written_12_f4(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 100u)), 0, 0, 0), at.x);
}

static void written_12_f5(texture2d<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2611u)), 0, 0, 0), uint2(at.xy), 1u);
}

[[gnu::noinline]] static void written_12_f6(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1123u)), 0, 0, 0), at.x);
}

static void written_12_f7(texture3d<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 171u) % 65536u), ushort(mix(h + 172u) % 65536u), ushort(mix(h + 173u) % 65536u), ushort(mix(h + 174u) % 65536u)), uint3(at.xyz), lod);
}

static void written_12_f8(texture3d<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 3339u) % 65536u), ushort(mix(h + 3340u) % 65536u), ushort(mix(h + 3341u) % 65536u), ushort(mix(h + 3342u) % 65536u)), ushort3(at.xyz), ushort(lod));
}

[[gnu::noinline]] static void written_12_f9(texture_buffer<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1541u)), 0, 0, 0), at.x);
}

static void written_12_f10(texture3d<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 661u) % 65536u), ushort(mix(h + 662u) % 65536u), ushort(mix(h + 663u) % 65536u), ushort(mix(h + 664u) % 65536u)), uint3(at.xyz), 0u);
}

kernel void written_12(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<ushort, access::read_write> t0 [[texture(0)]],
    texture2d<uint, access::read_write> t1 [[texture(1)]],
    texture_buffer<uint, access::write> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 3793u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 1613u) % 65536u), ushort(mix(h + 1614u) % 65536u), ushort(mix(h + 1615u) % 65536u), ushort(mix(h + 1616u) % 65536u)), uint3(at.xyz), lod); }
    }
    {
    uint owner = i, h = mix(owner * 15203u + in[1]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 1312u)), 0, 0, 0), uint2(at.xy), lod); }
    }
    {
    uint owner = i, h = mix(owner * 53502u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f0(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 2660u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f1(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 30966u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f2(t0, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 61356u + in[7]);
    uint3 size = uint3(4u, 2u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(2u));
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 23517u + in[3]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 297u)), 0, 0, 0), ushort2(at.xy), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38529u + in[4]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f3(t1, at, h, lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 35993u + in[7]);
    uint3 size = uint3(16u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 1112u)), 0, 0, 0), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 23315u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1388u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 15024u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 4055u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 12232u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1354u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 37742u + in[2]);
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
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 59754u + in[2]);
    uint3 size = uint3(8u, 4u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 704u) >> 16;
    if (p < many && false) { t1.atomic_fetch_xor(uint2(at.xy), uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 22994u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f4(t2, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 38529u + in[4]);
    uint3 size = uint3(8u, 4u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(1u));
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 3592u + in[2]);
    uint3 size = uint3(4u, 2u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 3043u)), 0, 0, 0), ushort2(at.xy), ushort(2u)); }
    }
    {
    uint owner = i, h = mix(owner * 4270u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 2951u) % 65536u), ushort(mix(h + 2952u) % 65536u), ushort(mix(h + 2953u) % 65536u), ushort(mix(h + 2954u) % 65536u)), ushort3(at.xyz), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 45757u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3560u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 8809u + in[0]);
    uint3 size = uint3(8u, 4u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f5(t1, at, h, 1u); }
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 3793u + in[0]);
    uint3 size = uint3(4u, 3u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 38259u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1735u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 61231u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 720u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 3793u + in[0]);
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
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 64011u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3192u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 21234u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1611u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 62570u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1605u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 41523u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f6(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 30669u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f7(t0, at, h, lod); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 7474u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(6u >> lod, 1u), max(5u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f8(t0, at, h, lod); }
    }
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 10436u + in[7]);
    uint3 size = uint3(16u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 1443u) >> 16;
    if (p < many) { t1.atomic_fetch_max(ushort2(at.xy), uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 56097u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3917u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 29530u + in[1]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 195u)), 0, 0, 0), ushort2(at.xy), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 7684u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2627u)), 0, 0, 0), at.x); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 46492u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 4069u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 3793u + in[0]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort3(at.xyz), ushort(0u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 61616u + in[0]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2900u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 7474u + in[0]);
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
    out[i * 8u + 6u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 13646u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f9(t2, at, h, 0u); }
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 5927u + in[4]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 1746u) >> 16;
    if (p < many && lod == 0) { t1.atomic_fetch_or(ushort2(at.xy), uint4(more)); }
    }
    {
    uint owner = i, h = mix(owner * 43704u + in[7]);
    uint3 size = uint3(8u, 6u, 5u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_12_f10(t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 23517u + in[3]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(lod));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_12_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture3d<ushort, access::read> t0 [[texture(0)]],
    texture2d<uint, access::read> t1 [[texture(1)]],
    texture_buffer<uint, access::read> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 240u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 6u, p / 48u);
        auto got = t0.read(uint3(at.xyz), 0u);
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 24u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 3u, p / 12u);
        auto got = t0.read(ushort3(at.xyz), ushort(1u));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 8u, p / 128u);
        auto got = t1.read(uint2(at.xy), 0u);
        hash1 = (hash1) * 31u + uint(got.x);
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t1.read(uint2(at.xy), 1u);
        hash1 = (hash1) * 31u + uint(got.x);
    }
    for (uint p = i; p < 8u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 2u, p / 8u);
        auto got = t1.read(uint2(at.xy), 2u);
        hash1 = (hash1) * 31u + uint(got.x);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = t2.read(at.x);
        hash2 = (hash2) * 31u + uint(got.x);
    }
    out[640u + i] = hash2;
}

[[gnu::noinline]] static void written_13_f0(texture1d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 3806u) % 4095u) - 2047), 0, 0, 0), ushort(at.x));
}

static void written_13_f1(texture1d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1201u) % 4095u) - 2047), 0, 0, 0), uint(at.x));
}

static void written_13_f2(texture1d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 3666u) % 4095u) - 2047), 0, 0, 0), ushort(at.x));
}

static void written_13_f3(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3287u) % 4095u) - 2047)), half(float(int(mix(h + 3288u) % 4095u) - 2047)), half(float(int(mix(h + 3289u) % 4095u) - 2047)), half(float(int(mix(h + 3290u) % 4095u) - 2047))), ushort2(at.xy));
}

static void written_13_f4(texture1d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 3132u) % 4095u) - 2047), 0, 0, 0), uint(at.x));
}

[[gnu::noinline]] static void written_13_f5(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 1073u) % 4095u) - 2047)), half(float(int(mix(h + 1074u) % 4095u) - 2047)), half(float(int(mix(h + 1075u) % 4095u) - 2047)), half(float(int(mix(h + 1076u) % 4095u) - 2047))), ushort2(at.xy), ushort(0u));
}

[[gnu::noinline]] static void written_13_f6(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 853u) % 4095u) - 2047)), half(float(int(mix(h + 854u) % 4095u) - 2047)), half(float(int(mix(h + 855u) % 4095u) - 2047)), half(float(int(mix(h + 856u) % 4095u) - 2047))), ushort2(at.xy));
}

kernel void written_13(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::read_write> t0 [[texture(0)]],
    texture1d<float, access::write> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 22221u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 1406u) % 4095u) - 2047)), half(float(int(mix(h + 1407u) % 4095u) - 2047)), half(float(int(mix(h + 1408u) % 4095u) - 2047)), half(float(int(mix(h + 1409u) % 4095u) - 2047))), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 18079u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f0(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 6959u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 2549u) % 4095u) - 2047), 0, 0, 0), uint(at.x)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 40710u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 1626u) % 4095u) - 2047), 0, 0, 0), uint(at.x)); }
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 32359u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 63473u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f1(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 21854u + in[5]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 1139u) % 4095u) - 2047), 0, 0, 0), uint(at.x)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 10465u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3275u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 28963u + in[7]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f2(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 20020u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3258u) % 4095u) - 2047), 0, 0, 0), uint(at.x)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 22570u + in[3]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 2127u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 22221u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), 0u);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 1u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 28106u + in[4]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 180u) % 4095u) - 2047), 0, 0, 0), uint(at.x)); }
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 22221u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 44188u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3262u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    {
    uint owner = i, h = mix(owner * 33892u + in[7]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f3(t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 5591u + in[2]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3097u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 3534u + in[7]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3345u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    {
    uint owner = i, h = mix(owner * 44103u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 2324u) % 4095u) - 2047)), half(float(int(mix(h + 2325u) % 4095u) - 2047)), half(float(int(mix(h + 2326u) % 4095u) - 2047)), half(float(int(mix(h + 2327u) % 4095u) - 2047))), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 44103u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), 0u);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 44022u + in[0]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f4(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 14555u + in[1]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 2212u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 16764u + in[6]);
    uint3 size = uint3(128u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 2749u) % 4095u) - 2047), 0, 0, 0), ushort(at.x)); }
    }
    {
    uint owner = i, h = mix(owner * 44103u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 22221u + in[5]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 2152u + in[3]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f5(t0, at, h, 0u); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 61547u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 3896u) % 4095u) - 2047)), half(float(int(mix(h + 3897u) % 4095u) - 2047)), half(float(int(mix(h + 3898u) % 4095u) - 2047)), half(float(int(mix(h + 3899u) % 4095u) - 2047))), ushort2(at.xy)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 17319u + in[7]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(0u));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 17054u + in[1]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_13_f6(t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 7u) % 16u, h = mix(owner * 59493u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_13_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::read> t0 [[texture(0)]],
    texture1d<float, access::read> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 9u, p / 9u % 8u, p / 72u);
        auto got = t0.read(ushort2(at.xy));
        hash0 = ((((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 128u, p / 128u % 1u, p / 128u);
        auto got = t1.read(ushort(at.x));
        hash1 = (hash1) * 31u + uint(int(got.x));
    }
    out[576u + i] = hash1;
}

[[gnu::noinline]] static void written_14_f0(texture_buffer<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2811u)), 0, 0, 0), at.x);
}

static void written_14_f1(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 3126u) % 1024u) / 1023.0f, float(mix(h + 3127u) % 1024u) / 1023.0f, float(mix(h + 3128u) % 1024u) / 1023.0f, float(mix(h + 3129u) % 4u) / 3.0f), uint2(at.xy), 0u);
}

static void written_14_f2(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 521u) % 1024u) / 1023.0f, float(mix(h + 522u) % 1024u) / 1023.0f, float(mix(h + 523u) % 1024u) / 1023.0f, float(mix(h + 524u) % 4u) / 3.0f), uint2(at.xy), 0u);
}

[[gnu::noinline]] static void written_14_f3(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2653u) % 128u), float(mix(h + 2654u) % 128u), float(mix(h + 2655u) % 64u), 0), uint2(at.xy), 0u);
}

static void written_14_f4(texturecube<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 2250u) % 256u), ushort(mix(h + 2251u) % 256u), ushort(mix(h + 2252u) % 256u), ushort(mix(h + 2253u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(1u));
}

static void written_14_f5(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 3111u) % 1024u) / 1023.0f, float(mix(h + 3112u) % 1024u) / 1023.0f, float(mix(h + 3113u) % 1024u) / 1023.0f, float(mix(h + 3114u) % 4u) / 3.0f), uint2(at.xy), 0u);
}

static void written_14_f6(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 3736u) % 65536u) / 65535.0f, float(mix(h + 3737u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u));
}

static void written_14_f7(texturecube<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 160u) % 256u), ushort(mix(h + 161u) % 256u), ushort(mix(h + 162u) % 256u), ushort(mix(h + 163u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
}

[[gnu::noinline]] static void written_14_f8(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1198u) % 1024u) / 1023.0f, float(mix(h + 1199u) % 1024u) / 1023.0f, float(mix(h + 1200u) % 1024u) / 1023.0f, float(mix(h + 1201u) % 4u) / 3.0f), ushort2(at.xy), ushort(1u));
}

static void written_14_f9(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 325u) % 1024u) / 1023.0f, float(mix(h + 326u) % 1024u) / 1023.0f, float(mix(h + 327u) % 1024u) / 1023.0f, float(mix(h + 328u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod));
}

[[gnu::noinline]] static void written_14_f10(texturecube<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 912u) % 256u), ushort(mix(h + 913u) % 256u), ushort(mix(h + 914u) % 256u), ushort(mix(h + 915u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(1u));
}

struct written_14_held {
    texture_buffer<uint, access::read_write> t0;
};

kernel void written_14(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_14_held &held [[buffer(2)]],
    texturecube<ushort, access::read_write> t1 [[texture(0)]],
    texture2d<float, access::write> t2 [[texture(1)]],
    array<texture2d<float, access::write>, 2> t3 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 31308u + in[6]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f0(held.t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 22733u + in[5]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 1550u) % 256u), ushort(mix(h + 1551u) % 256u), ushort(mix(h + 1552u) % 256u), ushort(mix(h + 1553u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 12074u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f1(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 322u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3[in[0] & 1u].write(float4(float(mix(h + 3408u) % 128u), float(mix(h + 3409u) % 128u), float(mix(h + 3410u) % 64u), 0), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 27397u + in[4]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 299u) % 256u), ushort(mix(h + 300u) % 256u), ushort(mix(h + 301u) % 256u), ushort(mix(h + 302u) % 256u)), uint2(at.xy), at.z % 6u, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 27397u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 9938u + in[3]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 2246u) % 256u), ushort(mix(h + 2247u) % 256u), ushort(mix(h + 2248u) % 256u), ushort(mix(h + 2249u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 23297u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(mix(h + 1776u) % 1024u) / 1023.0f, float(mix(h + 1777u) % 1024u) / 1023.0f, float(mix(h + 1778u) % 1024u) / 1023.0f, float(mix(h + 1779u) % 4u) / 3.0f), uint2(at.xy), lod); }
    }
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 24100u + in[3]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2766u) >> 16;
    if (p < many) { held.t0.atomic_fetch_min(at.x, uint4(more)); }
    }
    {
    uint owner = i, h = mix(owner * 3430u + in[0]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3[in[2] & 1u].write(float4(float(mix(h + 3535u) % 65536u) / 65535.0f, float(mix(h + 3536u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 13172u + in[7]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f2(t2, at, h, 0u); }
    }
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 14038u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2937u) >> 16;
    if (p < many) { held.t0.atomic_fetch_or(at.x, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 14038u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 21338u + in[6]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f3(t3[in[7] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 33713u + in[7]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f4(t1, at, h, 1u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 36687u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3[in[0] & 1u].write(float4(float(mix(h + 2651u) % 128u), float(mix(h + 2652u) % 128u), float(mix(h + 2653u) % 64u), 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 9938u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 14038u + in[4]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 14455u + in[7]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 970u) % 256u), ushort(mix(h + 971u) % 256u), ushort(mix(h + 972u) % 256u), ushort(mix(h + 973u) % 256u)), uint2(at.xy), at.z % 6u, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 60880u + in[7]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f5(t2, at, h, 0u); }
    }
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 52026u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2215u) >> 16;
    if (p < many) { held.t0.atomic_fetch_and(at.x, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 52026u + in[2]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 64081u + in[3]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(mix(h + 3445u) % 1024u) / 1023.0f, float(mix(h + 3446u) % 1024u) / 1023.0f, float(mix(h + 3447u) % 1024u) / 1023.0f, float(mix(h + 3448u) % 4u) / 3.0f), uint2(at.xy), 1u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38302u + in[5]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(mix(h + 389u) % 1024u) / 1023.0f, float(mix(h + 390u) % 1024u) / 1023.0f, float(mix(h + 391u) % 1024u) / 1023.0f, float(mix(h + 392u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 19608u + in[3]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f6(t3[in[2] & 1u], at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 9938u + in[3]);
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
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 49266u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f7(t1, at, h, lod); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 28573u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 4005u) % 256u), ushort(mix(h + 4006u) % 256u), ushort(mix(h + 4007u) % 256u), ushort(mix(h + 4008u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 16220u + in[2]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 8487u + in[2]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(mix(h + 522u) % 1024u) / 1023.0f, float(mix(h + 523u) % 1024u) / 1023.0f, float(mix(h + 524u) % 1024u) / 1023.0f, float(mix(h + 525u) % 4u) / 3.0f), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 9527u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(float4(float(mix(h + 3859u) % 1024u) / 1023.0f, float(mix(h + 3860u) % 1024u) / 1023.0f, float(mix(h + 3861u) % 1024u) / 1023.0f, float(mix(h + 3862u) % 4u) / 3.0f), ushort2(at.xy), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 49519u + in[5]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f8(t2, at, h, 1u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 3481u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(12u >> lod, 1u), max(10u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f9(t2, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 46643u + in[6]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_14_f10(t1, at, h, 1u); }
    }
    {
    uint owner = i, h = mix(owner * 5646u + in[1]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_14_seen_held {
    texture_buffer<uint, access::read> t0;
};

kernel void written_14_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_14_seen_held &held [[buffer(2)]],
    texturecube<ushort, access::read> t1 [[texture(0)]],
    texture2d<float, access::read> t2 [[texture(1)]],
    array<texture2d<float, access::read>, 2> t3 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = held.t0.read(at.x);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 384u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(0u));
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t1.read(uint2(at.xy), at.z % 6u, 1u);
        hash1 = ((((hash1) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t2.read(ushort2(at.xy), ushort(0u));
        hash2 = ((((hash2) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 30u; p += 64u) {
        uint3 at = uint3(p % 6u, p / 6u % 5u, p / 30u);
        auto got = t2.read(ushort2(at.xy), ushort(1u));
        hash2 = ((((hash2) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 9u, p / 72u);
        auto got = t3[0].read(uint2(at.xy), 0u);
        hash3 = ((hash3) * 31u + uint(int(round(float(got.x) * 65535.0f)))) * 31u + uint(int(round(float(got.y) * 65535.0f)));
    }
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t3[1].read(uint2(at.xy));
        hash3 = (((hash3) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    out[704u + i] = hash3;
}

[[gnu::noinline]] static void written_15_f0(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2158u) % 128u), float(mix(h + 2159u) % 128u), float(mix(h + 2160u) % 64u), 0), ushort2(at.xy));
}

static void written_15_f1(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 665u) % 1024u) / 1023.0f, float(mix(h + 666u) % 1024u) / 1023.0f, float(mix(h + 667u) % 1024u) / 1023.0f, float(mix(h + 668u) % 4u) / 3.0f), ushort2(at.xy), ushort(0u));
}

kernel void written_15(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<ushort, access::write> t0 [[texture(0)]],
    array<texture2d<float, access::write>, 2> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 16496u + in[5]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 3439u) % 1024u), ushort(mix(h + 3440u) % 1024u), ushort(mix(h + 3441u) % 1024u), ushort(mix(h + 3442u) % 4u)), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 12466u + in[6]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_15_f0(t1[in[1] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 12551u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_15_f1(t1[in[2] & 1u], at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 61455u + in[2]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1[in[1] & 1u].write(float4(float(mix(h + 2335u) % 128u), float(mix(h + 2336u) % 128u), float(mix(h + 2337u) % 64u), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 32300u + in[5]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(ushort4(ushort(mix(h + 3049u) % 1024u), ushort(mix(h + 3050u) % 1024u), ushort(mix(h + 3051u) % 1024u), ushort(mix(h + 3052u) % 4u)), ushort2(at.xy)); }
    }
    out[i] = i;
}

kernel void written_15_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<ushort, access::read> t0 [[texture(0)]],
    array<texture2d<float, access::read>, 2> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 8u, p / 96u);
        auto got = t0.read(uint2(at.xy));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t1[0].read(uint2(at.xy), 0u);
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 30u; p += 64u) {
        uint3 at = uint3(p % 6u, p / 6u % 5u, p / 30u);
        auto got = t1[0].read(ushort2(at.xy), ushort(1u));
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = t1[1].read(ushort2(at.xy), ushort(0u));
        hash1 = (((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    out[576u + i] = hash1;
}

[[gnu::noinline]] static void written_16_f0(texture2d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3271u) % 256u), 0, 0, 0), uint2(at.xy), at.z, 0u);
}

static void written_16_f1(texture3d<int, access::write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 505u) % 80001u) - 40000), 0, 0, 0), uint3(at.xyz), lod);
}

static void written_16_f2(texture3d<int, access::write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 1537u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(1u));
}

static void written_16_f3(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 1135u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1136u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1137u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1138u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z));
}

static void written_16_f4(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 1017u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1018u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1019u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1020u) % 255u) - 127) / 127.0f)), uint(at.x), at.z);
}

static void written_16_f5(texture1d_array<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 2289u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2290u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2291u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2292u) % 255u) - 127) / 127.0f)), uint(at.x), at.z);
}

struct written_16_held {
    array<texture2d_array<uint, access::read_write>, 2> t0;
    texture3d<int, access::write> t2;
};

kernel void written_16(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_16_held &held [[buffer(2)]],
    texture1d_array<half, access::write> t1 [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 42968u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_16_f0(held.t0[in[0] & 1u], at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 64701u + in[2]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 1048u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1049u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1050u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1051u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 57009u + in[0]);
    uint3 size = uint3(4u, 4u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 155u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(1u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 25228u + in[7]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 2754u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2755u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2756u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2757u) % 255u) - 127) / 127.0f)), uint(at.x), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 46825u + in[1]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_16_f1(held.t2, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 42968u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[4] & 1u].read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 24673u + in[1]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 3967u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 19351u + in[6]);
    uint3 size = uint3(4u, 4u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_16_f2(held.t2, at, h, 1u); }
    }
    {
    uint owner = i, h = mix(owner * 42968u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[5] & 1u].read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 14091u + in[6]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 3853u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3854u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3855u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 3856u) % 255u) - 127) / 127.0f)), uint(at.x), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 34447u + in[2]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 185u) % 80001u) - 40000), 0, 0, 0), uint3(at.xyz), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 20320u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 2898u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 23809u + in[3]);
    uint3 size = uint3(4u, 4u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(int4(int(int(mix(h + 833u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 64400u + in[6]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_16_f3(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 53766u + in[3]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_16_f4(t1, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 42968u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[6] & 1u].read(uint2(at.xy), at.z, 0u);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 42968u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[4] & 1u].read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 48413u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[4] & 1u].write(uint4(uint(mix(h + 2270u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    held.t0[0].fence();
    held.t0[1].fence();
    {
    uint owner = i, h = mix(owner * 7270u + in[0]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0[in[6] & 1u].write(uint4(uint(mix(h + 2649u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 2064u + in[5]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_16_f5(t1, at, h, 0u); }
    }
    held.t0[0].fence();
    held.t0[1].fence();
    {
    uint owner = i, h = mix(owner * 7270u + in[0]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[1] & 1u].read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 4u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 52652u + in[7]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 1200u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1201u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1202u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 1203u) % 255u) - 127) / 127.0f)), uint(at.x), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 40156u + in[0]);
    uint3 size = uint3(64u, 1u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(half4(half(float(int(mix(h + 2209u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2210u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2211u) % 255u) - 127) / 127.0f), half(float(int(mix(h + 2212u) % 255u) - 127) / 127.0f)), ushort(at.x), ushort(at.z)); }
    }
    {
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 6961u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[6] & 1u].read(ushort2(at.xy), ushort(at.z), ushort(0u));
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 7270u + in[0]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[7] & 1u].read(uint2(at.xy), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 6961u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0[in[1] & 1u].read(ushort2(at.xy), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_16_seen_held {
    array<texture2d_array<uint, access::read>, 2> t0;
    texture3d<int, access::read> t2;
};

kernel void written_16_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_16_seen_held &held [[buffer(2)]],
    texture1d_array<half, access::read> t1 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t0[0].read(ushort2(at.xy), ushort(at.z));
        hash0 = (hash0) * 31u + uint(got.x);
    }
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = held.t0[1].read(uint2(at.xy), at.z);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 64u, p / 64u % 1u, p / 64u);
        auto got = t1.read(ushort(at.x), ushort(at.z));
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 127.0f)))) * 31u + uint(int(round(float(got.y) * 127.0f)))) * 31u + uint(int(round(float(got.z) * 127.0f)))) * 31u + uint(int(round(float(got.w) * 127.0f)));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t2.read(uint3(at.xyz), 0u);
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = held.t2.read(ushort3(at.xyz), ushort(1u));
        hash2 = (hash2) * 31u + uint(int(got.x));
    }
    out[640u + i] = hash2;
}

[[gnu::noinline]] static void written_17_f0(texture2d<half, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(int(mix(h + 3348u) % 4095u) - 2047)), half(float(int(mix(h + 3349u) % 4095u) - 2047)), half(float(int(mix(h + 3350u) % 4095u) - 2047)), half(float(int(mix(h + 3351u) % 4095u) - 2047))), uint2(at.xy));
}

[[gnu::noinline]] static void written_17_f1(texture1d_array<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 98u)), 0, 0, 0), uint(at.x), at.z);
}

kernel void written_17(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::read_write> t0 [[texture(0)]],
    texture1d_array<uint, access::read_write> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 20819u + in[2]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 1354u) % 4095u) - 2047)), half(float(int(mix(h + 1355u) % 4095u) - 2047)), half(float(int(mix(h + 1356u) % 4095u) - 2047)), half(float(int(mix(h + 1357u) % 4095u) - 2047))), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 36503u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 2315u)), 0, 0, 0), ushort(at.x), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 36503u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 20217u + in[2]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 850u) % 4095u) - 2047)), half(float(int(mix(h + 851u) % 4095u) - 2047)), half(float(int(mix(h + 852u) % 4095u) - 2047)), half(float(int(mix(h + 853u) % 4095u) - 2047))), uint2(at.xy)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 33191u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 2502u) % 4095u) - 2047)), half(float(int(mix(h + 2503u) % 4095u) - 2047)), half(float(int(mix(h + 2504u) % 4095u) - 2047)), half(float(int(mix(h + 2505u) % 4095u) - 2047))), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 36503u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 36503u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort(at.x), ushort(at.z));
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + lane % 1u, h = mix(owner * 43703u + in[2]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2428u) >> 16;
    if (p < many) { t1.atomic_fetch_add(at.x, at.z, uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 36503u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 56106u + in[0]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_17_f0(t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 33191u + in[6]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 27705u + in[7]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(uint4(uint(mix(h + 2057u)), 0, 0, 0), uint(at.x), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 59406u + in[3]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 280u) % 4095u) - 2047)), half(float(int(mix(h + 281u) % 4095u) - 2047)), half(float(int(mix(h + 282u) % 4095u) - 2047)), half(float(int(mix(h + 283u) % 4095u) - 2047))), uint2(at.xy)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 19301u + in[4]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(0u));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 50099u + in[0]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_17_f1(t1, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 36503u + in[1]);
    uint3 size = uint3(32u, 1u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint(at.x), at.z);
        word = uint(got.x);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 38794u + in[7]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(half4(half(float(int(mix(h + 15u) % 4095u) - 2047)), half(float(int(mix(h + 16u) % 4095u) - 2047)), half(float(int(mix(h + 17u) % 4095u) - 2047)), half(float(int(mix(h + 18u) % 4095u) - 2047))), uint2(at.xy)); }
    }
    t0.fence();
    {
    uint owner = i, h = mix(owner * 56106u + in[0]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_17_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::read> t0 [[texture(0)]],
    texture1d_array<uint, access::read> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 9u, p / 9u % 8u, p / 72u);
        auto got = t0.read(ushort2(at.xy), ushort(0u));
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

[[gnu::noinline]] static void written_18_f0(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 934u) % 128u)), half(float(mix(h + 935u) % 128u)), half(float(mix(h + 936u) % 64u)), 0), uint2(at.xy), 0u);
}

[[gnu::noinline]] static void written_18_f1(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 2096u) % 128u)), half(float(mix(h + 2097u) % 128u)), half(float(mix(h + 2098u) % 64u)), 0), uint2(at.xy));
}

static void written_18_f2(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 2487u) % 65536u) / 65535.0f, float(mix(h + 2488u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy), 0u);
}

static void written_18_f3(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 1251u) % 128u)), half(float(mix(h + 1252u) % 128u)), half(float(mix(h + 1253u) % 64u)), 0), uint2(at.xy), 0u);
}

static void written_18_f4(texture2d<half, access::write> t, uint3 at, uint h, uint lod) {
    t.write(half4(half(float(mix(h + 435u) % 128u)), half(float(mix(h + 436u) % 128u)), half(float(mix(h + 437u) % 64u)), 0), ushort2(at.xy));
}

static void written_18_f5(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 608u) % 65536u) / 65535.0f, float(mix(h + 609u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy));
}

static void written_18_f6(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1186u) % 65536u) / 65535.0f, float(mix(h + 1187u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy));
}

struct written_18_held {
    texture2d<float, access::write> t0;
    texture2d<half, access::write> t2;
};

kernel void written_18(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_18_held &held [[buffer(2)]],
    texturecube_array<float, access::read_write> t1 [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 19260u + in[7]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 1512u) % 65536u) / 65535.0f, float(mix(h + 1513u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 35923u + in[3]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 565u) % 4095u) - 2047), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
    {
    uint owner = i, h = mix(owner * 46980u + in[5]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f0(held.t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 21698u + in[6]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(half4(half(float(mix(h + 1810u) % 128u)), half(float(mix(h + 1811u) % 128u)), half(float(mix(h + 1812u) % 64u)), 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 13343u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(half4(half(float(mix(h + 3386u) % 128u)), half(float(mix(h + 3387u) % 128u)), half(float(mix(h + 3388u) % 64u)), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 6757u + in[0]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 813u) % 65536u) / 65535.0f, float(mix(h + 814u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 15249u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u));
        word = uint(int(got.x));
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 22802u + in[2]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(half4(half(float(mix(h + 3451u) % 128u)), half(float(mix(h + 3452u) % 128u)), half(float(mix(h + 3453u) % 64u)), 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 39283u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 337u) % 65536u) / 65535.0f, float(mix(h + 338u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 23079u + in[1]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(half4(half(float(mix(h + 3922u) % 128u)), half(float(mix(h + 3923u) % 128u)), half(float(mix(h + 3924u) % 64u)), 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 15249u + in[0]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = i, h = mix(owner * 19772u + in[4]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 2742u) % 65536u) / 65535.0f, float(mix(h + 2743u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38131u + in[3]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f1(held.t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 27564u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f2(held.t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 27894u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f3(held.t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 33927u + in[0]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f4(held.t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 56384u + in[4]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 1194u) % 4095u) - 2047), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
    {
    uint owner = i, h = mix(owner * 14307u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 672u) % 65536u) / 65535.0f, float(mix(h + 673u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 32490u + in[1]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 1498u) % 65536u) / 65535.0f, float(mix(h + 1499u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 35923u + in[3]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 9723u + in[2]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 1740u) % 65536u) / 65535.0f, float(mix(h + 1741u) % 65536u) / 65535.0f, 0, 0), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 44872u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t2.write(half4(half(float(mix(h + 1516u) % 128u)), half(float(mix(h + 1517u) % 128u)), half(float(mix(h + 1518u) % 64u)), 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 40852u + in[6]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u);
        word = uint(int(got.x));
    }
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = i, h = mix(owner * 35923u + in[3]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, at.z / 6u, 0u);
        word = uint(int(got.x));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 56384u + in[4]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u));
        word = uint(int(got.x));
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 4593u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 3248u) % 65536u) / 65535.0f, float(mix(h + 3249u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 31445u + in[5]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 3405u) % 65536u) / 65535.0f, float(mix(h + 3406u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 34748u + in[2]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f5(held.t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 30738u + in[7]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(float4(float(int(mix(h + 3853u) % 4095u) - 2047), 0, 0, 0), ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 48513u + in[4]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_18_f6(held.t0, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 35923u + in[3]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u));
        word = uint(int(got.x));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 40852u + in[6]);
    uint3 size = uint3(4u, 4u, 12u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u), ushort(0u));
        word = uint(int(got.x));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_18_seen_held {
    texture2d<float, access::read> t0;
    texture2d<half, access::read> t2;
};

kernel void written_18_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_18_seen_held &held [[buffer(2)]],
    texturecube_array<float, access::read> t1 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 9u, p / 72u);
        auto got = held.t0.read(uint2(at.xy));
        hash0 = ((hash0) * 31u + uint(int(round(float(got.x) * 65535.0f)))) * 31u + uint(int(round(float(got.y) * 65535.0f)));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(at.z / 6u), ushort(0u));
        hash1 = (hash1) * 31u + uint(int(got.x));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = held.t2.read(ushort2(at.xy), ushort(0u));
        hash2 = (((hash2) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    out[640u + i] = hash2;
}

[[gnu::noinline]] static void written_19_f0(texture3d<int, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 4080u) % 80001u) - 40000), 0, 0, 0), ushort3(at.xyz), ushort(1u));
}

static void written_19_f1(texture2d_array<int, access::write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 336u) % 180001u) - 90000), int(int(mix(h + 337u) % 180001u) - 90000), int(int(mix(h + 338u) % 180001u) - 90000), int(int(mix(h + 339u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(0u));
}

static void written_19_f2(texture_buffer<uint, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3866u)), 0, 0, 0), at.x);
}

kernel void written_19(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read_write> t0 [[texture(0)]],
    texture2d_array<int, access::write> t1 [[texture(1)]],
    texture2d<uint, access::read_write> t2 [[texture(2)]],
    texture3d<int, access::read_write> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 18448u + in[5]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2653u)), 0, 0, 0), at.x); }
    }
    {
    uint owner = i, h = mix(owner * 4013u + in[7]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(int4(int(int(mix(h + 1889u) % 180001u) - 90000), int(int(mix(h + 1890u) % 180001u) - 90000), int(int(mix(h + 1891u) % 180001u) - 90000), int(int(mix(h + 1892u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 27717u + in[1]);
    uint3 size = uint3(16u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1412u)), 0, 0, 0), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 43819u + in[6]);
    uint3 size = uint3(4u, 4u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_19_f0(t3, at, h, 1u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 27717u + in[1]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), lod);
        word = uint(got.x);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 6106u + in[2]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(int4(int(int(mix(h + 395u) % 180001u) - 90000), int(int(mix(h + 396u) % 180001u) - 90000), int(int(mix(h + 397u) % 180001u) - 90000), int(int(mix(h + 398u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(1u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 44491u + in[1]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_19_f1(t1, at, h, 0u); }
    }
    {
    uint owner = group * 16u + (lane + 11u) % 16u, h = mix(owner * 27717u + in[1]);
    uint3 size = uint3(4u, 2u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(2u));
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 39862u + in[2]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 1586u) >> 16;
    if (p < many && lod == 0) { t2.atomic_fetch_or(uint2(at.xy), uint4(more)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 27717u + in[1]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(uint2(at.xy), lod);
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 18448u + in[5]);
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
    uint owner = group * 16u + (lane + 9u) % 16u, h = mix(owner * 18448u + in[5]);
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
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 57339u + in[7]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_19_f2(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 49757u + in[2]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(int4(int(int(mix(h + 3790u) % 180001u) - 90000), int(int(mix(h + 3791u) % 180001u) - 90000), int(int(mix(h + 3792u) % 180001u) - 90000), int(int(mix(h + 3793u) % 180001u) - 90000)), uint2(at.xy), at.z, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 30014u + in[5]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(int4(int(int(mix(h + 2176u) % 180001u) - 90000), int(int(mix(h + 2177u) % 180001u) - 90000), int(int(mix(h + 2178u) % 180001u) - 90000), int(int(mix(h + 2179u) % 180001u) - 90000)), uint2(at.xy), at.z, lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 17473u + in[0]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(int4(int(int(mix(h + 446u) % 180001u) - 90000), int(int(mix(h + 447u) % 180001u) - 90000), int(int(mix(h + 448u) % 180001u) - 90000), int(int(mix(h + 449u) % 180001u) - 90000)), uint2(at.xy), at.z, 1u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 49963u + in[5]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(int4(int(int(mix(h + 3592u) % 180001u) - 90000), int(int(mix(h + 3593u) % 180001u) - 90000), int(int(mix(h + 3594u) % 180001u) - 90000), int(int(mix(h + 3595u) % 180001u) - 90000)), uint2(at.xy), at.z, lod); }
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 43819u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), max(4u >> lod, 1u));
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(uint3(at.xyz), lod);
        word = uint(int(got.x));
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 5051u + in[2]);
    uint3 size = uint3(8u, 8u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 947u) >> 16;
    if (p < many) { t3.atomic_fetch_sub(uint3(at.xyz), int4(int(more) - 32768)); }
    }
    {
    uint owner = group * 16u + lane % 5u, h = mix(owner * 18293u + in[7]);
    uint3 size = uint3(4u, 4u, 2u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 766u) >> 16;
    if (p < many && false) { t3.atomic_fetch_sub(uint3(at.xyz), int4(int(more) - 32768)); }
    }
    {
    uint owner = i, h = mix(owner * 57339u + in[7]);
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
    uint owner = i, h = mix(owner * 18448u + in[5]);
    uint3 size = uint3(256u, 1u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(at.x);
        word = uint(got.x);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_19_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture_buffer<uint, access::read> t0 [[texture(0)]],
    texture2d_array<int, access::read> t1 [[texture(1)]],
    texture2d<uint, access::read> t2 [[texture(2)]],
    texture3d<int, access::read> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 256u, p / 256u % 1u, p / 256u);
        auto got = t0.read(at.x);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t1.read(uint2(at.xy), at.z, 0u);
        hash1 = ((((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t1.read(ushort2(at.xy), ushort(at.z), ushort(1u));
        hash1 = ((((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 8u, p / 128u);
        auto got = t2.read(uint2(at.xy), 0u);
        hash2 = (hash2) * 31u + uint(got.x);
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t2.read(ushort2(at.xy), ushort(1u));
        hash2 = (hash2) * 31u + uint(got.x);
    }
    for (uint p = i; p < 8u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 2u, p / 8u);
        auto got = t2.read(ushort2(at.xy), ushort(2u));
        hash2 = (hash2) * 31u + uint(got.x);
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 256u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t3.read(uint3(at.xyz), 0u);
        hash3 = (hash3) * 31u + uint(int(got.x));
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t3.read(ushort3(at.xyz), ushort(1u));
        hash3 = (hash3) * 31u + uint(int(got.x));
    }
    out[704u + i] = hash3;
}

[[gnu::noinline]] static void written_20_f0(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3418u) % 1024u), uint(mix(h + 3419u) % 1024u), uint(mix(h + 3420u) % 1024u), uint(mix(h + 3421u) % 4u)), uint2(at.xy));
}

static void written_20_f1(texturecube<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 3513u) % 256u), ushort(mix(h + 3514u) % 256u), ushort(mix(h + 3515u) % 256u), ushort(mix(h + 3516u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
}

[[gnu::noinline]] static void written_20_f2(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1092u)), uint(mix(h + 1093u)), 0, 0), ushort2(at.xy), ushort(0u));
}

[[gnu::noinline]] static void written_20_f3(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 718u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

[[gnu::noinline]] static void written_20_f4(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2517u)), uint(mix(h + 2518u)), 0, 0), uint2(at.xy), 0u);
}

static void written_20_f5(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1861u) % 1024u), uint(mix(h + 1862u) % 1024u), uint(mix(h + 1863u) % 1024u), uint(mix(h + 1864u) % 4u)), ushort2(at.xy));
}

[[gnu::noinline]] static void written_20_f6(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 3613u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z), ushort(0u));
}

static void written_20_f7(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 4066u)), uint(mix(h + 4067u)), 0, 0), ushort2(at.xy), ushort(0u));
}

static void written_20_f8(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 2086u)), uint(mix(h + 2087u)), 0, 0), ushort2(at.xy));
}

static void written_20_f9(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 4063u) % 1024u), uint(mix(h + 4064u) % 1024u), uint(mix(h + 4065u) % 1024u), uint(mix(h + 4066u) % 4u)), ushort2(at.xy));
}

static void written_20_f10(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 605u) % 1024u), uint(mix(h + 606u) % 1024u), uint(mix(h + 607u) % 1024u), uint(mix(h + 608u) % 4u)), ushort2(at.xy));
}

static void written_20_f11(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 90u) % 256u), 0, 0, 0), uint2(at.xy), at.z);
}

static void written_20_f12(texturecube<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 747u) % 256u), ushort(mix(h + 748u) % 256u), ushort(mix(h + 749u) % 256u), ushort(mix(h + 750u) % 256u)), uint2(at.xy), at.z % 6u, lod);
}

static void written_20_f13(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 2082u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

static void written_20_f14(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1645u)), uint(mix(h + 1646u)), 0, 0), ushort2(at.xy));
}

[[gnu::noinline]] static void written_20_f15(texturecube<ushort, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 3089u) % 256u), ushort(mix(h + 3090u) % 256u), ushort(mix(h + 3091u) % 256u), ushort(mix(h + 3092u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(1u));
}

static void written_20_f16(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 3434u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

static void written_20_f17(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 700u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

[[gnu::noinline]] static void written_20_f18(texture2d_array<ushort, access::write> t, uint3 at, uint h, uint lod) {
    t.write(ushort4(ushort(mix(h + 2015u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z));
}

static void written_20_f19(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 558u)), uint(mix(h + 559u)), 0, 0), uint2(at.xy));
}

[[gnu::noinline]] static void written_20_f20(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 3351u) % 1024u), uint(mix(h + 3352u) % 1024u), uint(mix(h + 3353u) % 1024u), uint(mix(h + 3354u) % 4u)), ushort2(at.xy));
}

[[gnu::noinline]] static void written_20_f21(texture2d<uint, access::write> t, uint3 at, uint h, uint lod) {
    t.write(uint4(uint(mix(h + 1918u)), uint(mix(h + 1919u)), 0, 0), ushort2(at.xy), ushort(0u));
}

kernel void written_20(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<uint, access::write> t0 [[texture(0)]],
    texturecube<ushort, access::read_write> t1 [[texture(1)]],
    texture2d<uint, access::write> t2 [[texture(2)]],
    texture2d_array<ushort, access::write> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 22080u + in[5]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f0(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 65225u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f1(t1, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 59898u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2473u)), uint(mix(h + 2474u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 58217u + in[0]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 643u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 37922u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 997u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 43937u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f2(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 10425u + in[0]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 121u)), uint(mix(h + 122u)), 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 22137u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f3(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 24819u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f4(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 38476u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2279u)), uint(mix(h + 2280u)), 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 46892u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1901u)), uint(mix(h + 1902u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 24977u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 3790u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 58330u + in[5]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 1975u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 65225u + in[0]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(0u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 52963u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 836u)), uint(mix(h + 837u)), 0, 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 46490u + in[7]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f5(t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 18618u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 916u)), uint(mix(h + 917u)), 0, 0), ushort2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 27556u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f6(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 6111u + in[3]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 1993u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 34632u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3991u)), uint(mix(h + 3992u)), 0, 0), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 5u) % 16u, h = mix(owner * 65225u + in[0]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 1u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 36965u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 3698u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 46727u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f7(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 12319u + in[2]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 768u) % 1024u), uint(mix(h + 769u) % 1024u), uint(mix(h + 770u) % 1024u), uint(mix(h + 771u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 21789u + in[5]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 2704u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 55514u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 1462u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 4806u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 2723u) % 256u), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 27771u + in[3]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2883u) % 1024u), uint(mix(h + 2884u) % 1024u), uint(mix(h + 2885u) % 1024u), uint(mix(h + 2886u) % 4u)), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 49748u + in[3]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 923u) % 1024u), uint(mix(h + 924u) % 1024u), uint(mix(h + 925u) % 1024u), uint(mix(h + 926u) % 4u)), ushort2(at.xy)); }
    }
    {
    uint owner = group * 16u + (lane + 6u) % 16u, h = mix(owner * 65225u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 43368u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f8(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 38367u + in[3]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1143u)), uint(mix(h + 1144u)), 0, 0), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 31832u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 920u)), uint(mix(h + 921u)), 0, 0), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 21183u + in[3]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 372u)), uint(mix(h + 373u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 4227u + in[0]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2025u) % 1024u), uint(mix(h + 2026u) % 1024u), uint(mix(h + 2027u) % 1024u), uint(mix(h + 2028u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 35665u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 3499u)), uint(mix(h + 3500u)), 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 64463u + in[6]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 2746u) % 256u), ushort(mix(h + 2747u) % 256u), ushort(mix(h + 2748u) % 256u), ushort(mix(h + 2749u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 20188u + in[5]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f9(t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 41183u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2993u)), uint(mix(h + 2994u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 42988u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 257u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 31798u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2244u)), uint(mix(h + 2245u)), 0, 0), uint2(at.xy), 0u); }
    }
    {
    uint owner = i, h = mix(owner * 40987u + in[7]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f10(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 46260u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f11(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 50973u + in[3]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 984u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    {
    uint owner = i, h = mix(owner * 19683u + in[4]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 3550u) % 256u), ushort(mix(h + 3551u) % 256u), ushort(mix(h + 3552u) % 256u), ushort(mix(h + 3553u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(1u)); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 32711u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f12(t1, at, h, lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 13u) % 16u, h = mix(owner * 27403u + in[3]);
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
    out[i * 8u + 3u] = word;
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 65225u + in[0]);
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
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 12059u + in[2]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 3657u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 51186u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 1433u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 56026u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 3393u) % 256u), ushort(mix(h + 3394u) % 256u), ushort(mix(h + 3395u) % 256u), ushort(mix(h + 3396u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod)); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 57626u + in[6]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(1u));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 5u] = word;
    }
    {
    uint owner = i, h = mix(owner * 14591u + in[2]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 505u) % 1024u), uint(mix(h + 506u) % 1024u), uint(mix(h + 507u) % 1024u), uint(mix(h + 508u) % 4u)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 13280u + in[0]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 855u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 6894u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f13(t3, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 4923u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 3035u) % 256u), ushort(mix(h + 3036u) % 256u), ushort(mix(h + 3037u) % 256u), ushort(mix(h + 3038u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    {
    uint owner = i, h = mix(owner * 61369u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f14(t2, at, h, 0u); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 43184u + in[4]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 1744u) % 256u), ushort(mix(h + 1745u) % 256u), ushort(mix(h + 1746u) % 256u), ushort(mix(h + 1747u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(1u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 25844u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2369u)), uint(mix(h + 2370u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 23042u + in[2]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f15(t1, at, h, 1u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 13557u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1639u)), uint(mix(h + 1640u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 9087u + in[6]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 3160u) % 256u), ushort(mix(h + 3161u) % 256u), ushort(mix(h + 3162u) % 256u), ushort(mix(h + 3163u) % 256u)), uint2(at.xy), at.z % 6u, 1u); }
    }
    {
    uint owner = i, h = mix(owner * 10606u + in[0]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 3908u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 47633u + in[3]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 1394u) % 256u), 0, 0, 0), uint2(at.xy), at.z); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 10174u + in[3]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f16(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 9728u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f17(t3, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 40809u + in[3]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2875u)), uint(mix(h + 2876u)), 0, 0), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 44094u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 645u)), uint(mix(h + 646u)), 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 45435u + in[7]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 1423u) % 256u), ushort(mix(h + 1424u) % 256u), ushort(mix(h + 1425u) % 256u), ushort(mix(h + 1426u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 43835u + in[1]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 3876u) % 256u), ushort(mix(h + 3877u) % 256u), ushort(mix(h + 3878u) % 256u), ushort(mix(h + 3879u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(1u)); }
    }
    {
    uint owner = i, h = mix(owner * 41246u + in[7]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f18(t3, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 38765u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 997u)), uint(mix(h + 998u)), 0, 0), ushort2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 3801u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f19(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 948u + in[7]);
    uint3 size = uint3(12u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f20(t0, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 65225u + in[0]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(ushort2(at.xy), ushort(at.z % 6u), ushort(lod));
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 52200u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 2585u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 12889u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2060u)), uint(mix(h + 2061u)), 0, 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 4229u + in[6]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 1034u) % 256u), 0, 0, 0), uint2(at.xy), at.z, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 26164u + in[2]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_20_f21(t2, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 7175u + in[4]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 2511u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 48578u + in[1]);
    uint3 size = uint3(8u, 4u, 4u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(ushort4(ushort(mix(h + 2287u) % 256u), 0, 0, 0), ushort2(at.xy), ushort(at.z)); }
    }
    {
    uint owner = i, h = mix(owner * 58936u + in[4]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 1054u) % 256u), ushort(mix(h + 1055u) % 256u), ushort(mix(h + 1056u) % 256u), ushort(mix(h + 1057u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod)); }
    }
    {
    uint owner = i, h = mix(owner * 11804u + in[6]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 2035u)), uint(mix(h + 2036u)), 0, 0), ushort2(at.xy)); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 55438u + in[4]);
    uint3 size = uint3(8u, 8u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 1203u) % 256u), ushort(mix(h + 1204u) % 256u), ushort(mix(h + 1205u) % 256u), ushort(mix(h + 1206u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(0u)); }
    }
    t1.fence();
    {
    uint owner = i, h = mix(owner * 34762u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t1.write(ushort4(ushort(mix(h + 1172u) % 256u), ushort(mix(h + 1173u) % 256u), ushort(mix(h + 1174u) % 256u), ushort(mix(h + 1175u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 3u) % 16u, h = mix(owner * 23042u + in[2]);
    uint3 size = uint3(4u, 4u, 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t1.read(uint2(at.xy), at.z % 6u, 1u);
        word = (((uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[i * 8u + 7u] = word;
    }
}

kernel void written_20_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<uint, access::read> t0 [[texture(0)]],
    texturecube<ushort, access::read> t1 [[texture(1)]],
    texture2d<uint, access::read> t2 [[texture(2)]],
    texture2d_array<ushort, access::read> t3 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 8u, p / 96u);
        auto got = t0.read(ushort2(at.xy));
        hash0 = ((((hash0) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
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
    for (uint p = i; p < 64u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t2.read(uint2(at.xy), 0u);
        hash2 = ((hash2) * 31u + uint(got.x)) * 31u + uint(got.y);
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t3.read(uint2(at.xy), at.z);
        hash3 = (hash3) * 31u + uint(got.x);
    }
    out[704u + i] = hash3;
}

[[gnu::noinline]] static void written_21_f0(texture2d<float, access::write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(mix(h + 1364u) % 128u), float(mix(h + 1365u) % 128u), float(mix(h + 1366u) % 64u), 0), uint2(at.xy), 0u);
}

struct written_21_held {
    texture2d<float, access::write> t0;
    array<texture2d<float, access::write>, 2> t1;
};

kernel void written_21(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_21_held &held [[buffer(2)]],
    texturecube<uint, access::write> t2 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 34299u + in[1]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(mix(h + 2007u) % 128u), float(mix(h + 2008u) % 128u), float(mix(h + 2009u) % 64u), 0), uint2(at.xy)); }
    }
    {
    uint owner = i, h = mix(owner * 28379u + in[6]);
    uint3 size = uint3(8u, 9u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1[in[1] & 1u].write(float4(float(mix(h + 1410u) % 65536u) / 65535.0f, float(mix(h + 1411u) % 65536u) / 65535.0f, 0, 0), ushort2(at.xy), ushort(0u)); }
    }
    {
    uint owner = i, h = mix(owner * 26491u + in[5]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1670u) % 256u), uint(mix(h + 1671u) % 256u), uint(mix(h + 1672u) % 256u), uint(mix(h + 1673u) % 256u)), ushort2(at.xy), ushort(at.z % 6u), ushort(lod)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = i, h = mix(owner * 12495u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 6u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(uint4(uint(mix(h + 1285u) % 256u), uint(mix(h + 1286u) % 256u), uint(mix(h + 1287u) % 256u), uint(mix(h + 1288u) % 256u)), uint2(at.xy), at.z % 6u, lod); }
    }
    {
    uint owner = i, h = mix(owner * 47818u + in[1]);
    uint3 size = uint3(6u, 5u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t1[in[5] & 1u].write(float4(float(mix(h + 540u) % 1024u) / 1023.0f, float(mix(h + 541u) % 1024u) / 1023.0f, float(mix(h + 542u) % 1024u) / 1023.0f, float(mix(h + 543u) % 4u) / 3.0f), uint2(at.xy), 1u); }
    }
    {
    uint owner = i, h = mix(owner * 48031u + in[4]);
    uint3 size = uint3(12u, 10u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_21_f0(held.t0, at, h, 0u); }
    }
    out[i] = i;
}

struct written_21_seen_held {
    texture2d<float, access::read> t0;
    array<texture2d<float, access::read>, 2> t1;
};

kernel void written_21_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_21_seen_held &held [[buffer(2)]],
    texturecube<uint, access::read> t2 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = held.t0.read(uint2(at.xy));
        hash0 = (((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z));
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 120u; p += 64u) {
        uint3 at = uint3(p % 12u, p / 12u % 10u, p / 120u);
        auto got = held.t1[0].read(ushort2(at.xy), ushort(0u));
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 30u; p += 64u) {
        uint3 at = uint3(p % 6u, p / 6u % 5u, p / 30u);
        auto got = held.t1[0].read(uint2(at.xy), 1u);
        hash1 = ((((hash1) * 31u + uint(int(round(float(got.x) * 1023.0f)))) * 31u + uint(int(round(float(got.y) * 1023.0f)))) * 31u + uint(int(round(float(got.z) * 1023.0f)))) * 31u + uint(int(round(float(got.w) * 3.0f)));
    }
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 9u, p / 72u);
        auto got = held.t1[1].read(ushort2(at.xy));
        hash1 = ((hash1) * 31u + uint(int(round(float(got.x) * 65535.0f)))) * 31u + uint(int(round(float(got.y) * 65535.0f)));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 384u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t2.read(ushort2(at.xy), ushort(at.z % 6u), ushort(0u));
        hash2 = ((((hash2) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    for (uint p = i; p < 96u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t2.read(uint2(at.xy), at.z % 6u, 1u);
        hash2 = ((((hash2) * 31u + uint(got.x)) * 31u + uint(got.y)) * 31u + uint(got.z)) * 31u + uint(got.w);
    }
    out[640u + i] = hash2;
}

[[gnu::noinline]] static void written_22_f0(texture2d<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 3195u) % 4095u) - 2047), float(int(mix(h + 3196u) % 4095u) - 2047), float(int(mix(h + 3197u) % 4095u) - 2047), float(int(mix(h + 3198u) % 4095u) - 2047)), uint2(at.xy), 0u);
}

static void written_22_f1(texture2d_array<int, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 1021u) % 180001u) - 90000), int(int(mix(h + 1022u) % 180001u) - 90000), int(int(mix(h + 1023u) % 180001u) - 90000), int(int(mix(h + 1024u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(0u));
}

static void written_22_f2(texture2d_array<int, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 2524u) % 180001u) - 90000), int(int(mix(h + 2525u) % 180001u) - 90000), int(int(mix(h + 2526u) % 180001u) - 90000), int(int(mix(h + 2527u) % 180001u) - 90000)), uint2(at.xy), at.z, lod);
}

static void written_22_f3(texture2d_array<int, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(int4(int(int(mix(h + 1648u) % 180001u) - 90000), int(int(mix(h + 1649u) % 180001u) - 90000), int(int(mix(h + 1650u) % 180001u) - 90000), int(int(mix(h + 1651u) % 180001u) - 90000)), uint2(at.xy), at.z, lod);
}

struct written_22_held {
    texture2d<float, access::read_write> t1;
};

kernel void written_22(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_22_held &held [[buffer(2)]],
    texture2d<uint, access::read_write> t0 [[texture(0)]],
    texture2d_array<int, access::read_write> t2 [[texture(1)]],
    texture2d<short, access::read_write> t3 [[texture(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 36633u + in[7]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t0.write(uint4(uint(mix(h + 2537u)), 0, 0, 0), uint2(at.xy), lod); }
    }
    {
    uint owner = i, h = mix(owner * 6969u + in[4]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_22_f0(held.t1, at, h, 0u); }
    }
    {
    uint owner = i, h = mix(owner * 49312u + in[6]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(int4(int(int(mix(h + 2593u) % 180001u) - 90000), int(int(mix(h + 2594u) % 180001u) - 90000), int(int(mix(h + 2595u) % 180001u) - 90000), int(int(mix(h + 2596u) % 180001u) - 90000)), uint2(at.xy), at.z, 1u); }
    }
    {
    uint owner = i, h = mix(owner * 15147u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t3.write(short4(short(int(mix(h + 2810u) % 65536u) - 32768), 0, 0, 0), uint2(at.xy), lod); }
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 52791u + in[7]);
    uint3 size = uint3(8u, 8u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_22_f1(t2, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + lane % 2u, h = mix(owner * 45672u + in[4]);
    uint3 size = uint3(16u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint more = mix(i + 2231u) >> 16;
    if (p < many) { t0.atomic_fetch_add(uint2(at.xy), uint4(more)); }
    }
    {
    uint owner = i, h = mix(owner * 9656u + in[2]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_22_f2(t2, at, h, lod); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 9656u + in[2]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t2.read(ushort2(at.xy), ushort(at.z), ushort(1u));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    {
    uint owner = i, h = mix(owner * 36633u + in[7]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), lod);
        word = uint(got.x);
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 7u) % 16u, h = mix(owner * 36633u + in[7]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(lod));
        word = uint(got.x);
    }
    out[i * 8u + 2u] = word;
    }
    {
    uint owner = i, h = mix(owner * 36633u + in[7]);
    uint3 size = uint3(4u, 2u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(uint2(at.xy), 2u);
        word = uint(got.x);
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 5790u + in[1]);
    uint3 size = uint3(4u, 4u, 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { t2.write(int4(int(int(mix(h + 2359u) % 180001u) - 90000), int(int(mix(h + 2360u) % 180001u) - 90000), int(int(mix(h + 2361u) % 180001u) - 90000), int(int(mix(h + 2362u) % 180001u) - 90000)), ushort2(at.xy), ushort(at.z), ushort(1u)); }
    }
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 15147u + in[3]);
    uint3 size = uint3(16u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(ushort2(at.xy), ushort(0u));
        word = uint(int(got.x));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = group * 16u + (lane + 14u) % 16u, h = mix(owner * 45672u + in[4]);
    uint lod = (h >> 27) % 3u;
    uint3 size = uint3(max(16u >> lod, 1u), max(8u >> lod, 1u), 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t0.read(ushort2(at.xy), ushort(lod));
        word = uint(got.x);
    }
    out[i * 8u + 5u] = word;
    }
    t2.fence();
    {
    uint owner = i, h = mix(owner * 28558u + in[3]);
    uint lod = (h >> 27) % 2u;
    uint3 size = uint3(max(8u >> lod, 1u), max(8u >> lod, 1u), 3u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_22_f3(t2, at, h, lod); }
    }
    {
    uint owner = i, h = mix(owner * 6969u + in[4]);
    uint3 size = uint3(9u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t1.read(uint2(at.xy), 0u);
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = i, h = mix(owner * 15147u + in[3]);
    uint3 size = uint3(8u, 4u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = t3.read(uint2(at.xy), 1u);
        word = uint(int(got.x));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_22_seen_held {
    texture2d<float, access::read> t1;
};

kernel void written_22_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_22_seen_held &held [[buffer(2)]],
    texture2d<uint, access::read> t0 [[texture(0)]],
    texture2d_array<int, access::read> t2 [[texture(1)]],
    texture2d<short, access::read> t3 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 8u, p / 128u);
        auto got = t0.read(ushort2(at.xy), ushort(0u));
        hash0 = (hash0) * 31u + uint(got.x);
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t0.read(uint2(at.xy), 1u);
        hash0 = (hash0) * 31u + uint(got.x);
    }
    for (uint p = i; p < 8u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 2u, p / 8u);
        auto got = t0.read(ushort2(at.xy), ushort(2u));
        hash0 = (hash0) * 31u + uint(got.x);
    }
    out[512u + i] = hash0;
    uint hash1 = in[1];
    for (uint p = i; p < 72u; p += 64u) {
        uint3 at = uint3(p % 9u, p / 9u % 8u, p / 72u);
        auto got = held.t1.read(ushort2(at.xy));
        hash1 = ((((hash1) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[576u + i] = hash1;
    uint hash2 = in[2];
    for (uint p = i; p < 192u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = t2.read(uint2(at.xy), at.z, 0u);
        hash2 = ((((hash2) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    for (uint p = i; p < 48u; p += 64u) {
        uint3 at = uint3(p % 4u, p / 4u % 4u, p / 16u);
        auto got = t2.read(uint2(at.xy), at.z, 1u);
        hash2 = ((((hash2) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[640u + i] = hash2;
    uint hash3 = in[3];
    for (uint p = i; p < 128u; p += 64u) {
        uint3 at = uint3(p % 16u, p / 16u % 8u, p / 128u);
        auto got = t3.read(ushort2(at.xy), ushort(0u));
        hash3 = (hash3) * 31u + uint(int(got.x));
    }
    for (uint p = i; p < 32u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 4u, p / 32u);
        auto got = t3.read(uint2(at.xy), 1u);
        hash3 = (hash3) * 31u + uint(int(got.x));
    }
    out[704u + i] = hash3;
}

static void written_23_f0(texture2d<float, access::read_write> t, uint3 at, uint h, uint lod) {
    t.write(float4(float(int(mix(h + 1124u) % 140001u) - 70000), float(int(mix(h + 1125u) % 140001u) - 70000), float(int(mix(h + 1126u) % 140001u) - 70000), float(int(mix(h + 1127u) % 140001u) - 70000)), uint2(at.xy));
}

struct written_23_held {
    texture2d<float, access::read_write> t0;
};

kernel void written_23(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_23_held &held [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    {
    uint owner = i, h = mix(owner * 29192u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 2862u) % 140001u) - 70000), float(int(mix(h + 2863u) % 140001u) - 70000), float(int(mix(h + 2864u) % 140001u) - 70000), float(int(mix(h + 2865u) % 140001u) - 70000)), uint2(at.xy)); }
    }
    held.t0.fence();
    {
    uint owner = i, h = mix(owner * 21757u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { written_23_f0(held.t0, at, h, 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 10u) % 16u, h = mix(owner * 29192u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(ushort2(at.xy), ushort(0u));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 0u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 42292u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 2384u) % 140001u) - 70000), float(int(mix(h + 2385u) % 140001u) - 70000), float(int(mix(h + 2386u) % 140001u) - 70000), float(int(mix(h + 2387u) % 140001u) - 70000)), uint2(at.xy)); }
    }
    held.t0.fence();
    {
    uint owner = i, h = mix(owner * 5723u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 2361u) % 140001u) - 70000), float(int(mix(h + 2362u) % 140001u) - 70000), float(int(mix(h + 2363u) % 140001u) - 70000), float(int(mix(h + 2364u) % 140001u) - 70000)), ushort2(at.xy)); }
    }
    held.t0.fence();
    {
    uint owner = i, h = mix(owner * 32872u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 1949u) % 140001u) - 70000), float(int(mix(h + 1950u) % 140001u) - 70000), float(int(mix(h + 1951u) % 140001u) - 70000), float(int(mix(h + 1952u) % 140001u) - 70000)), ushort2(at.xy)); }
    }
    held.t0.fence();
    {
    uint owner = i, h = mix(owner * 61212u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 1550u) % 140001u) - 70000), float(int(mix(h + 1551u) % 140001u) - 70000), float(int(mix(h + 1552u) % 140001u) - 70000), float(int(mix(h + 1553u) % 140001u) - 70000)), uint2(at.xy), 0u); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 32872u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(ushort2(at.xy), ushort(0u));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 1u] = word;
    }
    {
    uint owner = group * 16u + (lane + 7u) % 16u, h = mix(owner * 42292u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 2u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 45175u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 1656u) % 140001u) - 70000), float(int(mix(h + 1657u) % 140001u) - 70000), float(int(mix(h + 1658u) % 140001u) - 70000), float(int(mix(h + 1659u) % 140001u) - 70000)), ushort2(at.xy)); }
    }
    held.t0.fence();
    {
    uint owner = i, h = mix(owner * 27423u + in[2]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 3047u) % 140001u) - 70000), float(int(mix(h + 3048u) % 140001u) - 70000), float(int(mix(h + 3049u) % 140001u) - 70000), float(int(mix(h + 3050u) % 140001u) - 70000)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture | mem_flags::mem_device);
    {
    uint owner = group * 16u + (lane + 12u) % 16u, h = mix(owner * 29192u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 3u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 21460u + in[4]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 1998u) % 140001u) - 70000), float(int(mix(h + 1999u) % 140001u) - 70000), float(int(mix(h + 2000u) % 140001u) - 70000), float(int(mix(h + 2001u) % 140001u) - 70000)), uint2(at.xy)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 8u) % 16u, h = mix(owner * 61212u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 4u] = word;
    }
    {
    uint owner = i, h = mix(owner * 29192u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(uint2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 5u] = word;
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = i, h = mix(owner * 20138u + in[5]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 2427u) % 140001u) - 70000), float(int(mix(h + 2428u) % 140001u) - 70000), float(int(mix(h + 2429u) % 140001u) - 70000), float(int(mix(h + 2430u) % 140001u) - 70000)), ushort2(at.xy), ushort(0u)); }
    }
    held.t0.fence();
    {
    uint owner = i, h = mix(owner * 9328u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    if (p < many) { held.t0.write(float4(float(int(mix(h + 2266u) % 140001u) - 70000), float(int(mix(h + 2267u) % 140001u) - 70000), float(int(mix(h + 2268u) % 140001u) - 70000), float(int(mix(h + 2269u) % 140001u) - 70000)), ushort2(at.xy), ushort(0u)); }
    }
    threadgroup_barrier(mem_flags::mem_texture);
    {
    uint owner = group * 16u + (lane + 15u) % 16u, h = mix(owner * 61212u + in[1]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 6u] = word;
    }
    {
    uint owner = group * 16u + (lane + 2u) % 16u, h = mix(owner * 45175u + in[7]);
    uint3 size = uint3(8u, 8u, 1u);
    uint many = size.x * size.y * size.z;
    uint p = owner + 64u * (h % max(1u, many / 64u));
    uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));
    uint word = h;
    if (p < many) {
        auto got = held.t0.read(ushort2(at.xy));
        word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[i * 8u + 7u] = word;
    }
}

struct written_23_seen_held {
    texture2d<float, access::read> t0;
};

kernel void written_23_seen(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant written_23_seen_held &held [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    uint hash0 = in[0];
    for (uint p = i; p < 64u; p += 64u) {
        uint3 at = uint3(p % 8u, p / 8u % 8u, p / 64u);
        auto got = held.t0.read(uint2(at.xy));
        hash0 = ((((hash0) * 31u + uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    }
    out[512u + i] = hash0;
}
