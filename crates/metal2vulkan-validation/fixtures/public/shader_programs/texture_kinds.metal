// Owned fixture: one texture read as several types. A heap whose elements are textures of several
// types, each read as the one its kind says it is, at a place the run picks and at fixed ones; and a
// depth texture held by a colour texture's argument, member or element and compared through a
// reference to it as a depth texture, and the reverse; and members that hold another kind of thing than
// they are declared. Every handle is one the program put there and
// every texture is read as a type its format has. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename T> struct Of {
    T value;
};

struct Held {
    uint kind;
    texture2d<float> map;
};

#define BOUND device uint *out [[buffer(0)]], constant uint *keys [[buffer(2)]], uint i [[thread_position_in_grid]]
#define HEAP const device void *heap [[buffer(1)]], constant uint *kinds [[buffer(3)]]

constexpr sampler less_than(coord::normalized, address::clamp_to_edge, filter::nearest, compare_func::less);
constexpr sampler plain(coord::normalized, address::clamp_to_edge, filter::nearest);

template <typename T> static T at(const device void *heap, uint k) {
    return static_cast<const device Of<T> *>(heap)[k].value;
}

// Kind 0 a colour texture, 1 a depth texture, 2 two slices of integers, 3 an integer texture each
// thread writes its own texel of, 4 the address of integers.
static uint read_as(const device void *heap, uint k, uint kind, uint i) {
    switch (kind) {
    case 0: return uint(at<texture2d<float>>(heap, k).read(uint2(1, 0)).y);
    case 1: return uint(8 * at<depth2d<float>>(heap, k).read(uint2(i & 1, 0)));
    case 2: return at<texture2d_array<uint, access::read_write>>(heap, k).read(uint2(i & 3, 2), 0).x;
    case 3: {
        texture2d<uint, access::read_write> to = at<texture2d<uint, access::read_write>>(heap, k);
        to.write(uint4(300 + i), uint2(i, 5));
        to.fence();
        return to.read(uint2(i, 5)).x + to.get_width();
    }
    default: return at<const device uint *>(heap, k)[i];
    }
}

kernel void kinds_of_a_heap(BOUND, HEAP) { out[i] = read_as(heap, keys[i], kinds[keys[i]], i); }

// The loop is over fixed places, each of whose kinds the run finds.
kernel void kinds_of_fixed_places(BOUND, HEAP) {
    uint sum = 0;
    for (uint n = 0; n < 5; n++) sum = 5 * sum + read_as(heap, n, kinds[n], i);
    out[i] = sum;
}

template <typename T, typename U> static T as(U from) { return reinterpret_cast<thread const T &>(from); }

// A depth texture's texel and whether a value lies below it.
static uint compared(texture2d<float> map, uint i) {
    float2 place(i & 1 ? 0.75f : 0.25f, 0.5f);
    float below = 0.125f * float(i >> 1) + 0.0625f;
    depth2d<float> depth = as<depth2d<float>>(map);
    uint hit = uint(depth.sample_compare(less_than, place, below, level(0)));
    uint slope = uint(depth.sample_compare(less_than, place, below, gradient2d(float2(0), float2(0))));
    uint4 near = uint4(depth.gather_compare(less_than, float2(0.5f), below));
    return uint(8 * map.sample(plain, place, level(0)).x) + 10 * hit + 100 * slope + 1000 * (near.x + near.y + near.z + near.w);
}

kernel void a_colour_argument_compared(BOUND, texture2d<float> map [[texture(0)]]) { out[i] = compared(map, i); }

kernel void a_colour_member_compared(BOUND, constant Held *held [[buffer(1)]]) { out[i] = compared(held[keys[i] & 1].map, i); }

kernel void a_colour_element_compared(BOUND, HEAP) { out[i] = compared(at<texture2d<float>>(heap, 1 + 4 * (keys[i] & 1)), i); }

kernel void a_depth_argument_gathered_as_colour(BOUND, depth2d<float> map [[texture(0)]]) {
    texture2d<float> colour = as<texture2d<float>>(map);
    float4 near = colour.gather(plain, float2(0.5f), int2(0), component::x);
    out[i] = uint(8 * colour.read(uint2(i & 1, 0)).x) + 10 * uint(8 * map.read(uint2(i & 1, 0))) + 100 * uint(8 * near[i & 3]);
}

// The other types of depth texture, whose argument holds a colour texture's type.
kernel void other_types_compared(BOUND, texture2d_array<float> sheets [[texture(0)]],
                                 texturecube<float> box [[texture(1)]], texturecube_array<float> boxes [[texture(2)]]) {
    float3 way(1, 0.25f, 0.5f);
    float a = as<depth2d_array<float>>(sheets).sample_compare(less_than, float2(0.5f), keys[i], 0.5f, gradient2d(float2(0), float2(0)));
    float b = as<depthcube<float>>(box).sample_compare(less_than, way, 0.5f, level(0));
    float c = as<depthcube_array<float>>(boxes).sample_compare(less_than, way, keys[i], 0.5f, gradientcube(float3(0), float3(0)));
    out[i] = uint(a + 2 * b + 4 * c + sheets.read(uint2(0), 0).x + box.sample(plain, way, level(0)).x);
}

// Each place read as every kind before its own is known.
kernel void a_place_read_before_its_kind(BOUND, HEAP) {
    uint k = keys[i];
    texture2d<float> map = at<texture2d<float>>(heap, k);
    texture2d_array<uint, access::read_write> slices = at<texture2d_array<uint, access::read_write>>(heap, k);
    const device uint *words = at<const device uint *>(heap, k);
    uint kind = kinds[k];
    if (kind == 0) out[i] = uint(map.read(uint2(1, 0)).y);
    else if (kind == 2) out[i] = slices.read(uint2(i & 3, 2), 0).x;
    else if (kind == 4) out[i] = words[i];
    else out[i] = 1000 + kind;
}

// One place's bits, read as a texture before the writes and as an address after them, and the reverse;
// each is used twice where its kind is the place's.
kernel void an_address_read_after_a_texture(BOUND, HEAP) {
    uint k = keys[i], kind = kinds[k], sum = 0;
    texture2d<float> map = at<texture2d<float>>(heap, k);
    if (kind == 0) sum = uint(map.read(uint2(1, 0)).y);
    for (uint n = 0; n < (i & 3); n++) at<texture2d<uint, access::write>>(heap, 3).write(uint4(300 + i), uint2(i, 5));
    const device uint *words = at<const device uint *>(heap, k);
    if (kind == 4) sum = words[i];
    if (kind == 0) sum += 100 * uint(map.read(uint2(0, 0)).y);
    for (uint n = 0; n < (i >> 2); n++) sum = 3 * sum + kinds[n];
    if (kind == 4) sum += words[i ^ 1];
    out[i] = sum;
}

kernel void a_texture_read_after_an_address(BOUND, HEAP) {
    uint k = keys[i], kind = kinds[k], sum = 0;
    const device uint *words = at<const device uint *>(heap, k);
    if (kind == 4) sum = words[i];
    for (uint n = 0; n < (i & 3); n++) at<texture2d<uint, access::write>>(heap, 3).write(uint4(300 + i), uint2(i, 5));
    texture2d<float> map = at<texture2d<float>>(heap, k);
    if (kind == 0) sum = uint(map.read(uint2(1, 0)).y);
    if (kind == 4) sum += words[i ^ 1];
    for (uint n = 0; n < (i >> 2); n++) sum = 3 * sum + kinds[n];
    if (kind == 0) sum += 100 * uint(map.read(uint2(0, 0)).y);
    out[i] = sum;
}

// The sizes of textures that are read alone, where others of the heap are written alone.
kernel void sizes_beside_writes(BOUND, HEAP) {
    uint k = keys[i], kind = kinds[k], sum = kind;
    texture2d<float, access::write> to = at<texture2d<float, access::write>>(heap, k);
    texture2d<float> map = at<texture2d<float>>(heap, k);
    if (kind == 3) to.write(float4(300 + i), uint2(i & 3, i >> 2));
    if (kind == 0) sum = 1000 + map.get_width();
    if (kind == 3) to.write(float4(400 + i), uint2(i & 3, 2 + (i >> 2)));
    if (kind == 0) sum = 100 * sum + map.get_height();
    out[i] = sum;
}

// The sizes of the textures that are written alone, where the others are read.
kernel void sizes_beside_reads(BOUND, HEAP) {
    uint k = keys[i], kind = kinds[k], sum = kind;
    texture2d<float, access::write> to = at<texture2d<float, access::write>>(heap, k);
    texture2d<float> map = at<texture2d<float>>(heap, k);
    if (kind == 0) sum = uint(map.read(uint2(1, 0)).y);
    if (kind == 3) sum = 1000 + to.get_width();
    for (uint n = 0; n < (i >> 2); n++) sum = 3 * sum + kinds[n];
    if (kind == 0) sum += 100 * uint(map.read(uint2(0, 0)).y);
    if (kind == 3) sum = 100 * sum + to.get_height();
    out[i] = sum;
}

// And where the others are updated atomically alone: each thread's own texel, twice.
kernel void sizes_beside_atomics(BOUND, HEAP) {
    uint k = keys[i], kind = kinds[k], sum = kind;
    texture2d<uint, access::read_write> counts = at<texture2d<uint, access::read_write>>(heap, k);
    texture2d<float, access::write> to = at<texture2d<float, access::write>>(heap, k);
    if (kind == 2) sum = 7 + counts.atomic_fetch_add(uint2(i & 3, i >> 2), uint4(5 + i)).x;
    if (kind == 3) sum = 1000 + to.get_width();
    for (uint n = 0; n < (i >> 2); n++) sum = 3 * sum + kinds[n];
    if (kind == 2) sum = 100 * sum + counts.atomic_fetch_add(uint2(i & 3, i >> 2), uint4(1)).x;
    if (kind == 3) sum = 100 * sum + to.get_height();
    out[i] = sum;
}

struct Declared {
    array<texture2d<float>, 4> maps;
    const device uint *words;
    sampler edge;
};

// The second texture is a sampler, the third an address; the address is a texture, and the sampler a
// depth texture.
kernel void members_that_hold_another_kind(BOUND, constant Declared &held [[buffer(1)]]) {
    sampler edge = reinterpret_cast<constant sampler &>(held.maps[1]);
    const device uint *words = reinterpret_cast<const device uint *constant &>(held.maps[2]);
    texture2d<float> map = reinterpret_cast<constant texture2d<float> &>(held.words);
    depth2d<float> depth = reinterpret_cast<constant depth2d<float> &>(held.edge);
    uint past = uint(held.maps[3 * (keys[i] & 1)].sample(edge, float2(1.25f, 0.5f), level(0)).x);
    out[i] = past + 1000 * uint(map.read(uint2(1, 0)).y) + 100000 * uint(8 * depth.read(uint2(i & 1, 0))) + 1000000 * (words[i] - 699);
}
