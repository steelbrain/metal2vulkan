// Owned fixture: textures, samplers and structures of them read out of buffers whose type says nothing
// of them (an untyped pointer, bytes, an address kept as a number), at places the run picks. Every index
// stays inside the buffer and every handle read is one the program put there. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename T> struct Of {
    T value;
};

struct Item {
    texture2d<float> map;
    sampler edge;
    uint tag;
};

struct Roots {
    const device void *maps;
    constant void *edges;
    ulong items;
    uint first;
};

#define BOUND device uint *out [[buffer(0)]], constant uint *keys [[buffer(2)]], uint i [[thread_position_in_grid]]
#define HEAP const device void *heap [[buffer(1)]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }

// The texel past the last that the sampler's address mode picks: the texture's last or its first.
static uint edge_of(texture2d<float> from, sampler edge) {
    return uint(from.sample(edge, float2(1.25f, 0.5f), level(0)).x);
}

template <typename T> static T at(const device void *heap, uint k) {
    return static_cast<const device Of<T> *>(heap)[k].value;
}

kernel void a_texture_of_a_heap(BOUND, HEAP) { out[i] = seen(at<texture2d<float>>(heap, keys[i])); }

kernel void a_texture_of_a_constant_heap(BOUND, constant void *heap [[buffer(1)]]) {
    out[i] = seen(static_cast<constant Of<texture2d<float>> *>(heap)[keys[i]].value);
}

kernel void a_texture_and_a_sampler_of_two_heaps(BOUND, HEAP, const device void *edges [[buffer(3)]]) {
    out[i] = edge_of(at<texture2d<float>>(heap, keys[i]), at<sampler>(edges, i % 3));
}

kernel void items_of_a_heap(BOUND, HEAP) {
    const device Item &item = static_cast<const device Item *>(heap)[keys[i]];
    out[i] = 1000 * edge_of(item.map, item.edge) + item.tag;
}

// Bytes, at a distance of the run's.
kernel void a_texture_among_bytes(BOUND, const device uchar *heap [[buffer(1)]]) {
    out[i] = seen(*reinterpret_cast<const device texture2d<float> *>(heap + 8 * keys[i] + 16));
}

// The heaps' addresses are an argument buffer's: two pointers, and one address as a number.
kernel void heaps_of_an_argument_buffer(BOUND, constant Roots &roots [[buffer(4)]]) {
    constant Of<sampler> *edges = static_cast<constant Of<sampler> *>(roots.edges);
    const device Item *items = reinterpret_cast<const device Item *>(roots.items + 24 * keys[i]);
    uint a = edge_of(at<texture2d<float>>(roots.maps, roots.first + keys[i]), edges[i % 3].value);
    out[i] = 1000 * a + edge_of(items->map, items->edge) + 100000 * items->tag;
}

// A heap of the addresses of two parts of another.
kernel void a_heap_of_heaps(BOUND, const device void *parts [[buffer(5)]]) {
    out[i] = seen(at<texture2d<float>>(at<const device void *>(parts, i & 1), keys[i]));
}

// Copies: one chosen between two places, then others in a loop.
kernel void textures_kept_of_a_heap(BOUND, HEAP) {
    const device Of<texture2d<float>> *maps = static_cast<const device Of<texture2d<float>> *>(heap);
    Of<texture2d<float>> held = i & 1 ? maps[keys[i]] : maps[keys[i] + 3];
    uint sum = seen(held.value);
    for (uint n = 0; n < 1 + (i & 3); n++) {
        held = maps[(keys[i] + n) & 15];
        sum = 17 * sum + seen(held.value);
    }
    out[i] = sum;
}

// Each thread's own texel of the texture it picks.
kernel void texels_written_through_a_heap(BOUND, HEAP) {
    at<texture2d<float, access::write>>(heap, keys[i]).write(float4(i + 1, keys[i], 3, 4), uint2(i & 3, i >> 2));
    out[i] = keys[i];
}

kernel void texels_updated_through_a_heap(BOUND, HEAP) {
    texture2d<uint, access::read_write> to = at<texture2d<uint, access::read_write>>(heap, keys[i] & 1);
    to.write(uint4(100 + i), uint2(i, 3));
    to.fence();
    out[i] = to.read(uint2(i, 3)).x;
}

// The width and the height alone: nothing the kernel does says whether the textures may be written.
kernel void sizes_of_a_heap(BOUND, HEAP) {
    texture2d<float> map = at<texture2d<float>>(heap, keys[i]);
    out[i] = 100 * map.get_width() + map.get_height();
}

template <access A> struct Shapes {
    texture1d<uint, A> row;
    texture1d_array<uint, A> rows;
    texture2d<uint, A> flat;
    texture2d_array<uint, A> sheets;
    texture3d<uint, A> deep;
    texturecube<uint, A> box;
    texturecube_array<uint, A> boxes;
    texture_buffer<uint, A> texels;
};

// Every size of every type of texture, of the set the run picks.
template <access A> static void sizes(const device void *heap, uint k, device uint *out) {
    const device Shapes<A> &s = static_cast<const device Shapes<A> *>(heap)[k];
    out[0] = s.row.get_width();
    out[1] = s.rows.get_width();
    out[2] = s.rows.get_array_size();
    out[3] = s.flat.get_width();
    out[4] = s.flat.get_height();
    out[5] = s.flat.get_width(1);
    out[6] = s.flat.get_height(1);
    out[7] = s.sheets.get_width();
    out[8] = s.sheets.get_height();
    out[9] = s.sheets.get_array_size();
    out[10] = s.deep.get_width();
    out[11] = s.deep.get_height();
    out[12] = s.deep.get_depth();
    out[13] = s.deep.get_depth(1);
    out[14] = s.box.get_width();
    out[15] = s.box.get_height(1);
    out[16] = s.boxes.get_width();
    out[17] = s.boxes.get_height();
    out[18] = s.boxes.get_array_size();
    out[19] = s.texels.get_width();
}

kernel void sizes_of_written_shapes(BOUND, HEAP) { sizes<access::write>(heap, keys[i] & 1, out + 24 * i); }

kernel void sizes_of_updated_shapes(BOUND, HEAP) {
    const device Shapes<access::read_write> &s =
        static_cast<const device Shapes<access::read_write> *>(heap)[keys[i] & 1];
    sizes<access::read_write>(heap, keys[i] & 1, out + 24 * i);
    out[24 * i + 20] = s.flat.get_num_mip_levels();
    out[24 * i + 21] = s.sheets.get_num_mip_levels();
    out[24 * i + 22] = s.deep.get_num_mip_levels();
    out[24 * i + 23] = s.box.get_num_mip_levels();
}
