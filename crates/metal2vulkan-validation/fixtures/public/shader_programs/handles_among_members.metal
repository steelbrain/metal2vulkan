// Owned fixture: textures and samplers chosen among the members of one argument buffer, kept beside
// bound ones in thread memory, and chosen again there. Every index stays inside what it indexes and
// every texture read is one the program set. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Surface {
    texture2d<float> map;
    sampler by;
    texture2d<float> mask;
    uint tag;
};

struct Pair {
    texture2d<float> first, second;
};

struct Filtered {
    sampler by, other;
    texture2d<float> from;
};

// A texture, and right behind it samplers to choose from.
struct Lights {
    texture2d<float> map;
    sampler samplers[2];
};

struct Layer {
    uint tag, kind;
    texture2d<float> map;
};

struct Layers {
    Layer near, far;
    texture2d<float> next;
};

struct Sheet {
    texture2d<float> map;
    uint tag;
    texture2d<float> mask, last;
};

struct Book {
    Sheet sheets[2];
};

struct Scene {
    Surface items[3];
    Surface one;
    texture2d<float> more[2];
    sampler samplers[2];
    Pair pair;
    Filtered filtered;
    Layers layers[2];
    constant Book *book;
};

#define BOUND array<texture2d<float>, 4> t [[texture(0)]], array<sampler, 2> s [[sampler(0)]], constant Scene &scene [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }
// Twice its number, and one more where the sampler clamps.
static uint taken(texture2d<float> from, sampler by) {
    return uint(from.sample(by, float2(1.125f, 0.5f), level(0)).y) >> 2;
}

// Two members, each at an index the run decides.
kernel void one_member_or_another(BOUND) {
    texture2d<float> from = i & 1 ? scene.items[keys[i] % 3].map : scene.more[keys[i] & 1];
    out[i] = seen(from);
}

// The compiler scales the index itself.
kernel void a_sampler_by_the_last_key(BOUND, constant Lights &lights [[buffer(3)]]) {
    sampler by = lights.samplers[1];
    for (uint k = 0; k < 3; k++) by = lights.samplers[keys[(i + 3) & 7] % 2];
    out[i] = taken(t[1], by);
}

static void put(Pair of, thread texture2d<float> &to) { to = of.second; }

// One array holds bound textures and the argument buffer's.
kernel void an_array_of_both(BOUND) {
    texture2d<float> held[4];
    for (uint k = 0; k < 4; k++) held[k] = t[3];
    for (uint k = 0; k < 4; k++)
        if (taken(scene.pair.first, s[0]) + i & 1) put(scene.pair, held[0]);
    out[i] = seen(held[0]) * 32 + seen(held[1]);
}

// Structures no read is left of.
kernel void structures_never_read(BOUND) {
    uint sum = seen(scene.one.map);
    {
        Surface held[4];
        for (uint k = 0; k < 4; k++) held[k] = {scene.one.mask, scene.one.by, scene.one.map, sum};
    }
    out[i] = sum;
}

__attribute__((noinline)) static Filtered remade(sampler other, Filtered of) {
    texture2d<float> from = of.from;
    of = {seen(of.from) & 1 ? other : of.other, other, from};
    return of;
}

// A structure a function makes again.
kernel void a_structure_made_again(BOUND) {
    Filtered once = remade(s[1], scene.filtered);
    if (i & 1) once.from = scene.more[keys[i] & 1];
    Filtered twice = remade(s[0], once);
    out[i] = taken(once.from, once.by) * 32 + taken(twice.from, twice.by);
}

struct Stack {
    texture2d<float> held[2];
    texture2d<float> next;
};

__attribute__((noinline)) static Stack turned(Stack of) {
    of.held[0] = seen(of.held[1]) & 1 ? of.next : seen(of.held[1]) & 2 ? of.held[0] : of.next;
    return of;
}

// A structure of an array, and what a function that chooses among its members returns.
kernel void a_stack_turned_twice(BOUND) {
    Stack of = {{scene.more[keys[i] & 1], scene.pair.first}, scene.pair.second};
    of = turned(of);
    of.held[1] = scene.items[i % 3].map;
    out[i] = seen(turned(of).held[0]);
}

__attribute__((noinline)) static void changed(Pair of, uint i, thread Pair &to) {
    of.second = i & 4 ? of.second : to.second;
    Pair kept = of;
    to = {kept.second, to.second};
}

// A structure changed through a reference, round after round.
kernel void a_pair_changed_in_rounds(BOUND) {
    Pair held = {scene.more[0], t[i & 3]};
    uint sum = 0;
    for (uint k = 0; k < 4; k++) {
        sum = sum * 16 + seen(held.first);
        changed(held, i, held);
    }
    out[i] = sum;
}

__attribute__((noinline)) static void merged(uint i, Surface of, thread Surface &to) {
    to = {to.map, i & 2 ? to.by : of.by, of.mask, i};
}

// One structure of an array, some of its members another's.
kernel void members_of_two(BOUND) {
    Surface held[2];
    for (uint k = 0; k < 2; k++) held[k] = scene.items[1];
    merged(i, scene.one, held[1]);
    out[i] = taken(held[1].map, held[1].by) * 64 + seen(held[1].mask) * 4 + held[1].tag / 2;
}

// A bound texture, or one of a copy the run chooses.
kernel void a_bound_one_or_a_copy_s(BOUND) {
    Pair held[2];
    for (uint k = 0; k < 2; k++) held[k] = scene.pair;
    held[1].first = scene.more[1];
    uint sum = 0;
    for (uint k = 0; k < 2; k++)
        sum = sum * 32 + seen(keys[(i + k) & 7] & 1 ? t[2] : held[(seen(scene.one.map) + i) & 1].first);
    out[i] = sum;
}

// A choice in a choice, in a loop.
kernel void a_choice_in_a_choice(BOUND) {
    sampler by = s[1];
    uint sum = 0;
    for (uint k = 0; k < 4; k++) {
        by = (i >> k) & 1 ? by : ((keys[(i + k) & 7] & 1) ? s[0] : s[1]);
        sum = sum * 4 + taken(t[1], by);
    }
    out[i] = sum;
}

static void taken_over(thread Pair &to, Pair of) {
    of.second = seen(to.first) & 1 ? of.second : to.second;
    to = of;
}

// A member kept from one structure in the next.
kernel void a_texture_kept(BOUND) {
    Pair held[2] = {scene.pair, {scene.more[0], scene.more[1]}};
    if (i & 1) taken_over(held[keys[i] & 1], {scene.one.map, scene.one.mask});
    out[i] = seen(held[0].second) * 32 + seen(held[1].second);
}

// A member, or no texture at all, which nothing reads.
kernel void a_texture_or_none(BOUND) {
    texture2d<float> held[2] = {scene.more[1], i & 2 ? texture2d<float>() : scene.one.map};
    texture2d<float> from = i & 4 ? held[keys[i] & 1] : held[i & 1];
    out[i] = is_null_texture(from) ? 64 : seen(from);
}

// A choice a constant decides, around one it doesn't.
kernel void a_choice_decided(BOUND) {
    uint none = 0;
    Surface one = scene.one;
    texture2d<float> from = none & 1 ? t[0] : keys[i] & 1 ? one.mask : t[2];
    out[i] = seen(from);
}

__attribute__((noinline)) static void moved_to(Layers from, thread Layers &to) {
    Layers was = to;
    Layer kept[3];
    for (uint k = 0; k < 3; k++) kept[k] = to.far;
    to = {kept[seen(from.near.map) % 3], {7, 8, was.near.map}, to.far.map};
}

// One member of a structure passed by value, kept in an array too.
kernel void a_member_passed_and_kept(BOUND) {
    Layers held[4];
    for (uint k = 0; k < 4; k++)
        held[k] = {Layer(scene.layers[1].near), Layer(scene.layers[1].far), scene.layers[0].near.map};
    moved_to(Layers(scene.layers[0]), held[1]);
    out[i] = seen(held[0].next) * 32 + seen(held[i & 1].near.map);
}

static void replaced(texture2d<float> by, thread texture2d<float> &to) { to = by; }

// One member of an array of structures, written at a place the run decides, and an array nothing reads.
kernel void a_member_written_in_rounds(BOUND) {
    texture2d<float> from = scene.one.map, aside[2];
    for (uint k = 0; k < 2; k++) aside[k] = from;
    Pair held[4];
    for (uint k = 0; k < 4; k++) held[k] = Pair(scene.pair);
    for (uint k = 0; k < 2; k++) replaced(from, held[(k + keys[i]) & 3].first);
    out[i] = seen(held[0].first);
}

static void one_of(uint i, Pair of, texture2d<float> other, thread texture2d<float> &to) {
    Pair kept[2];
    for (uint k = 0; k < 2; k++) kept[k] = of;
    to = i & 1 ? kept[0].second : other;
}

// An array nothing reads, of a texture a function chose.
kernel void an_array_never_read(BOUND) {
    texture2d<float> from = scene.one.map;
    one_of(seen(from) + i, Pair(scene.pair), scene.more[0], from);
    out[i] = seen(from);
    texture2d<float> held[2];
    for (uint k = 0; k < 2; k++) held[k] = from;
}

// Structures of another argument buffer, which this one points to, or of bound textures.
kernel void a_sheet_of_the_book_or_not(BOUND) {
    Sheet held[2];
    for (uint k = 0; k < 2; k++)
        held[k] = keys[i] & 1 ? Sheet{scene.one.map, i, t[0], scene.book->sheets[0].map} : Sheet(scene.book->sheets[1]);
    out[i] = seen(held[0].mask) * 32 + seen(held[i & 1].last);
}

__attribute__((noinline)) static Sheet turned_over(Sheet of) { return Sheet{of.last, of.tag, of.mask, of.map}; }

// Two members of the argument buffer this one points to, which the compiler makes one address: one of two distances
// past its start.
kernel void a_mask_of_the_book_or_a_last(BOUND) {
    Sheet held[4];
    for (uint k = 0; k < 4; k++) held[k] = Sheet(scene.book->sheets[0]);
    texture2d<float> from = keys[(i + 3) & 7] & 1 ? scene.book->sheets[1].mask : scene.book->sheets[0].last;
    held[3] = turned_over(Sheet{from, i, scene.more[0], scene.more[1]});
    out[i] = seen(held[3].last) * 32 + seen(held[i & 3].map);
}

// An unoptimized choice between a member and a bound texture, one of whose sides a constant leaves alone.
kernel void a_choice_left_with_one_side(BOUND) {
    uint never = 0;
    Pair held = {scene.more[0], t[0]};
    held.second = i & 1 ? held.first : (never & 2 ? held.second : t[i >> 1]);
    out[i] = seen(held.second);
}

struct Kind {
    texture2d<float> from;
    texture2d<float, access::write> to;
};

struct Shelf {
    Kind one;
    depth2d<float> deep;
    Kind more[2];
};

struct Shelves {
    Shelf shelves[2];
};

// Textures read and written and one of depths in an array of structures, moved and used at places the run decides.
kernel void textures_of_three_kinds(array<texture2d<float>, 4> t [[texture(0)]], constant Shelves &all [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Shelf held[2];
    for (uint k = 0; k < 2; k++) held[k] = Shelf(all.shelves[k]);
    held[i & 1].more[keys[i] & 1] = held[keys[i] & 1].one;
    held[1].more[i >> 2].from = t[i & 3];
    Shelf last = held[i >> 1 & 1];
    Kind used = last.more[i & 1];
    used.to.write(float4(seen(used.from), i, 1, 2), uint2(i & 3, i >> 2));
    out[i] = seen(last.one.from) * 4096 + seen(used.from) * 64 + uint(last.deep.read(uint2(i & 1, 0)) * 4);
}

// The sizes alone of textures copied with their structures: one a program may only write is asked as it is held.
kernel void sizes_of_textures_copied(constant Shelves &all [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Shelf held = Shelf(all.shelves[i & 1]);
    held.more[keys[i] & 1] = Kind(all.shelves[1].one);
    Kind used = held.more[i >> 1 & 1];
    out[i] = used.to.get_width() * 1000 + used.to.get_height() * 100 + used.from.get_width() * 10 + used.from.get_height();
}

// A structure's member kept, or another in its place, beside a texture whose size alone is asked.
kernel void a_kind_kept_or_another(constant Shelves &all [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Shelf held = Shelf(all.shelves[1]);
    Kind other = Kind(all.shelves[0].more[keys[i] & 1]);
    held.one = i & 2 ? other : held.one;
    out[i] = held.more[0].to.get_width() * 1000 + seen(held.one.from);
}
