// Owned fixture: a pointer read or stored at one of two places the run chooses, which lie at
// different offsets of different objects in thread memory. The compiler loads once, from the place
// chosen. The pointers go to threadgroup memory or to the thread's own objects, and memory holds no
// address of either kind, so each has to be followed through each object at that object's offset.
// Every loop has a bound of its own and every place is masked to the array it names. Eight threads
// in one threadgroup; each has 32 words of `shared` of its own.
//
// The last kernel is only translated: it reads an address as a number, and has to be refused.

#include <metal_stdlib>
using namespace metal;

struct Behind {
    uint n;
    threadgroup uint *mine;
};

struct Ahead {
    threadgroup uint *mine;
    uint n;
};

struct Kit {
    threadgroup uint *mine;
    thread uint *kept;
    uint turn;
};

struct Place {
    uint kind;
    thread const Kit *kit;
    thread uint *at;
};

struct Node {
    uint n;
    thread const Node *next;
    threadgroup uint *mine;
};

struct Head {
    thread const Node *first;
};

#define KERNEL(name)                                                                               \
    kernel void name(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],           \
                     threadgroup uint *shared [[threadgroup(0)]],                                  \
                     uint tid [[thread_position_in_grid]])

static void filled(threadgroup uint *mine, constant uint *given, uint tid) {
    for (uint i = 0; i < 32; ++i) {
        mine[i] = given[(tid + i) & 31] * 5u + i;
    }
}

[[clang::noinline]] static void put(thread Behind &a, thread Ahead &b, threadgroup uint *to,
                                    uint w) {
    *((w & 1) ? &a.mine : &b.mine) = to;
    *((w & 2) ? &a.n : &b.n) += 3;
}

// One field of two structures, at another offset in each: stored where the run chooses, read back
// from both.
KERNEL(cp_put) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Behind a = {1, mine};
    Ahead b = {mine + 8, 2};
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        put(a, b, mine + 4 * i + (w & 15), w >> i);
        sum = sum * 31 + a.mine[(w >> i) & 3] + 7 * b.mine[(w >> (i + 2)) & 3] + a.n + 5 * b.n;
    }
    out[tid] = sum;
}

[[clang::noinline]] static uint word_of(thread const Place &place, uint w) {
    return ((w & 1) ? place.kit->kept : place.at)[(w >> 1) & 3] + place.kit->mine[(w >> 3) & 7];
}

// A pointer to the thread's own words, from an element of an array or from what the element points
// to.
KERNEL(cp_elements) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[2][8];
    for (uint i = 0; i < 8; ++i) {
        kept[0][i] = given[i] ^ w;
        kept[1][i] = given[i + 8] + w;
    }
    Kit kits[2] = {{mine, kept[0], 1}, {mine + 16, kept[1], 2}};
    Place places[2] = {{1, &kits[(w >> 3) & 1], kept[1] + 4}, {2, &kits[1], kept[0] + 3}};
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        thread const Place &one = places[(w >> i) & 1];
        sum = sum * 31 + word_of(one, w >> (2 * i)) + one.kind;
    }
    out[tid] = sum;
}

// A walk along a list from its head, whose links lie at another offset than the head's.
KERNEL(cp_walk) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Node nodes[3];
    uint first = w % 3, length = 1 + (w >> 4) % 3;
    for (uint i = 0; i < 3; ++i) {
        uint at = (first + i) % 3;
        nodes[at].n = 10 * i + tid;
        nodes[at].next = i + 1 < length ? &nodes[(at + 1) % 3] : nullptr;
        nodes[at].mine = mine + 8 * i;
    }
    Head head = {&nodes[first]};
    thread const Node *thread const *link = &head.first;
    uint sum = 0;
    for (uint i = 0; i < 3; ++i) {
        thread const Node *node = *link;
        if (node == nullptr) {
            break;
        }
        sum = sum * 31 + node->n + node->mine[(w >> (3 * i)) & 7];
        link = &node->next;
    }
    out[tid] = sum;
}

[[clang::noinline]] static thread const Kit *kit_or_none(thread const Place &place, uint w) {
    return (w & 1) ? nullptr : place.kit;
}

// A pointer out of a structure, or none, and the pointers behind it.
KERNEL(cp_maybe) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[8];
    for (uint i = 0; i < 8; ++i) {
        kept[i] = given[i] ^ w;
    }
    Kit kit = {mine + (w & 15), kept + 2, w >> 9};
    Place place = {w & 255, &kit, kept};
    uint sum = place.kind;
    for (uint i = 0; i < 4; ++i) {
        thread const Kit *one = kit_or_none(place, w >> i);
        if (one != nullptr) {
            sum = sum * 31 + one->mine[(w >> i) & 7] + one->kept[(w >> (i + 3)) & 3] + one->turn;
        } else {
            sum = sum * 5 + place.at[i];
        }
    }
    out[tid] = sum;
}

[[clang::noinline]] static uint number_at(thread const Behind &a, thread const Ahead &b, uint w) {
    return *((w & 1) ? (thread const uint *)&a.mine : &b.n) + *a.mine + *b.mine;
}

// Refused: half an address as a number, or the number beside one.
KERNEL(ce_bytes) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Behind a = {tid, mine + (w & 7)};
    Ahead b = {mine + 8 + (w & 7), w};
    out[tid] = number_at(a, b, w);
}
