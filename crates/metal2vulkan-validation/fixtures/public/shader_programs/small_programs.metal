// metal-std: metal4.0
// Owned fixture: small whole programs, each in one function's own memory or in the threadgroup's:
// tables, rings, lists and trees of pointers, arenas, unions, tables of functions. Thread t takes
// words of the input (`words`, `word`) and writes four words from 4t on. Every loop has its bound in
// the source and every index is masked. In the threadgroup's memory a thread writes its own element
// alone, before a barrier.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define PROGRAM(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     uint t [[thread_position_in_grid]])

static uint word(device const uint *in, uint t, uint i) {
    return in[(t * 5 + i * 7 + 1) & 63];
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

// A table of 16 places, a taken one's key looked for in the next.
struct Place {
    uint key;
    uint sum;
    ushort times;
    bool taken;
};

[[clang::noinline]] static thread Place *place(thread Place (&places)[16], uint key) {
    for (uint i = 0; i < 16; ++i) {
        thread Place &p = places[(key * 2654435761u >> 28) + i & 15];
        if (!p.taken) {
            p.taken = true;
            p.key = key;
            return &p;
        }
        if (p.key == key) return &p;
    }
    return nullptr;
}

PROGRAM(sp_table) {
    Place places[16] = {};
    uint lost = 0;
    for (uint i = 0; i < 24; ++i) {
        uint w = word(in, t, i);
        thread Place *p = place(places, w % 19);
        if (!p) {
            ++lost;
            continue;
        }
        p->sum += w & 1023;
        p->times++;
    }
    uint s = 0, n = 0;
    for (uint i = 0; i < 16; ++i) {
        if (places[i].taken) {
            s = s * 31 + places[i].key + places[i].sum * places[i].times;
            ++n;
        }
    }
    tell(out, t, s, n, lost);
}

struct Ring {
    uint held[8];
    thread uint *head;
    thread uint *tail;
    uint count;

    void put(uint w) thread {
        *head = w;
        if (++head == held + 8) head = held;
        ++count;
    }

    uint take() thread {
        uint w = *tail;
        if (++tail == held + 8) tail = held;
        --count;
        return w;
    }
};

PROGRAM(sp_ring) {
    Ring ring;
    ring.head = ring.tail = ring.held;
    ring.count = 0;
    uint s = 0, most = 0;
    for (uint i = 0; i < 30; ++i) {
        uint w = word(in, t, i);
        if (ring.count < 8 && (ring.count == 0 || w % 5 > 1)) ring.put(w);
        else s = s * 3 + ring.take();
        most = max(most, ring.count);
    }
    for (uint turn = 0; turn < 16 && ring.count; ++turn) s = s * 3 + ring.take();
    tell(out, t, s, most, uint(ring.head - ring.held));
}

struct Link {
    thread Link *next;
    uint held;
};

[[clang::noinline]] static uint told(thread const Link *link, thread uint &n) {
    uint s = 0;
    for (; link && n < 16; link = link->next, ++n) s = s * 31 + link->held;
    return s;
}

// A list kept in order as it grows, then without its odd words, through a pointer to the pointer
// that leads to each.
PROGRAM(sp_list) {
    Link links[12];
    thread Link *first = nullptr;
    for (uint i = 0; i < 12; ++i) {
        links[i].held = word(in, t, i) & 255;
        thread Link *thread *at = &first;
        for (uint j = 0; j < 12 && *at && (*at)->held < links[i].held; ++j) at = &(*at)->next;
        links[i].next = *at;
        *at = &links[i];
    }
    uint n = 0;
    uint s = told(first, n);
    thread Link *thread *at = &first;
    for (uint i = 0; i < 12 && *at; ++i) {
        if ((*at)->held & 1) *at = (*at)->next;
        else at = &(*at)->next;
    }
    uint even = 0;
    uint rest = told(first, even);
    tell(out, t, s, rest, n * 100 + even);
}

struct Node {
    thread Node *left;
    thread Node *right;
    uint held;
};

// A search tree grown word by word and walked in order with a stack of its own.
PROGRAM(sp_tree) {
    Node nodes[14];
    thread Node *root = nullptr;
    uint deepest = 0;
    for (uint i = 0; i < 14; ++i) {
        nodes[i] = {nullptr, nullptr, word(in, t, i) & 1023};
        thread Node *thread *at = &root;
        uint deep = 0;
        for (; deep < 14 && *at; ++deep) at = nodes[i].held < (*at)->held ? &(*at)->left : &(*at)->right;
        *at = &nodes[i];
        deepest = max(deepest, deep);
    }
    thread Node *stack[14];
    uint top = 0, s = 0, last = 0, rises = 0;
    thread Node *node = root;
    for (uint i = 0; i < 40 && (node || top); ++i) {
        if (node) {
            stack[top++] = node;
            node = node->left;
            continue;
        }
        node = stack[--top];
        s = s * 31 + node->held;
        rises += node->held >= last;
        last = node->held;
        node = node->right;
    }
    tell(out, t, s, rises, deepest);
}

struct Arena {
    ulong words[16];
    uint used;

    template <typename T> thread T *make() thread {
        used = (used + alignof(T) - 1) & ~uint(alignof(T) - 1);
        thread T *made = reinterpret_cast<thread T *>(reinterpret_cast<thread uchar *>(words) + used);
        used += sizeof(T);
        return made;
    }
};

struct Pair {
    ushort a;
    uchar b;
};

PROGRAM(sp_arena) {
    Arena arena;
    arena.used = 0;
    thread Pair *pair = arena.make<Pair>();
    thread uint *one = arena.make<uint>();
    thread uchar *byte = arena.make<uchar>();
    thread uint2 *two = arena.make<uint2>();
    pair->a = ushort(word(in, t, 0));
    pair->b = uchar(word(in, t, 1));
    *one = word(in, t, 2);
    *byte = uchar(word(in, t, 3));
    *two = uint2(word(in, t, 4), word(in, t, 5));
    thread uint *more = nullptr;
    for (uint i = 0; i < 6; ++i) {
        more = arena.make<uint>();
        *more = i * *one;
    }
    tell(out, t, pair->a * 3 + pair->b * 5 + *byte * 7, two->x ^ two->y ^ more[-2], arena.used);
}

struct Either {
    uint kind;
    union {
        thread uint *place;
        uint word;
        ushort2 halves;
        device const uint *far;
    };
};

[[clang::noinline]] static uint asked(thread const Either &e) {
    switch (e.kind) {
    case 0: return *e.place;
    case 1: return e.word;
    case 2: return e.halves.x * 3u + e.halves.y;
    default: return e.far[1];
    }
}

PROGRAM(sp_eithers) {
    uint own = word(in, t, 0);
    Either all[6];
    for (uint i = 0; i < 6; ++i) {
        uint w = word(in, t, i + 1);
        all[i].kind = w & 3;
        switch (w & 3) {
        case 0: all[i].place = &own; break;
        case 1: all[i].word = w; break;
        case 2: all[i].halves = ushort2(w, w >> 16); break;
        default: all[i].far = in + (w >> 4 & 31);
        }
    }
    uint s = 0;
    for (uint i = 0; i < 6; ++i) {
        s = s * 31 + asked(all[(i + t) % 6]);
        own += i;
    }
    tell(out, t, s, own, all[0].kind);
}

static uint added(uint a, uint b) { return a + b; }
static uint turned(uint a, uint b) { return rotate(a, b & 31); }
static uint mixed(uint a, uint b) { return (a ^ b) * 16777619u; }
static uint least(uint a, uint b) { return min(a, b) + 1; }
typedef uint (*Step)(uint, uint);

// A program of words: each picks a step and what the step takes.
PROGRAM(sp_steps) {
    const Step steps[4] = {added, turned, mixed, least};
    uint s = t, kinds = 0;
    for (uint i = 0; i < 20; ++i) {
        uint w = word(in, t, i);
        s = steps[w >> 3 & 3](s, w);
        kinds |= 1 << (w >> 3 & 3);
    }
    tell(out, t, s, kinds, 20);
}

// The fewest steps through a square of 8 by 8 whose walls the input's bits are.
PROGRAM(sp_maze) {
    uchar steps[64];
    uchar waiting[64];
    uint walls[2] = {word(in, t, 0) & word(in, t, 1) & ~1u, word(in, t, 2) & word(in, t, 3) & 0x7fffffffu};
    for (uint i = 0; i < 64; ++i) steps[i] = 255;
    uint first = 0, end = 1, reached = 0;
    waiting[0] = 0;
    steps[0] = 0;
    for (; first < end && first < 64; ++first) {
        int at = waiting[first];
        ++reached;
        const int2 ways[4] = {int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1)};
        for (int2 way : ways) {
            int2 to = int2(at & 7, at >> 3) + way;
            if (any(to < 0) || any(to > 7)) continue;
            uint next = uint(to.y * 8 + to.x);
            if (steps[next] != 255 || (walls[next >> 5] >> (next & 31) & 1)) continue;
            steps[next] = uchar(steps[at] + 1);
            waiting[end++ & 63] = uchar(next);
        }
    }
    uint s = 0;
    for (uint i = 0; i < 64; ++i) s = s * 31 + steps[i];
    tell(out, t, s, steps[63], reached);
}

template <typename T> static void swapped(thread T &a, thread T &b) {
    T held = a;
    a = b;
    b = held;
}

// A heap in place: the greatest first, then in order.
PROGRAM(sp_heap) {
    ushort heap[20];
    for (uint i = 0; i < 20; ++i) {
        uint at = i;
        heap[i] = ushort(word(in, t, i));
        for (uint up = 0; up < 8 && at && heap[(at - 1) / 2] < heap[at]; ++up) {
            swapped(heap[(at - 1) / 2], heap[at]);
            at = (at - 1) / 2;
        }
    }
    uint most = heap[0];
    for (uint left = 19; left > 0; --left) {
        swapped(heap[0], heap[left]);
        for (uint at = 0, down = 0; down < 8 && 2 * at + 1 < left; ++down) {
            uint under = 2 * at + 1;
            if (under + 1 < left && heap[under] < heap[under + 1]) ++under;
            if (heap[at] >= heap[under]) break;
            swapped(heap[at], heap[under]);
            at = under;
        }
    }
    uint s = 0, rises = 0;
    for (uint i = 0; i < 20; ++i) {
        s = s * 31 + heap[i];
        rises += i && heap[i - 1] <= heap[i];
    }
    tell(out, t, s, rises, most);
}

struct Wide {
    uint limbs[5];
};

[[clang::noinline]] static Wide times(Wide a, uint by, uint carried) {
    Wide made;
    ulong c = carried;
    for (uint i = 0; i < 5; ++i) {
        c += ulong(a.limbs[i]) * by;
        made.limbs[i] = uint(c);
        c >>= 32;
    }
    return made;
}

[[clang::noinline]] static uint divided(thread Wide &a, uint by) {
    ulong rest = 0;
    for (int i = 4; i >= 0; --i) {
        rest = rest << 32 | a.limbs[i];
        a.limbs[i] = uint(rest / by);
        rest %= by;
    }
    return uint(rest);
}

// A number of 160 bits from the input's words, and the digits of it.
PROGRAM(sp_digits) {
    Wide n = {};
    for (uint i = 0; i < 9; ++i) n = times(n, 65521, word(in, t, i) & 65535);
    uint low = n.limbs[0], s = 0, digits = 0;
    for (; digits < 48 && (n.limbs[0] | n.limbs[1] | n.limbs[2] | n.limbs[3] | n.limbs[4]); ++digits)
        s = s * 31 + divided(n, 10);
    tell(out, t, s, digits, low);
}

constant char kText[] = "12 +7*3 -(40 - 6)*2+ 9";

// The value of a sum in text, its operators' order kept with two stacks.
PROGRAM(sp_text) {
    int numbers[8];
    char waiting[8];
    uint n = 0, w = 0;
    auto weight = [](char c) { return c == '*' ? 2 : c == '(' ? 0 : 1; };
    auto apply = [&] {
        int b = numbers[--n], a = numbers[--n];
        char c = waiting[--w];
        numbers[n++] = c == '+' ? a + b : c == '-' ? a - b : a * b;
    };
    for (uint i = 0; i < sizeof(kText) - 1; ++i) {
        char c = kText[i];
        if (c == ' ') continue;
        if (c >= '0' && c <= '9') {
            int v = c - '0';
            for (; kText[i + 1] >= '0' && kText[i + 1] <= '9'; ++i) v = v * 10 + (kText[i + 1] - '0');
            numbers[n++ & 7] = v + int(in[t & 63] & 1);
            continue;
        }
        if (c == '(') {
            waiting[w++ & 7] = c;
            continue;
        }
        if (c == ')') {
            for (uint turn = 0; turn < 8 && w && waiting[w - 1] != '('; ++turn) apply();
            --w;
            continue;
        }
        for (uint turn = 0; turn < 8 && w && weight(waiting[w - 1]) >= weight(c); ++turn) apply();
        waiting[w++ & 7] = c;
    }
    for (uint turn = 0; turn < 8 && w; ++turn) apply();
    tell(out, t, uint(numbers[0]), n, w);
}

// Each thread's node leads to another's in the threadgroup's memory, and each thread walks from its
// own.
struct Hop {
    threadgroup Hop *next;
    uint held;
};

kernel void sp_hops(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                    threadgroup Hop *hops [[threadgroup(0)]],
                    uint t [[thread_index_in_threadgroup]]) {
    hops[t].next = word(in, t, 0) % 9 ? &hops[word(in, t, 1) & 31] : nullptr;
    hops[t].held = word(in, t, 2) & 4095;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0, n = 0;
    for (threadgroup const Hop *at = &hops[t]; at && n < 20; at = at->next, ++n) s = s * 31 + at->held;
    tell(out, t, s, n, 0);
}
