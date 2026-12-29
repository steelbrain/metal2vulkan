// Owned fixture: arrays of packed structures in thread memory, reached at places only the run
// knows, whose elements hold pointers into threadgroup memory, to objects of the thread and into
// constant memory behind a byte: no pointer starts at a multiple of its size, and neither does an
// element. Memory holds no address of the first two kinds, so each pointer has to be followed from
// the element it is put into to the one it is taken out of. Every loop has a bound of its own and
// every place lies in the array it names. Eight threads in one threadgroup; each has 32 words of
// `shared` of its own.
//
// The last kernel is only translated: its arrays of such structures lie in the elements of another
// array, and it has to be refused.

#include <metal_stdlib>
using namespace metal;

struct __attribute__((packed)) Link {
    uchar tag;
    threadgroup uint *mine;
    thread uint *own;
    constant uint *far;
};

struct Shelf {
    uint count;
    Link links[2];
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

// The words the link's three pointers name, at places `w` holds from `from` on.
static uint read(thread const Link &link, uint w, uint from) {
    return link.tag + link.mine[(w >> from) & 7] * 3 + link.own[(w >> (from + 3)) & 3] * 5 +
           link.far[(w >> (from + 5)) & 3] * 7;
}

// Elements written and read at places the run knows, and written through.
KERNEL(po_links) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[8];
    for (uint i = 0; i < 8; ++i) {
        kept[i] = given[i] ^ w;
    }
    Link links[3];
    for (uint i = 0; i < 3; ++i) {
        links[(i + (w & 3)) % 3] =
            Link{uchar(100 + i), mine + 8 * i, kept + 4 * (i & 1), given + 4 * i};
    }
    uint sum = 0;
    for (uint i = 0; i < 3; ++i) {
        thread Link &link = links[(w >> (4 * i)) % 3];
        sum = sum * 31 + read(link, w, 5 * i + 8);
        link.own[(w >> i) & 3] += 9;
        link.mine[(w >> (i + 2)) & 7] += 11;
        link.tag += 3;
    }
    out[tid] = sum;
}

// Such an array behind a word.
KERNEL(po_shelf) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[8];
    for (uint i = 0; i < 8; ++i) {
        kept[i] = given[i + 8] + w;
    }
    Shelf shelf;
    shelf.count = w >> 9;
    for (uint i = 0; i < 2; ++i) {
        shelf.links[i ^ (w & 1)] =
            Link{uchar(50 + i), mine + 16 * i, kept + 4 * i, given + 8 * i};
    }
    shelf.links[(w >> 1) & 1].tag = 7;
    shelf.links[(w >> 2) & 1].far = given + 20;
    uint sum = shelf.count;
    for (uint i = 0; i < 2; ++i) {
        sum = sum * 31 + read(shelf.links[(w >> (3 + i)) & 1], w, 7 * i + 5);
    }
    out[tid] = sum;
}

// Elements moved whole.
KERNEL(po_moved) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[8];
    for (uint i = 0; i < 8; ++i) {
        kept[i] = given[i + 16] ^ w;
    }
    Link links[3];
    for (uint i = 0; i < 3; ++i) {
        links[i] = Link{uchar(10 * i), mine + 8 * i, kept + 2 * i, given + 9 * i};
    }
    Link held = links[(w >> 2) % 3];
    links[(w >> 5) % 3] = held;
    held.own[1] = w >> 3;
    out[tid] = read(links[(w >> 8) % 3], w, 11) * 31 + read(held, w, 13);
}

KERNEL(pe_nested) {
    threadgroup uint *mine = shared + 32 * tid;
    uint w = given[tid];
    uint kept[4] = {w, w, w, w};
    Shelf shelves[2];
    for (uint i = 0; i < 4; ++i) {
        shelves[i >> 1].links[i & 1] = Link{uchar(i), mine + i, kept, given};
    }
    thread Link &link = shelves[(w >> 1) & 1].links[w & 1];
    *link.mine = 1;
    out[tid] = link.own[w & 3];
}
