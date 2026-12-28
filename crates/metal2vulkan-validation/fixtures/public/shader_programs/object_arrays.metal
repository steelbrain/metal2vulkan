// Owned fixture: arrays of small structures in thread memory, reached at places only the run
// knows, whose elements hold numbers beside pointers into threadgroup memory, or pointers to
// different objects. Memory holds no address of either kind, so each pointer has to be followed
// from the element it is put into to the one it is taken out of. Every loop has a bound of its own
// and every place is masked to the array it names. Eight threads in one threadgroup; each has 32
// words of `shared` of its own.
//
// The kernels of the second half are only translated: what they read is no pointer's to Metal, or
// an address as numbers, and they have to be refused.

#include <metal_stdlib>
using namespace metal;

struct Kind {
    uint kind;
    threadgroup uint *mine;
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

struct Stack {
    uint top;
    threadgroup uint *list[4];
};

struct Pack {
    uint count;
    Kind list[3];
};

struct Wide {
    uint words[4];
    threadgroup uint *mine;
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

// Elements written and read at places the run knows.
KERNEL(oa_kinds) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Kind list[4];
    for (uint i = 0; i < 4; ++i) {
        uint to = (i + w) & 3;
        list[to].kind = 100 * i + tid;
        list[to].mine = mine + 8 * i;
    }
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        thread const Kind &one = list[(w >> (2 * i)) & 3];
        sum = sum * 31 + one.kind + one.mine[(w >> (8 + 3 * i)) & 7];
        one.mine[0] += 7;
    }
    out[tid] = sum;
}

// Pointers to other objects of the thread, which hold pointers themselves.
KERNEL(oa_places) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[8], spare[8];
    for (uint i = 0; i < 8; ++i) {
        kept[i] = given[i] ^ w;
        spare[i] = given[i + 8] + w;
    }
    Kit first = {mine, kept, 1}, second = {mine + 16, spare, 2};
    Place list[2] = {{1, &first, spare + 2}, {2, &second, kept + 4}};
    thread const Place &one = list[w & 1];
    thread const Place &other = list[(w >> 1) & 1];
    one.at[w >> 2 & 3] += 9;
    uint sum = one.kit->mine[w >> 4 & 15] + one.kind;
    sum = sum * 31 + other.kit->kept[w >> 8 & 7] + other.kit->turn;
    out[tid] = sum * 31 + other.at[w >> 11 & 3];
}

// A count beside a list of pointers.
KERNEL(oa_stack) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Stack stack;
    stack.top = 0;
    uint sum = tid;
    for (uint i = 0; i < 12; ++i) {
        if (((w >> i) & 1) != 0 && stack.top < 4) {
            stack.list[stack.top++] = mine + ((w >> (i + 4)) & 15);
        } else if (stack.top > 0) {
            sum = sum * 31 + stack.list[--stack.top][i];
        }
    }
    out[tid] = sum * 31 + stack.top;
}

// Lists in the elements of a list.
KERNEL(oa_packs) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Pack packs[2];
    for (uint p = 0; p < 2; ++p) {
        packs[p].count = p + 2;
        for (uint i = 0; i < 3; ++i) {
            packs[p].list[i].kind = 10 * p + i;
            packs[p].list[i].mine = mine + 8 * p + 4 * i;
        }
    }
    uint sum = 0;
    for (uint i = 0; i < 5; ++i) {
        thread Pack &pack = packs[(w >> i) & 1];
        thread Kind &one = pack.list[(w >> (i + 5)) % pack.count];
        sum = sum * 31 + one.kind + one.mine[(w >> i) & 7];
        one.kind += 3;
    }
    out[tid] = sum;
}

// Numbers at places of their own in an element.
KERNEL(oa_wide) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Wide list[3];
    for (uint i = 0; i < 3; ++i) {
        for (uint j = 0; j < 4; ++j) {
            list[i].words[j] = given[4 * i + j];
        }
        list[i].mine = mine + 5 * i;
    }
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        thread Wide &one = list[(w >> i) % 3];
        one.words[(w >> (i + 3)) & 3] += one.mine[(w >> i) & 7];
        sum = sum * 31 + one.words[(w >> (i + 6)) & 3];
    }
    out[tid] = sum;
}

// Elements put in, moved and taken out whole.
KERNEL(oa_moved) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    uint kept[8];
    for (uint i = 0; i < 8; ++i) {
        kept[i] = given[i] + 3 * i;
    }
    Kit list[4];
    for (uint i = 0; i < 4; ++i) {
        Kit one = {mine + 7 * i, kept + i, 10 + i};
        list[(i + (w >> 3)) & 3] = one;
    }
    for (uint i = 0; i < 3; ++i) {
        uint a = (w >> i) & 3, b = (w >> (i + 5)) & 3;
        Kit one = list[a];
        list[a] = list[b];
        list[b] = one;
    }
    Kit again[4];
    for (uint i = 0; i < 4; ++i) {
        again[i] = list[(i + w) & 3];
    }
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        Kit one = again[(w >> (2 * i)) & 3];
        sum = sum * 31 + one.mine[i] + one.kept[i] + one.turn;
    }
    out[tid] = sum;
}

// A table of rows.
KERNEL(oa_rows) {
    threadgroup uint *mine = shared + 32 * tid;
    filled(mine, given, tid);
    uint w = given[tid];
    Kind rows[2][3];
    for (uint i = 0; i < 6; ++i) {
        thread Kind &one = rows[i & 1][i >> 1];
        one.kind = 20 + i;
        one.mine = mine + 4 * i;
    }
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        thread Kind &one = rows[(w >> i) & 1][(w >> (i + 2)) % 3];
        sum = sum * 31 + one.kind * one.mine[(w >> (i + 9)) & 7];
    }
    out[tid] = sum;
}

// ---- Only translated: each is refused. ----

union Either {
    struct {
        uint a;
        uint b;
    } words;
    threadgroup uint *mine;
};

// A number over the pointer's bytes.
KERNEL(oe_union) {
    uint w = given[tid];
    Either list[4];
    for (uint i = 0; i < 4; ++i) {
        list[(i + w) & 3].mine = shared + i;
    }
    out[tid] = list[w >> 2 & 3].words.a + *list[w >> 4 & 3].mine;
}

// The elements read as ones of another size.
KERNEL(oe_cast) {
    uint w = given[tid];
    Kit list[4];
    for (uint i = 0; i < 4; ++i) {
        list[i] = {shared + i, &w, i};
    }
    thread const Kind *kinds = reinterpret_cast<thread const Kind *>(list);
    out[tid] = kinds[w >> 2 & 3].kind + *list[w >> 4 & 3].mine;
}

// Part of an element copied by its bytes.
KERNEL(oe_bytes) {
    uint w = given[tid];
    Kind list[4], again[4];
    for (uint i = 0; i < 4; ++i) {
        list[i] = {i, shared + i};
        again[i] = list[i];
    }
    thread const uchar *from = reinterpret_cast<thread const uchar *>(&list[w & 3]);
    thread uchar *to = reinterpret_cast<thread uchar *>(&again[w >> 2 & 3]);
    for (uint i = 0; i < (w >> 8 & 15); ++i) {
        to[i] = from[i];
    }
    out[tid] = again[w >> 4 & 3].kind + *again[w >> 6 & 3].mine;
}
