// Owned fixture: threadgroup pointers that may be null. Slot 0 takes a thread's answer and slot 1
// holds a word. One thread fills the memory and every thread reads it past a barrier; no kernel
// reads through null.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define ARGS                                                                                       \
    device uint *out [[buffer(0)]], constant uint &m [[buffer(1)]],                                \
        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
#define SHARED threadgroup_barrier(mem_flags::mem_threadgroup)

typedef threadgroup uint *Words;

struct Node {
    uint value;
    threadgroup Node *next;
};

struct Pair {
    Words a;
    Words b;
};

static __attribute__((noinline)) void fill(Words t, uint n, uint m, uint lane) {
    if (lane == 0u) {
        for (uint j = 0u; j < n; j++) {
            t[j] = j * m + 3u;
        }
    }
    SHARED;
}

static __attribute__((noinline)) Words find(Words t, uint n, uint word) {
    for (uint j = 0u; j < n; j++) {
        if (t[j] == word) {
            return t + j;
        }
    }
    return nullptr;
}

static __attribute__((noinline)) bool same(Words a, Words b) { return a == b; }

static __attribute__((noinline)) uint added(uint x, Words extra) {
    return extra ? *extra + x : x;
}

static __attribute__((noinline)) uint word_of(Words p, uint j) {
    return p == nullptr ? 5u : p[j];
}

static __attribute__((noinline)) Pair pair(Words t, uint x) {
    Pair p;
    p.a = (x & 1u) != 0u ? t : nullptr;
    p.b = (x & 2u) != 0u ? t + 1 : nullptr;
    return p;
}

static __attribute__((noinline)) uint walked(threadgroup Node *p) {
    uint s = 0u;
    for (; p; p = p->next) {
        s = s * 3u + p->value + 1u;
    }
    return s;
}

// Where a word lies in memory the encoder gives, or nowhere.
kernel void tn_found(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 6u, m, lane);
    Words p = find(t, 6u, 3u + tid * m);
    out[tid] = p ? uint(p - t) + 1u : 0u;
}

// And in the kernel's own.
kernel void tn_found_own(ARGS) {
    threadgroup uint t[6];
    fill(t, 6u, m, lane);
    Words p = find(t, 6u, 3u + tid * m);
    out[tid] = p ? uint(p - t) + 1u : 0u;
}

// One of three arrays, the first the kernel's own, or null.
kernel void tn_arrays(ARGS, Words t [[threadgroup(0)]], Words u [[threadgroup(1)]]) {
    threadgroup uint own[4];
    fill(own, 4u, m + 1u, lane);
    fill(t, 4u, m + 2u, lane);
    fill(u, 4u, m + 3u, lane);
    Words p = tid % 4u == 0u ? own : tid % 4u == 1u ? t : tid % 4u == 2u ? u : nullptr;
    p = p && tid > 3u ? p + 1 : p;
    out[tid] = added(tid, p) * 16u + (p == own ? 1u : 0u) + (p != t ? 2u : 0u) + (p == u + 1 ? 4u : 0u) +
               (nullptr == p ? 8u : 0u);
}

// Pointers a thread holds in an array.
kernel void tn_held(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 4u, m, lane);
    Words held[3] = {t, t + 2, nullptr};
    Words p = held[tid % 3u];
    Words q = held[(tid + m + tid / 3u) % 3u];
    out[tid] = (p == q ? 1u : 0u) + (p == nullptr ? 2u : 0u) + (p ? *p * 4u : 0u);
}

// Compared and read by a function.
kernel void tn_passed(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 4u, m, lane);
    out[tid] = (same(t + (tid & 3u), t + (m & 3u)) ? 100u : 0u) + added(tid, (tid & 1u) != 0u ? t : nullptr);
}

// Two that close in on a word.
kernel void tn_halved(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 8u, m, lane);
    Words lo = t, hi = t + 8;
    while (lo < hi) {
        Words mid = lo + (hi - lo) / 2;
        if (*mid < tid * 4u) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    out[tid] = uint(lo - t);
}

// The best so far, none at first.
kernel void tn_best(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 8u, m, lane);
    Words best = nullptr;
    for (Words p = t; p != t + 8; p++) {
        if (*p > tid * 3u && (!best || (*p ^ tid) > (*best ^ tid))) {
            best = p;
        }
    }
    out[tid] = best ? uint(best - t) : 99u;
}

// A list through the kernel's own memory, its end chosen beside its other links.
kernel void tn_list(ARGS) {
    threadgroup Node n[5];
    if (lane == 0u) {
        for (uint j = 0u; j < 5u; j++) {
            n[j].value = j * m;
            n[j].next = j < 4u ? &n[j + 1u] : nullptr;
        }
    }
    SHARED;
    out[tid] = walked(&n[tid % 5u]);
}

// One through memory the encoder gives, its end stored alone.
kernel void tn_list_given(ARGS, threadgroup Node *n [[threadgroup(0)]]) {
    if (lane == 0u) {
        for (uint j = 0u; j < 5u; j++) {
            n[j].value = j * m;
            if (j < 4u) {
                n[j].next = &n[j + 1u];
            } else {
                n[j].next = nullptr;
            }
        }
    }
    SHARED;
    out[tid] = walked(&n[tid % 5u]);
}

// One whose head lies there too, null before the first node.
kernel void tn_list_head(ARGS) {
    threadgroup Node n[5];
    threadgroup Node *threadgroup head[2];
    if (lane == 0u) {
        head[0] = nullptr;
        head[1] = nullptr;
        for (uint j = 0u; j < 5u; j++) {
            n[j].value = j * m;
            n[j].next = head[0];
            if (j != m) {
                head[0] = &n[j];
            }
        }
    }
    SHARED;
    out[tid] = walked(head[tid & 1u]);
}

// Two in a struct a function returns.
kernel void tn_returned(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 4u, m, lane);
    Pair p = pair(t, tid);
    uint r = 0u;
    if (p.a) {
        r += *p.a;
    }
    if (p.b) {
        r += 7u * *p.b;
    }
    out[tid] = r + (p.a == p.b ? 1000u : 0u);
}

// Two in a struct that starts empty.
kernel void tn_emptied(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 4u, m, lane);
    Pair p[2] = {};
    p[tid & 1u].b = t + (tid & 3u);
    if ((tid & 4u) != 0u) {
        p[1].a = t + 1;
    }
    Pair q = p[(tid >> 1) & 1u];
    out[tid] = (q.a ? *q.a : 1u) + (q.b ? *q.b * 16u : 0u) + (q.a == q.b ? 1000u : 0u);
}

// The memory itself, which is not null.
kernel void tn_never(ARGS, Words t [[threadgroup(0)]]) {
    threadgroup uint own[4];
    fill(t, 4u, m, lane);
    fill(own, 4u, m, lane);
    out[tid] = word_of(t, tid & 3u) + word_of(own, tid & 3u) * 100u;
}

// Of a kernel whose own memory is all that Metal has.
kernel void tn_whole(ARGS) {
    threadgroup uint own[8192];
    if (lane == 0u) {
        own[0] = m;
        own[8191] = m + 1u;
    }
    SHARED;
    Words p = tid % 3u == 0u ? own : tid % 3u == 1u ? own + 8191 : nullptr;
    out[tid] = added(tid, p) + (p == own ? 100u : 0u);
}

// An atomic some threads add to.
kernel void tn_counted(ARGS, threadgroup atomic_uint *t [[threadgroup(0)]]) {
    threadgroup atomic_uint *p = (lane & 1u) != 0u ? t + 1 : nullptr;
    if (lane == 0u) {
        atomic_store_explicit(t + 1, 0u, memory_order_relaxed);
    }
    SHARED;
    if (p) {
        atomic_fetch_add_explicit(p, m, memory_order_relaxed);
    }
    SHARED;
    out[tid] = atomic_load_explicit(t + 1, memory_order_relaxed) + tid;
}

// Null again in every round of a loop.
kernel void tn_rounds(ARGS, Words t [[threadgroup(0)]]) {
    fill(t, 4u, m, lane);
    uint r = 0u;
    for (uint j = 0u; j < 3u; j++) {
        Words p = nullptr;
        if (((tid >> j) & 1u) != 0u) {
            p = t + j;
        }
        r = r * 32u + (p != nullptr ? *p : 1u);
    }
    out[tid] = r;
}
