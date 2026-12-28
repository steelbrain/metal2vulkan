// metal-std: metal4.0
// metal-optimize: off
// Owned fixture: functions that are handed an object of the thread or none, and look at the pointer
// before they read through it, in a library built without optimization: the pointer lies in the
// function's own memory and is compared where it is read back. Called with none alone it is null in
// every run; where the run chooses between two, or stores the object's address through a pointer it
// chose, it is not. No loop, no call that comes back to itself; eight threads in one threadgroup.

#include <metal_stdlib>
using namespace metal;

struct Box {
    uint x;
    uint y;
};

#define KERNEL(name)                                                                               \
    kernel void name(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],           \
                     uint tid [[thread_position_in_grid]])

#define KERNEL_SHARED(name)                                                                        \
    kernel void name(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],           \
                     threadgroup uint *shared [[threadgroup(0)]],                                  \
                     uint tid [[thread_position_in_grid]])

[[clang::noinline]] static uint read(thread const Box *box, uint w) {
    if (box != nullptr) {
        return box->x * 3 + box->y;
    }
    return w * 5 + 1;
}

[[clang::noinline]] static uint read_last(thread const Box *a, thread const Box *b, uint w) {
    thread const Box *last = b == nullptr ? a : b;
    if (nullptr == last) {
        return w ^ 0x5a5a;
    }
    return read(last, w) + (a == b ? 1 : 2);
}

// None alone: every compare has one answer.
KERNEL(na_alone) {
    uint w = given[tid];
    out[tid] = read(nullptr, w) + read_last(nullptr, nullptr, w >> 3);
}

// Each function called with none and with an object.
KERNEL(na_both) {
    uint w = given[tid];
    Box box = {w >> 5, w ^ tid};
    out[tid] = read(nullptr, w) + read(&box, w) * 7 + read_last(&box, nullptr, w) * 11 +
               read_last(nullptr, &box, w) * 13 + read_last(nullptr, nullptr, w) * 17;
}

// The run chooses which of two pointers is given the object's address; the other stays none.
KERNEL(na_hidden) {
    uint w = given[tid];
    Box box = {w >> 7, w + tid};
    thread const Box *a = nullptr;
    thread const Box *b = nullptr;
    thread const Box *thread *to = (w & 1) ? &a : &b;
    *to = &box;
    out[tid] = read(a, w) + read(b, w) * 7 + read_last(b, a, w) * 11;
}

struct Shelf {
    threadgroup uint *mine;
    thread const Box *box;
    uint n;
};

[[clang::noinline]] static uint read_members(thread const Shelf *shelf, uint w) {
    if (shelf == nullptr) {
        return w * 9 + 4;
    }
    uint sum = shelf->n + *shelf->mine;
    if (shelf->box != nullptr) {
        sum += shelf->box->x * 5 + shelf->box->y;
    }
    return sum;
}

// Pointers read through one that may be none, by functions called with none alone, and with an
// object that holds none.
KERNEL_SHARED(na_members) {
    uint w = given[tid];
    threadgroup uint *mine = shared + 32 * tid;
    *mine = w ^ tid;
    Box box = {w >> 5, w ^ (tid << 3)};
    Shelf full = {mine, &box, w >> 9};
    Shelf bare = {mine, nullptr, w >> 11};
    out[tid] = read_members(nullptr, w) + read_members(&full, w) * 7 + read_members(&bare, w) * 11;
}
