// Owned fixture: buffer pointers made of numbers. A list ends at a pointer no buffer has, a place
// that is taken or holds nothing is marked by one, and they are compared, chosen, passed on, kept
// in device and thread memory and read back as the 64 bits they hold. Nothing is read or written
// through one. Eight threads, each over four nodes of its own; every loop is bounded by 4.

#include <metal_stdlib>
using namespace metal;

struct Node {
    device Node *next;
    uint value;
    uint spare;
};

#define END ((device Node *)~0ul)
#define TAKEN ((device Node *)1)

/// A list of one to four nodes, made and then walked to its end.
kernel void em_walked(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      device Node *nodes [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
    device Node *own = nodes + 4 * t;
    uint last = in[t] & 3;
    for (uint i = 0; i < 4; ++i) {
        own[i].next = i < last ? own + i + 1 : END;
        own[i].value = in[t] + i;
    }
    uint sum = 0;
    device Node *p = own;
    for (uint i = 0; i < 4 && p != END; ++i) {
        sum = sum * 31 + p->value;
        p = p->next;
    }
    out[t] = sum;
}

/// A list pushed from its head, which starts as the end and may stay it.
kernel void em_pushed(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      device Node *nodes [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
    device Node *own = nodes + 4 * t;
    device Node *head = END;
    for (uint i = 0; i < 4; ++i) {
        if ((in[t] >> i) & 1) {
            own[i].value = in[t] ^ i;
            own[i].next = head;
            head = own + i;
        }
    }
    uint sum = head == END ? 5 : 9;
    for (uint i = 0; i < 4 && head != END; ++i) {
        sum = sum * 31 + head->value;
        head = head->next;
    }
    out[t] = sum;
}

/// Places that hold a node, nothing, or one of two marks, told apart when they are read back.
kernel void em_kinds(device uint *out [[buffer(0)]],
                     device const uint *in [[buffer(1)]],
                     device Node *nodes [[buffer(2)]],
                     uint t [[thread_position_in_grid]]) {
    device Node *own = nodes + 4 * t;
    for (uint i = 0; i < 4; ++i) {
        uint kind = (in[t] >> (2 * i)) & 3;
        own[i].value = in[t] + 3 * i;
        own[i].next = kind == 0 ? nullptr : kind == 1 ? TAKEN : kind == 2 ? END : own + (i ^ 1);
    }
    uint sum = 0;
    for (uint i = 0; i < 4; ++i) {
        device Node *p = own[i].next;
        uint found;
        if (p == nullptr) {
            found = 1;
        } else if (p == TAKEN) {
            found = 2;
        } else if (p == END) {
            found = 3;
        } else {
            found = p->value;
        }
        sum = sum * 31 + found;
    }
    out[t] = sum;
}

/// The bits a mark is kept as, those it is made an integer of, and its order beside an address where
/// that is known: every buffer lies after 1 and before ~0ul. Which side of the third mark one lies on
/// is the device's own.
kernel void em_bits(device uint *out [[buffer(0)]],
                    device const uint *in [[buffer(1)]],
                    device Node *nodes [[buffer(2)]],
                    uint t [[thread_position_in_grid]]) {
    device Node *own = nodes + 4 * t;
    device Node *mark = in[t] & 1 ? END : in[t] & 2 ? TAKEN : (device Node *)0x123456789abcdeful;
    own->next = mark;
    device const uint *kept = (device const uint *)own;
    bool before = (in[t] & 3) != 0 && own < mark;
    out[t] = (kept[0] * 31 + kept[1]) * 31 + uint(ulong(mark) >> 20) + (before ? 3 : 0);
}

/// Marks among the pointers of an array of the thread's.
kernel void em_listed(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    device const uint *none = (device const uint *)-1;
    device const uint *places[4] = {in + 1, none, in + 4, none};
    places[(in[t] >> 2) & 3] = in + t;
    device const uint *p = places[in[t] & 3];
    out[t] = p == none ? 7 : p[(in[t] >> 4) & 1 ? 0 : 1] + 1;
}

struct View {
    constant uint *at;
    uint count;
};

static View nothing() {
    return {(constant uint *)~0ul, 0};
}

[[gnu::noinline]] static uint first(View v, uint otherwise) {
    return v.at == nothing().at ? otherwise : v.at[v.count - 1];
}

/// The same of the `constant` address space, in a structure a function is handed.
kernel void em_viewed(device uint *out [[buffer(0)]],
                      constant uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    View v = in[t] & 1 ? View{in + 1, 1 + (in[t] & 7) / 2} : nothing();
    out[t] = first(v, 100 + t) + v.count;
}
