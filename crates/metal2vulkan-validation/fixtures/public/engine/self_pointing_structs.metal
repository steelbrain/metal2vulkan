// Owned fixture: structs in buffers that point to their own type: a list, two structs that point
// to each other, a tree whose nodes point to an array of nodes and one whose nodes hold an array
// of pointers, a list in the constant address space, a struct held by value that points back to
// its holder, an argument buffer that points to a list of each address space, and one that reaches
// two structs that point to each other from both, and itself. Each kernel's
// thread walks a few steps, counted by its place, and writes the value it reached. Written for
// this repository; no third-party source. Loops are bounded by the thread's place.
#include <metal_stdlib>
using namespace metal;

struct SpsLink {
    const device SpsLink *next;
    uint value;
};

struct SpsOdd;
struct SpsEven {
    const device SpsOdd *odd;
    uint value;
};
struct SpsOdd {
    const device SpsEven *even;
    uint value;
};

struct SpsNode {
    const device SpsNode *children;
    uint count;
    uint value;
};

struct SpsBranch {
    const device SpsBranch *sides[2];
    uint value;
};

struct SpsConstant {
    constant SpsConstant *next;
    uint value;
};

struct SpsHolder;
struct SpsHeld {
    const device SpsHolder *back;
    uint value;
};
struct SpsHolder {
    SpsHeld held;
    uint value;
};

struct SpsArguments {
    const device SpsLink *list;
    constant SpsConstant *other;
    texture2d<uint, access::read> texel;
    uint added;
};

struct SpsWeb {
    const device SpsEven *even;
    const device SpsOdd *odd;
    const device SpsWeb *web;
    uint value;
};

// The value of link i % 4 of a list of four, whose last has no next.
kernel void sps_list(device uint *out [[buffer(0)]], const device SpsLink &head [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    const device SpsLink *at = &head;
    for (uint k = 0u; k < i && at->next != nullptr; k++) {
        at = at->next;
    }
    out[i] = at->value;
}

// Two steps of an even and an odd struct in turn.
kernel void sps_in_turn(device uint *out [[buffer(0)]], const device SpsEven &head [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    const device SpsEven *even = &head;
    uint value = even->value;
    for (uint k = 0u; k < i && even->odd != nullptr; k++) {
        const device SpsOdd *odd = even->odd;
        value = value * 100u + odd->value;
        if (odd->even == nullptr) {
            break;
        }
        even = odd->even;
    }
    out[i] = value;
}

// A step to child i % count of the root, and one to child 0 of that.
kernel void sps_tree(device uint *out [[buffer(0)]], const device SpsNode &root [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    const device SpsNode &child = root.children[i % root.count];
    uint below = child.count == 0u ? 0u : child.children[0].value;
    out[i] = root.value * 10000u + child.value * 100u + below;
}

// Two steps down, by the bits of i.
kernel void sps_branch(device uint *out [[buffer(0)]], const device SpsBranch &root [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    const device SpsBranch *at = &root;
    for (uint k = 0u; k < 2u; k++) {
        const device SpsBranch *side = at->sides[(i >> k) & 1u];
        if (side == nullptr) {
            break;
        }
        at = side;
    }
    out[i] = at->value;
}

// The value of link i of a list of constants.
kernel void sps_constant(device uint *out [[buffer(0)]], constant SpsConstant &head [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    constant SpsConstant *at = &head;
    for (uint k = 0u; k < i && at->next != nullptr; k++) {
        at = at->next;
    }
    out[i] = at->value;
}

// The held struct's value, then its holder's, through the pointer back.
kernel void sps_holder(device uint *out [[buffer(0)]], const device SpsHolder &root [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    const device SpsHolder *at = &root;
    for (uint k = 0u; k < i && at->held.back != nullptr; k++) {
        at = at->held.back;
    }
    out[i] = at->held.value * 100u + at->value;
}

// A step along each list an argument buffer points to.
kernel void sps_arguments(device uint *out [[buffer(0)]],
                          constant SpsArguments &arguments [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    uint list = i % 2u == 0u ? arguments.list->value : arguments.list->next->value;
    uint other = i < 2u ? arguments.other->value : arguments.other->next->value;
    out[i] = list * 10000u + other * 100u + arguments.texel.read(uint2(0u)).x + arguments.added;
}

// Link i of a list of webs, and a step past each struct of its pair.
kernel void sps_web(device uint *out [[buffer(0)]], const device SpsWeb &root [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    const device SpsWeb *at = &root;
    for (uint k = 0u; k < i && at->web != nullptr; k++) {
        at = at->web;
    }
    out[i] = at->value * 10000u + at->even->odd->value * 100u + at->odd->even->value;
}

// The two structs of a pair, each a buffer of its own.
kernel void sps_both(device uint *out [[buffer(0)]], const device SpsEven &even [[buffer(1)]],
                     const device SpsOdd &odd [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = even.odd->value * 100u + odd.even->value;
}
