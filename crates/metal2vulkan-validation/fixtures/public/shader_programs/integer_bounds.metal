// metal-std: metal4.0
// Owned fixture: integers that something later goes by the upper bound of: products by a large
// constant, whose bits wrap, shifted, masked, compared and held to a least or a most, in 32, 16 and 8
// bits, alone and in vectors, and numbers of 16 and 8 bits shifted right with their sign. Thread t
// takes words of the input (`words`, `word`) and writes four words from 4t on. No loop but one of
// eight turns and one of four, and nothing is indexed by a number computed here but by the turn.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define PROGRAM(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     uint t [[thread_position_in_grid]])

static uint word(device const uint *in, uint t, uint i) {
    return in[(t * 5 + i * 7 + 1) & 63];
}

static void tell(device uint *out, uint t, uint4 words) {
    out[4 * t] = words.x;
    out[4 * t + 1] = words.y;
    out[4 * t + 2] = words.z;
    out[4 * t + 3] = words.w;
}

// The place of a hash's top four bits among sixteen, and of those behind it: eight places a word.
template <typename T> static uint places(T hash, uint first) {
    uint words = 0;
    words |= uint(hash + T(first) & T(15));
    words |= uint(hash + T(first + 1) & T(15)) << 4;
    words |= uint(hash + T(first + 2) & T(15)) << 8;
    words |= uint(hash + T(first + 3) & T(15)) << 12;
    words |= uint(hash + T(first + 4) & T(15)) << 16;
    words |= uint(hash + T(first + 5) & T(15)) << 20;
    words |= uint(hash + T(first + 6) & T(15)) << 24;
    words |= uint(hash + T(first + 7) & T(15)) << 28;
    return words;
}

// What a product by C is compared with and held to: numbers at and about C's own top four bits.
template <uint C> static uint compared(uint product) {
    const uint hash = product >> 28, top = C >> 28;
    uint bits = hash <= top ? 1 : 0;
    bits |= hash > top ? 2 : 0;
    bits |= product <= C ? 4 : 0;
    bits |= product > 0xF0000000u ? 8 : 0;
    bits |= min(hash, top + 1) << 4;
    bits |= max(hash, top + 1) << 8;
    bits |= clamp(hash, 2u, top) << 12;
    bits |= (product >> 20) / 3 << 16;
    return bits;
}

template <uint C> static uint4 of(uint key) {
    const uint product = key * C;
    return uint4(places(product >> 28, 1), places(product >> 28, 9), compared<C>(product),
                 min(product, (C & 0xF0000000u) + 0x0FFFFFFFu));
}

PROGRAM(ib_golden) {
    tell(out, t, of<2654435761u>(word(in, t, 0)));
}

PROGRAM(ib_golden_even) {
    tell(out, t, of<0x9E3779B8u>(word(in, t, 0)));
}

PROGRAM(ib_prime) {
    tell(out, t, of<16777619u>(word(in, t, 0)));
}

PROGRAM(ib_congruent) {
    tell(out, t, of<1103515245u>(word(in, t, 0)));
}

PROGRAM(ib_mixed) {
    tell(out, t, of<0xcc9e2d51u>(word(in, t, 0)));
}

// Two rounds of a mixer, each product shifted into the next.
PROGRAM(ib_rounds) {
    uint h = word(in, t, 0);
    h = (h ^ h >> 16) * 0x85ebca6bu;
    h = (h ^ h >> 13) * 0xc2b2ae35u;
    const uint last = h ^ h >> 16;
    tell(out, t, uint4(places(h >> 28, 0), last, last >> 28 < 12 ? 1 : 0, (h >> 26) % 48));
}

// A hash a loop carries, its product read again in the next turn.
PROGRAM(ib_carried) {
    uint h = 2166136261u, low = ~0u, most = 0;
    for (uint i = 0; i < 8; ++i) {
        h = (h ^ word(in, t, i)) * 0x9E3779B1u;
        low = min(low, h >> 24);
        most = max(most, (h >> 28) + 3 & 15);
    }
    tell(out, t, uint4(h, low, most, places(h >> 28, 1)));
}

// A product by a constant of a table, that of the turn, and one by a number the turn makes: constants
// once the loop is unrolled.
constant uint factors[4] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu};

PROGRAM(ib_table) {
    const uint key = word(in, t, 0);
    uint words = 0, sums = 0;
    for (uint i = 0; i < 4; ++i) {
        words |= ((key * factors[i] >> 28) + i & 15) << 8 * i;
        sums |= ((key * ((2 * i + 1) * 0x9E3779B1u) >> 28) + 3 & 15) << 8 * i;
    }
    tell(out, t, uint4(words, sums, words ^ sums << 4, key));
}

// Two constants in a row, and a sum before the second.
PROGRAM(ib_twice) {
    const uint key = word(in, t, 0);
    uint five = key * 5, high = key * 0x9E3779B1u, sum = key + 7;
    five *= 0x1F0F5A27u;
    high <<= 3;
    sum *= 0x9E3779B1u;
    tell(out, t, uint4(places(five >> 28, 1), places(high >> 28, 1), places(sum >> 28, 1),
                       (high >> 26) % 48));
}

// The low word of a 64-bit product, whole, and shifted.
PROGRAM(ib_long) {
    const ulong key = as_type<ulong>(uint2(word(in, t, 0), word(in, t, 1)));
    const ulong product = key * 0xFF51AFD7ED558CCDul, by_low = key * 0x9E3779B1ul;
    tell(out, t, uint4(places(uint(product) >> 28, 1), places(uint(by_low) >> 28, 1),
                       places(uint(by_low >> 28), 1), places(uint(product >> 60), 1)));
}

PROGRAM(ib_lanes) {
    const uint3 keys(word(in, t, 0), word(in, t, 1), word(in, t, 2));
    const uint3 products = keys * uint3(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
    const uint3 hashes = (products >> 28) + uint3(1, 2, 3) & 15;
    const uint3 held = min(products, uint3(0x9FFFFFFFu, 0x8FFFFFFFu, 0xCFFFFFFFu)) >> 16;
    tell(out, t, uint4(hashes, held.x ^ held.y << 8 ^ held.z << 16));
}

// Products of 16 and of 8 bits.
PROGRAM(ib_short_products) {
    const ushort key = ushort(word(in, t, 0));
    const ushort product = key * ushort(40503);
    const uchar small = uchar(word(in, t, 1)) * uchar(0x9D);
    tell(out, t,
         uint4(places(ushort(product >> 12), 1), min(product, ushort(0x9FFF)),
               places(uchar(small >> 4), 1),
               (product >> 12 < 10 ? 1 : 0) | (small < 0xA0 ? 2 : 0) | uint(small) << 8));
}

// What a number with a sign is, shifted right: below nothing, or not.
template <typename T> static uint signs(T s) {
    uint bits = s < T(0) ? 1 : 0;
    bits |= s >= T(0) ? 2 : 0;
    bits |= s < T(-5) ? 4 : 0;
    bits |= s > T(-3) ? 8 : 0;
    bits |= s <= T(7) ? 16 : 0;
    return bits;
}

PROGRAM(ib_shorts) {
    const short s = short(word(in, t, 0));
    const short four = s >> 4, some = s >> (word(in, t, 1) & 7), ninth = s / short(9);
    tell(out, t,
         uint4(signs(four) | signs(some) << 8 | signs(ninth) << 16,
               uint(ushort(max(four, short(-5)))) | uint(ushort(min(four, short(100)))) << 16,
               uint(ushort(clamp(short(s >> 3), short(-100), short(100)))) |
                   uint(ushort(abs(four))) << 16,
               uint(ushort(ninth)) | uint(ushort(s % short(9))) << 16));
}

PROGRAM(ib_chars) {
    const char s = char(word(in, t, 0));
    const char two = s >> 2, some = s >> (word(in, t, 1) & 3), third = s / char(3);
    tell(out, t,
         uint4(signs(two) | signs(some) << 8 | signs(third) << 16,
               uint(uchar(max(two, char(-5)))) | uint(uchar(min(two, char(20)))) << 16,
               uint(uchar(clamp(char(s >> 1), char(-10), char(10)))), uint(uchar(third))));
}

PROGRAM(ib_short_lanes) {
    const short4 s = as_type<short4>(uint2(word(in, t, 0), word(in, t, 1)));
    const short4 low = s >> 4, high = s >> short4(1, 3, 5, 7);
    const short4 held = clamp(high, short4(-64), short4(63));
    const bool4 below = low < short4(-5);
    tell(out, t, uint4(as_type<uint2>(held), (below.x ? 1 : 0) | (below.y ? 2 : 0) |
                                                 (below.z ? 4 : 0) | (below.w ? 8 : 0),
                       as_type<uint2>(low).x));
}
