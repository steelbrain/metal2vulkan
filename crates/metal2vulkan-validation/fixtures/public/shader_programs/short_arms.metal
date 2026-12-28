// metal-std: metal4.0
//
// Owned fixture: functions of a SIMD group and of a quad in short arms of a branch: one an arm, alone,
// as a choice, beside a store, in both arms, in one of another, in a loop, behind a loop's break, in
// arms of each length, in arms that set a variable a function changes or call a function, and in a
// visible function. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint word(simd_vote v) { return uint(ulong(simd_vote::vote_t(v))); }
static uint word(quad_vote v) { return uint(quad_vote::vote_t(v)); }

// The functions, each of `x`, a number of the thread's, or of its `lane`.
#define FUNCTIONS(F) \
    F(0, quad_broadcast_first(x)) \
    F(1, uint(quad_is_first())) \
    F(2, uint(quad_all(lane % 4u != 1u))) \
    F(3, uint(quad_any(lane % 4u == 2u))) \
    F(4, word(quad_ballot(lane % 2u == 0))) \
    F(5, word(quad_active_threads_mask())) \
    F(6, uint(simd_is_first())) \
    F(7, simd_broadcast_first(x)) \
    F(8, uint(simd_all(lane != 5u))) \
    F(9, uint(simd_any(lane == 5u))) \
    F(10, word(simd_ballot(lane % 2u == 0))) \
    F(11, word(simd_active_threads_mask())) \
    F(12, quad_sum(x)) \
    F(13, quad_product(lane % 4u + 2u)) \
    F(14, quad_min(x)) \
    F(15, quad_max(x)) \
    F(16, quad_and(x | 1024u)) \
    F(17, quad_or(x)) \
    F(18, quad_xor(x)) \
    F(19, quad_prefix_inclusive_sum(x)) \
    F(20, quad_prefix_exclusive_sum(x)) \
    F(21, simd_sum(x)) \
    F(22, simd_min(x)) \
    F(23, simd_max(x)) \
    F(24, simd_and(x | 1024u)) \
    F(25, simd_or(x)) \
    F(26, simd_xor(x)) \
    F(27, simd_prefix_inclusive_sum(x)) \
    F(28, simd_prefix_exclusive_sum(x))

// Two threads of three take the arm, others from one arm to the next.
#define TAKEN(k) ((lane + given[(k) & 7]) % 3u != 0)
#define START \
    uint x = 10u * lane + 1u + 1000u * simd; \
    device uint *mine = out + (simd * 32u + lane) * 32u

kernel void arms_of_one_function(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define ALONE(k, CALL) { uint r = 7777u; if (TAKEN(k)) { r = CALL; } mine[k] = r; }
    FUNCTIONS(ALONE)
}

kernel void arms_of_a_choice(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define CHOSEN(k, CALL) mine[k] = TAKEN(k) ? uint(CALL) : 7777u;
    FUNCTIONS(CHOSEN)
}

kernel void arms_with_a_store(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    device uint *marks [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
    device uint *mark = marks + (simd * 32u + lane) * 32u;
#define STORED(k, CALL) { uint r = 7777u; if (TAKEN(k)) { r = CALL; mark[k] = x + k; } mine[k] = r; }
    FUNCTIONS(STORED)
}

kernel void arms_of_two_ways(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define EITHER(k, CALL) \
    { uint r; if (TAKEN(k)) { r = CALL; } else { r = quad_broadcast_first(x + 5000u); } mine[k] = r; }
    FUNCTIONS(EITHER)
}

kernel void arms_of_two_functions(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define BOTH(k, CALL) \
    { uint r = 7777u; if (TAKEN(k)) { r = CALL; r = r * 100u + quad_broadcast_first(x + r); } mine[k] = r; }
    FUNCTIONS(BOTH)
}

// Four instructions more a step, none of which folds into another.
#define STEP(x) x = (((x ^ lane) + lane) * 5u) ^ (x >> 3u);

kernel void arms_in_other_forms(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
    uint r = 7777u, y = x;
    if (TAKEN(0)) {
        if (lane % 2u == 0) { y = y * 3u; }
        r = quad_broadcast_first(y);
    }
    mine[0] = r;
    r = 7777u;
    if (TAKEN(1)) {
        if (lane % 2u == 0) { r = quad_broadcast_first(x); }
    }
    mine[1] = r;
    r = x;
    for (uint k = 0; k < 3u; k++) {
        if ((lane + k) % 3u != 0) { r = r * 3u + quad_broadcast_first(r + k); }
    }
    mine[2] = r;
    r = x;
    for (uint k = 0; k < 3u; k++) {
        if ((lane + k) % 3u == 0) { continue; }
        r = r * 3u + quad_broadcast_first(r + k);
    }
    mine[3] = r;
    r = 7777u;
    y = x;
    if (TAKEN(5)) { STEP(y) STEP(y) r = quad_broadcast_first(y); }
    mine[4] = r;
    r = 7777u;
    y = x;
    if (TAKEN(6)) { STEP(y) STEP(y) STEP(y) r = quad_broadcast_first(y); }
    mine[5] = r;
    r = 7777u;
    y = x;
    if (TAKEN(7)) {
        STEP(y) STEP(y) STEP(y) STEP(y) STEP(y) STEP(y) STEP(y) STEP(y)
        r = quad_broadcast_first(y);
    }
    mine[6] = r;
    r = 7777u;
    if (TAKEN(0)) { r = quad_broadcast_first(x) + given[lane & 7u]; }
    mine[7] = r;
    r = 7777u;
    if (TAKEN(1)) { r = uint(simd_is_first()) + 2u * uint(quad_is_first()); }
    mine[8] = r;
}

[[gnu::noinline]] static void changed(thread uint &r) { r = r * 3u + 1u; }

kernel void arms_that_set_a_variable(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define KEPT(k, CALL) { uint r = 7777u; changed(r); if (TAKEN(k)) { r = CALL; } changed(r); mine[k] = r; }
    FUNCTIONS(KEPT)
}

// `n` turns of three instructions over `x`, in one expression.
#define TURN(v) ((((v) ^ lane) + simd) * 5u)
#define TURNS_1(v) TURN(v)
#define TURNS_2(v) TURN(TURNS_1(v))
#define TURNS_3(v) TURN(TURNS_2(v))
#define TURNS_4(v) TURN(TURNS_3(v))
#define TURNS_5(v) TURN(TURNS_4(v))
#define TURNS_6(v) TURN(TURNS_5(v))
#define TURNS_7(v) TURN(TURNS_6(v))
#define TURNS_8(v) TURN(TURNS_7(v))
#define TURNS_9(v) TURN(TURNS_8(v))
#define TURNS_10(v) TURN(TURNS_9(v))
#define TURNS_11(v) TURN(TURNS_10(v))
#define TURNS_12(v) TURN(TURNS_11(v))

kernel void choices_of_each_length(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define LONG(k, n) mine[k] = TAKEN(k) ? quad_broadcast_first(TURNS_##n(x)) : 7777u;
    LONG(0, 1) LONG(1, 2) LONG(2, 3) LONG(3, 4) LONG(4, 5) LONG(5, 6)
    LONG(6, 7) LONG(7, 8) LONG(8, 9) LONG(9, 10) LONG(10, 11) LONG(11, 12)
}

// Loops of 2, 4, 8, 16 and 32 trips as the source says, and of as many as `given` says but 8 at most,
// each left by some threads before others.
kernel void arms_behind_a_break(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
#define LEFT(k, TRIPS) \
    { \
        uint r = x; \
        for (uint i = 0; i < (TRIPS); i++) { \
            if ((lane * 7u + i) % 19u == 18u) { break; } \
            r = r * 3u + quad_broadcast_first(r + i); \
        } \
        mine[k] = r; \
    }
    LEFT(0, 2u) LEFT(1, 4u) LEFT(2, 8u) LEFT(3, 16u) LEFT(4, 32u) LEFT(5, min(given[3] + 4u, 8u))
    uint r = x;
    for (uint i = 0; i < 3u; i++) {
        if ((lane + i) % 5u == 4u) { break; }
        r = r * 3u + quad_broadcast_first(r + i);
    }
    mine[6] = r;
}

[[gnu::noinline]] static uint broadcast_of(uint x) { return quad_broadcast_first(x); }
[[gnu::noinline]] static uint first_of(uint x) { return x + uint(simd_is_first()); }

kernel void arms_with_a_call(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
    uint r = 7777u;
    if (TAKEN(0)) { r = broadcast_of(x); }
    mine[0] = r;
    mine[1] = TAKEN(1) ? broadcast_of(x) : 7777u;
    mine[2] = TAKEN(2) ? first_of(x) : 7777u;
    // A variable a function changes, which the arm reads alone.
    r = x;
    changed(r);
    mine[3] = TAKEN(3) ? quad_broadcast_first(r) : 7777u;
    // A variable of the arm's own.
    mine[4] = TAKEN(4) ? ({ uint own = x * 3u; quad_broadcast_first(own); }) : 7777u;
    // Both arms of a choice, and a choice in one.
    mine[5] = TAKEN(5) ? quad_broadcast_first(x) : quad_broadcast_first(x + 5000u);
    mine[6] = TAKEN(6) ? (lane % 2u == 0 ? quad_broadcast_first(x) : 8888u) : 7777u;
    // A choice whose value another function then takes.
    mine[7] = TAKEN(7) ? quad_broadcast_first(x + uint(quad_is_first())) : 7777u;
    // Arms with one end between them.
    r = x;
    do {
        if (!(TAKEN(0))) { break; }
        r = quad_broadcast_first(r);
        if (!(TAKEN(3))) { break; }
        r = r * 3u + quad_broadcast_first(r + 1u);
        if (!(TAKEN(4))) { break; }
        r = r * 3u + quad_broadcast_first(r + 2u);
    } while (false);
    mine[8] = r;
}

[[visible]] uint broadcast_in_an_arm(uint x, uint taken);
[[visible]] uint first_in_an_arm(uint x, uint taken);

kernel void arms_of_a_visible_function(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    START;
    mine[0] = broadcast_in_an_arm(x, uint(TAKEN(0)));
    mine[1] = first_in_an_arm(x, uint(TAKEN(1)));
    uint r = 7777u;
    if (TAKEN(2)) { r = quad_broadcast_first(x); }
    mine[2] = r;
}
