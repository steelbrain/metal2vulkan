// metal-std: metal4.0
// Owned fixture: the parts of C++ that drawn functions have none of: members through pointers to
// members, lambdas that keep references, values and other lambdas, methods, templates over a class
// that is called, operators, references that a condition picks, and structures handed back by value.
// Thread t takes four words of the input (`words`) and writes four words from 4t on.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define PROGRAM(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     uint t [[thread_position_in_grid]])

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

struct Fields {
    uint a;
    ushort b;
    uint c[3];
    float4 v;
};

[[clang::noinline]] static uint taken(thread Fields &f, uint Fields::*field) { return f.*field; }

[[clang::noinline]] static void raised(thread Fields &f, thread uint &sum) {
    f.a += f.c[f.b & 1];
    f.v.y += 2;
    sum += f.a;
}

PROGRAM(cl_members) {
    uint4 w = words(in, t);
    Fields f = {w.x, ushort(w.y), {w.z, w.w, 7}, float4(float(w.x & 255))};
    uint sum = taken(f, &Fields::a);
    raised(f, sum);
    uint Fields::*field = &Fields::a;
    f.*field ^= 0x1234;
    uint(Fields::*list)[3] = &Fields::c;
    (f.*list)[w.x & 1] += 5;
    tell(out, t, sum, f.a + f.c[0] * 3 + f.c[1] * 5, uint(f.v.x + f.v.y));
}

PROGRAM(cl_captures) {
    uint4 w = words(in, t);
    uint sum = w.x, rounds = 0;
    uint kept[4] = {1, 2, 3, 4};
    auto add = [&](uint i) {
        sum += i;
        kept[i & 3] += sum;
        return ++rounds;
    };
    for (uint i = 0; i < 4; ++i) add(w[i]);
    auto by_value = [=](uint i) mutable {
        sum += i;
        return sum + kept[i & 3];
    };
    uint first = by_value(w.y), second = by_value(w.y);
    auto both = [&add, by_value, factor = w.z | 1](uint i) mutable { return add(i) * factor + by_value(i); };
    uint third = both(2) + both(3);
    tell(out, t, sum + rounds * 1000003, first * 3 + second, third ^ kept[w.w & 3]);
}

struct Counter {
    uint n;
    uint most;
    void rise(uint by) thread {
        n += by;
        most = max(most, by);
    }
    uint read() const thread { return n * 10 + (most & 7); }
};

struct Doubled {
    uint4 lanes[2];
    Counter counter;
    void rise(uint by) thread {
        counter.rise(2 * by);
        lanes[by & 1][by >> 1 & 3] += by;
    }
    thread Counter &inner() thread { return counter; }
};

[[clang::noinline]] static void risen(thread Counter &c, uint by) { c.rise(by + 1); }

PROGRAM(cl_methods) {
    uint4 w = words(in, t);
    Doubled d;
    d.counter = {1, 0};
    d.lanes[0] = uint4(1, 2, 3, 4);
    d.lanes[1] = uint4(5, 6, 7, 8);
    d.rise(w.x & 1023);
    risen(d.counter, w.y & 1023);
    d.inner().rise(w.z & 1023);
    Counter cut = d.inner();
    cut.rise(4096);
    uint4 lanes = d.lanes[0] * 3 + d.lanes[1];
    tell(out, t, d.counter.read(), cut.read(), lanes.x ^ lanes.y * 3 ^ lanes.z * 5 ^ lanes.w * 7);
}

template <typename Of> struct Shape {
    Of of;
    uint area() const thread { return of() * Of::kFactor; }
};
struct Square {
    static constant constexpr uint kFactor = 2;
    uint side;
    uint operator()() const thread { return side * side; }
};
struct Strip {
    static constant constexpr uint kFactor = 3;
    uint wide, high;
    uint operator()() const thread { return wide * high; }
};

template <typename... Shapes> static uint sum_of(thread const Shapes &...shapes) { return (shapes.area() + ...); }

template <uint N, typename F> static void each(F f) {
    if constexpr (N > 0) {
        each<N - 1>(f);
        f(N - 1);
    }
}

PROGRAM(cl_templates) {
    uint4 w = words(in, t);
    Shape<Square> a = {{w.x & 255}};
    Shape<Strip> b = {{w.y & 255, w.z & 255}};
    uint s = 0;
    each<5>([&](uint i) { s = s * 7 + w[i & 3]; });
    tell(out, t, sum_of(a, b), sum_of(b, a, b), s);
}

struct Whole {
    int up, down;
    Whole operator+(Whole other) const thread { return {up * other.down + other.up * down, down * other.down}; }
    Whole operator-() const thread { return {-up, down}; }
    bool operator<(Whole other) const thread { return long(up) * other.down < long(other.up) * down; }
    thread Whole &operator+=(Whole other) thread { return *this = *this + other; }
    explicit operator float() const thread { return float(up) / float(down); }
    int operator[](uint i) const thread { return i ? down : up; }
};

PROGRAM(cl_operators) {
    uint4 w = words(in, t);
    Whole a = {int(w.x & 15), 1 + int(w.y & 3)}, b = {int(w.z & 15), 1 + int(w.w & 3)};
    Whole sum = a + -b;
    sum += {1, 2};
    Whole least = a < b ? a : b;
    tell(out, t, uint(sum[0]), uint(sum[1]) * 16 + (a < b) * 2 + (b < a), uint(least[w.x & 1]));
}

template <typename T> static void swapped(thread T &a, thread T &b) {
    T held = a;
    a = b;
    b = held;
}

[[clang::noinline]] static thread uint &at(thread uint (&grid)[4][4], int x, int y) {
    return grid[clamp(x, 0, 3)][clamp(y, 0, 3)];
}

PROGRAM(cl_references) {
    uint4 w = words(in, t);
    uint a = w.x & 255, b = w.y & 255;
    thread uint &less = a < b ? a : b;
    less = 1000;
    (w.z & 1 ? a : b) += 3;
    uint grid[4][4] = {};
    for (int i = 0; i < 6; ++i) at(grid, i - 1, int(w[i & 3] & 7) - 2) += i + 1;
    swapped(at(grid, 0, 1), at(grid, 1, int(w.w & 3)));
    thread uint(&row)[4] = grid[w.x & 3];
    for (thread uint &one : row) one = one * 2 + 1;
    uint s = 0;
    for (thread auto &line : grid)
        for (uint one : line) s = s * 5 + one;
    tell(out, t, a, b, s);
}

struct Told {
    uint4 lanes;
    uint list[5];
    thread uint *place;
    device const uint *far;
    uchar3 small;
};

[[clang::noinline]] static Told made(uint4 w, thread uint &own, device const uint *in) {
    Told told = {w.wzyx, {w.x, w.y, w.z, w.w, 9}, &own, in + (w.x & 31), uchar3(w.xyz)};
    told.list[w.y & 3] = 77;
    return told;
}

[[clang::noinline]] static Told again(Told told, uint i) {
    told.list[i & 3] += told.far[i & 3];
    *told.place += told.list[4];
    told.lanes[i & 3] ^= told.small.y;
    return told;
}

PROGRAM(cl_handed_back) {
    uint4 w = words(in, t);
    uint own = w.z & 1023;
    Told told = made(w, own, in);
    told = again(again(told, w.x), w.y);
    told = again(told, w.z);
    uint s = 0;
    for (uint one : told.list) s = s * 31 + one;
    uint4 l = told.lanes * uint4(1, 3, 5, 7);
    tell(out, t, s, l.x ^ l.y ^ l.z ^ l.w, own);
}

constant float3 kTurns[2][3] = {{float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)},
                                {float3(1, 2, 3), float3(4, 5, 6), float3(7, 8, 10)}};
constant bool kFlags[5] = {true, false, false, true, true};
constant short2 kSteps[] = {short2(-1, 1), short2(5, -25), short2(300, 7)};
constant struct {
    uchar a;
    ushort b[2];
    float c;
} kMixed[3] = {{1, {2, 3}, 4}, {5, {6, 7}, 8}, {9, {10, 11}, 12}};

PROGRAM(cl_tables) {
    uint4 w = words(in, t);
    constant auto &turn = kTurns[w.x & 1];
    float3x3 m = float3x3(turn[0], turn[1], turn[2]);
    float3 r = m * float3(1, 2, 3) + m[w.y % 3];
    constant short2 *step = &kSteps[w.z % 3];
    constant auto &mixed = kMixed[w.w % 3];
    array<uint, 4> a = {{w.x, w.y, 2, 3}}, b = a;
    b[w.z & 3]++;
    bool same = true;
    for (uint i = 0; i < a.size(); ++i) same = same && a[i] == b[i];
    tell(out, t, uint(r.x + r.y * 100 + r.z * 10000), uint(int(step->x) * 1000 + step->y),
         mixed.a + mixed.b[w.x & 1] * 20 + uint(mixed.c) * 400 + kFlags[w.y % 5] * 8000 + same * 16000);
}
