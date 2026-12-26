// Owned fixture: signed integers between stages and of a target read back, a clip distance, a depth
// and a buffer write beside a discard, and a sample mask of each run of a function run once a
// sample. Read by the conformance suite's `quiet_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

static float4 corner(uint v, float depth) {
    return float4(float(v & 1) * 4 - 1, float(v >> 1) * 4 - 1, depth, 1);
}

struct Whole {
    float4 position [[position]];
    int2 tag [[flat]];
};
struct Cut {
    float4 position [[position]];
    float cut [[clip_distance]];
    int2 tag [[flat]];
};

vertex Whole ho_whole(uint v [[vertex_id]], uint n [[instance_id]]) {
    return {corner(v, 0.25f), int2(-3 - int(n), 70000)};
}

// Keeps the pixels right of a quarter of a target 4 wide.
vertex Cut ho_cut(uint v [[vertex_id]]) {
    const float4 at = corner(v, 0.25f);
    return {at, at.x + 0.5f, int2(-3, 70000)};
}

struct Tagged {
    int2 tag [[flat]];
};

fragment int4 ho_signed(Tagged in [[stage_in]], int4 under [[color(0)]]) {
    return int4(in.tag, under.x * 3, -under.w);
}

struct Kept {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

// Every run of a pixel has the pixel's color; the run of sample `s` keeps it where bit `s` of `which`
// is 1.
fragment Kept ho_runs(float4 position [[position]], uint s [[sample_id]],
                      uint covered [[sample_mask]], constant uint &which [[buffer(0)]]) {
    const bool keeps = (which >> s & 1) != 0;
    return {float4(floor(position.xy), float(covered), 1), keeps ? covered : 0u};
}

struct Deep {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

fragment Deep ho_deep(float4 position [[position]], float4 under [[color(0)]],
                      device uint *out [[buffer(0)]]) {
    const uint at = uint(position.x) + 4 * uint(position.y);
    if ((at & 3) == 1) discard_fragment();
    out[at] = at + 1;
    return {under + 0.25f, float(at) / 16};
}

fragment float4 ho_white() {
    return 1;
}

struct Point {
    float4 position [[position]];
    int3 tag [[flat]];
};
struct Face {
    int which [[flat]];
    short2 pair [[flat]];
};
using Meshed = mesh<Point, Face, 3, 1, topology::triangle>;

[[mesh]] void ho_mesh(Meshed m, uint n [[thread_index_in_threadgroup]]) {
    m.set_primitive_count(1);
    m.set_vertex(n, {corner(n, 0), int3(-4, 70000, -9)});
    m.set_index(n, n);
    if (n == 0) m.set_primitive(0, {-5, short2(-7, 300)});
}

struct FromMesh {
    Point v;
    Face p;
};

fragment int4 ho_meshed(FromMesh in [[stage_in]]) {
    return int4(in.v.tag.xz, in.p.which, in.p.pair.x * in.p.pair.y);
}
