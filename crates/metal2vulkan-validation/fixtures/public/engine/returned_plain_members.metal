// Owned fixture: a struct holding a texture and a plain struct, which a helper the compiler keeps
// out of line returns with the plain struct's fields set one by one, and a kernel that reads the
// plain struct through the returned struct. Metal's compiler builds the returned struct with one
// insertion per field, and the caller extracts the plain member whole, then its fields.
// Loop-free.
// - rpm_pair: the plain struct is a pair of floats set from the helper's arguments; the kernel
//   hands it whole to a second out-of-line helper: out[t] = texel (0, 0).x + t + 2 * 3;
// - rpm_weights: the plain struct is an array of two floats the helper loads from `all[t & 1]`;
//   the kernel reads its second float: out[t] = texel (0, 0).x * all[t & 1].w[1].
#include <metal_stdlib>
using namespace metal;

struct Pair {
    float a;
    float b;
};

struct Paired {
    texture2d<float> image;
    Pair pair;
};

struct Weights {
    float w[2];
};

struct Weighted {
    texture2d<float> image;
    Weights weights;
};

__attribute__((noinline)) Paired rpm_paired(texture2d<float> image, float a, float b) {
    Paired r;
    r.image = image;
    r.pair.a = a;
    r.pair.b = b;
    return r;
}

__attribute__((noinline)) float rpm_pair_sum(Pair p) {
    return p.a + 2.0f * p.b;
}

__attribute__((noinline)) Weighted rpm_weighted(texture2d<float> image, constant Weights *all, uint i) {
    Weighted r;
    r.image = image;
    r.weights = all[i];
    return r;
}

kernel void rpm_pair(texture2d<float> image [[texture(0)]],
                     device float *out [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    Paired r = rpm_paired(image, float(t), 3.0f);
    out[t] = r.image.read(uint2(0, 0)).x + rpm_pair_sum(r.pair);
}

kernel void rpm_weights(texture2d<float> image [[texture(0)]],
                        constant Weights *all [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    Weighted r = rpm_weighted(image, all, t & 1u);
    out[t] = r.image.read(uint2(0, 0)).x * r.weights.w[1];
}
