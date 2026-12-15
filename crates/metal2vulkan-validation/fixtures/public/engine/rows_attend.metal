// Owned fixture: a one-query attention over blocks of 8 rows, written to have the shape of the
// kernel behind the RTX 5080 hang (driver 615.71.09). Threadgroups of 64 threads, two SIMD groups
// of 32. SIMD group s takes the row blocks that start at 8 s and step by 8 step while below keys,
// so with keys = 128 and step = 1 SIMD group 0 runs 16 blocks and SIMD group 1 runs 15, and with
// step = 2 each runs 8. In each block, every lane loops over the vector by 32, holds 8 rows' values
// of k in a private array, and adds simd_sum of each one times q to that row's score in a loop of 8
// (simd_max, and a running maximum, in rows_attend_max). An online softmax over the 8 scores, with
// a bias per row, weights 8 rows of v into the SIMD group's output in threadgroup memory. After one
// threadgroup barrier SIMD group 0 joins the outputs of the SIMD groups there are into out.
//
// Four tensors (q, k, v and the bias) are picked from six buffers by indices in the shape, so
// every load reaches a pointer chosen at run time. The loops of 8 are not unrolled.
//
// fixed_loop_sum and lone_sum hold the same simd_sum of k times q in one loop of 8 and outside
// every loop, each before one threadgroup barrier.
#include <metal_stdlib>
using namespace metal;

struct Shape {
    uint d;      // the vector length, at most 64
    uint keys;   // the rows of k and v
    uint stride; // the row stride of k and v, in elements
    uint step;   // the row loop's step, in blocks of 8 rows
    uint q;      // which of the six buffers each tensor is
    uint k;
    uint v;
    uint bias;
    float scale;
};

static const device half *pick(uint which, const device half *t0, const device half *t1,
                                 const device half *t2, const device half *t3,
                                 const device half *t4, const device half *t5) {
    switch (min(which, 5u)) {
    case 0:
        return t0;
    case 1:
        return t1;
    case 2:
        return t2;
    case 3:
        return t3;
    case 4:
        return t4;
    default:
        return t5;
    }
}

template <bool MAX>
kernel void rows_attend(const device half *t0 [[buffer(0)]], const device half *t1 [[buffer(1)]],
                        const device half *t2 [[buffer(2)]], const device half *t3 [[buffer(3)]],
                        const device half *t4 [[buffer(4)]], const device half *t5 [[buffer(5)]],
                        device float *out [[buffer(6)]], constant Shape &s [[buffer(7)]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint sgs [[simdgroups_per_threadgroup]],
                        uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float o[128];
    threadgroup float m_of[2];
    threadgroup float l_of[2];
    const uint g = group.x + 128u * group.z;
    const device half *q = pick(s.q, t0, t1, t2, t3, t4, t5) + g * s.d;
    const device half *k = pick(s.k, t0, t1, t2, t3, t4, t5);
    const device half *v = pick(s.v, t0, t1, t2, t3, t4, t5);
    const device half *bias = pick(s.bias, t0, t1, t2, t3, t4, t5);
    for (uint j = lane; j < s.d; j += 32u) {
        o[64u * sg + j] = 0.0f;
    }
    float m = -FLT_MAX;
    float l = 0.0f;
    for (uint row = 8u * sg; row < s.keys; row += 8u * s.step) {
        float score[8];
        float b[8];
#pragma clang loop unroll(disable)
        for (uint i = 0u; i < 8u; ++i) {
            score[i] = MAX ? -FLT_MAX : 0.0f;
        }
#pragma clang loop unroll(disable)
        for (uint i = 0u; i < 8u; ++i) {
            b[i] = float(bias[row + i]);
        }
        for (uint j0 = 0u; j0 < s.d; j0 += 32u) {
            const uint j = j0 + lane;
            const float qj = j < s.d ? s.scale * float(q[j]) : 0.0f;
            float kj[8];
#pragma clang loop unroll(disable)
            for (uint i = 0u; i < 8u; ++i) {
                kj[i] = j < s.d ? float(k[(row + i) * s.stride + j]) : 0.0f;
            }
#pragma clang loop unroll(disable)
            for (uint i = 0u; i < 8u; ++i) {
                if (MAX) {
                    score[i] = max(score[i], simd_max(kj[i] * qj));
                } else {
                    score[i] += simd_sum(kj[i] * qj);
                }
            }
        }
        float mx = m;
#pragma clang loop unroll(disable)
        for (uint i = 0u; i < 8u; ++i) {
            score[i] += b[i];
            mx = max(mx, score[i]);
        }
        float sum = 0.0f;
#pragma clang loop unroll(disable)
        for (uint i = 0u; i < 8u; ++i) {
            score[i] = exp(score[i] - mx);
            sum += score[i];
        }
        const float carried = exp(m - mx) * l;
        const float total = carried + sum;
        for (uint j0 = 0u; j0 < s.d; j0 += 32u) {
            const uint j = j0 + lane;
            float vj[8];
#pragma clang loop unroll(disable)
            for (uint i = 0u; i < 8u; ++i) {
                vj[i] = j < s.d ? float(v[(row + i) * s.stride + j]) : 0.0f;
            }
            float acc = 0.0f;
#pragma clang loop unroll(disable)
            for (uint i = 0u; i < 8u; ++i) {
                acc += score[i] * vj[i];
            }
            if (j < s.d) {
                o[64u * sg + j] = total == 0.0f ? 0.0f : (carried * o[64u * sg + j] + acc) / total;
            }
        }
        m = mx;
        l = total;
    }
    m_of[sg] = m;
    l_of[sg] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float mx = sgs > 1u ? max(m_of[0], m_of[1]) : m_of[0];
        const float w0 = exp(m_of[0] - mx) * l_of[0];
        const float w1 = sgs > 1u ? exp(m_of[1] - mx) * l_of[1] : 0.0f;
        for (uint j = lane; j < s.d; j += 32u) {
            out[g * s.d + j] = (w0 * o[j] + w1 * o[64u + j]) / (w0 + w1);
        }
    }
}

template [[host_name("rows_attend")]] kernel void
rows_attend<false>(const device half *, const device half *, const device half *,
                   const device half *, const device half *, const device half *, device float *,
                   constant Shape &, uint, uint, uint, uint3);
template [[host_name("rows_attend_max")]] kernel void
rows_attend<true>(const device half *, const device half *, const device half *,
                  const device half *, const device half *, const device half *, device float *,
                  constant Shape &, uint, uint, uint, uint3);

kernel void fixed_loop_sum(const device half *k [[buffer(1)]], const device half *qv [[buffer(2)]],
                           device float *out [[buffer(6)]], constant Shape &s [[buffer(7)]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float part[2];
    const uint g = group.x + 128u * group.z;
    const float qj = lane < s.d ? s.scale * float(qv[g * s.d + lane]) : 0.0f;
    float kj[8];
#pragma clang loop unroll(disable)
    for (uint i = 0u; i < 8u; ++i) {
        kj[i] = lane < s.d ? float(k[(8u * sg + i) * s.stride + lane]) : 0.0f;
    }
    float score = 0.0f;
#pragma clang loop unroll(disable)
    for (uint i = 0u; i < 8u; ++i) {
        score += simd_sum(kj[i] * qj);
    }
    part[sg] = score;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        out[g] = part[0] + part[1];
    }
}

kernel void lone_sum(const device half *k [[buffer(1)]], const device half *qv [[buffer(2)]],
                     device float *out [[buffer(6)]], constant Shape &s [[buffer(7)]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float part[2];
    const uint g = group.x + 128u * group.z;
    const float qj = lane < s.d ? s.scale * float(qv[g * s.d + lane]) : 0.0f;
    const float kj = lane < s.d ? float(k[8u * sg * s.stride + lane]) : 0.0f;
    part[sg] = simd_sum(kj * qj);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        out[g] = part[0] + part[1];
    }
}
