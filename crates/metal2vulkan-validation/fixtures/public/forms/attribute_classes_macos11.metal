// Owned fixture: one stage-input attribute of each class, read by a vertex function, by a kernel,
// at a patch's control point and as a patch's own, compiled for macOS 11.
//
// The conformance cases `vertex-attribute-classes-of-macos-11`,
// `stage-input-attribute-classes-of-macos-11` and `patch-attribute-classes-of-macos-11` make a
// state of each function for the formats and run none; `vertex-attribute-casts-of-macos-11` draws the
// vertex functions with the integer formats they cast.
// - `ac_vertex_*`: vertex v writes the attribute it fetched to out[v].
// - `ac_kernel_*`: thread t writes the attribute it fetched to out[t].
// - `ac_point_*`: a post-tessellation vertex function that writes control point 0's attribute.
// - `ac_patch_*`: a post-tessellation vertex function that writes its patch's attribute.
// Loop-free, no texture, no rasterization.
// metal-macos-min: 11.0
#include <metal_stdlib>
using namespace metal;

#define AC(TYPE)                                                                                   \
    struct Attribute_##TYPE {                                                                      \
        TYPE a [[attribute(0)]];                                                                   \
    };                                                                                             \
    struct Points_##TYPE {                                                                         \
        patch_control_point<Attribute_##TYPE> points;                                              \
    };                                                                                             \
    vertex void ac_vertex_##TYPE(Attribute_##TYPE in [[stage_in]], device TYPE *out [[buffer(0)]], \
                                 uint v [[vertex_id]]) {                                           \
        out[v] = in.a;                                                                             \
    }                                                                                              \
    kernel void ac_kernel_##TYPE(Attribute_##TYPE in [[stage_in]], device TYPE *out [[buffer(0)]], \
                                 uint t [[thread_position_in_grid]]) {                             \
        out[t] = in.a;                                                                             \
    }                                                                                              \
    [[patch(quad, 1)]] vertex void ac_point_##TYPE(Points_##TYPE in [[stage_in]],                  \
                                                   device TYPE *out [[buffer(0)]],                 \
                                                   uint patch [[patch_id]]) {                      \
        out[patch] = in.points[0].a;                                                               \
    }                                                                                              \
    [[patch(quad, 1)]] vertex void ac_patch_##TYPE(Attribute_##TYPE in [[stage_in]],               \
                                                   device TYPE *out [[buffer(0)]],                 \
                                                   uint patch [[patch_id]]) {                      \
        out[patch] = in.a;                                                                         \
    }

AC(float4)
AC(half4)
AC(int4)
AC(uint4)
AC(short4)
AC(ushort4)
AC(char4)
AC(uchar4)
