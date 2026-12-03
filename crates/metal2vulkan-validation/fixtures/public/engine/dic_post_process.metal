// Owned MSL: a full-screen pass's pair, in the shape of a render pipeline state a model viewer
// makes. `dic_full_screen` reads two `[[stage_in]]` attributes, a float4 position at attribute 0
// and a float2 coordinate at attribute 1 (the test's vertex descriptor fetches them from buffers 0
// and 5, at strides 16 and 8), and `dic_post_process` samples the scene at texture 0 through the
// sampler at sampler 0 and changes the colour under four bool function constants, 0, 1, 3 and 4,
// into one RGBA16Float colour. Loop-free.
#include <metal_stdlib>
using namespace metal;

constant bool dic_tone [[function_constant(0)]];
constant bool dic_gamma [[function_constant(1)]];
constant bool dic_invert [[function_constant(3)]];
constant bool dic_vignette [[function_constant(4)]];

struct DicAttributes {
    float4 position [[attribute(0)]];
    float2 uv [[attribute(1)]];
};

struct DicVaryings {
    float4 position [[position]];
    float2 uv;
};

vertex DicVaryings dic_full_screen(DicAttributes in [[stage_in]]) {
    DicVaryings out;
    out.position = in.position;
    out.uv = in.uv;
    return out;
}

fragment half4 dic_post_process(DicVaryings in [[stage_in]],
                                texture2d<half> scene [[texture(0)]],
                                sampler linear [[sampler(0)]]) {
    half4 color = scene.sample(linear, in.uv);
    if (dic_tone) {
        color.rgb = color.rgb / (color.rgb + 1.0h);
    }
    if (dic_gamma) {
        color.rgb = sqrt(color.rgb);
    }
    if (dic_invert) {
        color.rgb = 1.0h - color.rgb;
    }
    if (dic_vignette) {
        float2 d = in.uv - 0.5f;
        color.rgb *= half(1.0f - dot(d, d));
    }
    return color;
}
