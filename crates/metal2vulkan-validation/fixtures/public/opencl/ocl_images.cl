// Owned OpenCL C: reads of two images, without a sampler, through two constant ones and through an
// argument's, and writes to two more, over a grid of the images' size. The conformance suite's
// `opencl-images` runs it. The arguments of each kind (images, a sampler, pointers) lie between
// those of the others, so that each kind's indices show.
__constant sampler_t edge = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
__constant sampler_t between = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR;

uint4 codes(float4 texel) { return convert_uint4(texel * 255.0f + 0.5f); }

__kernel void ocl_images(__read_only image2d_t colour, __write_only image2d_t copy, sampler_t given,
                         __global uint4 *read, __read_only image2d_t words, __global uint4 *fetched,
                         __write_only image2d_t marks) {
    int2 at = (int2)(get_global_id(0), get_global_id(1));
    float2 size = (float2)(get_global_size(0), get_global_size(1));
    size_t i = get_global_id(1) * get_global_size(0) + get_global_id(0);
    float2 centre = convert_float2(at) + 0.5f;
    float4 texel = read_imagef(colour, at);
    read[4 * i] = codes(texel);
    read[4 * i + 1] = codes(read_imagef(colour, edge, at + (int2)(-2, 1)));
    read[4 * i + 2] = codes(read_imagef(colour, between, (centre + (float2)(0.5f, 0.0f)) / size));
    read[4 * i + 3] = codes(read_imagef(colour, given, (centre + (float2)(3.0f, 1.0f)) / size));
    uint4 word = read_imageui(words, at);
    fetched[i] = word;
    write_imagef(copy, at, texel.wzyx);
    write_imageui(marks, at, word.yxwz + 1u);
}
