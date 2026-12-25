// Owned OpenCL C: reads and writes of a line, an array of lines, an array of layers and a volume
// (read alone), over a grid of 4 by 2 by 2. The conformance suite's `opencl-images` runs it. OpenCL
// binds a line as a 2D texture of height 1, and an array of lines as an array of those.
__kernel void ocl_layers(__read_only image1d_t line, __read_only image1d_array_t lines,
                         __read_only image2d_array_t layers, __read_only image3d_t volume,
                         __write_only image1d_t line_out, __write_only image1d_array_t lines_out,
                         __write_only image2d_array_t layers_out, __global uint4 *read) {
    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
    int i = 4 * (2 * z + y) + x;
    uint4 a = read_imageui(line, x);
    uint4 b = read_imageui(lines, (int2)(x, y));
    uint4 c = read_imageui(layers, (int4)(x, y, z, 0));
    read[4 * i] = a;
    read[4 * i + 1] = b;
    read[4 * i + 2] = c;
    read[4 * i + 3] = read_imageui(volume, (int4)(x, y, z, 0));
    if (y == 0 && z == 0)
        write_imageui(line_out, x, a + 1u);
    if (z == 0)
        write_imageui(lines_out, (int2)(x, y), b + 2u);
    write_imageui(layers_out, (int4)(x, y, z, 0), c + 3u);
}
