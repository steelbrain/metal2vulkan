// Owned OpenCL C: what each image argument answers of its size, its channel order and its channel
// data type. The conformance suite's `opencl-images` runs it with one work-item. The orders and the
// data types are the words the dispatch binds at the pipeline's third hidden buffer.
__kernel void ocl_queries(__read_only image2d_t plane, __write_only image2d_t written,
                          __read_only image1d_t line, __read_only image1d_array_t lines,
                          __read_only image2d_array_t layers, __read_only image3d_t volume,
                          __global int *sizes, __global int *formats) {
    sizes[0] = get_image_width(plane);
    sizes[1] = get_image_height(plane);
    sizes[2] = get_image_width(written);
    sizes[3] = get_image_height(written);
    sizes[4] = get_image_width(line);
    sizes[5] = get_image_width(lines);
    sizes[6] = (int)get_image_array_size(lines);
    sizes[7] = get_image_width(layers);
    sizes[8] = get_image_height(layers);
    sizes[9] = (int)get_image_array_size(layers);
    sizes[10] = get_image_width(volume);
    sizes[11] = get_image_height(volume);
    sizes[12] = get_image_depth(volume);
    formats[0] = get_image_channel_order(plane);
    formats[1] = get_image_channel_data_type(plane);
    formats[2] = get_image_channel_order(written);
    formats[3] = get_image_channel_data_type(written);
    formats[4] = get_image_channel_order(line);
    formats[5] = get_image_channel_data_type(line);
    formats[6] = get_image_channel_order(volume);
    formats[7] = get_image_channel_data_type(volume);
}
