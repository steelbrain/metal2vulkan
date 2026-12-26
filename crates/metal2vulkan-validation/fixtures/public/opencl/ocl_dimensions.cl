// Owned OpenCL C: the work-item functions of a dimension only the run knows, one of them past the
// third. The conformance suite's `opencl-groups` runs it.
__kernel void ocl_dimensions(__global const uint *dimensions, __global uint *out) {
    size_t x = get_global_id(0) - get_global_offset(0);
    size_t y = get_global_id(1) - get_global_offset(1);
    size_t i = y * get_global_size(0) + x;
    uint d = dimensions[i];
    out += 7 * i;
    out[0] = (uint)get_global_id(d);
    out[1] = (uint)get_local_id(d);
    out[2] = (uint)get_group_id(d);
    out[3] = (uint)get_global_size(d);
    out[4] = (uint)get_local_size(d);
    out[5] = (uint)get_num_groups(d);
    out[6] = (uint)get_global_offset(d);
}
