// Owned OpenCL C: every work-item function of a dispatch of three dimensions at an offset. Each
// work-item stores eight words. The conformance suite's `opencl-groups` runs it.
__kernel void ocl_items(__global uint *out, __global uint *whole) {
    size_t x = get_global_id(0) - get_global_offset(0);
    size_t y = get_global_id(1) - get_global_offset(1);
    size_t z = get_global_id(2) - get_global_offset(2);
    size_t i = 8 * ((z * get_global_size(1) + y) * get_global_size(0) + x);
    out[i] = (uint)get_global_id(0);
    out[i + 1] = (uint)get_global_id(1);
    out[i + 2] = (uint)get_global_id(2);
    out[i + 3] = (uint)(get_local_id(0) | get_local_id(1) << 8 | get_local_id(2) << 16);
    out[i + 4] = (uint)(get_group_id(0) | get_group_id(1) << 8 | get_group_id(2) << 16);
    out[i + 5] = (uint)(get_local_size(0) | get_local_size(1) << 8 | get_local_size(2) << 16);
    out[i + 6] = (uint)(get_num_groups(0) | get_num_groups(1) << 8 | get_num_groups(2) << 16);
    out[i + 7] = get_work_dim();
    if (i == 0) {
        whole[0] = (uint)get_global_size(0);
        whole[1] = (uint)get_global_size(1);
        whole[2] = (uint)get_global_size(2);
        whole[3] = (uint)get_global_offset(0);
        whole[4] = (uint)get_global_offset(1);
        whole[5] = (uint)get_global_offset(2);
    }
}
