// Owned OpenCL C: a kernel whose declared work-group size is 8 by 2, which stores where each
// work-item lies in its work-group and the size of it. The conformance suite's `opencl-groups` runs
// it.
__kernel __attribute__((reqd_work_group_size(8, 2, 1))) void ocl_group(__global uint *out) {
    size_t i = get_global_id(1) * get_global_size(0) + get_global_id(0);
    out[i] = (uint)(get_local_id(0) | get_local_id(1) << 8 | get_local_size(0) << 16 | get_local_size(1) << 24);
}
