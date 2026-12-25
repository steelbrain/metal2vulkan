// Owned OpenCL C: two `__local` arguments between `__global` ones. Each work-group of 8 reverses its
// words through one, on either side of a barrier, and counts its work-items' values in the other
// with an atomic addition. The conformance suite's `opencl-groups` runs it.
__kernel void ocl_local(__global const uint *in, __local uint *tile, __global uint *out,
                        __local volatile int *sum, __global int *sums) {
    size_t i = get_local_id(0), n = get_local_size(0), g = get_global_id(0);
    tile[i] = in[g];
    if (i == 0)
        *sum = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    atomic_add(sum, (int)in[g]);
    barrier(CLK_LOCAL_MEM_FENCE);
    out[g] = tile[n - 1 - i];
    if (i == 0)
        sums[get_group_id(0)] = *sum;
}
