// Owned OpenCL C: conversions with a rounding or a saturation that the conversion states, of
// integers to float, floats to integers and integers to narrower ones, one of each work-item's
// words at a time. The conformance suite's `opencl-conversions` runs it.
__kernel void ocl_conversions(__global uint *out, __global const int *words,
                              __global const float *floats) {
    size_t i = get_global_id(0);
    int x = words[i];
    uint u = as_uint(x);
    float f = floats[i];
    __global uint *own = out + 24 * i;
    own[0] = as_uint(convert_float_rte(x));
    own[1] = as_uint(convert_float_rtz(x));
    own[2] = as_uint(convert_float_rtp(x));
    own[3] = as_uint(convert_float_rtn(x));
    own[4] = as_uint(convert_float_rte(u));
    own[5] = as_uint(convert_float_rtz(u));
    own[6] = as_uint(convert_float_rtp(u));
    own[7] = as_uint(convert_float_rtn(u));
    own[8] = convert_int_rte(f);
    own[9] = convert_int_rtp(f);
    own[10] = convert_int_rtn(f);
    own[11] = convert_int_sat(f * 1.0e9f);
    own[12] = convert_uint_sat_rte(f);
    own[13] = convert_uchar_sat(f);
    own[14] = (uint)(int)convert_char_sat(x);
    own[15] = convert_uchar_sat(x);
    own[16] = (uint)(int)convert_short_sat(x);
    own[17] = convert_ushort_sat(u);
    own[18] = (uint)convert_int_sat(u);
    own[19] = convert_uint_sat(x);
    vstore4(convert_uint4_sat((int4)(x, -x, f, i)), 0, own + 20);
}
