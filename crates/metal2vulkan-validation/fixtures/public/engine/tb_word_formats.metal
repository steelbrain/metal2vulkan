// Owned fixture: texture buffers of the formats the runtime holds as words (A8Unorm, the 8-bit
// sRGB formats, RGB9E5Float, the packed 16-bit formats, BGR10A2Unorm and the extended-range
// formats), read and written through each access. Thread t reads texel t of src into reads[t],
// writes values[t] to texel t of dst, and reads texel t of rw into rw_reads[t] before writing
// values[t] there; thread 0 writes the three widths. A thread past the width reads Metal's
// out-of-bounds texel and writes nothing. Neighbouring threads write neighbouring texels, which
// share a word where a texel is smaller than one. tb_word_formats_args reads src and writes dst
// through an argument buffer's handles instead of slots. tb_word_fragment colours the pixel at x
// with texel x % 5 of its texture buffer. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct TbArgs {
    texture_buffer<float, access::read> src;
    texture_buffer<float, access::write> dst;
};

kernel void tb_word_formats(device const float4 *values [[buffer(0)]],
                            texture_buffer<float, access::read> src [[texture(0)]],
                            texture_buffer<float, access::write> dst [[texture(1)]],
                            texture_buffer<float, access::read_write> rw [[texture(2)]],
                            device float4 *reads [[buffer(1)]],
                            device float4 *rw_reads [[buffer(2)]],
                            device uint *widths [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
    reads[t] = src.read(t);
    dst.write(values[t], t);
    rw_reads[t] = rw.read(t);
    rw.write(values[t], t);
    if (t == 0) {
        widths[0] = src.get_width();
        widths[1] = dst.get_width();
        widths[2] = rw.get_width();
    }
}

kernel void tb_word_formats_args(device const float4 *values [[buffer(0)]],
                                 device float4 *reads [[buffer(1)]],
                                 device uint *widths [[buffer(3)]],
                                 constant TbArgs &args [[buffer(4)]],
                                 uint t [[thread_position_in_grid]]) {
    reads[t] = args.src.read(t);
    args.dst.write(values[t], t);
    if (t == 0) {
        widths[0] = args.src.get_width();
        widths[1] = args.dst.get_width();
    }
}

fragment float4 tb_word_fragment(float4 pos [[position]],
                                 texture_buffer<float, access::read> t [[texture(0)]]) {
    return t.read(uint(pos.x) % 5u);
}
