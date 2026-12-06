// Owned fixture: reads each texel of an int texture buffer whole, its four channels, inside it and
// past its width (MSL 4.1: a read out of bounds returns zero, alpha one where the format has
// none), as a texture buffer, its views and texture buffers made with a swizzle are compared.
// Thread t reads texel t of src into out[t]. Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void tbv_read_int(texture_buffer<int, access::read> src [[texture(0)]],
                         device int4 *out [[buffer(0)]],
                         uint t [[thread_position_in_grid]]) {
    out[t] = src.read(t);
}
