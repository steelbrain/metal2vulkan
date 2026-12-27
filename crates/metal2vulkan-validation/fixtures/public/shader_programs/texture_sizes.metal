// Owned fixture: every size of every type of texture a kernel may write, asked of an argument
// buffer's member and of a copy of it in thread memory, of write access and of read and write.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <access A> struct Shapes {
    texture1d<uint, A> row;
    texture1d_array<uint, A> rows;
    texture2d<uint, A> flat;
    texture2d_array<uint, A> sheets;
    texture3d<uint, A> deep;
    texturecube<uint, A> box;
    texturecube_array<uint, A> boxes;
    texture_buffer<uint, A> texels;
};

template <access A> struct Sets {
    Shapes<A> of[2];
};

// `S` is a reference: the sizes are asked where the structure is.
template <typename S> void sizes(S s, device uint *out) {
    out[0] = s.row.get_width();
    out[1] = s.rows.get_width();
    out[2] = s.rows.get_array_size();
    out[3] = s.flat.get_width();
    out[4] = s.flat.get_height();
    out[5] = s.flat.get_width(1);
    out[6] = s.flat.get_height(1);
    out[7] = s.sheets.get_width();
    out[8] = s.sheets.get_height();
    out[9] = s.sheets.get_array_size();
    out[10] = s.sheets.get_width(1);
    out[11] = s.sheets.get_height(1);
    out[12] = s.deep.get_width();
    out[13] = s.deep.get_height();
    out[14] = s.deep.get_depth();
    out[15] = s.deep.get_width(1);
    out[16] = s.deep.get_height(1);
    out[17] = s.deep.get_depth(1);
    out[18] = s.box.get_width();
    out[19] = s.box.get_height();
    out[20] = s.box.get_width(1);
    out[21] = s.box.get_height(1);
    out[22] = s.boxes.get_width();
    out[23] = s.boxes.get_height();
    out[24] = s.boxes.get_array_size();
    out[25] = s.boxes.get_width(1);
    out[26] = s.boxes.get_height(1);
    out[27] = s.texels.get_width();
}

template <typename S> void levels(S s, device uint *out) {
    out[28] = s.flat.get_num_mip_levels();
    out[29] = s.sheets.get_num_mip_levels();
    out[30] = s.deep.get_num_mip_levels();
    out[31] = s.box.get_num_mip_levels();
    out[32] = s.boxes.get_num_mip_levels();
}

// Two copies of each set, one of them picked at a place the run decides.
template <access A> Shapes<A> a_copy(constant Sets<A> &all, uint i) {
    Shapes<A> held[2];
    for (uint k = 0; k < 2; k++) held[(i + k) & 1] = Shapes<A>(all.of[k]);
    return held[i >> 1 & 1];
}

#define SETS(A) constant Sets<access::A> &all [[buffer(1)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

kernel void sizes_of_members_written(SETS(write)) {
    sizes<constant Shapes<access::write> &>(all.of[i & 1], out + 33 * i);
}

kernel void levels_of_members_written(SETS(write)) {
    levels<constant Shapes<access::write> &>(all.of[i & 1], out + 33 * i);
}

kernel void sizes_of_members_updated(SETS(read_write)) {
    sizes<constant Shapes<access::read_write> &>(all.of[i & 1], out + 33 * i);
    levels<constant Shapes<access::read_write> &>(all.of[i & 1], out + 33 * i);
}

kernel void sizes_of_copies_written(SETS(write)) {
    Shapes<access::write> held = a_copy(all, i);
    sizes<thread Shapes<access::write> &>(held, out + 33 * i);
}

kernel void sizes_of_copies_updated(SETS(read_write)) {
    Shapes<access::read_write> held = a_copy(all, i);
    sizes<thread Shapes<access::read_write> &>(held, out + 33 * i);
    levels<thread Shapes<access::read_write> &>(held, out + 33 * i);
}

kernel void levels_of_copies_written(SETS(write)) {
    Shapes<access::write> held = a_copy(all, i);
    levels<thread Shapes<access::write> &>(held, out + 33 * i);
}
