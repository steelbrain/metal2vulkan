// Owned fixture: loops under a count of two words, and accesses a comparison with a length or a
// size guards.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A loop that leaves when a count of two words has come down to 0, the high word lent from when the
// low one is 0. Its step is taken at the top of every turn but the first. The loop has an end of its
// own after 16 turns, whatever the count does.
kernel void loops_under_a_count(device const uint2 *counts [[buffer(0)]], device const uint *ends [[buffer(1)]],
                                device uint4 *out [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint2 left = counts[t];
    uint turns = 0, step = 0, sum = 0;
    bool stepped = true;
    while (true) {
        if (all(left == uint2(0u))) { break; }
        left -= uint2(left.y == 0u, 1u);
        if (turns == 16u) { break; }
        turns += 1u;
        if (!stepped) { step += 1u; }
        stepped = false;
        if (step < ends[t]) {
        } else {
            break;
        }
        switch (step & 3u) {
        case 1: { continue; }
        case 2: { sum += 100u; break; }
        default: { sum += 1u; break; }
        }
        sum = sum * 3u + step;
    }
    out[t] = uint4(sum, step, left);
}

// One such loop in another, both counts begun at the largest numbers.
kernel void loops_in_a_loop(device const uint2 *ends [[buffer(0)]], device const uint *words [[buffer(1)]],
                            device uint4 *out [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint2 end = ends[t];
    uint row = 0, sum = 0, most = 0, rows = 0;
    uint2 rows_left = uint2(4294967295u);
    bool begun = false;
    while (true) {
        if (all(rows_left == uint2(0u))) { break; }
        rows_left -= uint2(rows_left.y == 0u, 1u);
        if (rows == 16u) { break; }
        rows += 1u;
        if (begun) { row += 1u; }
        begun = true;
        if (row < end.x) {
        } else {
            break;
        }
        uint column = 0, columns = 0;
        uint2 columns_left = uint2(4294967295u);
        bool entered = false;
        while (true) {
            if (all(columns_left == uint2(0u))) { break; }
            columns_left -= uint2(columns_left.y == 0u, 1u);
            if (columns == 16u) { break; }
            columns += 1u;
            if (entered) { column += 1u; }
            entered = true;
            if (column < end.y) {
            } else {
                break;
            }
            uint word = words[(row * 5u + column) & 15u];
            if (word == 0u) { break; }
            most = max(most, word);
            sum = sum * 7u + word;
        }
        sum += columns_left.y;
    }
    out[t] = uint4(sum, most, row, rows_left.y);
}

// Numbers behind the end of a structure whose array says one element, as many as a length given
// apart from the buffer says. A thread whose place lies past the length does nothing.
struct Kept {
    uint head;
    uint pair[2];
    atomic_uint cells[1];
};
struct Plain {
    float2 head;
    int numbers[1];
};
struct Lengths {
    uint kept;
    uint plain;
};
kernel void atomics_behind_a_length(device Kept &kept [[buffer(0)]], device Plain &plain [[buffer(1)]],
                                    constant uint *places [[buffer(2)]], constant Lengths &lengths [[buffer(3)]],
                                    device uint4 *out [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    uint at = places[t];
    uint added = uint(at) < 1 + (lengths.kept - 12 - 4) / 4
                     ? atomic_fetch_add_explicit(&kept.cells[at], 5u + t, memory_order_relaxed)
                     : 0u;
    uint swapped = uint(at) < 1 + (lengths.kept - 12 - 4) / 4
                       ? atomic_exchange_explicit(&kept.cells[at], added * 2u + 1u, memory_order_relaxed)
                       : 0u;
    int number = uint(at) < 1 + (lengths.plain - 8 - 4) / 4 ? plain.numbers[at] : 0;
    if (uint(at) < 1 + (lengths.plain - 8 - 4) / 4) { plain.numbers[at] = number - int(t); }
    out[t] = uint4(added, swapped, uint(number), at);
}

// Reads that ask the texture whether it holds the place, and reads moved to the nearest one it does.
kernel void reads_inside_their_texture(texture2d<uint> plane [[texture(0)]], texture2d_array<uint> planes [[texture(1)]],
                                       texture3d<uint> block [[texture(2)]], constant uint4 *places [[buffer(0)]],
                                       device uint4 *out [[buffer(1)]], uint t [[thread_position_in_grid]]) {
    uint4 at = places[t];
    device uint4 *own = out + 6 * t;
    own[0] = at.w < plane.get_num_mip_levels() &&
                     all(at.xy < uint2(plane.get_width(at.w), plane.get_height(at.w)))
                 ? plane.read(at.xy, at.w)
                 : uint4(0u);
    uint level = min(at.w, plane.get_num_mip_levels() - 1);
    own[1] = plane.read(min(at.xy, uint2(plane.get_width(level), plane.get_height(level)) - 1), level);
    own[2] = at.w < planes.get_num_mip_levels() && at.z < planes.get_array_size() &&
                     all(at.xy < uint2(planes.get_width(at.w), planes.get_height(at.w)))
                 ? planes.read(at.xy, at.z, at.w)
                 : uint4(0u);
    level = min(at.w, planes.get_num_mip_levels() - 1);
    own[3] = planes.read(min(at.xy, uint2(planes.get_width(level), planes.get_height(level)) - 1),
                         min(at.z, planes.get_array_size() - 1), level);
    own[4] = at.w < block.get_num_mip_levels() &&
                     all(at.xyz < uint3(block.get_width(at.w), block.get_height(at.w), block.get_depth(at.w)))
                 ? block.read(at.xyz, at.w)
                 : uint4(0u);
    level = min(at.w, block.get_num_mip_levels() - 1);
    own[5] = block.read(min(at.xyz, uint3(block.get_width(level), block.get_height(level), block.get_depth(level)) - 1),
                        level);
}
