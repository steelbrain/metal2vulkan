// Owned fixture: a visible function that calls itself with an array of 64 words kept across the call,
// and two that call each other, one with that array and one with a word. Every depth is the source's:
// the kernels go 64 activations deep, which takes more thread memory than 16 KiB, the vertex function
// and the first fragment function 4, and the second fragment function 800. Written for this repository;
// no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

[[visible]] uint df_down(uint left, uint word) {
  uint kept[64];
  for (uint i = 0u; i < 64u; i++) { kept[i] = word * 64u + i; }
  uint sum = left == 0u ? word : df_down(left - 1u, word * 3u + 1u);
  for (uint i = 0u; i < 64u; i++) { sum += kept[(i * 7u + word) & 63u] * (i + 1u); }
  return sum;
}

[[visible]] uint df_wide(uint left, uint word);

[[visible]] uint df_narrow(uint left, uint word) {
  if (left == 0u) { return word; }
  return word * 3u + df_wide(left - 1u, word + 1u);
}

[[visible]] uint df_wide(uint left, uint word) {
  uint kept[64];
  for (uint i = 0u; i < 64u; i++) { kept[i] = word * 64u + i; }
  uint sum = left == 0u ? word : df_narrow(left - 1u, word + 5u);
  for (uint i = 0u; i < 64u; i++) { sum += kept[(i * 7u + word) & 63u] * (i + 1u); }
  return sum;
}

kernel void df_alone(device uint *out [[buffer(0)]], device const uint *words [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  out[i] = df_down(63u, words[i]);
}

kernel void df_by_turns(device uint *out [[buffer(0)]], device const uint *words [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = df_narrow(127u, words[i]);
}

struct DfPixel {
  float4 at [[position]];
  uint word [[flat]];
};

vertex DfPixel df_covers(uint id [[vertex_id]]) {
  DfPixel out;
  out.at = float4(id == 1u ? 3.0f : -1.0f, id == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
  out.word = df_down(3u, 5u) ^ df_narrow(7u, 9u);
  return out;
}

fragment uint4 df_pixel(DfPixel in [[stage_in]]) {
  uint word = uint(in.at.x) + 8u * uint(in.at.y);
  return uint4(in.word, df_down(3u, word), df_narrow(7u, word), word);
}

fragment uint4 df_pixel_800_deep(DfPixel in [[stage_in]]) {
  uint word = uint(in.at.x) + 8u * uint(in.at.y);
  return uint4(in.word, df_down(799u, word), word, 1u);
}
