// Owned fixture: two visible functions that call each other, one that keeps an array of 64 words
// across its call and one that keeps a word. A Metal kernel may recurse; the kernel calls the first
// with a depth the source states, three calls deep, and hands each thread's word down. Written for
// this repository; no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

[[visible]] uint uf_wide(uint left, uint word);

[[visible]] uint uf_narrow(uint left, uint word) {
  if (left == 0u) { return word; }
  return word * 3u + uf_wide(left - 1u, word + 1u);
}

[[visible]] uint uf_wide(uint left, uint word) {
  uint kept[64];
  for (uint i = 0u; i < 64u; i++) { kept[i] = word * 64u + i; }
  uint sum = left == 0u ? word : uf_narrow(left - 1u, word + 5u);
  for (uint i = 0u; i < 64u; i++) { sum += kept[(i * 7u + word) & 63u] * (i + 1u); }
  return sum;
}

kernel void uf_three_deep(device uint *out [[buffer(0)]], device const uint *words [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
  out[i] = uf_narrow(3u, words[i]);
}
