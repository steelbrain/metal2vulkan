// metal-std: macos-metal2.0
// metal-macos-min: 10.13
// Owned fixture: `get_num_samples()` in a fragment function as Metal 1.1 to 2.0 compile it, a call
// without the operand later versions pass (`spc_num_samples`). Written for this repository; no
// third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

fragment uint sample_count_metal20() {
    return get_num_samples();
}
