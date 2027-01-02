# Known gaps of pipeline states

- While a program dispatches kernels that bind their buffers, the device may keep more memory for
  their descriptor sets than one that kept 16 free pools for every size of kernel would: up to 64
  free pools for a second after their last use ([Bound kernel buffers](FLOOR.md#bound-kernel-buffers)).
  Computed from a pool's measured weight in the driver's host memory, 0.257 MiB for 256 sets of 4
  slots of each type and 0.475 MiB for 256 of 31 on an RTX 2080 (NVIDIA), 68 pools hold up to 17.5
  MiB there, 9.4 MiB more than 17 pools of 256 sets of 31 slots do; on an RX 7900 XTX (RADV), where
  either weighs about 0.03 MiB, up to 1.6 MiB more; on an Iris Xe (ANV) less. A quiet device holds
  less on each, host and device memory together. On the RTX 2080 the memory of destroyed pools went
  back to the process's allocator, for its next allocations, and not to the system. Metal keeps no
  such sets.
- The runtime makes a state of a kernel whose text asks for more than 1,024 threads
  (`[[max_total_threads_per_threadgroup(2048)]]`), whose `maxTotalThreadsPerThreadgroup` is then
  1,024; Metal answers nil (`compute-pipelines-made-or-not`).
- It makes one of a kernel whose own threadgroup memory is past Metal's 32,768 bytes and within the
  device's `maxComputeSharedMemorySize` (65,536 bytes on the AMD GPUs measured, 49,152 on NVIDIA's
  and on the Iris Xe), and its dispatches run. `Device::max_threadgroup_memory_length` tells a
  program 32,768 at most, and Metal answers nil for such a state (the same case).
- Before the process's first pipeline that takes a shader, the runtime makes and destroys a small
  kernel of its own, alone ([The cache directory](COMPUTE-PIPELINES.md#the-cache-directory)). Metal makes none. It costs one small
  creation's time, once for a process, and pipelines begun meanwhile on other threads wait for it.
  Where the driver keeps a disk cache of its own, each process leaves that kernel's entry in it.
- On an AMD Radeon RX 7900 XTX (RADV, Mesa 26.2.6, Linux 7.3.3), one guest compute kernel whose two
  small constant-space arguments are read through uniform buffers ([Constant views](FLOOR.md#constant-views)) runs 4.0% slower
  in GPU time than through storage buffers (7.400 against 7.118 µs a dispatch); its compiled code is
  the same in both forms but for four scalar instructions fewer in the uniform form, so the cause is
  outside the kernel's code and not identified. The variant a dispatch lowers where no uniform range
  holds a binding ([Constant views](FLOOR.md#constant-views)) is a compile at that dispatch.
- Mesa's Intel driver (ANV) can lose a value a kernel computed just before it left a loop, where
  the driver's compiler keeps that value in scratch memory, as it does in a kernel whose values
  fill the registers. The thread then goes on with the word the scratch memory held before. On an
  Iris Xe of RPL-P (Mesa 26.1.8, 26.2.1, 26.2.6 and 26.3.2, Linux 7.3.1) two kernels written to
  keep many values through a loop with five ways out gave wrong words in 1 to 7 of 262,144 threads
  in most of their runs. The runtime makes such a kernel and runs it: the driver chooses what it
  keeps in scratch memory and where it writes it, and no Vulkan query tells of the loss. In a build
  of the driver from its source, one more wait for the registers the write reads, before the loop's
  way out or behind the loop, gave the right words in each of 28 runs, and plain `nop`s in either
  place did not. The waits the compiler puts in by itself are complete in such a kernel's machine
  code, so whether the driver or the hardware is at fault is open.
- Mesa's Intel driver (ANV) answers a bit field of a small literal wrongly on an Iris Xe of RPL-P
  (Mesa 26.2.6): `extract_bits(1u, 15u, 5u)` with the last two from a buffer is 2, not 0. The
  translator writes a field of a literal, and a literal shifted down, in forms the driver does not
  misread; a number that becomes a literal of 16 bits only inside the driver, as a loop's
  index does where the driver unrolls the loop, still meets the fault.
- On NVIDIA's driver a loop that only adds up 64-bit numbers which count up themselves takes one
  32-bit addition more each turn (the driver-bug row `floor::DriverBug::CounterSums`), on cards that
  would make the pipeline with the plain loop too. The row holds every version and every card: the
  process ended on an RTX 5080 Laptop GPU at 615.71.09 and did not on an RTX 2080 at 620.85.02, and
  whether the version or the card decides is not known. A loop of that shape alone pays. On that RTX
  2080, in GPU time over 65,536 threads of 4,000 turns, one that does nothing else took 20% longer
  (0.221 against 0.184 ms), and one with three shifts and three exclusive ors beside the sum 6%
  longer (0.480 against 0.452 ms). A loop that adds up numbers read from memory, and one whose
  sum has 32 bits, are as they were.
- On Mesa's Intel (ANV) and Radeon (RADV) drivers from Mesa 26.2.0 to 26.2.6 and at 26.3.0, a
  product by a constant of 2^16 or more (a hash's), or by a number that may become one when a loop
  is unrolled, takes two or three instructions more where the compiler would drop a mask, a
  comparison, a minimum or a maximum wrongly, or take a place in an array or a factor for a smaller
  one (the driver-bug row `floor::DriverBug::IntegerBounds`, `src/driver_bugs.rs`). Those releases
  take the largest number such a product can be too low, so a hash's place in a table could lie past
  the table's end (measured on an Iris Xe of RPL-P at 26.2.6; RADV's part read in the code it makes
  at 26.2.6). A product by a smaller constant is as it was, and could be taken wrong there only
  where it wrapped to one of the last 2^16 numbers below 2^32. Mesa 26.2.7, 26.3.1 and later
  releases are without the row.
- The same two drivers, from Mesa 26.2.0 to 26.2.8 and from 26.3.0 to 26.3.2, may drop a comparison or
  a mask of a negative number shifted right with its sign, by their source: the compiler takes the
  number's own upper bound for that of the result, though `0xfffffffe >> 1` is `0xffffffff`. It takes
  an `int` whose low bits a mask has cleared, shifted right, read as a `uint` and compared with a
  number at least as large as that mask. Mesa 26.3.3 mends it. No fixture of this repository is met by
  it: of each it could touch, 26.3.2 and 26.3.3 make the same code for a Radeon.
- The same two drivers, from Mesa 26.2.0 to 26.2.2, may answer `x` for `max(x, c)` where the compiler
  has found that `x` never passes the constant `c`, by their source: the answer is always `c`. Mesa
  26.2.3 mends it. No fixture of this repository is met by it: of each it could touch, 26.2.2 and
  26.2.3 make the same code for a Radeon.
- On Mesa's Radeon (RADV) and Intel (ANV) drivers a function that writes no buffer and looks more than
  once with atomic loads at a word that another dispatch or draw writes meanwhile may get one answer
  for all its looks. By their source, from 19.3.0 on and still in 26.3.3, their compiler takes every
  buffer of such a shader for one nobody writes, whatever its decorations say. Metal shows the later
  word. A function that writes any buffer is not met by it, nor are `coherent(device)` loads.
- Mesa's Intel driver (ANV), from Mesa 19.1 on, reads a `bool` that a loop carries wrong in some
  shaders (an Iris Xe of RPL-P, Mesa 26.2.6; the range by reading the driver's source). It takes the
  old value of a flag that is a condition, is worked out anew and is a condition again with no other
  comparison between (from 24.2), and the new value of `b` where `c = !a && b; b = a && b; a = !c`
  means the old. Such an answer is wrong on every run. The driver-bug row `floor::DriverBug::LoopBools`
  (`src/driver_bugs.rs`) keeps every `bool` that a loop carries, the shader's own and the flags the
  translator adds, as a 32-bit number there, which meets neither. What stays: from 24.2 a number of the
  shader's own that a loop carries, compared, changed and compared again with the same number, fares as
  the first flag does. Whether a shader meets it shows in the driver's machine code alone.
- A state of a kernel whose function was specialized with a required function constant left
  without a value is refused (`Error::Translation`) where the translator's reading of that
  constant leaves a structure it cannot lower, and Metal makes and runs the state: a kernel whose
  explicit imageblock argument that constant gates, and whose body still reaches the imageblock,
  carries the translator's `Unsupported{Imageblocks}` with `ImageblockCause::Missing`. What Metal
  computes from such a constant is undefined ([Accepted differences](../ACCEPTED-DIFFERENCES.md), "Function constants").
- A function that chooses at run time between a sampler its argument buffer holds and a constexpr
  sampler of its own is refused (`Error::Translation`, its cause
  `ArgumentBufferCause::StaticAndHeap`) where the constexpr sampler has a level bias or Metal's
  bicubic filter: the word that states a sampler beside its resource ID holds neither. The
  conformance case `fixture-argument-buffer-or-bound` holds Metal's answers.
- A function that stores a bound or constexpr sampler into device memory (`scene.by = mine;`,
  `scene` an argument buffer it writes) is refused (`Error::Translation`, `AccessCause::HandleUse`),
  and with it the whole pipeline. The Metal Shading Language forbids the store (2.13.1: a sampler goes
  into an argument buffer straight from another argument buffer alone); Metal's compiler takes it, and
  Metal runs the rest of the function. A texture, bound or an argument buffer's, may be stored.
- A simdgroup sum, product, prefix sum or prefix product is a tree of shuffles with ordinary
  arithmetic on every device, never the device's subgroup arithmetic. That is slower than the tree
  on every NVIDIA card measured (an RTX 3090, an RTX 2080 and an RTX 5080 Laptop GPU), faster on an
  Iris Xe, and on AMD's cards faster or slower by the kernel; no Vulkan query tells them apart, and
  no form is taken at a loss on one card for a gain on another. In each of five
  rounds a lane reads the partial of the other block of its aligned lanes and combines it with its
  own, each `float` round an operation of its own. Where every lane of the SIMD group takes part it
  reads the lane across the block: in rounds one and two by a quad swap where the stage takes quad
  instructions (a shuffle-xor elsewhere), in the others by a shuffle-xor. Where part of the SIMD
  group may take part it reads that block's first lane found by a ballot, by an indexed shuffle. A
  `half` sum or product is Metal's tree of rounded `half` operations: held at 16 bits with
  `shaderFloat16` (the 16-bit floats query), and in `float`
  rounded to `half` each round elsewhere; the emulated tier keeps its workgroup tree. Where the
  device's reduction was faster the tree costs GPU time, most where part of the SIMD group takes
  part: the device's reduction fills the lanes that do not with the identity, and a shader cannot
  read them. GPU time at the 50th percentile over three rounds, the tree's and the reduction's it
  replaced each from one job on the same card, for the harness's `simd_fsum` (16 `float` sums a
  thread, half of them with part of the SIMD group taking part) and `simd_fscan` (16 inclusive and
  exclusive prefix sums a thread, the same way): an Iris Xe (ANV, Mesa 26.2.6) 2559.2-2559.9 us
  against 2512.5-2512.8 us (+1.9% between the medians) and 3286.1-3286.7 us against
  2512.0-2513.5 us (+30.8%), a Radeon 780M (RADV, Mesa 26.2.6) 892.7-893.4 us against
  857.7-859.9 us (+4.1%) and 1040.5-1043.2 us against 858.2-859.0 us (+21.3%), an RX 7900 XTX
  (RADV, Mesa 26.2.6) 164.9-165.7 us against 153.8-154.4 us (+7.3%) and 174.0-175.0 us against
  154.0-155.0 us (+12.8%), and an RTX 3090 (NVIDIA 620.70.06) 131.7-132.7 us against
  164.2-165.6 us (-20.1%) and 151.2-153.6 us against 170.9-172.1 us (-12.0%). The harness's
  integer `simd_reduce` is within 1.7% on the four. Another kernel, 32 rounds of a shuffle and a sum
  written in GLSL with each form, gives other figures: 2,110 us with the tree against 822 us with the
  device's sum on the Iris Xe (ANV, Mesa 26.2.6), and 22 us against 27 us on the RX 7900 XTX (RADV,
  Mesa 26.3.2).
- A `float` or `half` `simd_min` or `simd_max` whose call does not carry `nnan` hands the device's
  subgroup minimum or maximum the reduction's identity (`+inf` for the minimum, `-inf` for the
  maximum) in place of each NaN lane's operand, on every device: SPIR-V picks the number of a NaN
  and a number there, yet under `SignedZeroInfNanPreserve` a device can answer a NaN or another
  lane's number. That select costs GPU time where the reductions are nearly all of a kernel's work.
  For dependent `float` `simd_min`s and `simd_max`s without `nnan`, 128 a thread and little else,
  against the same kernel without the select, the median of five alternated rounds' GPU time at the
  50th percentile: an RX 7900 XTX (RADV, Mesa 26.2.6, Linux 7.3.3) 133.4 µs against 125.1 µs
  (+6.6%), an Iris Xe of RPL-P (ANV, Mesa 26.2.6, Linux 7.3.1) 2455.6 µs against 2369.6 µs
  (+3.6%), and an RTX 3090 (NVIDIA 620.70.06, Linux 7.3.1) 567.3 µs against 566.7 µs (+0.1%).
- A saturating sum or difference of unsigned 64-bit numbers is found to leave its type by the high
  halves of its numbers on every device. NVIDIA's driver 620.85.02 on an RTX 2080 answers the plain
  form (a comparison and a choice, a minimum or a maximum) for the low halves alone, however it is
  written. What a program holds at the type's end itself, and Metal's compiler leaves as it was
  written, is lowered so too where it is `max(x, y) - y`, `x - min(x, y)` or `min(x, ~y) + y`, `x + y`
  tested against one or both of its numbers, or a number and a constant held at the end by a
  comparison of the number. Another spelling that driver takes for one of these may answer wrong on
  it; an RTX 5080 Laptop GPU with 615.71.09 answers the plain form right. A kernel
  that loads three numbers, multiplies two, takes one such difference and one such sum, and stores
  takes the same GPU time as with the plain form, within the spread of three alternated rounds, on an
  RX 7900 XTX (RADV, Mesa 26.3.2), an Iris Xe (ANV, Mesa 26.2.6) and an RTX 2080. One of 64 that
  depend on each other and little else takes 0.40 ms against 0.20 ms on the RX 7900 XTX, 0.73 ms
  against 0.62 ms on the RTX 2080, and the same on the Iris Xe.
- A kernel's four word stores at consecutive words of one 16-byte block are one 16-byte store where
  the invocation's address is a multiple of 16. Elsewhere, on a device whose compute stage runs the
  subgroup ballot and shuffle classes, a kernel that binds its buffers stores the aligned 16-byte
  unit a lane's last words share with the first words of its subgroup neighbour (the next lane,
  storing the 16 bytes after its own) as one store, the neighbour's words read by a shuffle, where
  the kernel's IR shows that nothing else of the invocation reaches those words: the argument
  declared unaliased, its address not escaping, the stores' block in no cycle, and no other access
  of the buffer and no fence or barrier on a path through that block. Each such block of four
  stores adds a ballot, two shuffles and about 70 other instructions to the kernel, and 192 to its
  weight against the stage bound below. The four word stores stay where the IR does not show that,
  among them every block of four stores inside a loop (the block must be in no cycle, so that each
  invocation runs it at most once), on a buffer reached at its device address, on a device without
  those classes, and for the words of a lane whose neighbour does not store the 16 bytes after its
  own (the last lane of a subgroup, a lane whose neighbour takes another way). Into a Shared buffer,
  which is host memory on a discrete NVIDIA card, word stores are slow: a word took 27-219 ns of
  GPU time on an RTX 5080 Laptop GPU and 8-28 ns on an RTX 2080, by row and by process (the cause
  of the 5080's cost is not identified). The harness's `row_tail` rows store contiguous rows of
  floats four a thread, so a row starts at a multiple of 16 bytes every row for rows of 224 floats,
  every other row for 27,730 floats and one row in four for 27,729 and 49 floats; at the 50th
  percentile of their GPU time in processes of 200 timed runs (100 for the RTX 5080 Laptop GPU's
  lower figures), with every row that does not start at a multiple of 16 stored by word stores (a
  build without the exchange):
  - rows of 27,729 floats take 26-28 ms on an RTX 2080 in some processes and 9.4-9.6 ms in others,
    142-249 ms on an RTX 5080 Laptop GPU and 0.9 ms on an RX 7900 XTX (RADV); on an RTX 3090 they
    take 3.5-4.1 ms in some processes and 55.7-57.7 ms in others (the cause of either card's levels
    is not identified);
  - rows of 27,730 floats take 18-20.6 ms on the RTX 2080, 96-156 ms on the RTX 5080 Laptop GPU
    and 19.1-21.9 ms on the RTX 3090, whose 10th percentile is 2.4-2.6 ms in the same processes;
  - rows of 49 floats take 13-30 ms on the RTX 2080, 30-200 ms on the RTX 5080 Laptop GPU and
    3.3 ms or 32-36 ms by process on the RTX 3090, and 0.2-0.5 ms on the three NVIDIA cards when
    they are stored into Private memory;
  - rows of 224 floats, every one at a multiple of 16, take 3.3 ms, 0.24 ms, 0.9 ms and 2.1 ms on
    the RTX 2080, the RTX 5080 Laptop GPU, the RX 7900 XTX and the RTX 3090.
  With the exchange, against a build without it on the same card (four alternated rounds, the
  median of their 50th percentiles; release; NVIDIA 620.70.06 on the RTX 2080 and the RTX 3090,
  615.71.09 on the RTX 5080 Laptop GPU, Mesa 26.2.6 on the RX 7900 XTX and an Iris Xe (RPL-P)):
  - rows of 27,730 floats take 3.6 ms against 20.5 ms on the RTX 2080, 2.6 ms against 21.2 ms on
    the RTX 3090, 2.1 ms against 97.5 ms on the RTX 5080 Laptop GPU, 91 us against 104 us on the
    Iris Xe, and 0.92 ms either way on the RX 7900 XTX;
  - rows of 27,729 floats take 3.8 ms against 9.6 ms, 2.8 ms against 3.9 ms, 3.1 ms against 145 ms,
    94 us against 116 us, and 0.92 ms either way, on the same five;
  - rows of 49 floats take 6.6 ms against 13.1 ms on the RTX 2080, 19.5 ms against 45.2 ms on the
    RTX 5080 Laptop GPU, 104 us against 119 us on the Iris Xe and 0.88 ms against 0.87 ms on the
    RX 7900 XTX; on an RTX 3090, rows of 49 floats take one level with the exchange (5.3 ms) where
    the word stores take two by run (3.3 ms, and 10 to 86 ms with a mean of 38 ms, in 61 to 73% of
    runs), cause not identified: over 800 runs of each the exchange's mean is 5.3 ms against
    25.8 ms, and where the word stores' 50th percentile is their faster level it reads 3.3 ms
    against the exchange's 5.4 ms;
  - the Private rows take 1.6-2.1% more on the RTX 2080, 0.8-1.2% more on the RTX 3090, 0.1-2.6%
    more on the RTX 5080 Laptop GPU and within 1.2% either way on the RX 7900 XTX, and on the Iris
    Xe 15% and 14% less for rows of 27,730 and 49 floats and the same for 224;
  - rows of 224 and 27,732 floats, every one at a multiple of 16, are within 0.1%.
  On the RTX 5080 Laptop GPU, word stores into Shared memory vary in time from run to run: in one
  process of 200 timed runs of the harness's rows of 49 floats with the exchange, the dispatch's
  GPU time ranged from 7.5 to 21.6 ms (median 13.6 ms), with stretches of eight runs at 7.5-8.5 ms
  both before and after the harness's idle wait, though the module and its work were the same in
  every run; aligned and Private rows run at one level, and the RTX 3090 runs the same module at
  one level, 5.4 ms. No cause is identified.
  In place of the word stores, two 8-byte stores took 21.9 ms on an RTX 3090 for rows of 27,728
  floats bound 8 bytes past a multiple of 16, and one 16-byte store at the first word's own offset
  made no difference to rows of 27,730 floats there, and left rows of 27,729 and 27,730 floats
  within 4% on an RTX 2080; on the RTX 5080 Laptop GPU it took rows of 49 floats from 45.2 ms to
  3.5 ms and left rows of 27,729 and 27,730 floats within 1%.
- A kernel bound below its argument's alignment (an argument of 8 or 16 bytes at a multiple of 4)
  runs a relaxed form of the kernel, whose accesses of that buffer claim 4-byte alignment. A build
  that took that form for every such argument, bound so or not, ran the harness's four `constant_*`
  rows on an RTX 3090 in 234-252 us against 99-122 us.
- On a device that binds a kernel's buffers ([Bound kernel buffers](FLOOR.md#bound-kernel-buffers)), a dispatch whose buffers
  differ from those its command buffer bound last writes a descriptor set for them and binds it,
  and a kernel whose accesses through a bound storage buffer cost the device more than through an
  address runs slower than at its addresses. The harness's rows, GPU time of a build with the form
  over a build that reaches every buffer argument at its address, on the same device (two
  alternated pairs a job, so two ratios; release; Mesa 26.2.6, NVIDIA 620.70.06), and the CPU
  instructions the form adds to a dispatch (user space, a run's over its dispatches):
  - the sets, in rows of many small dispatches: 2,000 command buffers of one dispatch each, each
    binding its two buffers (`burst_2000`), 1.07x-1.08x and +2,951 instructions on the Iris Xe,
    1.09x and +1,685 on the Radeon 780M, 1.13x-1.19x and +2,089 on the RX 7900 XTX, and 1.00x and
    +3,772 on the RTX 3090; 2,000 command buffers of five such dispatches, each in its own compute
    encoder (`burst_2000x5`), in the same order, 0.94x and +1,161, 1.13x-1.14x and +821, 1.08x-1.09x
    and +780, and 1.00x and +1,217; a chain of 512 dependent dispatches, each with its own
    `setBytes` (`dispatch_chain`), 1.02x and +1,842, 1.26x-1.27x and +490, 1.29x and +489, and
    0.99x-1.00x and +2,422;
  - the kernel's access, in a row of one large dispatch whose buffers are bound once: a 3x3 filter
    over a 1920x1080 image (`image_filter`) takes 1.07x-1.08x on the Iris Xe, and 1.00x on the 780M,
    the RX 7900 XTX and the RTX 3090; a plain Vulkan program of that filter, holding none of the
    runtime's code and with no robustness enabled, takes 1.07x with its buffers bound against the
    same program reaching them by address on the Iris Xe (two alternated pairs at p50);
  - a recorded stream with compute dispatches took 7.98% more GPU time a frame on the Iris Xe,
    41.528 ms against 38.460 ms over its 1,050 frames, its four checked frames equal.
    How much of that is the sets' and how much the kernels' slower access is not measured.

  A load wider than 32 bits that crosses a kernel's `set_bytes` copy's bound (its length rounded
  up to a multiple of 4) reads its in-bound bytes, zero past them, or zero, by the device's
  robustness, which may check it as 32-bit accesses (lavapipe, RADV) or as one access (the RTX
  2080, and the address form's check in the shader), as the `set_bytes` tail tests in
  `tests::compute` record; Metal defines nothing there.
- On a device without the bound form ([Bound kernel buffers](FLOOR.md#bound-kernel-buffers): lavapipe, the UHD 630's Windows driver
  and the 780M under AMDVLK 2025.Q2.1 among the lab's, each with the query it fails), on a kernel's
  slots that keep their addresses by structure, and on every render stage, a buffer argument is
  reached at its device address, with its accesses at an offset that is not a constant checked in
  the shader ([Compute encoders](COMPUTE-ENCODERS.md)), where a native Vulkan program binds the buffer as a storage
  buffer and the device's own range check applies. A build that reached every kernel's buffer
  arguments at their addresses took, over a native Vulkan build of the same kernel on the same
  device (device-local buffers, release, two runs each):
  - a particle kernel whose inner loop makes one 8-byte load: 1.15x on an RTX 3090, 1.35x on an RX
    7900 XTX, 1.37x on an Iris Xe and 1.48x-1.50x on a Radeon 780M;
  - a vertical and a horizontal convolution: 1.86x-2.02x and 1.83x on the RTX 3090,
    1.23x-1.28x and 1.22x on the RX 7900 XTX, 1.05x and 1.11x on the Radeon 780M.

  A build that bound those arguments as storage buffers under the pipeline's robust buffer access
  2 ran the particle kernel at 1.01x-1.02x of the native build on the 780M, 1.02x-1.03x on the RX
  7900 XTX, 1.05x on the RTX 3090 and 1.09x on the Iris Xe, so that much of the difference is the
  address form's.
- A driver's create of a state's main pipeline can fail after the state has answered, where Metal
  compiles the state before it answers and a program never meets a state it was given that cannot
  run. Vulkan lets `vkCreateComputePipelines` and `vkCreateGraphicsPipelines` fail with
  `VK_ERROR_OUT_OF_HOST_MEMORY`, `VK_ERROR_OUT_OF_DEVICE_MEMORY`, `VK_ERROR_UNKNOWN` or
  `VK_ERROR_VALIDATION_FAILED` (and `VK_ERROR_INVALID_SHADER_NV`, of an extension the runtime does
  not enable). `finish_pipeline` returns the failure as `Error::Vulkan`, keeps nothing and counts
  it (`Metrics::failed_finishes`); the first dispatch or draw that needs the pipeline makes it
  again, and where that make fails too, that dispatch or draw returns the `Error::Vulkan`. A
  kernel past the stage bound makes its main pipeline at the state's creation ([Kernels past the
  stage bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound)): a make the stage bound refuses fails the creation, and any other failure
  there is the first dispatch's in the same way, uncounted by `failed_finishes`.
- A set of pipelines past the pipeline cache's 256 MiB is not kept whole. KosmicKrisp (the Mac host's
  driver) takes about 140 KB of data a pipeline against 3-25 KB on NVIDIA's, RADV's and ANV's drivers
  for the same pipelines, so about 1,900 fill it there; ANV took about 173 KB a pipeline for a
  compute benchmark's 1022, so about 1,550 of those fill it there. Pipelines an earlier translator
  version's SPIR-V made count too until their parts are the ones used longest ago. A guest boot's set
  (32.3 MB after one boot on that host) and one long recorded session's 448 pipelines (62.6 MB) fit.
  Past the bound a program that needs more than the parts that stay makes the rest again at each
  launch: on an M3 Max (KosmicKrisp in Mesa 26.3.1) the driver compiled those 448 in 1,669-2,370 ms,
  and made them in 80.4-81.0 ms where the cache held them.
- Ray tracing's bound acceleration structure is not built (ray tracing is out of scope,
  docs/REFUSALS.md's `RayTracing` row). The runtime makes no acceleration structure, no encoder
  binds one (`setAccelerationStructure:atBufferIndex:`), and nothing supplies the instance count
  of a bound instance structure that the translator's intersection reads. Device creation enables
  neither `rayQuery` nor `accelerationStructure`, so a function that takes an acceleration
  structure is refused when its state is made, as the translator refuses it on a device without
  them (`Unsupported{RayTracing}` naming the two features, the translator's
  `tests::engine_ray_tracing`). On a device with both features the
  translator refuses such a function too (`Unsupported{IdentityDomains}`, not implemented), and on
  every device `get_acceleration_structure(instance)` and a pointer to an instance structure's records
  (`air.get_data_pointer_instance_acceleration_structure`, whose layout Metal documents nowhere).
- A sample at a texel offset the shader computes, on a device without `maintenance8` ([Chosen by a
  query](FLOOR.md#chosen-by-a-query)): the sample branches over the offset's values, one branch per combination of the 16
  values of each lane the shader computes (256 for a 2D offset), each with its value as
  `ConstOffset`, where a
  device with the feature takes the offset as the sample's own `Offset` operand. The branch costs
  compile time: on NVIDIA's driver one fragment function's 255 branches took 193 s to create on an
  RTX 3090, against 80 ms with the operand. Intel's Windows driver for the UHD 630 (101.2145)
  does not list `VK_KHR_maintenance8`, so it takes the branch; its compile time there is not
  measured. For a nearest sample through a constexpr pixel sampler with no mip filtering or
  anisotropy, the shader moves the texel by the offset on every device. It uses the clamped
  texel in a fetch or samples at the moved texel's centre. Test: `tests::filter_nest`.
- A sample through a sampler bound at a slot pays for pixel coordinates where the sampler takes
  none. Whether it does is known when the draw or dispatch is made, after its pipeline, so each lane
  of the coordinate goes through a floor, an addition, a select by the slot's pushed word and a
  multiplication by a factor (1 for a normalized sampler), which a driver cannot drop. The
  coordinate of a gather, and a sample's gradients, go through the multiplication alone. A constexpr
  sampler of normalized coordinates pays nothing. Two cheaper forms were tried. One branch around
  the arithmetic at each sample made a full-screen function of many samples slower on an RX 7900 XTX
  (RADV, Mesa 26.3.2). The multiplication alone, with the texel's rule in the factor, reads other
  texels than Metal: at 16,228 of the 16,384 sizes a side can have, some texel edge and the `f32`
  just below it give one product, so no device can tell the two texels apart.
- A sample or gather of a texture the function picks at run time among its bound slots
  (`array<texture2d<T>, N>`, or any choice between texture arguments) reads the chosen texture's
  element of set 1 where it may be one of 8 slots or more (`memory::handles::CHOSEN_SLOTS`) and is
  the same in the four pixels of a quad, or in a kernel's threadgroup. A level query over any
  number of slots reads the element too, one query for each pixel of the quad where they may choose
  different textures. Any other choice is a
  switch with one sample a slot, whose cost grows with the slots, and whose derivatives are taken
  before it, so its level is computed from them (`PrecisionNote::GradFromBias` where it has a bias):
  a choice among fewer than 8 slots, a texture that differs inside a quad, a read, a write or an
  atomic, a bicubic constexpr sampler, and a choice of the sampler too. The
  bound of 8 is fixed, the same on every device. Measured on an RTX 2080 (NVIDIA 620.85.02), a Radeon
  780M (RADV, Mesa 26.3.2) and an Iris Xe (ANV, Mesa 26.2.6), full-target draws whose fragments
  sample one of N textures, the median GPU time of the switch against the element's: with 8 slots
  and one index a draw 1,663 against 643 us, 4,131 against 1,683 us and 5,568 against 4,271 us;
  with 8 and one index a tile of the target 1,758 against 835, 4,624 against 3,016 and 6,488 against
  5,807. An index a primitive loses on the Iris Xe with 2, 3, 5 and 6 slots, and gains on all three
  from 7. An index a pixel costs the Iris Xe 11% more by the element with 8 slots and ten times as
  much with 31, so a texture that differs inside a quad stays a switch, though the other two gain.
- An argument buffer's texture or sampler that may differ between the pixels of a quad: Vulkan leaves
  an implicit level undefined there where a device does not state `quadDivergentImplicitLod`, so such
  a sample takes the coordinate's own derivatives as gradients (`PrecisionNote::GradFromBias` where it
  has a bias), on every device. A texture proven the same over the quad, picked by a uniform, a flat
  input or an instance, keeps the implicit sample and its time. Full-target draws that sample one of
  2, 8 and 31 such textures, the gradients against the implicit sample they replace: with one index a
  tile of the target 56%, 60% and 11% more GPU time on an Iris Xe (ANV, Mesa 26.2.6), 21%, 19% and
  15% on a Radeon 780M (RADV, Mesa 26.3.2) and 16%, 15% and 12% on an RTX 2080 (NVIDIA 620.85.02);
  with one index a pixel 65%, 36% and 49%, 13%, 2% and 1%, and 71%, 37% and 4%.
- A narrow integer's high bits (an 8- or 16-bit value held in a 32-bit word) are cleared by
  `OpBitwiseAnd` by the width's mask on every device. NVIDIA's driver 615.71.09 on Ampere GA10x
  dropped that mask after a signed clamp to exactly the narrow range, so such a kernel answered the
  clamp's sign-extended words there; 620.70.06 answers right, and no card the runtime is run on has
  that driver on that architecture. The other form, `OpBitFieldUExtract(x, 0, N)`, loses the
  device on Intel's Windows driver 101.2145 (UHD 630) at a desktop's first pipelines, so it is not
  used. Test: `tests::narrow`'s `every_device_zero_extends_a_narrow_clamped_sum`.
- A fragment function over its tile's threadgroup memory (a `[[threadgroup(n)]]` argument of a
  fragment function), or that reads its place in the pass's tiles (`[[pixel_position_in_tile]]`,
  `[[pixels_per_tile]]`, `[[tile_index]]`), is `Error::Translation` of `Unsupported{TileShading}`,
  not implemented, as the translator's tile pipelines are for a tile function that reaches its
  tile's memory: the golden table holds both refusals (`engine/cfit_fragment_tile_memory`,
  `engine/k10ts_*`), and the device test `tests::reflection_answers` compares the text of
  `engine/k10ts_tile_grid`'s across every make. No guest of the consumer's can ask for one: Metal's
  feature set tables give tile shaders and imageblocks from the Apple4 family, and both its guests,
  x86-64 and arm64, answer no Apple family.
- Some forms are not lowered by the translator's identity domains, which every state is translated
  under, among them forms argument buffers take under `MTLArgumentBuffersTier1` or
  `MTLArgumentBuffersTier2`, which `Device::argument_buffers_support` answers. A state over a
  function that holds one is `Error::Translation` of `Unsupported{IdentityDomains}`, not
  implemented, whose symbol names the first form it holds:
  - a value of the encoder's ("an encoder value the function reads as F", `F` the `PushField`):
    a bound instance acceleration structure's `InstanceCount`; and, on a device whose kernels do
    not bind their buffers, `SlotBindOffset`;
  - a buffer argument not reached through its device address;
  - a texture argument of a type the identity arrays hold no element of, or whose bound texture's
    state beyond its resource ID the function reads, a storage texture declared with a format of
    its own among them;
  - a texture argument sampled through a sampler the identity sampling does not take;
  - other state of a bound texture or sampler beyond its resource ID, `F` the `RuntimeFact`: a
    cube's view shape, `ImageViewShape`, and a storage texture's numeric type that nothing in the
    function states, `StorageTextureNumericType`;
  - a resource bound through a descriptor;
  - with no symbol, a storage texture's access without a format, not a texture buffer's, that
    neither the device's `shaderStorageImageReadWithoutFormat` or
    `shaderStorageImageWriteWithoutFormat` nor the formats' own bits grant;
  - an argument buffer's texture of a type the identity arrays hold no element of (a cube read as
    an array, level views, a two-plane, extended-range, RGBX or `ulong` form, or a storage texture
    with a format), one read through another numeric type than its own or as the raw texels of an
    extended-range member, a read of one that decodes an extended-range member, and a handle that
    reads its table entry beyond its element.
- A bicubic constexpr sampler's sample of an argument buffer's texture reads what Metal's filter
  does with the texture's format from the format its resource ID names, so an ID that holds the
  index alone filters without a clamp. Where the function takes the texture's handle out of a
  struct it loaded whole, or makes it of merged integers, the sample is `Error::Translation` of
  `Unsupported{SamplerBicubicFilter}`. The conformance case `bicubic-samples-mirrored-and-held`
  holds Metal's answers.
- A sequentially consistent fence (`atomic_thread_fence` of `memory_order_seq_cst` beyond the
  thread, at any scope, an LLVM `fence seq_cst`, or a `seq_cst` barrier whose memory scope is the
  device) costs one contended atomic: Vulkan has no sequentially consistent order, so each such
  fence keeps its acquire-release barrier and then adds 1 to one `u32` that every such fence of
  the device shares (`metal2vulkan::pipeline::SEQ_CST_FENCE_WORD` bytes past the zero range the
  runtime pushes as `PushField::ZeroAddress`), at `Device` scope, which totally orders them. A
  threadgroup or simdgroup fence takes the same device word, so it pays the same contention,
  though Metal orders it only within its threadgroup or simdgroup. A `seq_cst` atomic operation on
  device or threadgroup memory takes the same barrier and add, after a store, a read-modify-write
  or a compare-exchange, and before a load (so that no two loads of one thread see two other
  threads' stores in the order another thread's two loads invert). Every non-explicit atomic of
  MSL 4.1 (`atomic_store`, `atomic_load`, `atomic_fetch_add` and the rest) is one, as is an
  `_explicit` atomic of `memory_order_seq_cst` and an LLVM atomic of `seq_cst`: a function built
  for MSL 4.1 pays one contended add for each such atomic it executes. Measured on device fences (a
  synthetic kernel of 1,048,576 invocations, each doing N rounds of integer work, a relaxed
  atomic store, the fence and a relaxed atomic load; median of 9 alternated rounds, the fence
  alone against the fence and its add), the add costs a fixed time per fence executed: on an RTX
  3090 0.0158 against 0.0331 ms at N = 0 (2.09 times) and 0.0188 against 0.0344 ms at 64 (1.83
  times); on a Radeon RX 7900 XTX 0.0143 against 0.0205 ms at 0 (1.43 times) and 1.005 times at
  64; on an Iris Xe 1.015 times at 0 and 1.032 at 64; within 1% on all three from N = 1024. A
  kernel that does little but such fences runs slower by that much; the threadgroup and simdgroup
  fences' cost, and the atomic operations', is read from these device rows, not measured apart. The add is a memory write of
  the function's (`StageInterface::writes_memory`), so a function whose only write it is counts as
  one that writes memory: a dispatch of such a kernel runs where a kernel without writes runs
  nothing, such a fragment function in a pipeline of more than one sample carries
  `PrecisionNote::DeviceFragmentRuns` and takes the sample mask a function with writes takes.
- Some pointers a kernel makes are refused on every device, as `Error::Translation`. A generic
  pointer (MSL 4.1's, of no address space) that points into one of two or three spaces as the run
  decides is read, written, stepped, compared for equality, asked its space, cast to a named one and
  used by atomics, and passes through thread memory, an array of such pointers included; one that is
  stored in other memory, held in an aggregate register, passed to a function the compiler
  keeps, made an integer or ordered against another is `Unsupported{GenericPointer(TwoSpaces)}`. One
  loaded from a buffer is a device pointer or null, as any other space's points at nothing once its
  threads are over; a kernel that stores another space's in a buffer and loads one from a buffer is
  refused alike. A thread pointer's bits pass through an integer (`PrecisionNote::ThreadPointerBits`: the number is
  not Metal's; the round trip, equality, distances inside an object and its alignment are), and so do
  those of a threadgroup pointer, one that the kernel stores in memory its threads share too, but not
  a thread pointer's in a kernel whose recursion keeps its variables on a call stack
  (`AccessCause::PointerInteger`). Three more shapes are refused that Metal makes: a thread
  pointer made of a number (`(thread uint *)~0ul`), a threadgroup pointer compared with one made of a
  number, and a pointer to a variable of the thread's own that is kept in threadgroup memory.
- A structure of more than 256 numbers that a function hands over whole is refused where the compiler
  left the call (`Error::Translation`, `AccessCause::AccessType`), as it does without its
  optimizations. Metal makes such a function.
- A 64-bit texture atomic (`atomic_min` or `atomic_max` on a `ulong` texture), which Metal's
  feature set tables give the Apple8 family and later ("GPU devices in the Apple8 family support
  64-bit atomic minimum and maximum using ulong, on both buffers and textures, only on macOS"),
  is a 64-bit image atomic (`shaderImageInt64Atomics`), and of a texture buffer a 64-bit buffer
  atomic (`shaderBufferInt64Atomics`) of its memory: no form over 32-bit atomics is exact. On a
  device without the feature, a state over a function that calls one is `Error::Translation` of
  `Unsupported{ImageAtomics}`, which names it. On every device, one of a texture buffer that the
  function takes from an argument buffer is refused, not implemented: its handle names an element
  and no address. On Mesa's Intel driver a texture view that starts at a level other than its
  texture's first is refused where a function would update its `ulong` texels so:
  `Gap::StorageElement` of `StorageElementCase::LowerLevelWords`, by the driver-bug row
  `floor::DriverBug::WordAtomicLevels` (`src/driver_bugs.rs`). That driver computes the texel's address
  in the shader and leaves the view's level out, so the update reaches the texture's first level
  (measured on an Iris Xe at Mesa 26.2.6; the repro is
  `crates/metal2vulkan-devtools/examples/word_atomic_level_repro.rs`). A view of a later slice at the
  first level is right there, and so are reads and writes at every level. At a slot the refusal comes
  as the view is bound, where the function updates that slot. Of an argument buffer the runtime cannot
  tell which texture a function updates, so its dispatch or draw is refused where the encoder declared
  any such view of a texture made with `ShaderAtomic` usage (`useResource:usage:`), one the function
  only reads too. The row holds every version and every GPU of the driver, Intel's Xe2 among them,
  where by its source the GPU updates the texel itself: the table names a driver and its versions
  alone.
- A function that reads a `texturecube` or `texturecube_array` through a sampler
  (`read(sampler, ...)`) is refused on every device, as `Error::Translation` of
  `Unsupported{Lowering(Texture)}`, not implemented. An Apple M3 Max reads zero at a coordinate past
  the face at the read's level, where a read through a sampler of any other texture is clamped or
  wrapped as the sampler says.
- An atomic of a `texturecube` or `texturecube_array`, which Metal's feature set tables give from the
  Apple10 family alone, is refused on every device, as `Error::Translation` of
  `Unsupported{CubeAtomics}`, not implemented.
- A fragment function with a `vertex_value<T>` input, which Metal's feature set tables give from the
  Apple10 family ("Access to pre-raster per-vertex values"), is refused on every device, as
  `Error::Translation` of `Unsupported{PerVertexValues}`, not implemented.
- A kernel that calls `mpp::tensor_ops::matmul2d` and was compiled for a deployment target of macOS
  27.3 is refused (`Tensors`, not implemented): that target's header calls the `_v3` forms of
  the functions, which the translator does not read. Of the forms of 27.0 and before it takes a
  product into a cooperative tensor, of `tensor_inline` or cooperative inputs, with a constant `k`,
  of `float`, `half`, `bfloat`, `metal_fp8_e4m3_format` or `metal_fp8_e5m2_format` elements into
  `float` or of `int8_t` ones into `int`, at the shapes and simdgroup counts Metal's layout was
  measured at (32 x 32 x 32 on one simdgroup for the 8-bit floats); any other product is refused.
- A tensor that a kernel takes, as an argument of its own or in an argument buffer, is refused
  (`Tensors`, not implemented): the program would have it from an `MTLTensor`, and the runtime makes
  none.
- Every `VkPipeline` is made through the device's `VkPipelineCache` ([The cache directory](COMPUTE-PIPELINES.md#the-cache-directory)),
  which is empty on a host's first run. Cold, the driver's time for a recorded session's render
  pipelines made through it, against the same pipelines made past any cache (states-only plays):
  5.8% slower on an RTX 3090 (NVIDIA 620.70.06) and 6.8% slower on a second RTX 3090 with a second
  session; 9.8% faster on an Iris Xe (ANV), whose driver shares compiled stages between the
  pipelines made through one cache; level on a Radeon 780M (RADV), 0.4% slower, within the plays'
  spread. Warm, in a second process on the directory a first one filled, with the driver's own disk
  cache on: the second session's 274 render pipelines took 21.4 against 21.0 ms through the cache
  against past it on the second RTX 3090, 5.5 against 21.5 ms on the Iris Xe and 3.6 against 8.1 ms
  on the Radeon 780M; with the driver's disk cache off, 5.6 against 4,280.6 ms on the Iris Xe and
  3.7 against 845.8 ms on the Radeon 780M.
- What a state's creation is given is made there, as Metal compiles a state when it is made:
  every lowering, a kernel's variants among them. Each `VkPipeline` whose key the descriptor
  holds (a kernel's, [Compute pipeline states](COMPUTE-PIPELINES.md); a render content's triangle class, and its
  line or point class where `inputPrimitiveTopology` names that class) is made after the answer,
  by the consumer's `finish_pipeline` call, or by the first dispatch or draw that needs it before
  that call has made it. What only a dispatch or a draw gives waits for it: a kernel's
  `VkPipeline` at a threadgroup size, threadgroup memory lengths and an explicit imageblock's size
  is made at the consumer's `prepare_dispatch` call or at the dispatch, a render content's line or point class, unless its
  descriptor names that class, at its first draw of it (one `VkPipeline` for every class needs
  `dynamicPrimitiveTopologyUnrestricted`, which the floor does not require, and no second form is
  chosen by it; on a device with graphics pipeline libraries that make is the class's front
  library, which compiles the vertex stage alone, and a link, [Render pipeline states](RENDER-PIPELINES.md)), and its `VkPipeline` under the depth clip mode `Clamp` or the triangle fill mode
  `Lines` or `Points`, or for the last provoking vertex, at its first draw under it ([Known gaps of
  render pipeline states](RENDER-PIPELINES.md#known-gaps-of-render-pipeline-states)). Each such make at a dispatch or a draw is a first-use wait, and on a
  cold cache it compiles in that call, where Metal changes these with no compile: on a cold play,
  `Metrics::first_use_waits` against `Metrics::made_ahead_variants` reads what the consumer's
  pre-pass left to the encoding threads.
- Each compute `VkPipeline` is created from a shader module of its own, made of the kernel's
  words with every specialization constant the fixed constant of its value
  (`metal2vulkan::pipeline::specialize`) and destroyed once the create returns: the driver is
  handed no `VkSpecializationInfo`, every array length is a plain constant, and the workgroup's
  size is the entry point's `LocalSize` literals, so no driver can size a workgroup or an array
  from a constant's default. A render pipeline's stages are made the same way once, with the
  content: each stage's module holds its sample count and amplification count fixed, and no
  graphics `VkPipeline` takes a specialization either. Tests: `tests::deep_threadgroups`, and
  every draw test for the render stages.
- A kernel's module keeps 64 `VkPipeline`s of the threadgroup sizes, threadgroup memory lengths,
  imageblock sizes and tiles its dispatches give: the first 8 it made, and past them the 56
  dispatched last. A make past them evicts the least recently dispatched ones no command buffer not
  yet retired dispatched, and none where work holds every one, so a command buffer that dispatches
  more keys keeps each variant until it retires, and the kernel's next make after that evicts the
  idle ones past 64. A variant evicted and dispatched again is made again, through the device's
  pipeline cache, a first-use wait where Metal makes nothing. One small kernel's variant, made,
  evicted and made again (release build, no validation layer, the drivers' disk caches off): 313 µs
  and then 104 µs on lavapipe (llvmpipe, LLVM 23.1.4), 2,727 µs and then 5.1 µs on an RTX 3090.
  `Gauges::kernel_variants` counts the live variants. A dispatch's threadgroup memory length is
  rounded up to a multiple of 512 bytes where the device has room ([Compute encoders](COMPUTE-ENCODERS.md)), so the
  lengths of one step, 32 multiples of 16, run one variant; each threadgroup size is a variant of its own, as a `VkPipeline` fixes its
  workgroup size (30,343 sizes at 1,024 threads), and so is each imageblock size. Tests:
  `tests::kernel_variants`.
- A compute kernel with an explicit imageblock runs at the size the compute encoder's
  `set_imageblock_size` (`setImageblockWidth:height:`) set last, 1 by 1 where it set none, as
  Metal's does. The size is a specialization of the kernel's `VkPipeline`, as a threadgroup memory
  length is, so each size a kernel runs at is one more `VkPipeline`, made at the consumer's
  `prepare_dispatch` call or at the dispatch, a first-use wait (`first_use_variant_waits`), and
  `finish_pipeline` makes none for such a kernel. Metal changes the size with no compile: on an
  Apple M3 Max, a dispatch's first use of a size cost what its second did (medians of 25 runs at 4
  by 4, 16 by 16 and 32 by 32: 202, 228 and 312 µs against 205, 207 and 228 µs, a dispatch at a size
  already used 222 µs). Metal's rule for the size, powers of two of at most 1024 cells, holds a
  kernel to 66 sizes. The Metal Shading Language specification supports imageblocks on macOS for
  Apple silicon only (sections 5.6 and 6.14), so a device that answers `supportsImageBlocks` NO
  gives a guest no imageblock to use. The conformance case `compute-imageblock-sizes` holds one encoder's
  dispatches before any size and at two sizes equal to Metal's.
- A kernel that writes an integer slice of an explicit imageblock to a texture slot no earlier
  operation of the kernel gives a type is refused at its state's creation
  (`NeedsInput(StorageTextureFormat)`): Metal compiles it for whichever integer format is bound,
  and the runtime states a slot's format for a texture's storage alias alone. Metal gives
  imageblocks from the Apple4 family, which no device of the consumer's guests answers.
- A multisample imageblock's operations (`get_num_samples`, `get_num_colors`,
  `get_color_coverage_mask` and a `write` with a coverage mask) are refused on every device
  (`Unsupported{Imageblocks}`, not implemented), for the same family.
- An image-only kernel's first dispatch over a grid more than one deep at a tile no state of its
  content has run makes that tile's `VkPipeline` on the calling thread, which waits for it
  (`Metrics::first_use_waits`), through the device's pipeline cache. In each of the two recorded
  streams measured, on a device that holds 1,024 threads along `z`, that made 50 pipelines, all in
  one frame: the frame where the stream's image-only dispatches over such grids start (frame 224
  of one stream and 312 of the other). The 50th, of tile 1x1x256, runs as one row, so a device
  that holds 64 makes the same 50.
- A kernel's variants are lowered at their first need, where Metal compiles a state whole when it is
  made: the partial-threadgroups variant a ragged grid runs, the emulated-SIMD-group variant a
  threadgroup that is not whole subgroups runs, and the two in one. A dispatch that no
  `prepare_dispatch` call came before ([Compute pipeline states](COMPUTE-PIPELINES.md)) waits for that translation
  on the encoding thread, once a content and variant, beside the driver's create it waits for
  already, and meets the variant's refusal there. For the observing kernel the device tests run, a
  grid template over threadgroup memory, one lowering took 0.61 to 0.63 ms on an RX 7900 XTX in a
  release build; a larger kernel's lowering takes longer. A state that declares its threadgroup size
  lowers up to two of them at its creation, which its program may never dispatch.
- On a device whose compiler chooses a kernel's SIMD width between a `minSubgroupSize` below 32 and
  a `maxSubgroupSize` of 32, a kernel that reads across its SIMD group runs pinned to 32 lanes, or
  on emulated SIMD groups where it holds more than 256 instructions and is estimated to hold more
  than 36 32-bit words at once, or where it is a kernel of 8x8 matrix products ([docs/API.md section 3](../API.md#3-a-compute-pipeline)). The
  first of the two rules does not weigh the kind or the number of the SIMD-group operations, so it
  does not always take the faster form. Measured on one card, an Iris Xe of RPL-P (ANV, Mesa
  26.2.6), with 565 authored kernels run in both forms: of the 176 the rule emulates, 71 are slower
  than pinned (1.8 times the GPU time on the mean, 11.6 times for the worst, a small kernel of many
  `simd_max` calls), and of the 389 it pins, 103 are slower than emulated (1.14 times on the mean,
  1.45 times or less but for one of 32 `simd_prefix_exclusive_sum` calls, 4.8 times). The bounds of
  the second rule (2 memory operations and 128 instructions for each product) were measured on that
  card alone, the Iris Xe; every other card whose compiler chooses the width is unaudited. There 307
  cases, each a kernel at a threadgroup size, ran in both forms in a build whose first bound was 3,
  where one case the rule took was level; the 95 the rule takes at a bound of 2 are 1.11 to 4.6
  times as fast emulated. That figure is computed from that run's rows: a build with the bound of 2
  was run for its choices and its answers, and not timed. The rule leaves faster forms untaken, up
  to 4.8 times for a kernel of products with three memory operations for each, 1.6 to 1.8 times for
  products in a branch some SIMD groups skip, 2.7 times for one product beside one SIMD shuffle. On
  a device with less than 48 KiB of shared memory (the UHD Graphics 630 under Intel's Windows driver
  has 32) the second rule takes no kernel, and small kernels of products run pinned; their emulated
  form was not measured there.
- A draw or dispatch waits on the encoding thread for each translation made at encode, where Metal
  compiled the state whole at its creation: a kernel's variant that neither the state's creation nor
  a `prepare_dispatch` call lowered first; a compute state's content for
  a dispatch's buffers bound at a multiple of 4 below their alignment, or for its textures written
  through their storage alias; a render state's content for a draw's buffers bound so, or for its
  textures written through their storage alias; and a render state's content for a pass it does not
  render into as made (a colour attachment the pass lacks, or a fetched colour in a 2D array); a
  compute or render state's content for the 4:2:2 textures, those held in two planes, those of
  `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` or the padded 10-bit planes a dispatch or draw reaches; a compute or render
  state's second content, for a texture whose codes need a map ([Known gaps of textures](TEXTURE-GAPS.md)); and a render content's twin for a
  viewport or a vertex stride. Each is made once and kept in the device's map of contents, so a
  reuse makes nothing; a content the map forgot is made again where its state does not keep it. Each
  state keeps the last two contents it took for its passes, draws or dispatches (a 4:2:2 texture
  alive and none, say), so taking one of them again neither keys the descriptor nor looks the map
  up, and the map's bound decides only for a third. A render state's content for a pass keeps the
  last two contents it took for its draws the same way, so a render state keeps up to six contents
  alive beside its own while it lives (two for its passes, each with two for its draws), and a
  compute state up to two; and either its second content for extended-range textures, once made.
  `Metrics::content_lookups_at_encode` counts the lookups of the map at encode.
  `Metrics::translations_at_encode` counts these makes, made or refused,
  `translation_at_encode_nanos` sums their time and `translation_at_encode_max_nanos` holds the
  longest one. Only the first kind has a pre-pass that moves it off the encoding thread.
- On Intel's Windows driver (101.2145) for the UHD 630, the driver's compile of a tiling kernel's
  `VkPipeline`, the state's main one, took medians of 6,680 to 6,853 µs for the harness's
  `create_state` kernel, in three processes of 40 compiles each with no driver cache hit. The
  workgroup accounts for 1.1 to 1.3 ms of it: the runtime makes the pipeline at 256 threads, the
  tile it runs every grid of such a kernel in, against a pipeline at the dispatch's threadgroup,
  here one thread. The decode of the pushed tile accounts for 0.4 to 0.55 ms, and the module's
  device addresses, against storage-buffer descriptors, for 0.37 to 0.47 ms. The runtime's pipeline
  layout and its pipeline cache cost nothing measurable there. The cost is paid once per driver
  cache: the driver keeps compiled pipelines across processes, and the same modules compiled again
  in a new process took 45 to 48 µs.
- A kernel that reads anything the encoder does not supply yet, an intersection-function table, or a
  sampler or texture state the translator would take from the bound object rather than from its
  resource ID, is refused (`Gap::KernelInput`, whose `KernelInputKind` names what the runtime found:
  `Slot` for an intersection-function table).
- A kernel of OpenCL mode (`open_cl_mode_enabled`) reads a 1D image (`image1d_t` or
  `image1d_array_t`) as the 2D texture of height 1, or the 2D array texture of that height, that
  Apple's OpenCL binds for it. A dispatch with a 1D or 1D array texture bound at any of its texture
  slots, which Apple's OpenCL never binds, is `Gap::OpenClLineTexture`: no reading of it is
  documented Metal, and Macs answer differently (a Radeon Pro 5300M, macOS 26.7.1, reads the 1D
  texture's texels, an Intel UHD Graphics 630 layer 0 of an array, an M3 Max texel 0 at every
  coordinate). Test: `tests::opencl_lines`.
- A kernel of OpenCL C that calls `printf` is refused by the translator (`Unsupported` with
  `DirectCall`, naming `printf`): nothing states where its text would go. OpenCL C's functions that
  Metal's shading language has not and the translator does not know are refused by name too
  (`UnknownIntrinsic`).
- A visible-function table's words take a Shared block of their own, 64 KiB at the least, for a
  table of any size.
- On a device whose Shared type is not host-coherent, the entries of a table a command buffer reaches
  only through its resource ID are flushed where the consumer made the table in a block it names
  (`new_visible_function_table_in`) and declares that block (`CommandBuffer::declare_read_block`). A
  table in a block of its own is flushed only where the command buffer also binds it ([Shared
  memory's coherence](MEMORY.md#shared-memorys-coherence)).
- A state whose kernel the consumer compiled (`StageSource::Compiled`), and a render state's stage
  the consumer compiled, holds no linked functions and answers no handle (`function_handle` is
  `None` for every function), so its tables hold only null entries.
- Metal reads a stage-in region from its buffer (`set_stage_in_region_with_indirect_buffer`) before
  the dispatch's first thread runs, and the runtime's threads each read it: the threads of a kernel
  that writes the very region its own dispatch reads may see the words it wrote.
- A kernel that encodes plain or indexed triangle draws, plain or indexed patch draws, or dispatches
  into an indirect command buffer is built ([Indirect command buffers](INDIRECT-COMMAND-BUFFERS.md)); one that encodes
  anything else the translator refuses
  (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`).
- A threadgroup that is not whole SIMD groups of a kernel whose SIMD groups run one per subgroup
  of 32 is refused (`Gap::PartialSimdgroups`) where the kernel has no emulated-SIMD-group module:
  for a kernel the consumer compiled (`StageSource::Compiled`), and where the translator refuses
  the emulated variant. Any other failure of a variant's lowering, this one's or the
  partial-threadgroups one's, is reported as itself (`Error::Translation`, or `Gap::KernelInput`
  for an input the compute encoder does not supply). The emulated module's scratch counts in the
  dispatch's threadgroup memory (`Limit::ThreadgroupMemory`).
- On a device whose subgroups never hold 32 lanes, a kernel's SIMD groups are emulated, and its
  threadgroups hold no more of them than `maxComputeSharedMemorySize` holds of their scratch
  beside the kernel's own threadgroup memory. A dispatch past that, of a threadgroup of up to
  Metal's 1,024 threads, is refused (`Limit::ThreadgroupThreads`): on lavapipe, of 32 KiB of
  shared memory and subgroups of 8, the conformance case `compute-threadgroup-simd-scratch` runs
  256 threads and not 1,024. `ComputePipelineState::max_total_threads_per_threadgroup` answers
  the most.
- `dispatch_threads` with a grid that is not a whole number of threadgroups on some axis is
  refused (`Gap::PartialThreadgroups`) at a threadgroup that is not whole subgroups of a kernel
  that runs only whole subgroups where the translator refuses its partial-threadgroups variant on
  emulated SIMD groups (site `SimdGroups`), and for a kernel that observes its threadgroup
  partition and whose partial-threadgroups variant the translator refuses, the site naming why:
  a structure of the kernel's the variant does not take (`Structure`, its
  `PartialThreadgroupsCause`: a tile function), or another refusal of the variant's
  (`Translator`).
  [The cache directory](COMPUTE-PIPELINES.md#the-cache-directory) keeps the site with the refusal.
- A kernel whose barriers in a loop vote on its partial-threadgroups variant takes a 4-byte word
  beside its threadgroup memory in `maxComputeSharedMemorySize`, which
  `Device::max_threadgroup_memory_length` leaves room for. Where its own memory leaves no room for
  the word, as that of a kernel built for a Mac's 32,768 bytes does on a device of 32,768, the
  walk votes in a word of that memory, which it saves and restores: three workgroup barriers more a
  round of the loop, in its ragged grids alone. Where lengths the encoder sets leave none, the
  ragged grid is refused (`Limit::ThreadgroupMemory`). The device's answer does not
  count an emulated SIMD group's scratch, whose bytes vary by kernel, so a kernel at the answer
  whose SIMD groups are emulated can still pass the device's limit (`Limit::ThreadgroupMemory`).
- A kernel on emulated SIMD groups whose static threadgroup memory leaves no room for one SIMD
  group's scratch exchanges through words of that memory, which each thread saves before the
  exchange and restores after it: four workgroup barriers more an exchange than beside a scratch,
  and a load and a store more for each word a lane publishes. Of the committed profiles only
  lavapipe's and the floor's reach it in a kernel's main module, and MoltenVK's in its
  emulated-SIMD-group variant. The memory must
  hold the exchange of the device's most threads in a workgroup, and the kernel take no threadgroup
  argument and no imageblock; any other such kernel is refused (`ThreadgroupMemorySize`). Test:
  `tests::deep_threadgroups`.
- A kernel that observes its threadgroup partition makes a `VkPipeline` per threadgroup size it
  is dispatched at: the state's main pipeline at the descriptor's
  `requiredThreadsPerThreadgroup` where the kernel takes no threadgroup memory length from the
  encoder, and otherwise at a `prepare_dispatch` call or its first dispatch at that size.
- A kernel that observes its threadgroup partition runs in workgroups of its own threadgroup
  size, never in tiles. On Intel's Windows driver (101.2145) for the UHD 630, a kernel that
  touches a buffer per thread through its device address runs slower in narrow square workgroups
  than in tiles or in wide workgroups. Over a 2048x2048 grid of `RGBA16Float` texels, a kernel
  reading one texel and storing 16 bytes per thread took 7,775 µs in 16x16 workgroups, against
  3,721 µs in tiles and 3,735 µs in 128x2 workgroups; one reading 16 bytes and writing one texel
  took 6,554 µs, against 4,634 and 4,735 µs. That driver does not offer the bound form ([Bound kernel
  buffers](FLOOR.md#bound-kernel-buffers)).
- A kernel that does not observe its threadgroup partition and is not image-only runs every grid,
  one more than one deep and one a single line alike, in the tiles its regions carry, not in
  workgroups of the threadgroup size the dispatch gives: its position comes from the pushed tile
  in all three dimensions and is tested against the grid in all three. On an RX 550 (RADV, Mesa
  26.2.6), with buffers reached by address, a pipeline that held its tile as a constant took 0.83
  to 0.92 of the pushed tiles' GPU time over three grids more than one deep, and workgroups of the
  kernel's own 256x1 threadgroup 0.90 over a line of 2^20 threads.
- A dispatch of a size other than the descriptor's `requiredThreadsPerThreadgroup`, which Metal's
  validation stops, runs at the size it gives.
- A kernel past the stage bound is made only from its helper's compile ([Kernels past the stage
  bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound)). On a device with no cache directory, or whose driver writes no pipeline cache
  header (lavapipe in Mesa 26.2.4), on a driver that answers compile-required for its helper's
  cache data, and where the helper passed the consumer's cap, or its time in two device lives, it
  is refused (`Gap::StageSize`) where Metal makes it. A dispatch of it waits for the consumer's
  helper, where Metal compiles in the program's process. A kernel whose helper passed the
  consumer's time in one device life is asked of the helper once more by the next device, which
  waits up to that time again, and is refused in every life once that helper passes it too.
- A kernel past 131,072 inlined instructions whose calls merge can take longer to make than with
  one body for each shared function ([Kernels past the stage bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound), gives the figures), and
  its one body can weigh more: past the stage bound it is made from its helper's compile, where the
  other form would compile in the process. No dispatch measured is slower for it on the Iris Xe of
  RPL-P, an RX 7900 XTX or an RTX 2080.
- A kernel past 131,072 inlined instructions with a barrier, a simdgroup or quad operation or a call
  through a function pointer keeps every copy of each function that has one, and every copy of the
  others that no merge of calls takes ([Kernels past the stage bound](COMPUTE-PIPELINES.md#kernels-past-the-stage-bound)): one for each stretch
  of the program between two of these operations, and more where a loop's turns do not all call. One
  that inlines past the
  translator's instruction limit is refused (`Limit::InlinedInstructions`), and one under it can be
  refused as the kernels above are.
- On a host whose Vulkan driver is ANV, Mesa's Intel driver, a guest's kernels of entry weight
  186,065 to 424,132 are refused (`Gap::StageSize`) where Metal makes them: their helper's compile
  passes the consumer's 3 GiB cap. On the Iris Xe of RPL-P under the packaged Mesa 26.2.6, the cold
  launch of a 3D modelling program made 2 of its 8 heavy kernels (entry weights 121,523 and
  128,372, helper peaks 2,620 and 2,763 MiB) and refused 6 (186,065 to 424,132, helper peaks 3,091
  to 3,334 MiB). Each refused make returns its error to the guest's Metal call: the synchronous form
  answers nil with the error, the asynchronous forms call their handler with it. A program that
  waits for a kernel with no exit for a failed make waits forever: that program showed its first
  sample line 143 s after launch and never advanced, with no error shown, while the guest stayed
  usable. Under an 8 GiB cap, the helpers of the two heaviest (355,578 and 424,132) passed 8 GiB 34
  s and 51 s into their compiles. A Mesa 26.2.6 build that adds count prints and a heap census let
  the lighter one run on: it was past 18 GiB resident and unfinished at 840 s. The stock driver's
  time past 8 GiB is not measured. Both costs are in Mesa's Intel compiler and grow with the product
  of two of the kernel's sizes (source lines of Mesa 26.3.1). Its liveness analysis gives every
  block six bitsets over all virtual registers (`src/intel/compiler/brw/brw_analysis_liveness.cpp`,
  lines 240-247): 4,972 MiB for the heavier kernel's first dead-code pass and 9,549 MiB for its
  next. Its register allocator's interference graph holds a bit for each pair of nodes and doubles
  its node capacity once spill nodes pass it (`src/util/register_allocate.c`, lines 504-508 and
  633-639): 3,124 MiB for the lighter kernel's 228,938 nodes, then 12,498 MiB.
- A loop asks the driver nothing about unrolling unless its AIR does (`#pragma unroll`,
  `#pragma nounroll`) or the translator wrote the loop itself (`DontUnroll`), so the driver's
  choice decides, and it can differ from Metal's compiler's. RADV (Mesa 26.2.6) unrolls a
  128-iteration loop of one 16-byte device read fully. On an RX 7900 XTX, with neighbouring
  threads 976 bytes apart in a 64 KiB table, that loop took 207 to 209 µs unrolled against 105 to
  113 µs rolled; over 16 KiB and 256 KiB tables the unrolled loop was 7 to 17% faster.
- A `half` `fma` on a device with `shaderFloat16` is the device's 16-bit `Fma`
  (`PrecisionNote::NativeFma`), whichever 16-bit float controls the device offers. Vulkan
  gives `Fma` the precision of a multiply followed by an add, each rounded, where Metal's rounds
  once. KosmicKrisp (Mesa 26.3.1, an M3 Max) splits it into the two in a kernel without fast math:
  of 15,253,137 triples of finite `half`s 1,442,024 answers differ from Metal's, none in a kernel of
  fast math. An RTX 2080, a Radeon 780M, an RX 7900 XTX and an Iris Xe round every one once, and
  each step of a chain of 1,024 (driver 620.85.02 on the RTX 2080, Mesa 26.3.2 on the Radeons, Mesa
  26.2.6 on the Iris Xe). Elsewhere a `half` `fma` is the device's `float` `Fma` on the operands,
  rounded to `half`, within one `half` ulp.
- A kernel keeps the reconvergence mode (`MaximallyReconvergesKHR`, where the device lists
  `shaderMaximalReconvergence`) when one of its SIMD-group operations stands in a block the
  translator does not prove uniform for the threadgroup, as in a loop whose trip count is a count
  read from a buffer at run time less a per-thread offset. AMD's open Linux driver (AMDVLK
  2025.Q2.1, LLPC) on a Radeon 780M runs such kernels slower with the mode than the same modules
  without it. Mesa's RADV (26.2.6) on the same chip runs the session below in the same compute time
  with the mode on such kernels alone as with it on every kernel (21.05 s against 21.03 s and
  21.06 s to frame 349). In one recorded session on that card, five kernels of that shape keep the
  mode. Under AMDVLK the play's compute GPU time to frame 349 was 59.22 s, 5.8% above the 55.98 s of
  the same play with the mode removed from every kernel, a measurement and not a form the runtime
  has. In one span of that play, where the five took 4.40 s timed per dispatch with the same five
  modules, compute was 11.67 s against 9.03 s without the mode. Test: the translator's
  `tests::engine_reconvergence_together::a_shuffle_outside_uniform_control_flow_keeps_the_mode`.
- AMD's open Linux driver (AMDVLK 2025.Q2.1, LLPC) on a Radeon 780M may compile a kernel whose
  thread-local array of 256 or 512 bytes is indexed at run time with that array in scratch memory,
  where Mesa's RADV (26.2.6) on the same chip keeps it in registers. In one recorded session on
  that card, one kernel's module came to 148 VGPRs, 528 bytes of scratch and 512 scratch
  instructions under AMDVLK, against 224 VGPRs and no scratch under RADV. Per dispatch, the kernel's
  states that AMDVLK compiled with scratch ran 2 to 9 times as long as under RADV, and those it
  compiled without scratch ran at 0.86 to 0.93 times. The array's storage class does not change it:
  the same modules with every such array a `Function` variable instead of a `Private` one compiled
  to the same registers and scratch. Neither the array's size nor the module's register count
  separates the modules AMDVLK spills from those it does not: a module holding the same 512-byte
  array, all eight of its access chains indexed at run time, compiled to 174 VGPRs and no scratch.
