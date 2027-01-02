# Documentation

One subject a page. Each crate's rustdoc documents its public items
(`cargo doc --workspace --all-features --open`).

## The translator

| Page | Read it when |
|---|---|
| [API.md](API.md) | You use the translator's API: devices, libraries, pipelines, binding, caching, errors |
| [C-API.md](C-API.md) | You call the translator from C, C++ or another language: the package, its rules, a first program |
| [C-API-COVERAGE.md](C-API-COVERAGE.md) | You ask what the C interface does not reach (generated) |
| [The command line](COMMAND-LINE.md) | You compile from a shell: the options, exit codes and repro bundles of `metal2vulkan` |
| [What a compile makes of the code](FORMS.md) | You ask which form a compile takes for a device, and which compute features it compiles |
| [Precision notes](PRECISION-NOTES.md) | You ask where an answer may differ from Metal's, and by how much |
| [Accepted differences](ACCEPTED-DIFFERENCES.md) | You ask where the runtime answers otherwise than Metal on purpose |
| [HOWTO.md](HOWTO.md) | You integrate: tools, caching, failures, isolation, the runtime's shader cache |
| [RESOURCE-ID.md](RESOURCE-ID.md) | You compute a texture's or sampler's `gpuResourceID` on the guest's side |
| [ARCHITECTURE.md](ARCHITECTURE.md) | You change the translator |

Precision notes and accepted differences cover the runtime too.

## The runtime

| Page | Read it when |
|---|---|
| [The runtime's device and the consumer's part](runtime/DEVICE.md) | You make a device, end one, or ask what the consumer implements itself |
| [Floor](runtime/FLOOR.md) | You ask whether a Vulkan device is enough, and what its answers choose |
| [Memory blocks and buffers](runtime/MEMORY.md) | You take memory and make buffers in it |
| [Memory shared with other APIs](runtime/SHARED-WITH-OTHERS.md) | You import memory, or hand memory or a surface to another API |
| [Known gaps of memory blocks](runtime/MEMORY-GAPS.md) | What memory, imports and exports do otherwise than Metal, or cost |
| [Set 1 and index grants](runtime/SET-1.md) | You ask how shaders reach textures and samplers by index |
| [Textures and samplers](runtime/TEXTURES.md) | You make textures, views and sampler states |
| [Known gaps of textures](runtime/TEXTURE-GAPS.md) | What textures do otherwise than Metal, or cost |
| [Queues, command buffers and events](runtime/QUEUES.md) | You commit work, wait for it, or end the process; its known gaps |
| [Compute encoders](runtime/COMPUTE-ENCODERS.md) | You encode dispatches |
| [Blit encoders](runtime/BLIT-ENCODERS.md) | You copy and fill; its known gaps |
| [Compute pipeline states](runtime/COMPUTE-PIPELINES.md) | You make compute pipelines, or keep a cache directory |
| [Known gaps of pipeline states](runtime/COMPUTE-PIPELINE-GAPS.md) | What compute pipelines do otherwise than Metal, or cost |
| [Render pipeline states](runtime/RENDER-PIPELINES.md) | You make render pipelines; their known gaps |
| [Render encoders](runtime/RENDER-ENCODERS.md) | You encode passes and draws |
| [Known gaps of render encoders](runtime/RENDER-ENCODER-GAPS.md) | What passes and draws do otherwise than Metal, or cost |
| [Indirect command buffers](runtime/INDIRECT-COMMAND-BUFFERS.md) | You encode commands into indirect command buffers; their known gaps |
| [Presenting](runtime/PRESENTING.md) | You present drawables; its known gaps |

## What is covered, and how it is checked

| Page | Read it when |
|---|---|
| [METAL-COVERAGE.md](METAL-COVERAGE.md) | You ask whether a Metal API item is covered (generated) |
| [REFUSALS.md](REFUSALS.md) | You ask what Metal accepts that the code refuses (generated) |
| [The conformance suite](CONFORMANCE.md) | You replay Metal's recorded answers, or read the known-gaps ledger |
| [The case set](CONFORMANCE-CASES.md) | You ask what the conformance suite compares |
| [CONFORMANCE-COVERAGE.md](CONFORMANCE-COVERAGE.md) | You ask which Metal items the conformance suite compares with Metal (generated) |
| [VALIDATION.md](VALIDATION.md) | You check behavior against Metal |
| [REPLAY-STREAM.md](REPLAY-STREAM.md) | You write or read a recorded stream of a program's Metal calls |
