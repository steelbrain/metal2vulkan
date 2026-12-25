# regen-opencl-fixtures

Compiles the owned OpenCL C kernels in `crates/metal2vulkan-validation/fixtures/public/opencl/*.cl`
with the compiler Metal runs for Apple's OpenCL and writes each one's module, `<name>.ll`, beside
its source. CPU only; nothing runs on a GPU. It needs a Mac, for `newLibraryWithSource:options:error:`
with the private compile option `sourceLanguage` 1 is that compiler's one entry, and `llvm-dis` of
the LLVM the other fixtures pin.

The conformance suite's `opencl_kernels` cases read both files: Metal's side compiles the `.cl`, and
the runtime's side reads the module.
