//! The Function storage a thread holds correctly: [`ProfileFields::function_storage`].
//!
//! A thread's private memory, its `alloca`s (a recursion's call stack among them) and the constants
//! its module holds as `Private` variables, is storage a driver backs with scratch memory. No
//! Vulkan property states how much of it a thread holds, and past it a driver can answer wrongly or
//! hang with no error: measured, the Radeon 780M and the RX 7900 XTX under RADV over 4096 threads
//! at 128 KiB a thread, the Iris Xe under ANV at 48 KiB, the RTX 5080 at 48 KiB and the RTX 3090 at
//! 192 KiB (both Xid 109).
//!
//! Every device holds [`FLOOR`], 16 KiB a thread: half the least any measured device held
//! (32 KiB), and below every size any of them failed at (48 KiB and up). Private memory within it
//! is taken as held on every device, and records nothing. Past it a function of a render
//! pipeline (vertex, fragment, object or mesh) runs up to [`METAL`], 192 KiB a thread, the most a Metal device was measured to hold, and
//! records `PrecisionNote::FunctionStorageAssumed`: past the floor it rests on no measurement, and
//! a driver that holds less can answer wrongly or hang the GPU, as the RTX 5080 at 48 KiB and the
//! RTX 3090 at 192 KiB hung when probed. A kernel without a call stack past the floor keeps the
//! private memory a run-time index reaches in device memory the runtime owns, one slot a thread
//! (`memory::plan::ArenaLayout::device`, `RuntimeFact::PrivateArena`), and what is left is held to
//! the floor. A function's constants of 4 KiB or more together (`memory::blob::PIPELINE_BYTES`) are
//! the pipeline's data in every stage, read at a pushed address
//! (`memory::plan::ConstantBlob::device`), and no private memory. A kernel with a call stack past
//! the floor is refused, as are a tile function past it, and a function of a render pipeline past
//! [`METAL`]: typed (`Unsupported{PrivateMemory}`, or
//! `Unsupported{Recursion}` for a stage with a call stack, needing
//! `VkLimit::FunctionStorageBytesPerThread`).
//!
//! [`ProfileFields::function_storage`]: crate::device::profile::ProfileFields::function_storage

use crate::pipeline::sym::Stage;

const KIB: u64 = 1024;

/// The Function storage every device holds, a thread: 16 KiB (the module docs).
pub(crate) const FLOOR: u64 = 16 * KIB;

/// The most Function storage a thread was measured to hold on Metal: the Apple M3 Max and M4 hold
/// 192 KiB and refuse 256 KiB at pipeline creation. A function of a render pipeline may keep
/// this much, past [`FLOOR`] with `PrecisionNote::FunctionStorageAssumed` (the module docs).
pub(crate) const METAL: u64 = 192 * KIB;

/// The private memory a thread of a `stage` function may keep on a device whose threads hold
/// `storage` bytes: those, but [`METAL`] for a function of a render pipeline, which past [`FLOOR`]
/// rests on no measurement (the module docs).
pub(crate) fn ceiling(storage: u64, stage: Stage) -> u64 {
    match stage {
        Stage::Vertex | Stage::Fragment | Stage::Object | Stage::Mesh => METAL,
        Stage::Kernel => storage,
    }
}
