//! Every read the runtime makes of memory the GPU writes. A guest shader holds raw device
//! addresses, so any value read here may be forged. Each function bounds what its value can
//! decide to the reading command buffer's own guest-visible results: it never fails, stalls or
//! ends anything else, and never indexes host memory with the value. A rule test holds every such
//! read to this module, and docs/runtime/QUEUES.md lists the sites.

use std::ptr::NonNull;

use ash::vk;

/// A completed command buffer's two timestamps, from its pair in the device's pools; None where
/// the driver does not report both available, so the command buffer's GPU times stay 0.
///
/// The read does not wait (no `VK_QUERY_RESULT_WAIT_BIT`). A submission the device cancelled at a
/// reset may still signal its progress value having run nothing, its queries never made
/// available: a waiting read of them runs until the driver gives up (RADV: twice the kernel's
/// 60 s compute timeout), and the read without the wait reports no times at once
/// ("`vkGetQueryPoolResults` may return `VK_NOT_READY` if there are queries in the unavailable
/// state").
///
/// The caller reads a pair only once a host wait of the completion thread has seen its submission's
/// progress value (with one value pending, a wait with a timeout of 0 on it; with more, that wait
/// on the value the counter read found). The read has no wait bit, and Vulkan defines a dependency
/// on the timestamp writes only for a read with `VK_QUERY_RESULT_WAIT_BIT`: the signal says nothing
/// about the queries' availability, so a pair can read as not available though its submission ran,
/// as from a driver that makes timestamps available only after the signal (MoltenVK 1.4.2 on an M3
/// Max did, for most command buffers; it is below the floor). Such a pair leaves the GPU times 0
/// with no other sign, so the caller counts each pair that reads as not available
/// (`Metrics::stamps_not_available`): every play reports the count, and every device test holds it
/// at 0 on a device not lost.
///
/// Bound: the values only decide that command buffer's `GPUStartTime`, through arithmetic defined
/// for every value that gives a time no later than its `GPUEndTime`.
///
/// # Safety
///
/// `pool` is a timestamp pool of `device` with the queries `first`, `first + 1` and `ahead`, none of
/// which another thread resets while it reads.
pub(crate) unsafe fn timestamps(
    device: &ash::Device,
    pool: vk::QueryPool,
    first: u32,
    ahead: Option<u32>,
) -> Option<(u64, u64)> {
    let read = |first, values: &mut [u64]| {
        // SAFETY: by the caller; `values` holds a 64-bit result of each query.
        unsafe { device.get_query_pool_results(pool, first, values, vk::QueryResultFlags::TYPE_64) }
    };
    let (mut pair, mut start) = ([0; 2], [0]);
    read(first, &mut pair).ok()?;
    match ahead {
        Some(query) => read(query, &mut start).ok()?,
        None => start = [pair[0]],
    }
    Some((start[0], pair[1]))
}

/// Whether the start and the end timestamp of a command buffer in flight at a loss are written, from
/// its pair in the device's pools, as the driver reports their queries available
/// (`crate::GpuProgress`). The copies that went ahead of its first segment count as its start,
/// where it has any (`ahead`).
///
/// The read does not wait, and takes no value: a query of a command buffer in flight was reset
/// before its submission, so it is available only once that submission wrote it. A driver may
/// refuse any call on a device it knows lost (RADV, ANV and NVK of Mesa 26.3.2 do,
/// `VK_ERROR_DEVICE_LOST`). Lavapipe's call waits for the device to be idle.
///
/// Err: the driver's answer, where it gave none of them.
///
/// Bound: the answer only decides what the loss's record says of that command buffer.
///
/// # Safety
///
/// `pool` is a timestamp pool of `device` with the queries `first`, `first + 1` and `ahead`, none of
/// which another thread resets while it reads.
pub(crate) unsafe fn written(
    device: &ash::Device,
    pool: vk::QueryPool,
    first: u32,
    ahead: Option<u32>,
) -> Result<(bool, bool), vk::Result> {
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
    let read = |first, queries: &mut [[u64; 2]]| {
        // SAFETY: by the caller; `queries` holds a 64-bit result of each query and its
        // availability.
        match unsafe { device.get_query_pool_results(pool, first, queries, flags) } {
            Ok(()) | Err(vk::Result::NOT_READY) => Ok(()),
            Err(result) => Err(result),
        }
    };
    let (mut pair, mut copies) = ([[0; 2]; 2], [[0; 2]]);
    read(first, &mut pair)?;
    if let Some(query) = ahead {
        read(query, &mut copies)?;
    }
    let [start, end] = pair.map(|[_, available]| available != 0);
    Ok((start || copies[0][1] != 0, end))
}

/// Reads the byte `first`, the first of an allocation's memory, so that a kernel driver which gathers
/// the memory's pages at its first use does so now ([`crate::memory::gather`]). The read waits while
/// the driver gathers them, and for no work of the device.
///
/// Bound: the value is dropped here and decides nothing.
///
/// # Safety
///
/// `first` maps a byte of the memory until this returns.
pub(crate) unsafe fn touched(first: NonNull<u8>) {
    // SAFETY: by the caller.
    unsafe { first.read_volatile() };
}

/// Copies `runs` (each an offset in `bytes`, one in `staging`, and a length) from a span of the
/// staging region the GPU copied a texture's bytes into, for `Texture::get_bytes`.
///
/// Bound: the bytes only reach the caller's buffer as the texture's bytes; the offsets and the
/// length come from the call's checked region, never from the bytes, and the read does not wait.
///
/// # Safety
///
/// `staging` maps each run's staging offset plus its length, the copy into it completed and its
/// writes are visible to the host, and each run's offset plus its length lies in `bytes`.
pub(crate) unsafe fn texels(
    staging: *const u8,
    bytes: &mut [u8],
    runs: impl Iterator<Item = (usize, usize, usize)>,
) {
    for (to, from, len) in runs {
        // SAFETY: by the caller.
        unsafe {
            staging
                .add(from)
                .copy_to_nonoverlapping(bytes.as_mut_ptr().add(to), len)
        };
    }
}

/// The records of an indirect command buffer's dispatches, as the copy of them that an execution
/// made before it runs the commands left them (`crate::deferred`).
///
/// Bound: a command's state is only looked up among the pipeline states the device keeps for kernels
/// to name, and its threadgroup's size and memory lengths are checked against that state's and the
/// device's limits, as an encoder's own are, before a pipeline is made for them, of which a kernel
/// keeps a bounded number. They decide what that command of the reading command buffer runs: nothing
/// where it names no state or a size Metal takes of none, and where the device runs none such, the
/// execution alone is refused.
///
/// # Safety
///
/// `records` maps `length` bytes for as long as the answer is used, the copy into them completed and
/// its writes are visible to the host, and nothing writes them again meanwhile.
pub(crate) unsafe fn dispatch_records<'a>(records: NonNull<u8>, length: usize) -> &'a [u8] {
    // SAFETY: by the caller.
    unsafe { std::slice::from_raw_parts(records.as_ptr(), length) }
}

/// The words that name the pipeline states of an indirect command buffer's commands, or its records
/// whole, as the copy of them that a pass made before it executes the commands left them
/// (`crate::render_encoder::chosen_states`).
///
/// Bound: a word is only looked up among the pipeline states the device keeps for functions to name,
/// and decides which of them one command of the reading command buffer draws with: of none, the
/// command draws nothing, and one that no draw of the pass takes refuses that execution alone. A
/// record's primitive type is one of Metal's, and the address, count and type of its indices are
/// only looked up among the device's buffers in use: where one holds them all, that one command's
/// draw reads them there, and else it draws nothing.
///
/// # Safety
///
/// `words` maps `length` bytes for as long as the answer is used, the copy into them completed and
/// its writes are visible to the host, and nothing writes them again meanwhile.
pub(crate) unsafe fn render_records<'a>(words: NonNull<u8>, length: usize) -> &'a [u8] {
    // SAFETY: by the caller.
    unsafe { std::slice::from_raw_parts(words.as_ptr(), length) }
}
