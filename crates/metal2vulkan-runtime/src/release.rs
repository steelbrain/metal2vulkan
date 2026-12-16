//! The other API's release points of an exported surface, on Linux
//! ([`Surface::wait_for_release`](crate::Surface::wait_for_release)): a sync file the consumer
//! hands over, held by the surface's [`Aliases`] until a part of a `vkQueueSubmit2` hands the
//! surface's memory over, whose acquire then waits for it on the GPU.
//!
//! A part's acquire of the surface's memory is a command buffer of the runtime's own at the
//! part's head (`crate::handed`), which starts a submit info of its own where it waits
//! (`crate::submit::infos`). The sync file is imported into a new binary semaphore, temporarily,
//! as Vulkan requires of a sync file (`VUID-VkImportSemaphoreFdInfoKHR-handleType-07307`), and that
//! submit info waits for it at every stage. Its second synchronization scope holds the acquire,
//! whose barrier orders every later command after it: every command of the part, and of the
//! parts after it, runs after the release point. The semaphore is destroyed once the upload that
//! waits for it retires (`crate::complete::Recycle`).
//!
//! A second sync file before a part takes the first merges with it into one, by the kernel's
//! `SYNC_IOC_MERGE`, whose interface the runtime states below: one sync file signals once both
//! have.
//!
//! A sync file taken is never dropped on a live device. Its semaphore waits in the submit info
//! its acquire starts, which a retry of the `vkQueueSubmit2` short of memory submits again and a
//! withdrawal keeps (`crate::submit::withdraw` keeps every staged entry with waits); every other
//! failure of the submission's calls, and a failed hand-over, is the device's loss, after which
//! no part runs. The import itself, where a call answers out of memory, is made once more after a
//! free of the pool's idle allocations, as a recording is (`crate::record::retried`), the file
//! kept for it.

use crate::command::DeviceLoss;
use crate::counters::Metric;
use crate::device::{lock, Core};
use crate::error::Error;
use crate::handed::{Aliases, Handed};
use ash::vk;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::sync::{Arc, Mutex};

/// The argument of the kernel's `SYNC_IOC_MERGE` on a sync file, 48 bytes as the kernel's UAPI
/// lays it out: the new sync file's name, 32 bytes from 0; the second sync file's fd, an `i32` at
/// 32; the new sync file's fd, an `i32` at 36, which the kernel writes; and two `u32` at 40 and 44
/// that the kernel requires to be zero.
type Merge = [u8; 48];

/// Where [`Merge`] holds the second sync file's fd and the new one's.
const SECOND: usize = 32;
const MERGED: usize = 36;

/// `SYNC_IOC_MERGE`: the sync file ioctls' type `'>'`, number 3, reading and writing a
/// [`Merge`].
const SYNC_IOC_MERGE: libc::Ioctl = libc::_IOWR::<Merge>(b'>' as u32, 3);

/// For the device tests: the kernel merges asked so far, in this process ([`merge`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) static MERGE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A new sync file that signals once both `first` and `second` have. Err: the kernel's, as for a
/// `second` that is not a sync file.
fn merge(first: &OwnedFd, second: &OwnedFd) -> io::Result<OwnedFd> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    MERGE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut data: Merge = [0; 48];
    let name = b"metal2vulkan release";
    data[..name.len()].copy_from_slice(name);
    data[SECOND..SECOND + 4].copy_from_slice(&second.as_raw_fd().to_ne_bytes());
    data[MERGED..MERGED + 4].copy_from_slice(&(-1i32).to_ne_bytes());
    // SAFETY: both fds are open; the kernel reads and writes the 48 bytes, laid out as it takes
    // them.
    let result = unsafe { libc::ioctl(first.as_raw_fd(), SYNC_IOC_MERGE, data.as_mut_ptr()) };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut merged = [0; 4];
    merged.copy_from_slice(&data[MERGED..MERGED + 4]);
    // SAFETY: the kernel made the fd for this call; no one else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(i32::from_ne_bytes(merged)) })
}

/// A surface's pending release point: the sync file the next part that hands its memory over
/// waits for, `None` where none is pending.
#[derive(Default)]
pub(crate) struct Pending {
    file: Mutex<Option<OwnedFd>>,
}

impl Pending {
    /// Holds `file` as the release point, merged with the one pending where one is: whether it
    /// merged. A file that is not a sync file is refused by one kernel call either way: with none
    /// pending, by its merge with itself ([`check`]); with one pending, by the merge, which takes
    /// only sync files. Err: the kernel's, with the pending one kept.
    pub(crate) fn hold(&self, file: OwnedFd) -> io::Result<bool> {
        let mut pending = lock(&self.file);
        match pending.take() {
            None => {
                check(&file)?;
                *pending = Some(file);
                Ok(false)
            }
            Some(first) => match merge(&first, &file) {
                Ok(merged) => {
                    *pending = Some(merged);
                    Ok(true)
                }
                Err(error) => {
                    *pending = Some(first);
                    Err(error)
                }
            },
        }
    }

    /// The pending sync file, taken.
    fn take(&self) -> Option<OwnedFd> {
        lock(&self.file).take()
    }

    /// For the device tests: whether a sync file is pending.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn pending(&self) -> bool {
        lock(&self.file).is_some()
    }
}

/// A new binary semaphore with `file` imported into it, temporarily. Where a call answers out of
/// host or device memory, the block-maker thread frees its idle allocations and the import is made
/// once more, from a new semaphore (`crate::record::retried`, counted in
/// [`Metric::RecordRetries`]); the file stays the runtime's until an import succeeds, which then
/// owns it, and is closed where none does. Err: the loss of the call that failed last.
fn import(
    core: &Core,
    sync_files: &ash::khr::external_semaphore_fd::Device,
    file: OwnedFd,
) -> Result<vk::Semaphore, DeviceLoss> {
    let semaphore = crate::record::retried(core, || attempt(core, sync_files, file.as_raw_fd()))?;
    // The import owns the fd now (`vkImportSemaphoreFdKHR`).
    let _ = file.into_raw_fd();
    Ok(semaphore)
}

/// One import of the sync file `raw` into a new binary semaphore, temporarily: the semaphore, or
/// the failed call, with the semaphore destroyed and the fd still the caller's. For the device
/// tests, the import fails out of host memory in place of the driver's call while
/// `Core::fail_sync_file_imports` takes one.
fn attempt(
    core: &Core,
    sync_files: &ash::khr::external_semaphore_fd::Device,
    raw: RawFd,
) -> Result<vk::Semaphore, Error> {
    let device = &core.device;
    // SAFETY: the device is live.
    let semaphore = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
        .map_err(|result| Error::Vulkan {
        call: "vkCreateSemaphore",
        result,
    })?;
    let info = vk::ImportSemaphoreFdInfoKHR::default()
        .semaphore(semaphore)
        .flags(vk::SemaphoreImportFlags::TEMPORARY)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
        .fd(raw);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if crate::record::fails(&core.fail_sync_file_imports) {
        // SAFETY: the semaphore is unused.
        unsafe { device.destroy_semaphore(semaphore, None) };
        return Err(Error::Vulkan {
            call: "vkImportSemaphoreFdKHR",
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        });
    }
    // SAFETY: the semaphore is new and unused; the device imports sync files into binary
    // semaphores (`Exports::sync_file`); a successful import owns the fd, and a failed one leaves
    // it the caller's.
    let imported = unsafe { sync_files.import_semaphore_fd(&info) };
    imported.map(|()| semaphore).map_err(|result| {
        // SAFETY: the semaphore is unused.
        unsafe { device.destroy_semaphore(semaphore, None) };
        Error::Vulkan {
            call: "vkImportSemaphoreFdKHR",
            result,
        }
    })
}

/// Whether `file` is a sync file, as the kernel answers: its merge with itself, a new sync file
/// closed at once. A semaphore's import of an fd that is not a sync file is invalid
/// (`VUID-VkImportSemaphoreFdInfoKHR-fd-01544`), so a file held with none pending is asked this
/// first ([`Pending::hold`]). Err: the kernel's, for a file that is not one.
fn check(file: &OwnedFd) -> io::Result<()> {
    merge(file, file).map(drop)
}

/// The semaphores a part's acquire of `handed` waits for: one for each surface among them whose
/// release point is pending and that no earlier part of the submission waited for (`waited`, the
/// surfaces waited for so far), its sync file taken and imported, each counted in
/// [`Metric::SurfaceReleaseWaits`]. Err: an import whose call failed other than out of memory,
/// or failed again after its retry ([`import`]), which loses the device; the semaphores made
/// before it are destroyed.
pub(crate) fn waits(
    core: &Core,
    handed: &[Handed],
    waited: &mut Vec<Arc<Aliases>>,
) -> Result<Vec<vk::Semaphore>, DeviceLoss> {
    let mut semaphores = Vec::new();
    // No release point is pending on a device that imports no sync file: the call that gives one
    // refuses there.
    let Some(sync_files) = core.exports.sync_file.as_ref() else {
        return Ok(semaphores);
    };
    for item in handed {
        let Some(aliases) = item.aliases() else {
            continue;
        };
        if waited.iter().any(|seen| Arc::ptr_eq(seen, aliases)) {
            continue;
        }
        waited.push(Arc::clone(aliases));
        let Some(file) = aliases.release.take() else {
            continue;
        };
        match import(core, sync_files, file) {
            Ok(semaphore) => {
                semaphores.push(semaphore);
                core.counters.count(Metric::SurfaceReleaseWaits);
            }
            Err(loss) => {
                destroy(core, &semaphores);
                return Err(loss);
            }
        }
    }
    Ok(semaphores)
}

/// Destroys `semaphores`, whose waits have completed or were never submitted.
pub(crate) fn destroy(core: &Core, semaphores: &[vk::Semaphore]) {
    for &semaphore in semaphores {
        // SAFETY: the caller's.
        unsafe { core.device.destroy_semaphore(semaphore, None) };
    }
}
