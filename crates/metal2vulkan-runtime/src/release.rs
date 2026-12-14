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

use crate::command::DeviceLoss;
use crate::counters::Metric;
use crate::device::{lock, Core};
use crate::handed::{Aliases, Handed};
use ash::vk;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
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

/// A new sync file that signals once both `first` and `second` have.
fn merge(first: &OwnedFd, second: &OwnedFd) -> io::Result<OwnedFd> {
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
    /// merged. Err: the merge's, with the pending one kept.
    pub(crate) fn hold(&self, file: OwnedFd) -> io::Result<bool> {
        let mut pending = lock(&self.file);
        match pending.take() {
            None => {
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
}

/// A new binary semaphore with `file` imported into it, temporarily: the import owns the file
/// once it succeeds, and the file is closed where it fails. Err: the failed call and its result.
fn import(
    core: &Core,
    sync_files: &ash::khr::external_semaphore_fd::Device,
    file: OwnedFd,
) -> Result<vk::Semaphore, (&'static str, vk::Result)> {
    let device = &core.device;
    // SAFETY: the device is live.
    let semaphore = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
        .map_err(|result| ("vkCreateSemaphore", result))?;
    let raw = file.into_raw_fd();
    let info = vk::ImportSemaphoreFdInfoKHR::default()
        .semaphore(semaphore)
        .flags(vk::SemaphoreImportFlags::TEMPORARY)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
        .fd(raw);
    // SAFETY: the semaphore is new and unused; the device imports sync files into binary
    // semaphores (`Exports::sync_file`); a successful import owns the fd.
    match unsafe { sync_files.import_semaphore_fd(&info) } {
        Ok(()) => Ok(semaphore),
        Err(result) => {
            // SAFETY: the failed import left the fd ours; the semaphore is unused.
            unsafe {
                drop(OwnedFd::from_raw_fd(raw));
                device.destroy_semaphore(semaphore, None);
            }
            Err(("vkImportSemaphoreFdKHR", result))
        }
    }
}

/// Whether `file` is a sync file, as the kernel answers: its merge with itself, a new sync file
/// closed at once. A semaphore's import of an fd that is not a sync file is invalid
/// (`VUID-VkImportSemaphoreFdInfoKHR-fd-01544`), so the call that takes one asks this first. Err:
/// the kernel's, for a file that is not one.
pub(crate) fn check(file: &OwnedFd) -> io::Result<()> {
    merge(file, file).map(drop)
}

/// The semaphores a part's acquire of `handed` waits for: one for each surface among them whose
/// release point is pending and that no earlier part of the submission waited for (`waited`, the
/// surfaces waited for so far), its sync file taken and imported, each counted in
/// [`Metric::SurfaceReleaseWaits`]. Err: a failed call, which loses the device; the semaphores
/// made before it are destroyed.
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
            Err((call, result)) => {
                destroy(core, &semaphores);
                return Err(DeviceLoss::of(call)(result));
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
