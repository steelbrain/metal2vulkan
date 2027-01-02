//! Whether the directory the consumer names for the caches ([`DeviceOptions::pipeline_cache_dir`])
//! is the user's own: what a file of it holds goes to the driver as a compiled pipeline or to the
//! device as a shader, so one another user can put a file in is not used.
//!
//! The directory is looked at once, as the device is made, through one open handle, a symbolic link
//! followed. Windows' rights are inherited from the directory above and are left as they are.
//!
//! Not held: who can write to the directories above it. Where others can, and no sticky bit keeps
//! them off what is not theirs, they can put another directory in this one's place after the look,
//! as the caches open their files by path.
//!
//! [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir

use std::fmt;
#[cfg(unix)]
use std::fs::{self, DirBuilder, File, Permissions};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

/// No Metal counterpart: why a device keeps nothing in the directory
/// [`DeviceOptions::pipeline_cache_dir`](crate::DeviceOptions::pipeline_cache_dir) names
/// ([`Device::cache_dir_unused`](crate::Device::cache_dir_unused)). Its text is one line for the
/// consumer's log.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheDirUnused {
    /// It belongs to another user, root included: one that a program run by `sudo` made in
    /// its caller's home takes no file of the caller's own programs.
    OtherOwner {
        /// The user the directory belongs to.
        owner: u32,
        /// The user this process runs as.
        user: u32,
    },
    /// It is this process's user's, other users can write to it, and its sticky bit marks it as
    /// shared, as `/tmp`'s does for root, so it is not closed to them.
    OthersWrite {
        /// Its permission bits.
        mode: u32,
    },
}

impl fmt::Display for CacheDirUnused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cost = "each start compiles every shader again";
        let name = |user: u32| match user {
            0 => "root".to_owned(),
            user => format!("user {user}"),
        };
        match self {
            CacheDirUnused::OtherOwner { owner, user } => write!(
                f,
                "the shader cache directory is not used, and {cost}: it belongs to {}, and this \
                 process runs as {}",
                name(*owner),
                name(*user)
            ),
            CacheDirUnused::OthersWrite { mode } => write!(
                f,
                "the shader cache directory is not used, and {cost}: other users can write to it \
                 (mode {mode:o}), and it is marked as shared"
            ),
        }
    }
}

/// Makes the directory `dir` where it is missing, for this user alone, and says whether the device
/// may use it. Where it is this user's and open to others, it is closed to them first.
#[cfg(unix)]
pub(crate) fn admit(dir: &Path) -> Result<(), CacheDirUnused> {
    // SAFETY: `geteuid` takes nothing and always succeeds.
    admit_as(dir, unsafe { libc::geteuid() })
}

/// As [`admit`], for a process of user `user`.
#[cfg(unix)]
pub(crate) fn admit_as(dir: &Path, user: u32) -> Result<(), CacheDirUnused> {
    let _ = (DirBuilder::new().recursive(true).mode(OWNER)).create(dir);
    let directory = (File::options().read(true))
        .custom_flags(libc::O_DIRECTORY)
        .open(dir)
        .ok();
    // A directory this process may not list may still give it a file by name.
    let meta = match &directory {
        Some(directory) => directory.metadata(),
        None => fs::metadata(dir),
    };
    // What is not there keeps nothing and gives nothing: each lookup in it is a miss.
    let Ok(meta) = meta else {
        return Ok(());
    };
    let mode = meta.mode() & 0o7777;
    let close = judge(meta.uid(), mode, user)?;
    if let (true, Some(directory)) = (close, directory) {
        // A file system that keeps permissions gives a directory's owner this change. One that
        // refuses it, or takes it and shows the mode of before, keeps none: its modes say nothing
        // of who can write, and each file of it shows the one user it was mounted for.
        let _ = directory.set_permissions(Permissions::from_mode(mode & OWNER));
    }
    Ok(())
}

/// Whether a process of user `user` is to close a directory of user `owner` and of permission bits
/// `mode` to the other users before it uses it, or why it does not use it.
#[cfg(unix)]
pub(crate) fn judge(owner: u32, mode: u32, user: u32) -> Result<bool, CacheDirUnused> {
    if owner != user {
        return Err(CacheDirUnused::OtherOwner { owner, user });
    }
    if mode & OTHERS_WRITE != 0 && mode & SHARED != 0 {
        return Err(CacheDirUnused::OthersWrite { mode });
    }
    Ok(mode & OTHERS != 0)
}

/// Windows: the rights are the directory's above it.
#[cfg(not(unix))]
pub(crate) fn admit(_dir: &Path) -> Result<(), CacheDirUnused> {
    Ok(())
}

/// The permission bits of a directory's owner, of everybody else, of everybody else's writes, and
/// the sticky bit.
#[cfg(unix)]
const OWNER: u32 = 0o700;
#[cfg(unix)]
const OTHERS: u32 = 0o077;
#[cfg(unix)]
const OTHERS_WRITE: u32 = 0o022;
#[cfg(unix)]
const SHARED: u32 = 0o1000;
