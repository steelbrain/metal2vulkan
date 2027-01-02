//! The folder the caches lie in, as the device finds it: made for this user alone, closed to the
//! others where it is this user's and open to them, its files kept, and not used where it is another
//! user's or shared.

use crate::cache_folder::{admit, admit_as, judge, CacheDirUnused};
use std::fs::{self, Permissions};
use std::os::unix::fs::{chown, symlink, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// A folder of its own under the OS temp dir, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("m2v-rt-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).expect("the folder");
        Scratch(dir)
    }

    /// A folder in it of permission bits `mode` that holds one file.
    fn folder(&self, mode: u32) -> PathBuf {
        let dir = self.0.join("cache");
        fs::create_dir(&dir).expect("the folder");
        fs::write(dir.join("state"), b"kept").expect("the file");
        set_mode(&dir, mode);
        dir
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn set_mode(dir: &Path, mode: u32) {
    fs::set_permissions(dir, Permissions::from_mode(mode)).expect("the mode");
}

fn mode(dir: &Path) -> u32 {
    fs::metadata(dir).expect("the folder").mode() & 0o7777
}

/// What the device finds at `path`, where `dir` is the folder there, given to another user: by its
/// owner where this process is root, and by a process of another number where it is not.
fn another_users(path: &Path, dir: &Path) -> Result<(), CacheDirUnused> {
    let user = fs::metadata(dir).expect("the folder").uid();
    if user != 0 {
        return admit_as(path, user + 1);
    }
    chown(dir, Some(1), None).expect("the owner");
    admit(path)
}

#[test]
fn a_missing_folder_is_made_for_its_user_alone() {
    let scratch = Scratch::new("folder-missing");
    let dir = scratch.0.join("a/b");
    assert_eq!(admit(&dir), Ok(()));
    assert_eq!(mode(&dir), 0o700);
}

/// What a umask of 002 or 022 leaves, and a folder its user may only read.
#[test]
fn a_users_own_folder_is_closed_to_the_others_and_keeps_its_files() {
    for (was, is) in [
        (0o775, 0o700),
        (0o755, 0o700),
        (0o777, 0o700),
        (0o555, 0o500),
    ] {
        let scratch = Scratch::new(&format!("folder-own-{was:o}"));
        let dir = scratch.folder(was);
        assert_eq!(admit(&dir), Ok(()), "{was:o}");
        assert_eq!(mode(&dir), is, "{was:o}");
        assert_eq!(fs::read(dir.join("state")).expect("the file"), b"kept");
        set_mode(&dir, 0o700);
    }
}

#[test]
fn another_users_folder_is_not_used_and_not_changed() {
    for open in [0o755, 0o711, 0o777] {
        let scratch = Scratch::new(&format!("folder-other-{open:o}"));
        let dir = scratch.folder(open);
        let unused = another_users(&dir, &dir).expect_err("another user's");
        assert!(matches!(unused, CacheDirUnused::OtherOwner { owner, user } if owner != user));
        assert_eq!(mode(&dir), open);
    }
}

/// The system's own shared folder, for a plain user and for root.
#[test]
fn the_systems_shared_folder_is_not_used_and_not_changed() {
    let shared = Path::new("/tmp");
    let was = mode(shared);
    assert_eq!(was, 0o1777);
    let others_write = CacheDirUnused::OthersWrite { mode: was };
    assert_eq!(admit(shared), Err(others_write));
    assert_eq!(mode(shared), was);
}

/// Who can write to the folder above is the consumer's affair: it is neither changed nor a reason.
#[test]
fn a_folder_in_one_others_can_write_to_is_used() {
    let scratch = Scratch::new("folder-parent");
    let dir = scratch.folder(0o775);
    set_mode(&scratch.0, 0o777);
    assert_eq!(admit(&dir), Ok(()));
    assert_eq!((mode(&dir), mode(&scratch.0)), (0o700, 0o777));
}

#[test]
fn a_symbolic_link_is_as_the_folder_it_leads_to() {
    let scratch = Scratch::new("folder-link");
    let (dir, link) = (scratch.folder(0o775), scratch.0.join("link"));
    symlink(&dir, &link).expect("the link");
    assert_eq!(admit(&link), Ok(()));
    assert_eq!(mode(&dir), 0o700);
    another_users(&link, &dir).expect_err("another user's");
}

/// Each owner and mode, those no test can make without root among them. A user's own folder is
/// used whatever it shows once closed: a file system without permissions changes nothing.
#[test]
fn a_folder_is_judged_by_its_owner_and_who_can_write() {
    let (root, user, other) = (0, 1000, 1001);
    let others_write = |mode| Err(CacheDirUnused::OthersWrite { mode });
    let other_owner = |owner, user| Err(CacheDirUnused::OtherOwner { owner, user });
    for (owner, mode, by, found) in [
        (user, 0o700, user, Ok(false)),
        (user, 0o775, user, Ok(true)),
        (user, 0o777, user, Ok(true)),
        (user, 0o1777, user, others_write(0o1777)),
        (user, 0o1700, user, Ok(false)),
        (root, 0o755, user, Ok(false)),
        (root, 0o775, user, others_write(0o775)),
        (root, 0o1777, user, others_write(0o1777)),
        (root, 0o1777, root, others_write(0o1777)),
        (root, 0o755, root, Ok(true)),
        (other, 0o700, user, other_owner(other, user)),
        (user, 0o700, root, other_owner(user, root)),
    ] {
        assert_eq!(judge(owner, mode, by), found, "{owner} {mode:o} {by}");
    }
}

/// `/proc` refuses a change of mode to a folder's owner, as a file system without permissions may.
#[cfg(target_os = "linux")]
#[test]
fn a_users_own_folder_whose_mode_cannot_change_is_used() {
    let dir = Path::new("/proc/self/task");
    let was = mode(dir);
    assert_ne!(was & 0o077, 0, "{was:o}");
    assert_eq!(admit(dir), Ok(()));
    assert_eq!(mode(dir), was);
}

/// The line names why, and what it costs.
#[test]
fn the_reason_is_one_line_that_says_what_it_costs() {
    let unused = judge(1000, 0o700, 0).expect_err("a user's folder, and root");
    assert_eq!(
        unused.to_string(),
        "the shader cache folder is not used, and each start compiles every shader again: it \
         belongs to user 1000, and this process runs as user 0"
    );
}

/// A device given a folder every user can write to is made, keeps nothing there and says why; one
/// given its user's own uses it, closed to the others.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_given_a_shared_folder_is_made_without_one() {
    use crate::{Device, DeviceOptions};

    let instance = crate::tests::validation::instance(&[]);
    let devices = crate::tests::devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    let shared = Path::new("/tmp").canonicalize().expect("/tmp");
    assert_eq!(mode(&shared), 0o1777);
    for (name, physical) in &devices {
        let on = |dir: &Path| {
            let options = DeviceOptions {
                pipeline_cache_dir: Some(dir.to_owned()),
                ..DeviceOptions::default()
            };
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let unused = on(&shared).cache_dir_unused();
        let others_write = CacheDirUnused::OthersWrite { mode: 0o1777 };
        assert_eq!(unused, Some(others_write), "{name}");
        assert!(!shared.join("state").exists(), "{name}");
        let scratch = Scratch::new("folder-device");
        let dir = scratch.folder(0o775);
        assert_eq!(on(&dir).cache_dir_unused(), None, "{name}");
        assert_eq!(mode(&dir), 0o700, "{name}");
        assert!(
            dir.join("g1").exists() || dir.join("state").exists(),
            "{name}"
        );
    }
}
