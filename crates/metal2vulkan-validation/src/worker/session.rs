//! Process sessions: a child that starts workers of its own leads one, and every process left in it
//! when the child ends is killed, those workers included (each runs in a process group of its own
//! inside the session, which a group kill would miss).

use std::process::{Child, Command};
use std::time::{Duration, Instant};

/// How long the processes left in a session may take to go after SIGKILL.
const DRAIN: Duration = Duration::from_secs(5);

/// Start `command` as the leader of a session of its own, and so of a process group too.
#[cfg(unix)]
pub fn spawn(command: &mut Command) -> std::io::Result<Child> {
    use std::os::unix::process::CommandExt as _;
    // SAFETY: setsid is async-signal-safe and touches no memory of the parent.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command.spawn()
}

#[cfg(not(unix))]
pub fn spawn(_command: &mut Command) -> std::io::Result<Child> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "sessions need a Unix host",
    ))
}

/// SIGKILL every process left in `child`'s session (`child` itself if it still runs), reap
/// `child`, and wait up to 5 seconds for the rest to go. An error names what survived.
#[cfg(unix)]
pub fn end(child: &mut Child) -> Result<(), String> {
    let left = members(child.id()).map(|members| kill(&members));
    let _ = child.kill();
    let _ = child.wait();
    left?;
    clear(child.id())
}

#[cfg(not(unix))]
pub fn end(child: &mut Child) -> Result<(), String> {
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

/// [`end`] for a session whose leader was reaped already: nothing waits for that pid again.
#[cfg(unix)]
pub fn clear(session: u32) -> Result<(), String> {
    let started = Instant::now();
    loop {
        let left = members(session)?;
        if left.is_empty() {
            return Ok(());
        }
        if started.elapsed() >= DRAIN {
            return Err(format!("session {session} left processes {left:?}"));
        }
        kill(&left);
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(not(unix))]
pub fn clear(_session: u32) -> Result<(), String> {
    Ok(())
}

#[cfg(unix)]
fn kill(members: &[libc::pid_t]) {
    for &pid in members {
        // SAFETY: plain syscall on a pid read from the session.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
}

/// The live processes of `session`, never this process.
#[cfg(unix)]
fn members(session: u32) -> Result<Vec<libc::pid_t>, String> {
    let own = std::process::id() as libc::pid_t;
    Ok(all_pids()?
        .into_iter()
        .filter(|&pid| pid > 0 && pid != own)
        // SAFETY: plain syscall; an exited pid or one not visible returns -1.
        .filter(|&pid| unsafe { libc::getsid(pid) } == session as libc::pid_t)
        .filter(|&pid| !has_ended(pid))
        .collect())
}

#[cfg(target_os = "linux")]
fn all_pids() -> Result<Vec<libc::pid_t>, String> {
    let entries =
        std::fs::read_dir("/proc").map_err(|error| format!("enumerate processes: {error}"))?;
    Ok(entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().to_str()?.parse::<libc::pid_t>().ok())
        .collect())
}

/// Whether a listed process has ended. A zombie waits for its parent (the container's init for an
/// orphan) and holds nothing, and one its parent reaped since the listing has no state to read.
#[cfg(target_os = "linux")]
fn has_ended(pid: libc::pid_t) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat
            .rsplit_once(')')
            .is_some_and(|(_, rest)| rest.trim_start().starts_with(['Z', 'X'])),
        Err(error) => super::process::process_gone(&error),
    }
}

#[cfg(target_os = "macos")]
fn all_pids() -> Result<Vec<libc::pid_t>, String> {
    let mut pids = vec![0 as libc::pid_t; 16384];
    let capacity = std::mem::size_of_val(pids.as_slice()) as libc::c_int;
    // SAFETY: the buffer holds `capacity` bytes; PROC_ALL_PIDS (1) ignores the argument.
    let bytes = unsafe { libc::proc_listpids(1, 0, pids.as_mut_ptr().cast(), capacity) };
    if bytes <= 0 {
        return Err(format!(
            "enumerate processes: {}",
            std::io::Error::last_os_error()
        ));
    }
    pids.truncate(bytes as usize / std::mem::size_of::<libc::pid_t>());
    Ok(pids)
}

/// macOS: an orphan is reaped by launchd as soon as it dies.
#[cfg(target_os = "macos")]
fn has_ended(_pid: libc::pid_t) -> bool {
    false
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn all_pids() -> Result<Vec<libc::pid_t>, String> {
    Err("enumerating a session needs Linux or macOS".into())
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn has_ended(_pid: libc::pid_t) -> bool {
    false
}

/// Whether process `pid` runs: one that [`has_ended`] does not.
#[cfg(all(test, unix))]
pub fn runs(pid: u32) -> bool {
    let pid = pid as libc::pid_t;
    all_pids().is_ok_and(|pids| pids.contains(&pid)) && !has_ended(pid)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// The bug class: a process reaped between the listing and the reading of its state was
    /// taken for a running one, since only a state that reads as a zombie's counted as ended.
    #[test]
    fn a_process_reaped_since_the_listing_has_ended() {
        let mut child = Command::new("true").spawn().unwrap();
        let pid = child.id() as libc::pid_t;
        child.wait().unwrap();
        assert!(has_ended(pid));
        assert!(!has_ended(std::process::id() as libc::pid_t));
    }
}
