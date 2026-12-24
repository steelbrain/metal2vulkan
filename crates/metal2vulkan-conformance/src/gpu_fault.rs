//! What record mode does where a case's work faults Metal's GPU: it stops.
//!
//! A hang, a page fault or a revoked queue is a case that must not run on the oracle, and the next
//! run of it, or its validated leg, faults the GPU again: a machine's GPU is reset under everything
//! drawing on it. So the native side reads each command buffer's error as its wait returns
//! ([`check`]), and the first that is a fault ends the whole process ([`stop`]), a `record` of a
//! selection and the child of a validated leg alike, whatever the case does with a failed call.
//!
//! An error a case asks for is not a fault: Metal fails a command buffer that copies a memoryless
//! texture with `MTLCommandBufferErrorInvalidResource` and the GPU goes on.

use std::sync::{Mutex, PoisonError};

/// The status the process exits with, by which record mode knows it of a validated leg's child.
pub const STOPPED: i32 = 86;

/// The domain of a command buffer's errors, `MTLCommandBufferErrorDomain`.
pub const DOMAIN: &str = "MTLCommandBufferErrorDomain";

/// The case the process runs, which [`stop`] names.
static CASE: Mutex<String> = Mutex::new(String::new());

/// Name `case` as the one the process runs from here.
pub fn starts(case: &str) {
    case.clone_into(&mut CASE.lock().unwrap_or_else(PoisonError::into_inner));
}

/// The `MTLCommandBufferError` that `code` of `domain` is, where it says that the GPU faulted or
/// that the process lost it.
pub fn fault(domain: &str, code: i64) -> Option<&'static str> {
    if domain != DOMAIN {
        return None;
    }
    match code {
        1 => Some("Internal"),
        2 => Some("Timeout"),
        3 => Some("PageFault"),
        4 => Some("AccessRevoked"),
        11 => Some("DeviceRemoved"),
        12 => Some("StackOverflow"),
        _ => None,
    }
}

/// Stop the process where `code` of `domain`, a finished command buffer's error, is a fault.
pub fn check(domain: &str, code: i64, says: &str) {
    if let Some(name) = fault(domain, code) {
        stop(&format!(
            "MTLCommandBufferError{name} (code {code}): {says}"
        ));
    }
}

/// Print the case and `why`, and end the process.
pub fn stop(why: &str) -> ! {
    let case = CASE.lock().unwrap_or_else(PoisonError::into_inner);
    eprintln!(
        "{case}: STOPPED, a command buffer of it faulted the GPU: {why}\nNothing runs after it. \
         The case must not run on Metal again: take the shape out, or carry its answer."
    );
    std::process::exit(STOPPED)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The errors that stop a run are those of a GPU that faulted, hung or was taken away, by the
    /// SDK's codes; the errors cases record (`InvalidResource`), a program's own mistakes and every
    /// other domain's are not.
    #[test]
    fn a_fault_is_the_gpu_s_and_no_error_a_case_asks_for() {
        let faults: Vec<i64> = (0..=16)
            .filter(|code| fault(DOMAIN, *code).is_some())
            .collect();
        assert_eq!(faults, [1, 2, 3, 4, 11, 12]);
        assert_eq!(fault(DOMAIN, 2), Some("Timeout"));
        for code in 0..=16 {
            assert_eq!(fault("MTLLibraryErrorDomain", code), None);
        }
    }

    /// A process whose command buffer faulted ends there with [`STOPPED`] and the case's name, and
    /// runs nothing after it; one whose command buffer failed as a case asks goes on. Each is this
    /// test in a child process, told what error to read by its environment.
    #[test]
    fn a_fault_ends_the_process_and_names_the_case() {
        const CODE: &str = "M2V_CONFORMANCE_FAULT_CODE";
        if let Some(code) = std::env::var_os(CODE) {
            starts("a-case");
            let code = code.to_str().and_then(|code| code.parse().ok());
            check(DOMAIN, code.expect("a code"), "said");
            eprintln!("went on");
            return;
        }
        let name = "gpu_fault::tests::a_fault_ends_the_process_and_names_the_case";
        for (code, stopped) in [("2", true), ("9", false)] {
            let output = std::process::Command::new(std::env::current_exe().expect("this test"))
                .args([name, "--exact", "--nocapture"])
                .env(CODE, code)
                .output()
                .expect("a child");
            let said = String::from_utf8_lossy(&output.stderr).into_owned();
            assert_eq!(said.contains("a-case: STOPPED"), stopped, "{said}");
            assert_eq!(said.contains("went on"), !stopped, "{said}");
            let status = output.status.code();
            assert_eq!(status, Some(if stopped { STOPPED } else { 0 }), "{said}");
        }
    }
}
