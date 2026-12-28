//! The programs of Apple's toolchain the Metal side runs, each through `xcrun`, and the program an
//! override names in one's place: `METAL2VULKAN_METAL_AS`, `METAL2VULKAN_METALLIB` and
//! `METAL2VULKAN_METAL` ([`tool_path_override`]).
//!
//! A check may run other programs than Apple's. A recording is Metal's own answer to what Apple's
//! wrote, so record mode refuses while an override is set ([`apples_own`]).

use std::ffi::{OsStr, OsString};
use std::process::Command;

use metal2vulkan_devtools::tools::tool_path_override;

/// The programs the Metal side runs.
pub const TOOLS: [&str; 3] = ["metal-as", "metallib", "metal"];

/// Run `xcrun tool args`, or the program `tool`'s override names in its place, answering why it
/// could not.
pub fn xcrun(tool: &str, args: &[&OsStr]) -> Result<(), String> {
    run(tool, tool_path_override(tool), args)
}

/// [`xcrun`] with `named` as the override. What it answers names the program that ran.
fn run(tool: &str, named: Option<OsString>, args: &[&OsStr]) -> Result<(), String> {
    let (mut command, program) = match named {
        Some(program) => {
            let said = program.display().to_string();
            (Command::new(program), said)
        }
        None => {
            let mut command = Command::new("/usr/bin/xcrun");
            command.arg(tool);
            (command, format!("xcrun {tool}"))
        }
    };
    let output = (command.args(args).output()).map_err(|error| format!("{program}: {error}"))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{program} failed ({}): {}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// Refuse where an override is set for any of [`TOOLS`].
pub fn apples_own() -> Result<(), String> {
    apples(tool_path_override)
}

/// [`apples_own`] with `named` answering each tool's override.
fn apples(named: impl Fn(&str) -> Option<OsString>) -> Result<(), String> {
    match TOOLS.iter().find_map(|tool| Some((tool, named(tool)?))) {
        None => Ok(()),
        Some((tool, program)) => Err(format!(
            "a recording is taken with Apple's own {tool}, and its override names {}: unset \
             METAL2VULKAN_METAL_AS, METAL2VULKAN_METALLIB and METAL2VULKAN_METAL",
            program.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_is_refused_while_any_tool_is_overridden() {
        assert_eq!(apples(|_| None), Ok(()));
        for tool in TOOLS {
            let named = |asked: &str| (asked == tool).then(|| OsString::from("/a/stand-in"));
            let why = apples(named).unwrap_err();
            assert!(why.contains(tool) && why.contains("/a/stand-in"), "{why}");
        }
    }

    // The programs are the system's own, which only unix hosts have there.
    #[cfg(unix)]
    #[test]
    fn a_failure_names_the_program_that_ran() {
        let args = ["-c", "echo refused >&2; exit 3"].map(OsStr::new);
        let why = run("metal-as", Some("/bin/sh".into()), &args).unwrap_err();
        assert!(
            why.starts_with("/bin/sh failed (exit status: 3): refused"),
            "{why}"
        );
        let why = run("metal-as", Some("/no/such/program".into()), &args).unwrap_err();
        assert!(why.starts_with("/no/such/program: "), "{why}");
        assert_eq!(
            run(
                "metal-as",
                Some("/bin/sh".into()),
                &["-c", "exit 0"].map(OsStr::new)
            ),
            Ok(())
        );
    }
}
