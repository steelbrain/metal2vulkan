//! Builds the C library and installs it: the header, both libraries, the pkg-config and CMake files,
//! an example and the licenses. `scripts/capi-install` runs it; docs/C-API.md is its guide.

mod build;
mod files;
mod notices;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: capi-install --prefix DIR [--target TRIPLE] [--profile NAME] [-- CARGO_ARGS...]

Builds the C library of metal2vulkan with cargo and installs it under DIR: include/, lib/ (and bin/
on Windows) and share/metal2vulkan/. What is installed can be moved as a whole.

  --prefix DIR      where to; made where it is missing
  --target TRIPLE   the target to build for; the host's without it
  --profile NAME    cargo's profile, release without it
  CARGO_ARGS        given to cargo as they are
";

/// What the command line asks for.
pub struct Asked {
    pub prefix: PathBuf,
    pub target: Option<String>,
    pub profile: String,
    pub cargo: Vec<String>,
}

/// An error in words, which end the program.
pub type Words = String;

/// Reads the command line; `None` asks for the usage.
fn asked(mut args: impl Iterator<Item = String>) -> Result<Option<Asked>, Words> {
    let (mut prefix, mut target, mut profile) = (None, None, "release".to_owned());
    let mut cargo = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} takes a value"));
        match &*arg {
            "--prefix" => prefix = Some(PathBuf::from(value()?)),
            "--target" => target = Some(value()?),
            "--profile" => profile = value()?,
            "--help" | "-h" => return Ok(None),
            "--" => cargo.extend(args.by_ref()),
            _ => return Err(format!("{arg} is no option\n\n{USAGE}")),
        }
    }
    let prefix = prefix.ok_or_else(|| format!("--prefix is missing\n\n{USAGE}"))?;
    Ok(Some(Asked {
        prefix,
        target,
        profile,
        cargo,
    }))
}

fn run() -> Result<(), Words> {
    let Some(asked) = asked(std::env::args().skip(1))? else {
        print!("{USAGE}");
        return Ok(());
    };
    let built = build::build(&asked)?;
    let notices = notices::notices(&asked, &built)?;
    for (file, size) in files::install(&asked.prefix, &built, &notices)? {
        println!("{size:>12}  {file}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(words) => {
            eprintln!("capi-install: {words}");
            ExitCode::FAILURE
        }
    }
}
