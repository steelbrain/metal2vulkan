//! A case's shader, from a committed fixture.
//!
//! This is the primary path, not a fallback: a case names one of the owned fixtures under
//! `metal2vulkan_devtools::engine_dir()`, and the shader is assembled from its committed text at
//! run time. Nothing in the path needs `xcrun metal` or a prebuilt binary, which is what lets a
//! case run where there is no Metal.
//!
//! It is also where a recording's key comes from: the fixture's own bytes are what a case
//! fingerprints, so a recording decays loudly rather than silently when a fixture changes.
//!
//! Two texts, one shader. The runtime parses the bitcode `llvm-as` assembles from the fixture's
//! `.ll`, or Apple's own bitcode of it where the directory holds a `.air` (its pointers have types,
//! which a library for macOS 12 or older needs: its metadata says no address space); Metal's own
//! assembler reads the fixture's `.air.ll` (typed pointers), which
//! `xcrun metal-as` reassembles and `xcrun metallib` packages. A case covers both in its input
//! fingerprint.
//!
//! # Which directory a name lies in
//!
//! The owned fixtures are not one directory: `fixtures/public/` holds `engine/` beside
//! `reflection/`, `msl_portability/` and the rest, each with its own `TOOLCHAIN` record and its own
//! reason to exist. A name with no `/` lies in `engine/`, which is where every case of this suite's
//! first rounds named its shader; a name with one `/` names its own directory under
//! `fixtures/public/`, so a case can read a fixture written for another lane rather than a copy of
//! it. The rule is the path's and not a case's: nothing here chooses a directory by what a fixture
//! holds, and a copied fixture would be a second set of bytes to keep in step with the first.

use crate::case::{made, Abort, Failure, Handle, Input, ShaderSource, Side};
use crate::recording::ShaderRef;
use crate::transcript::Sites;
use metal2vulkan_devtools::{engine_dir, fixtures_dir, try_llvm_assemble, AssembleError};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// The builds [`take_builds_from`] named, and the fixtures assembled from there.
static BUILDS: OnceLock<PathBuf> = OnceLock::new();
static TAKEN: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

/// From here on the runtime's side assembles a fixture's `.ll` out of `dir` where `dir` holds one
/// at the fixture's place under `fixtures/public/`, in place of the committed text. A case's inputs
/// are still the committed texts, and so is its recording: this is how the suite runs its programs
/// as a library built for another version of macOS holds them, against the answers Metal gave.
pub fn take_builds_from(dir: &Path) -> Result<(), String> {
    if !dir.is_dir() {
        return Err(format!("{}: no directory", dir.display()));
    }
    (BUILDS.set(dir.to_owned())).map_err(|_| "builds are taken from one directory".to_owned())
}

/// Whether the builds [`take_builds_from`] named hold `text`, a [`ShaderRef`]'s fixture.
pub fn is_built(text: &str) -> bool {
    BUILDS
        .get()
        .is_some_and(|dir| dir.join(placed(text)).is_file())
}

/// The fixtures assembled out of [`take_builds_from`]'s directory so far.
pub fn builds_taken() -> usize {
    TAKEN.lock().map_or(0, |taken| taken.len())
}

/// The place of `name` under `fixtures/public/`.
fn placed(name: &str) -> String {
    match name.contains('/') {
        true => name.to_owned(),
        false => format!("engine/{name}"),
    }
}

/// The extension of the text the runtime's side assembles.
pub const RUNTIME_TEXT: &str = ".ll";

/// The bitcode Apple's compiler or assembler wrote of the same text, which few fixtures hold.
const APPLE_BITCODE: &str = ".air";

/// The extension of the text Metal's own assembler reads.
pub const METAL_TEXT: &str = ".air.ll";

/// The extension of a kernel's OpenCL C, which Metal's side compiles.
pub const OPENCL_C_TEXT: &str = ".cl";

/// A committed fixture, by its name without an extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fixture {
    /// The fixture's name, without an extension: bare for one of [`engine_dir`]'s, or
    /// `<directory>/<name>` for one of another directory's under `fixtures/public/`.
    pub name: &'static str,
    /// The entry point a case runs.
    pub entry: &'static str,
}

impl Fixture {
    /// The fixture `name`, whose entry point is its own name.
    pub const fn new(name: &'static str) -> Self {
        Self { name, entry: name }
    }

    /// The path of the fixture's companion in the dialect `extension` names.
    fn path(&self, extension: &str) -> PathBuf {
        let named = format!("{}{extension}", self.name);
        match self.name.contains('/') {
            true => fixtures_dir().join(named),
            false => engine_dir().join(named),
        }
    }

    /// The fixture's committed text in the dialect `extension` names ([`RUNTIME_TEXT`],
    /// [`METAL_TEXT`]).
    pub fn text(&self, extension: &str) -> Result<String, String> {
        let path = self.path(extension);
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
    }

    /// The AIR bitcode the runtime parses: Apple's own where the fixture's directory holds it, whose
    /// pointers have types, and else what `llvm-as` assembles of the fixture's `.ll`.
    pub fn bitcode(&self) -> Result<Vec<u8>, String> {
        let committed = self.path(APPLE_BITCODE);
        if committed.exists() {
            return std::fs::read(&committed)
                .map_err(|error| format!("{}: {error}", committed.display()));
        }
        let built = (BUILDS.get())
            .map(|dir| dir.join(format!("{}{RUNTIME_TEXT}", placed(self.name))))
            .filter(|path| path.is_file());
        if built.is_some() {
            if let Ok(mut taken) = TAKEN.lock() {
                taken.insert(self.name);
            }
        }
        let path = built.unwrap_or_else(|| self.path(RUNTIME_TEXT));
        try_llvm_assemble(&path).map_err(|error| match error {
            AssembleError::Missing(why) => format!("no llvm-as: {why}"),
            AssembleError::Rejected(why) => format!("llvm-as rejected {}: {why}", self.name),
        })
    }

    /// The fixture's two texts as a recording names them, for each of `entries` in turn: a case
    /// whose shaders these are is fingerprinted by them.
    pub fn shaders(&self, entries: &[&str]) -> Result<Vec<ShaderRef>, String> {
        self.shaders_of([RUNTIME_TEXT, METAL_TEXT], entries)
    }

    /// [`Fixture::shaders`] of the texts `extensions` name.
    pub fn shaders_of(
        &self,
        extensions: [&str; 2],
        entries: &[&str],
    ) -> Result<Vec<ShaderRef>, String> {
        let mut texts = Vec::with_capacity(2);
        for extension in extensions {
            texts.push((
                format!("{}{extension}", self.name),
                crate::sha256_hex(self.text(extension)?.as_bytes()),
            ));
        }
        Ok(entries
            .iter()
            .flat_map(|entry| {
                texts.iter().map(|(fixture, digest)| ShaderRef {
                    fixture: fixture.clone(),
                    entry: (*entry).to_owned(),
                    source_sha256: digest.clone(),
                })
            })
            .collect())
    }

    /// What a case fingerprints of the fixture: its two texts, as the inputs `air` and `air-typed`.
    pub fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![
            Input::bytes("air", self.text(RUNTIME_TEXT)?.as_bytes()),
            Input::bytes("air-typed", self.text(METAL_TEXT)?.as_bytes()),
        ])
    }

    /// The fixture's library on `side`, emitted at `at`. A fixture that cannot be read stops the
    /// run there.
    pub fn library(
        &self,
        side: &mut dyn Side,
        sites: &mut Sites,
        at: &str,
    ) -> Result<Handle, Abort> {
        let loaded = self.loaded().map_err(|why| Abort {
            at: at.to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        made(sites, at, side.library(&loaded.source()))
    }

    /// Both forms of the fixture, held so a [`ShaderSource`] can borrow them.
    pub fn loaded(&self) -> Result<Loaded, String> {
        Ok(Loaded {
            bitcode: self.bitcode()?,
            air_text: self.text(METAL_TEXT)?,
            entry: self.entry,
        })
    }
}

/// A fixture's two forms in hand, from which a [`ShaderSource`] borrows.
pub struct Loaded {
    pub bitcode: Vec<u8>,
    pub air_text: String,
    pub entry: &'static str,
}

impl Loaded {
    /// The shader as a side takes it.
    pub fn source(&self) -> ShaderSource<'_> {
        ShaderSource {
            bitcode: &self.bitcode,
            air_text: &self.air_text,
            entry: self.entry,
        }
    }
}

/// Whether `text` names `function`, which a writer of AIR texts may put in quotes.
#[cfg(test)]
pub(crate) fn defines(text: &str, function: &str) -> bool {
    [format!("@{function}("), format!("@\"{function}\"(")]
        .iter()
        .any(|name| text.contains(name))
}
