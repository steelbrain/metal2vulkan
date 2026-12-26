//! The rt side of [`crate::case::Side::archives`]: programs over a library made of bytes and over
//! dynamic libraries, answered by the translator's [`Library`] and [`DynamicLibrary`], which the
//! runtime's pipelines link.
//!
//! The translator takes a library's bytes and opens no file, so this side reads and writes the
//! program's files as its consumer does, and every answer of a container is the translator's. It
//! keeps no label and no device on a library: those two are refused fields. Nor has it an archive
//! (`MTLBinaryArchive` is the consumer's), so a program that makes one is refused whole.

use super::functions::{device, facts_of};
use crate::archives::{
    container, Bytes, DynamicSource, LibraryAt, Observation, Program, Scratch, Step,
};
use crate::case::{Answer, Failure};
use metal2vulkan::library::{DynamicLibrary, Library};
use metal2vulkan::Budget;

/// The libraries a program made, each `None` where its creation was refused.
#[derive(Default)]
struct Held {
    from_data: Vec<Option<Library>>,
    dynamics: Vec<Option<DynamicLibrary>>,
}

/// The bytes a step names.
fn bytes_of(program: &Program<'_>, bytes: Bytes) -> Answer<Vec<u8>> {
    let of = |library: usize, install_name| {
        let held = (program.libraries.get(library))
            .ok_or_else(|| Failure::named("NoSuchProgramLibrary", library.to_string()))?;
        Ok(container(
            held.source.bitcode,
            held.entries,
            install_name,
            &[],
        ))
    };
    match bytes {
        Bytes::Metallib { library } => of(library, None),
        Bytes::DynamicLibraryFile {
            library,
            install_name,
        } => of(library, Some(install_name)),
        Bytes::Text(text) => Ok(text.as_bytes().to_vec()),
        Bytes::Empty => Ok(Vec::new()),
    }
}

/// The dynamic library `from` names, or `None` where a creation of it is refused.
fn dynamic_of(
    program: &Program<'_>,
    scratch: &Scratch,
    held: &Held,
    from: DynamicSource,
) -> Answer<Option<DynamicLibrary>> {
    let library = match from {
        DynamicSource::Library(LibraryAt::Program(library)) => {
            Library::from_metallib(&bytes_of(program, Bytes::Metallib { library })?).ok()
        }
        DynamicSource::Library(LibraryAt::FromData(at)) => {
            held.from_data.get(at).cloned().flatten()
        }
        DynamicSource::Url(source) => std::fs::read(scratch.source(source))
            .ok()
            .and_then(|bytes| Library::from_metallib(&bytes).ok()),
    };
    Ok(library.and_then(|library| DynamicLibrary::new(library, &Budget::standard()).ok()))
}

/// One step.
fn answer(
    program: &Program<'_>,
    scratch: &Scratch,
    held: &mut Held,
    step: Step,
) -> Answer<Observation> {
    let dynamic = |held: &Held, at: usize| held.dynamics.get(at).cloned().flatten();
    Ok(match step {
        Step::Write { file, bytes } => Observation::Made {
            refused: std::fs::write(scratch.path(file), bytes_of(program, bytes)?).is_err(),
        },
        Step::FileState { file } => scratch.state(file),
        Step::NewLibraryWithData { bytes } => {
            let made = Library::from_metallib(&bytes_of(program, bytes)?).ok();
            let observation = Observation::Library {
                refused: made.is_none(),
                facts: made.as_ref().map(facts_of),
            };
            held.from_data.push(made);
            observation
        }
        Step::NewDynamicLibrary { from } => {
            let made = dynamic_of(program, scratch, held, from)?;
            let observation = Observation::Dynamic {
                refused: made.is_none(),
                install_name: made.as_ref().map(|made| made.install_name().to_owned()),
            };
            held.dynamics.push(made);
            observation
        }
        Step::DynamicLabel { dynamic: at, .. } if dynamic(held, at).is_some() => {
            Observation::Label(Err(Failure::unavailable("label")))
        }
        Step::DynamicDevice { dynamic: at } if dynamic(held, at).is_some() => {
            Observation::Flag(device())
        }
        Step::SerializeDynamic { dynamic: at, to } => match dynamic(held, at) {
            Some(library) => Observation::Made {
                refused: std::fs::write(scratch.path(to), library.library().bytes()).is_err(),
            },
            None => Observation::refused_for(&step),
        },
        Step::DynamicLabel { .. } | Step::DynamicDevice { .. } => Observation::refused_for(&step),
        Step::NewArchive { .. }
        | Step::ArchiveLabel { .. }
        | Step::ArchiveDevice { .. }
        | Step::Add { .. }
        | Step::Serialize { .. }
        | Step::Create { .. } => return Err(Failure::unavailable("archives")),
    })
}

/// [`crate::case::Side::archives`].
pub(super) fn run(program: &Program<'_>) -> Answer<Vec<Observation>> {
    let scratch = Scratch::new().map_err(|why| Failure::named("Scratch", why))?;
    let mut held = Held::default();
    (program.steps.iter())
        .map(|(_, step)| answer(program, &scratch, &mut held, *step))
        .collect()
}
