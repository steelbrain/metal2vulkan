//! How a play keeps Managed buffers (`docs/REPLAY-STREAM.md`, sections 6 and 10): in the form the
//! recording's device kept them, one copy or two, and in the other form only where the command line
//! says that is meant. A recording made with two copies holds no write for bytes the program's CPU
//! copy never changed, such as the zero it announces again before each round of a counter its
//! kernels raise. Played with one copy the counter is never set back, and a loop it bounds runs
//! thousands of times too long.

use std::fmt;
use std::path::Path;

/// How the device that recorded a stream kept a Managed buffer: Metal's `hasUnifiedMemory`
/// there. With unified memory a Managed buffer is one copy, so a CPU write needs no
/// `didModifyRange:`; without it the GPU has a copy of its own, made from the buffer's bytes at
/// its creation and changed after only by `didModifyRange:`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedCopies {
    /// Recorded with unified memory: every Managed buffer plays as a Shared one, on every device.
    One,
    /// Recorded without it: a Managed buffer plays as the runtime's Managed buffer. A no-copy
    /// one's GPU copy takes the bytes the stream records before its first use, its nearest record
    /// of its bytes at creation.
    Two,
}

impl fmt::Display for ManagedCopies {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ManagedCopies::One => "one copy",
            ManagedCopies::Two => "two copies",
        })
    }
}

/// What a play's form of Managed buffers came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedSource {
    /// The stream's `m2v.deviceIdentity` record.
    Identity,
    /// The row of the table with this label ([`RECORDED_MANAGED`]).
    Table(&'static str),
    /// `--managed`, of a stream whose form nothing says.
    Setting,
    /// `--managed` against the recorded form or an unknown one, as `--wrong-managed-form yes`
    /// asked.
    OnPurpose,
}

impl fmt::Display for ManagedSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ManagedSource::Identity => f.write_str("the stream's device identity"),
            ManagedSource::Table(label) => write!(f, "the player's table, {label}"),
            ManagedSource::Setting => f.write_str("the player's setting"),
            ManagedSource::OnPurpose => {
                f.write_str("the player's setting, a wrong form on purpose")
            }
        }
    }
}

/// Why a play makes no Managed buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedRefusal {
    /// `--managed` names the form the recording's device did not keep.
    OtherForm {
        recorded: ManagedCopies,
        source: ManagedSource,
        named: ManagedCopies,
    },
    /// Nothing says how the recording's device kept them, and `--managed one-copy` on a GPU could
    /// give it work without end.
    UnknownOnGpu,
    /// Nothing says how the recording's device kept them, the command line included.
    Unknown,
}

impl fmt::Display for ManagedRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ManagedRefusal::OtherForm {
                recorded,
                source,
                named,
            } => write!(
                f,
                "the recording's device kept {recorded} of a Managed buffer ({source}), and \
                 --managed asks for {named}: leave --managed out, or add --wrong-managed-form yes \
                 to play the wrong form on purpose"
            ),
            ManagedRefusal::UnknownOnGpu => f.write_str(
                "nothing says how the recording's device kept a Managed buffer (no \
                 m2v.deviceIdentity record, no table row), and a stream recorded with two copies \
                 played with one can give a GPU work without end: --managed one-copy plays on a \
                 GPU only with --wrong-managed-form yes",
            ),
            ManagedRefusal::Unknown => f.write_str(
                "a Managed buffer, and nothing says how the recording's device kept one (no \
                 m2v.deviceIdentity record, no table row): play it with --managed one-copy where \
                 that device had unified memory (hasUnifiedMemory), --managed two-copy where it \
                 had not",
            ),
        }
    }
}

/// A row of a table of recorded forms: a stream's label, its first segment's file name and byte
/// length, and how its recording's device kept Managed buffers.
pub type ManagedRow = (&'static str, &'static str, u64, ManagedCopies);

/// The forms of the streams recorded before their recorder wrote `m2v.deviceIdentity` records,
/// each found by its first segment's file name and byte length.
pub const RECORDED_MANAGED: &[ManagedRow] = &[
    ("r2", "3989224.0000.m2vr", 1_106_926_183, ManagedCopies::Two),
    ("b2", "3079491.0000.m2vr", 109_048_584, ManagedCopies::One),
];

/// The row of `table` that names the file name and length of `first`, a stream's first segment:
/// its form and label.
pub fn recorded_managed(
    first: &Path,
    table: &[ManagedRow],
) -> Result<Option<(ManagedCopies, &'static str)>, String> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let bytes = std::fs::metadata(first)
        .map_err(|error| format!("{}: {error}", first.display()))?
        .len();
    Ok(table
        .iter()
        .find(|(_, file, length, _)| *file == name && *length == bytes)
        .map(|&(label, _, _, copies)| (copies, label)))
}

/// What a play is told of its Managed buffers before it starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ManagedSetting {
    /// The stream's row of the table ([`recorded_managed`]).
    pub table: Option<(ManagedCopies, &'static str)>,
    /// `--managed`.
    pub named: Option<ManagedCopies>,
    /// `--wrong-managed-form yes`: play `named` whatever the recording's device kept.
    pub wrong_on_purpose: bool,
}

impl ManagedSetting {
    /// The form a play's Managed buffers take, on a GPU or a CPU device: the recorded one, from the
    /// stream's `identity` record, else from its table row; else the one the command line names.
    pub fn form(
        &self,
        identity: Option<ManagedCopies>,
        gpu: bool,
    ) -> Result<(ManagedCopies, ManagedSource), ManagedRefusal> {
        let recorded = identity
            .map(|copies| (copies, ManagedSource::Identity))
            .or_else(|| {
                self.table
                    .map(|(copies, label)| (copies, ManagedSource::Table(label)))
            });
        let Some(named) = self.named else {
            return recorded.ok_or(ManagedRefusal::Unknown);
        };
        match recorded {
            Some((copies, source)) if copies == named => Ok((copies, source)),
            _ if self.wrong_on_purpose => Ok((named, ManagedSource::OnPurpose)),
            Some((recorded, source)) => Err(ManagedRefusal::OtherForm {
                recorded,
                source,
                named,
            }),
            None if gpu && named == ManagedCopies::One => Err(ManagedRefusal::UnknownOnGpu),
            None => Ok((named, ManagedSource::Setting)),
        }
    }

    /// The report's line of what is known before the play starts.
    pub fn line(&self) -> String {
        match self.table {
            Some((copies, label)) => {
                format!("managed form recorded: {copies} (the player's table, {label})")
            }
            None => {
                "managed form recorded: unknown unless the stream's device identity says".to_owned()
            }
        }
    }
}
