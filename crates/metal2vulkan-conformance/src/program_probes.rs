//! Probes of whole programs no other family makes: command buffers several threads enqueue in turn,
//! one enqueued and dropped, an event several queues wait for, a heap's resources reached through an
//! argument buffer alone, two buffers over the same bytes, an execution range a draw wrote, and
//! what a kernel's lanes and an argument buffer's textures do.
//!
//! As [`crate::api_probes`], whose [`Facts`] they answer in: each side writes the program out, and
//! the two sides state the same names. Every wait has a bound.
//!
//! [`Facts`]: crate::api_probes::Facts

use std::time::Duration;

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramProbe {
    /// Command buffers four threads make and enqueue one after another, each committing its own
    /// once all are enqueued, the last one's thread first.
    EnqueuedInTurn,
    /// A command buffer of work, enqueued and dropped with no commit, and one committed behind it.
    BehindADropped,
    /// Command buffers of four queues that wait for the value a fifth signals behind its work.
    AwaitedBySeveral,
    /// A buffer and a texture of a heap, reached through an argument buffer and named by
    /// `useHeap:` alone, beside a texture `useResource:usage:` names as sampled.
    HeapThroughArguments,
    /// Two buffers over the same bytes of a heap, written and read in turn by one encoder.
    OverOneRange,
    /// The commands of an indirect command buffer whose range a fragment of the pass before wrote.
    RangeOfADraw,
    /// Barriers between the lanes of a SIMD group, over each kind of memory.
    LaneBarriers,
    /// Atomics on a texture an argument buffer names, and the levels of another.
    CountedThroughArguments,
    /// Function constants and stage inputs set, reset and set again, and descriptors of arrays
    /// replaced by `setObject:atIndexedSubscript:`.
    ResetDescriptors,
    /// A compute state made for indirect command buffers, dispatched by an encoder.
    DispatchedDirectly,
    /// A texture array, a render target and a buffer with a texture over it, in turn over the same
    /// bytes of a heap.
    AliasedKinds,
}

/// The words of the probes' buffers, and the texels of their 8x8 textures.
pub const WORDS: usize = 64;

/// The factor and the addend of each command buffer of [`ProgramProbe::EnqueuedInTurn`], of the
/// waiting queues of [`ProgramProbe::AwaitedBySeveral`] and of the steps of
/// [`ProgramProbe::OverOneRange`]: no two orders of them give the same words.
pub const EACH: [[u32; 2]; 4] = [[3, 1], [5, 2], [7, 3], [2, 9]];

/// What the signalling queue of [`ProgramProbe::AwaitedBySeveral`] does before it signals, and the
/// value it signals.
pub const SOURCE: [u32; 2] = [11, 4];
pub const SIGNALLED: u64 = 9;

/// What the textures of [`ProgramProbe::HeapThroughArguments`] are filled with, and the word its
/// argument buffer adds.
pub const READ_TEXELS: [u32; 2] = [2, 1];
pub const SAMPLED_TEXELS: [u32; 2] = [3, 8];
pub const ADDED: u32 = 1000;
/// How long the wait behind the command buffer enqueued and dropped goes on: its place is never given
/// up, so the wait ends by this bound alone.
pub const BLOCKED: Duration = Duration::from_secs(3);
/// The bytes of its argument buffer: two addresses, two texture IDs, a word and its padding.
pub const REACHED_BYTES: usize = 40;

/// The argument buffer's bytes: `members` are its two addresses and its two texture IDs.
pub fn reached_bytes(members: [u64; 4]) -> Vec<u8> {
    let added = [ADDED.to_le_bytes(), [0; 4]].concat();
    let members = members.into_iter().flat_map(u64::to_le_bytes);
    members.chain(added).collect()
}

/// The commands of [`ProgramProbe::RangeOfADraw`]: command `n` draws columns `2 n` and `2 n + 1`.
/// The ranges its fragments write, one a frame: the last holds no command.
pub const COLUMNS: u32 = 4;
pub const RANGES: [[u32; 2]; 3] = [[1, 2], [3, 1], [2, 0]];

/// The levels of the texture [`ProgramProbe::CountedThroughArguments`] asks for its levels, and
/// its extent.
pub const LEVELS: u32 = 4;
pub const EXTENT: [u32; 2] = [40, 24];

/// The constants of [`ProgramProbe::ResetDescriptors`]: what indices 0 and 1 take before the reset,
/// and what index 1 takes behind it.
pub const BEFORE_RESET: [u32; 2] = [11, 22];
pub const AFTER_RESET: u32 = 33;

/// Its stage inputs: the threads, and the words of the two buffers, of which a thread reads a pair
/// from the first, 4 bytes into each 16, and a word from the second.
pub const STAGED: u32 = 8;
pub fn staged_words() -> [Vec<u32>; 2] {
    let pairs = (0..4 * STAGED).map(|word| word + 1).collect();
    let ones = (0..STAGED).map(|word| 50 + word).collect();
    [pairs, ones]
}
pub const STAGED_ADDED: u32 = 1_000_000;

/// The layers of the array of [`ProgramProbe::AliasedKinds`], the bytes between the rows of the
/// texture over its buffer, the rounds, and what step `step` writes: a factor and an addend.
pub const LAYERS: u32 = 2;
pub const ROW_BYTES: usize = 256;
pub const ROUNDS: usize = 2;
pub fn aliased(step: usize) -> [u32; 2] {
    [2 * step as u32 + 3, 100 * step as u32 + 1]
}
/// The words a round reads back: the array's texels, the target's and the texture's over the buffer.
pub const ROUND_WORDS: usize = (LAYERS as usize + 2) * WORDS;
