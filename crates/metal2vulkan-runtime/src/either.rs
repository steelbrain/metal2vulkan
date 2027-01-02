//! A draw or dispatch recorded with two pipelines, one of which runs: the plain pipeline of a
//! function that reaches a texture buffer through a handle, and its words twin
//! (`crate::pipeline::Twins`), which tests at each access whether the texture buffer is held as
//! words.
//!
//! The twin is wanted only where a texture buffer held as words lives, and one made in a heap the
//! encoder declared may come to live after the call is recorded and before it runs
//! (`crate::pipeline::WordsRun::Heap`). So the call is recorded as two indirect commands, and one
//! of the two has a count of 0. Which, its segment's submission says ([`settle`]): the submit
//! thread stages a segment once every event it waits for is reached, so a texture buffer made while
//! the command buffer was held behind one is seen too.
//!
//! Neither pipeline tests which of the two should run, for a test costs: a kernel whose accesses
//! each test their texture's word, or whose entry chooses once between a copy with the tests and
//! one without, took 130% and 38% more GPU time than its plain pipeline on an RTX 2080, where this
//! takes the plain pipeline's (docs/runtime/TEXTURE-GAPS.md).

use crate::counters::{Counters, Metric};
use crate::program::{Lives, Program};
use crate::ring::{Placed, Reserved};

/// The most words of an indirect command: `VkDrawIndexedIndirectCommand`'s.
const WORDS: usize = 5;

/// A call's two indirect commands, one after the other in the ring: its plain pipeline's, then its
/// words twin's.
pub(crate) struct Either {
    commands: Reserved,
    /// Where a command's count lies in it: one that leaves it nothing to run at 0.
    count_at: u64,
    /// How far the second lies past the first.
    second: u64,
    /// The call's count.
    count: u32,
}

impl Either {
    /// The ring's bytes the two commands `command` take.
    pub(crate) fn bytes(command: &[u32]) -> u64 {
        2 * 4 * command.len() as u64
    }

    /// Writes `command` twice into `commands`, its [`bytes`](Self::bytes), the words of a
    /// `VkDispatchIndirectCommand`, a `VkDrawIndirectCommand` or a `VkDrawIndexedIndirectCommand`
    /// whose word `count` is a count: the second's is 0, as no texture buffer held as words lives
    /// while the call is recorded.
    pub(crate) fn new(commands: Reserved, command: &[u32], count: usize) -> Either {
        debug_assert!(count < command.len() && command.len() <= WORDS);
        let mut bytes = [0; 2 * 4 * WORDS];
        for (at, word) in command.iter().chain(command).enumerate() {
            let word = if at == command.len() + count {
                0
            } else {
                *word
            };
            bytes[4 * at..4 * at + 4].copy_from_slice(&word.to_le_bytes());
        }
        // SAFETY: twice the command's words are reserved, and its command buffer still records.
        unsafe { commands.write(0, &bytes[..8 * command.len()]) };
        Either {
            commands,
            count_at: 4 * count as u64,
            second: 4 * command.len() as u64,
            count: command[count],
        }
    }

    /// Where the plain pipeline's command lies, and the words twin's.
    pub(crate) fn placed(&self) -> [Placed; 2] {
        let first = self.commands.placed;
        let second = Placed {
            address: first.address + self.second,
            buffer: first.buffer,
            offset: first.offset + self.second,
        };
        [first, second]
    }
}

/// Before a segment of a queue of `program` is submitted, that recorded `calls`: where a texture
/// buffer held as words lives in the program ([`Lives::WordBuffer`]), each runs its words twin, else its plain pipeline, as recorded.
pub(crate) fn settle(counters: &Counters, program: &Program, calls: &[Either]) {
    if calls.is_empty() || program.live(Lives::WordBuffer) == 0 {
        return;
    }
    for call in calls {
        // SAFETY: both counts lie in the bytes reserved, whose command buffer's segment is not
        // submitted yet.
        unsafe {
            (call.commands).write(call.count_at, &0u32.to_le_bytes());
            (call.commands).write(call.second + call.count_at, &call.count.to_le_bytes());
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        counters.ran_twin();
    }
    counters.count_by(Metric::TestedWordRuns, calls.len() as u64);
}
