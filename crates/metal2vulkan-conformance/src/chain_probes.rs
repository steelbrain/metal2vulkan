//! Probes of what one part of a program leaves to the next: the children of a parallel render
//! encoder, command buffers of several queues that hand a value on, a command buffer that ends
//! with an error among others, a heap's place used again, and objects made on several threads.
//!
//! As [`crate::api_probes`], whose [`Facts`] they answer in: each side writes the program out, and
//! the two sides state the same names. Every wait has a bound, no function loops, and a dispatch is
//! 64 threads.

use crate::api_probes::Facts;

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainProbe {
    /// The children of one parallel render encoder, encoded and ended in several orders.
    ParallelChildren,
    /// Store actions set on a parallel render encoder, and the pass that loads what they stored.
    ParallelStores,
    /// Command buffers of three queues that hand one buffer on by one event, turn after turn.
    ThreeQueues,
    /// An event one command buffer signals twice and a completed handler sets, with waits for each
    /// value on queues of their own.
    SignalledTwice,
    /// A command buffer that ends with an error between two others, on one queue, each committed
    /// once the one before it ended, and another queue's committed behind the error. An Apple M3 Max
    /// (macOS 27.0.1) skipped what the same queue had committed behind the failing one before the
    /// failure came through, with the same error, and ran the skipped ones' completed handlers before
    /// those of the work ahead of them (`probes/error_then_next.m`). Apple documents neither and both
    /// depend on timing, so the case asks for neither; the runtime runs such command buffers.
    ErrorBetween,
    /// A buffer made aliasable, and another in its place in an automatic heap.
    MadeAliasable,
    /// Pipelines, textures, buffers and command buffers made on several threads at once.
    MadeOnThreads,
}

/// The words of the probes' buffers, and the side of their targets in texels, a word each.
pub const WORDS: usize = 64;
pub const SIDE: u32 = 8;

/// A child of [`ChainProbe::ParallelChildren`]: what it draws, and what it sets of the encoder's
/// state, before its draw and after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Child {
    /// The corners of its rectangle, and its colour; none where it draws nothing.
    pub draws: Option<[[f32; 4]; 2]>,
    /// The left half of the target as its viewport and its scissor rectangle, set before the draw.
    pub left_half: bool,
    /// The faces it culls, set after its draw: 1 the front, 2 the back.
    pub culls: u32,
}

/// A colour of 8-bit values.
const fn colour(red: u8, green: u8, blue: u8, alpha: u8) -> [f32; 4] {
    [
        red as f32 / 255.0,
        green as f32 / 255.0,
        blue as f32 / 255.0,
        alpha as f32 / 255.0,
    ]
}

/// The children, in the order they are made. The pipeline adds the source and takes the target by
/// one minus the source's alpha: alpha 1 replaces what is there and alpha 0 adds to it, so another
/// order of the children leaves other texels.
pub const CHILDREN: [Child; 6] = [
    Child {
        draws: Some([[-1.0, -1.0, 1.0, 1.0], colour(16, 32, 48, 255)]),
        left_half: false,
        culls: 1,
    },
    Child {
        draws: Some([[-1.0, -1.0, 1.0, 0.5], colour(5, 0, 7, 0)]),
        left_half: true,
        culls: 2,
    },
    Child {
        draws: Some([[-0.5, -0.5, 1.0, 1.0], colour(64, 96, 0, 255)]),
        left_half: false,
        culls: 1,
    },
    Child {
        draws: None,
        left_half: true,
        culls: 2,
    },
    Child {
        draws: Some([[-1.0, 0.0, 1.0, 1.0], colour(1, 2, 3, 0)]),
        left_half: false,
        culls: 2,
    },
    Child {
        draws: Some([[0.0, -1.0, 0.75, 0.25], colour(9, 0, 100, 0)]),
        left_half: false,
        culls: 0,
    },
];

/// The orders the children are encoded and ended in, one a pass.
pub const ORDERS: [&str; 3] = ["as-made", "the-last-first", "at-once"];

/// The two rectangles and colours of [`ChainProbe::ParallelStores`]: the children's, and what the
/// second pass draws over the whole target where the depth is the children's.
pub const STORED: [[[f32; 4]; 2]; 2] = [
    [[-1.0, -1.0, 0.0, 1.0], colour(200, 0, 0, 255)],
    [[0.5, -1.0, 1.0, 0.0], colour(0, 200, 0, 255)],
];
pub const OVER_THEM: [[f32; 4]; 2] = [[-1.0, -1.0, 1.0, 1.0], colour(0, 0, 50, 255)];

/// The turns of [`ChainProbe::ThreeQueues`], and the factor and addend of queue `queue`'s command
/// buffer of turn `turn`: no two orders of them give the same words.
pub const TURNS: usize = 6;
pub const QUEUES: usize = 3;
pub fn handed_on(turn: usize, queue: usize) -> [u32; 2] {
    [3 + 2 * queue as u32, 1 + (10 * turn + queue) as u32]
}

/// The factor and addend of each region of [`ChainProbe::SignalledTwice`]: the signalling command
/// buffer's two, those of the waits for 1, 2 and 2, and that of the wait for the value the handler
/// sets.
pub const REGIONS: [[u32; 2]; 6] = [[3, 1], [5, 2], [7, 3], [11, 4], [13, 5], [2, 9]];
/// The value each of the four waiting command buffers waits for, and the region it reads.
pub const WAITED: [(u64, usize); 4] = [(1, 0), (2, 1), (2, 1), (SET_BY_THE_HANDLER, 0)];
pub const SET_BY_THE_HANDLER: u64 = 5;

/// The factor and addend of each dispatch of [`ChainProbe::ErrorBetween`]: the first and the last
/// command buffer's of the queue, the other queue's, and the one ahead of the failing copy in its
/// command buffer.
pub const AROUND: [[u32; 2]; 4] = [[3, 1], [5, 2], [7, 3], [11, 4]];

/// The command buffers of [`ChainProbe::ErrorBetween`], the middle one the error's.
pub const ENDED: usize = 3;

/// The bytes of each buffer of [`ChainProbe::MadeAliasable`].
pub const PLACED_BYTES: u64 = 1 << 16;
/// The factor and addend each is written with.
pub const PLACED: [[u32; 2]; 2] = [[3, 1], [5, 2]];

/// The threads of [`ChainProbe::MadeOnThreads`], and the constant of thread `thread`'s function:
/// each two threads make the same one.
pub const THREADS: usize = 8;
pub fn constant(thread: usize) -> u32 {
    100 * (thread as u32 / 2 + 1)
}

/// A colour's four channels, then a rectangle's four corners, as a buffer of floats' words, the
/// rectangle first.
pub fn drawn_words([rectangle, colour]: [[f32; 4]; 2]) -> [u32; 8] {
    let mut words = [0; 8];
    for (word, value) in words.iter_mut().zip(rectangle.into_iter().chain(colour)) {
        *word = value.to_bits();
    }
    words
}

/// What a pass left: its command buffer's status and its target's texels.
pub fn drawn(
    facts: Facts,
    name: &str,
    status: &crate::event_orders::Status,
    texels: &[u32],
) -> Facts {
    facts
        .value(format!("{name}/status"), status.value())
        .words(format!("{name}/texels"), texels)
}
