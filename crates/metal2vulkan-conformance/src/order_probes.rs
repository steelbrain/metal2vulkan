//! Probes of queues, events and indirect command buffers: which work saw which, who was called
//! when, and what the commands of one buffer drew.
//!
//! As [`crate::api_probes`], whose [`Facts`] they answer in: each side writes the program out, and
//! the two sides state the same names. Every wait has a bound.

use crate::api_probes::Facts;
use crate::event_orders::Status;
use std::time::Duration;

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderProbe {
    /// Command buffers one thread enqueues, each encoded and committed by a thread of its own.
    EnqueuedByOneThread,
    /// Three completed and two scheduled handlers on each of two command buffers of a queue.
    HandlersInOrder,
    /// Command buffers of four queues that wait for one shared event at values the host passes and
    /// one it does not.
    WaitsPassed,
    /// A signal in the middle of a command buffer, seen by the host and by a listener that lets
    /// the rest of it go on.
    SignalledInTheMiddle,
    /// A listener that commits the work another queue waits for.
    ListenerCommits,
    /// Command buffers of nothing but waits and signals, in turn over two queues.
    EventsAlone,
    /// What a shared event reads once a command buffer that waited for it completed, while a
    /// handler of the one that signalled it still runs.
    ValueBehindAWaiter(BehindAWaiter),
    /// Two textures over one buffer and the buffer itself, used in turn by encoders fences order.
    BufferTextures,
    /// Commands of several kinds in one indirect command buffer, executed over three frames.
    IndirectCommands,
}

/// The words of the probes' buffers.
pub const WORDS: usize = 64;

/// The factor and the addend of each command buffer of [`OrderProbe::EnqueuedByOneThread`]: no two
/// orders of them give the same words.
pub const ENQUEUED: [[u32; 2]; 8] = [
    [3, 1],
    [5, 2],
    [7, 3],
    [2, 9],
    [11, 4],
    [13, 5],
    [3, 8],
    [5, 6],
];

/// The command buffers of [`OrderProbe::HandlersInOrder`], and each one's handlers of both kinds.
pub const HANDLED: usize = 2;
pub const COMPLETED_HANDLERS: usize = 3;
pub const SCHEDULED_HANDLERS: usize = 2;

/// The values [`OrderProbe::WaitsPassed`]'s command buffers wait for, the value the host sets
/// first, and the one that lets the last go.
pub const AWAITED: [u64; 4] = [2, 5, 5, 6];
pub const SET_FIRST: u64 = 5;
pub const SET_LAST: u64 = 6;

/// The factors and addends of the dispatches before and after an event.
pub const BEFORE: [u32; 2] = [3, 1];
pub const AFTER: [u32; 2] = [5, 2];

/// The command buffers of [`OrderProbe::EventsAlone`].
pub const IN_TURN: usize = 8;

/// How [`OrderProbe::ValueBehindAWaiter`] signals, waits and reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BehindAWaiter {
    /// The one that waits is committed before the one that signals.
    pub waiter_first: bool,
    /// The value is read in the waiting command buffer's completed handler, not by the thread
    /// that waited for it.
    pub in_its_handler: bool,
    /// The signals of the signalling command buffer, 1 and up.
    pub signals: u64,
    /// The value the other waits for.
    pub awaited: u64,
}

/// The words the signalling command buffer fills before its signals, 1 MiB, and how long its
/// completed handler stays.
pub const FILLED_FIRST: usize = 1 << 18;
pub const HANDLER_STAYS: Duration = Duration::from_millis(20);
/// The byte the waiting command buffer fills its word with.
pub const WAITED_BYTE: u8 = 0x5a;

/// The answers of [`OrderProbe::ValueBehindAWaiter`]: how the waiting command buffer ended and the
/// word it filled, its two reads of the event's value, how the signalling one ended, and the value
/// then. A read is told as a relation, so no time enters it.
pub fn behind_a_waiter(
    how: BehindAWaiter,
    (waiter, word): (Status, &[u32]),
    reads: Option<[u64; 2]>,
    (signaller, last): (Status, u64),
) -> Facts {
    Facts::new()
        .value("waiter/status", waiter.value())
        .words("waiter/word", word)
        .truth(
            "first-read/at-least-the-value-waited-for",
            reads.is_some_and(|[first, _]| first >= how.awaited),
        )
        .truth(
            "second-read/no-lower-than-the-first",
            reads.is_some_and(|[first, second]| second >= first),
        )
        .value("signaller/status", signaller.value())
        .count("value-at-the-end", last)
}

/// The bytes between rows of [`OrderProbe::BufferTextures`]'s textures, a multiple of every GPU's
/// alignment, and its buffer's words: 8 rows of 64.
pub const ROW_BYTES: usize = 256;
pub const ROW_WORDS: usize = ROW_BYTES / 4;
pub const BUFFER_WORDS: usize = 8 * ROW_WORDS;
/// What its texture fill, its buffer dispatch and its texture step do.
pub const FILLED: [u32; 2] = [2, 7];
pub const WORKED: [u32; 2] = [3, 1];
pub const STEPPED: [u32; 2] = [5, 4];

/// How a command of [`OrderProbe::IndirectCommands`] draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// `drawPrimitives:` of the corners in order.
    Corners,
    /// `drawIndexedPrimitives:` over 16-bit or 32-bit indices, from the byte the command's indices
    /// start at.
    Indexed { wide: bool, base_vertex: u32 },
}

/// The primitive of a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    Point,
    Triangle,
    TriangleStrip,
}

/// One command: its corners in pixels, its indices, its value in the target, and what it draws.
#[derive(Clone, Copy, Debug)]
pub struct Command {
    pub primitive: Primitive,
    pub drawn: Drawn,
    pub corners: &'static [[f32; 2]],
    pub indices: &'static [u32],
    /// The corners or the indices drawn, and the instances.
    pub count: u32,
    pub instances: u32,
    /// Whether the command is put back as a fresh one after it was encoded.
    pub reset: bool,
}

/// The restart index of 32-bit indices.
const RESTART: u32 = u32::MAX;

/// A rectangle's two triangles.
const fn rectangle(x0: f32, y0: f32, x1: f32, y1: f32) -> [[f32; 2]; 6] {
    [[x0, y0], [x1, y0], [x0, y1], [x1, y0], [x1, y1], [x0, y1]]
}

/// A rectangle's corners as a strip.
const fn strip(x0: f32, y0: f32, x1: f32, y1: f32) -> [[f32; 2]; 4] {
    [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]
}

static LEFT: [[f32; 2]; 6] = rectangle(0.0, 0.0, 2.0, 8.0);
static WHOLE: [[f32; 2]; 6] = rectangle(0.0, 0.0, 8.0, 8.0);
static RIGHT: [[f32; 2]; 6] = rectangle(7.0, 0.0, 8.0, 8.0);
static UPPER: [[f32; 2]; 4] = strip(2.0, 0.0, 4.0, 4.0);
/// Two corners no index names, and a one-pixel-wide column its two instances draw side by side.
static COLUMN: [[f32; 2]; 6] = [
    [0.0, 0.0],
    [8.0, 8.0],
    [4.0, 0.0],
    [5.0, 0.0],
    [4.0, 8.0],
    [5.0, 8.0],
];
static TWO_STRIPS: [[f32; 2]; 8] = [
    [2.0, 4.0],
    [3.0, 4.0],
    [2.0, 5.0],
    [3.0, 5.0],
    [3.0, 6.0],
    [4.0, 6.0],
    [3.0, 8.0],
    [4.0, 8.0],
];
static POINTS: [[f32; 2]; 3] = [[6.5, 1.5], [6.5, 3.5], [6.5, 5.5]];

/// The commands, each at its place in the buffer. The target starts at 0, and command `n` writes
/// [`value`]`(frame, n)`.
pub static COMMANDS: [Option<Command>; 10] = [
    // Two triangles.
    Some(Command {
        primitive: Primitive::Triangle,
        drawn: Drawn::Corners,
        corners: &LEFT,
        indices: &[],
        count: 6,
        instances: 1,
        reset: false,
    }),
    // A strip.
    Some(Command {
        primitive: Primitive::TriangleStrip,
        drawn: Drawn::Corners,
        corners: &UPPER,
        indices: &[],
        count: 4,
        instances: 1,
        reset: false,
    }),
    // The whole target, by no instance.
    Some(Command {
        primitive: Primitive::Triangle,
        drawn: Drawn::Corners,
        corners: &WHOLE,
        indices: &[],
        count: 6,
        instances: 0,
        reset: false,
    }),
    // 16-bit indices past a base vertex, by two instances.
    Some(Command {
        primitive: Primitive::Triangle,
        drawn: Drawn::Indexed {
            wide: false,
            base_vertex: 2,
        },
        corners: &COLUMN,
        indices: &[0, 1, 2, 1, 3, 2],
        count: 6,
        instances: 2,
        reset: false,
    }),
    // 32-bit indices of two strips apart.
    Some(Command {
        primitive: Primitive::TriangleStrip,
        drawn: Drawn::Indexed {
            wide: true,
            base_vertex: 0,
        },
        corners: &TWO_STRIPS,
        indices: &[0, 1, 2, 3, RESTART, 4, 5, 6, 7],
        count: 9,
        instances: 1,
        reset: false,
    }),
    // The whole target, by no index.
    Some(Command {
        primitive: Primitive::Triangle,
        drawn: Drawn::Indexed {
            wide: false,
            base_vertex: 0,
        },
        corners: &WHOLE,
        indices: &[0, 1, 2, 3, 4, 5],
        count: 0,
        instances: 1,
        reset: false,
    }),
    // The whole target, reset.
    Some(Command {
        primitive: Primitive::Triangle,
        drawn: Drawn::Corners,
        corners: &WHOLE,
        indices: &[],
        count: 6,
        instances: 1,
        reset: true,
    }),
    // Three points.
    Some(Command {
        primitive: Primitive::Point,
        drawn: Drawn::Corners,
        corners: &POINTS,
        indices: &[],
        count: 3,
        instances: 1,
        reset: false,
    }),
    // Never encoded.
    None,
    Some(Command {
        primitive: Primitive::Triangle,
        drawn: Drawn::Corners,
        corners: &RIGHT,
        indices: &[],
        count: 6,
        instances: 1,
        reset: false,
    }),
];

/// The commands each frame executes, first and count.
pub const EXECUTED: [[u32; 2]; 3] = [[0, 10], [0, 4], [3, 7]];

/// The most corners and indices a command has, and so the words each has room for.
pub const CORNERS: usize = 8;
pub const INDICES: usize = 9;

/// The value command `at` draws in frame `frame`.
pub fn value(frame: usize, at: usize) -> u32 {
    100 * (frame as u32 + 1) + at as u32 + 1
}

/// Each command's corners in frame `frame`, [`CORNERS`] a command: a frame moves its even
/// commands' corners a pixel down.
pub fn corner_words(frame: usize) -> Vec<u32> {
    let mut words = vec![0; COMMANDS.len() * 2 * CORNERS];
    for (at, command) in COMMANDS.iter().enumerate() {
        let down = if at % 2 == 0 { frame as f32 } else { 0.0 };
        let corners = command.map_or(&[][..], |command| command.corners);
        for (corner, [x, y]) in corners.iter().enumerate() {
            let to = 2 * (CORNERS * at + corner);
            words[to] = x.to_bits();
            words[to + 1] = (y + down).to_bits();
        }
    }
    words
}

/// The bytes each command's indices have room for, a multiple of 4, and the indices of all: 16-bit
/// ones in the low half of the room.
pub const INDEX_ROOM: usize = 4 * INDICES;
pub fn index_words() -> Vec<u32> {
    let mut words = vec![0; COMMANDS.len() * INDICES];
    for (at, command) in COMMANDS.iter().enumerate() {
        let Some(command) = command else { continue };
        let to = at * INDICES;
        if let Drawn::Indexed { wide, .. } = command.drawn {
            for (k, &index) in command.indices.iter().enumerate() {
                match wide {
                    true => words[to + k] = index,
                    false => words[to + k / 2] |= (index & 0xffff) << (16 * (k % 2)),
                }
            }
        }
    }
    words
}

/// The values of all commands in frame `frame`.
pub fn values(frame: usize) -> Vec<u32> {
    (0..COMMANDS.len()).map(|at| value(frame, at)).collect()
}

/// The order handlers were called in: each call's command buffer times 10 plus its place among
/// that command buffer's handlers of the kind.
pub fn called(facts: Facts, kind: &str, calls: &[Option<u64>]) -> Facts {
    let mut facts = facts;
    for (at, call) in calls.iter().enumerate() {
        let name = format!("{kind}/{at}");
        facts = match call {
            Some(call) => facts.count(name, *call),
            None => facts.truth(name, false),
        };
    }
    facts
}
