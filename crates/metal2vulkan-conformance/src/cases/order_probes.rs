//! Which work saw which, over queues, events, buffer textures and indirect commands, in programs no
//! other family makes ([`crate::order_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`ENQUEUED`] | eight command buffers one thread enqueues, each encoded and committed by a thread of its own, the last one's first: they work on one buffer in the enqueue order |
//! | [`HANDLERS`] | the order of three completed and two scheduled handlers on each of two command buffers of a queue |
//! | [`WAITS_PASSED`] | command buffers of four queues that wait for one shared event at 2, 5, 5 and 6: the host sets 5, which lets three go and not the last, then 6 |
//! | [`IN_THE_MIDDLE`] | a signal between two dispatches of one command buffer: the host's `waitUntilSignaledValue:timeoutMS:` answers and a listener is called while the rest waits, the first dispatch's words are there to read, and the listener lets the rest go on |
//! | [`LISTENER_COMMITS`] | a listener that encodes and commits, on another queue, the work the first command buffer waits for in its middle |
//! | [`EVENTS_ALONE`] | eight command buffers of nothing but a wait and a signal, in turn over two queues, the waiting ones committed first; then a wait for a value passed long before |
//! | [`BEHIND_A_WAITER`] | one queue's command buffer fills 1 MiB, signals a shared event and has a completed handler that stays 20 ms; another queue's waits for the value: once that one completed, the event reads the value or a higher one. [`BEHIND_A_WAITER_FIRST`] commits the waiting one first, [`BEHIND_A_WAITER_IN_ITS_HANDLER`] reads in its completed handler, and [`BEHIND_A_WAITER_OF_THREE`] signals 1, 2 and 3 and waits for 2 |
//! | [`BUFFER_TEXTURES`] | two textures and the untracked Private buffer under them: one texture is written, the buffer worked on whole, the other texture read and written, and the buffer copied out, a fence between each two encoders |
//! | [`COMMANDS`] | one indirect command buffer of points, triangles, strips and both index types with a strip that restarts, draws of no instance and no index, one command reset and one never encoded, executed over three ranges in three frames whose buffers change; and a compute pipeline made for indirect command buffers dispatched directly |

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::order_probes::{
    corner_words, index_words, values, BehindAWaiter, OrderProbe, AFTER, AWAITED, BEFORE,
    BUFFER_WORDS, COMMANDS as DRAWN, COMPLETED_HANDLERS, ENQUEUED as EACH, EXECUTED, FILLED,
    FILLED_FIRST, HANDLED, HANDLER_STAYS, IN_TURN, ROW_BYTES, SCHEDULED_HANDLERS, SET_FIRST,
    SET_LAST, STEPPED, WAITED_BYTE, WORDS, WORKED,
};
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const ENQUEUED: &str = "enqueued-by-one-thread-committed-by-many";
pub const HANDLERS: &str = "handlers-of-one-command-buffer-in-order";
pub const WAITS_PASSED: &str = "event-value-set-above-pending-waits";
pub const IN_THE_MIDDLE: &str = "event-signalled-in-the-middle";
pub const LISTENER_COMMITS: &str = "commits-from-a-listener";
pub const EVENTS_ALONE: &str = "command-buffers-of-events-alone";
pub const BEHIND_A_WAITER: &str = "event-value-behind-a-waiter";
pub const BEHIND_A_WAITER_FIRST: &str = "event-value-behind-a-waiter-committed-first";
pub const BEHIND_A_WAITER_IN_ITS_HANDLER: &str = "event-value-in-a-waiters-handler";
pub const BEHIND_A_WAITER_OF_THREE: &str = "event-value-behind-a-waiter-of-three-signals";
pub const BUFFER_TEXTURES: &str = "textures-over-one-buffer-in-turn";
pub const COMMANDS: &str = "indirect-commands-of-several-kinds";

/// The fixture every probe takes its functions from.
const FIXTURE: Fixture = Fixture::new("api_orders");

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family: a probe, and the entry points it runs.
pub struct OrderProbes {
    name: &'static str,
    probe: OrderProbe,
    entries: &'static [&'static str],
}

/// The family.
pub fn all() -> [OrderProbes; 12] {
    let case = |name, probe, entries| OrderProbes {
        name,
        probe,
        entries,
    };
    let of_words = |name, probe| case(name, probe, &["aor_words"]);
    let behind = |name, how| of_words(name, OrderProbe::ValueBehindAWaiter(how));
    let one = BehindAWaiter {
        waiter_first: false,
        in_its_handler: false,
        signals: 1,
        awaited: 1,
    };
    [
        of_words(ENQUEUED, OrderProbe::EnqueuedByOneThread),
        of_words(HANDLERS, OrderProbe::HandlersInOrder),
        of_words(WAITS_PASSED, OrderProbe::WaitsPassed),
        of_words(IN_THE_MIDDLE, OrderProbe::SignalledInTheMiddle),
        of_words(LISTENER_COMMITS, OrderProbe::ListenerCommits),
        of_words(EVENTS_ALONE, OrderProbe::EventsAlone),
        behind(BEHIND_A_WAITER, one),
        behind(
            BEHIND_A_WAITER_FIRST,
            BehindAWaiter {
                waiter_first: true,
                ..one
            },
        ),
        behind(
            BEHIND_A_WAITER_IN_ITS_HANDLER,
            BehindAWaiter {
                in_its_handler: true,
                ..one
            },
        ),
        behind(
            BEHIND_A_WAITER_OF_THREE,
            BehindAWaiter {
                signals: 3,
                awaited: 2,
                ..one
            },
        ),
        case(
            BUFFER_TEXTURES,
            OrderProbe::BufferTextures,
            &["aor_fill", "aor_step", "aor_texels", "aor_words"],
        ),
        case(
            COMMANDS,
            OrderProbe::IndirectCommands,
            &["aor_corner", "aor_value", "aor_texels", "aor_words"],
        ),
    ]
}

impl OrderProbes {
    /// The words the probe runs with, beside its functions.
    fn words(&self) -> Vec<u32> {
        let mut words = vec![WORDS as u32];
        match self.probe {
            OrderProbe::EnqueuedByOneThread => words.extend(EACH.as_flattened()),
            OrderProbe::HandlersInOrder => {
                words.extend([HANDLED, COMPLETED_HANDLERS, SCHEDULED_HANDLERS].map(|n| n as u32));
                words.extend(EACH[..HANDLED].as_flattened());
            }
            OrderProbe::WaitsPassed => {
                let values = AWAITED.into_iter().chain([SET_FIRST, SET_LAST]);
                words.extend(values.map(|value| value as u32));
                words.extend(BEFORE);
            }
            OrderProbe::SignalledInTheMiddle => words.extend([BEFORE, AFTER].concat()),
            OrderProbe::ListenerCommits => words.extend([BEFORE, EACH[1], AFTER].concat()),
            OrderProbe::EventsAlone => {
                words.push(IN_TURN as u32);
                words.extend(BEFORE);
            }
            OrderProbe::ValueBehindAWaiter(how) => {
                words.extend([how.waiter_first, how.in_its_handler].map(u32::from));
                words.extend([how.signals, how.awaited].map(|value| value as u32));
                words.extend([FILLED_FIRST as u32, HANDLER_STAYS.as_millis() as u32]);
                words.push(WAITED_BYTE.into());
            }
            OrderProbe::BufferTextures => {
                words.extend([BUFFER_WORDS, ROW_BYTES].map(|n| n as u32));
                words.extend([FILLED, WORKED, STEPPED].concat());
            }
            OrderProbe::IndirectCommands => {
                for command in &DRAWN {
                    // The debug form names the kind of draw, its counts and whether it is reset.
                    let stated = format!("{command:?}").into_bytes();
                    words.extend(stated.into_iter().map(u32::from));
                }
                for frame in 0..EXECUTED.len() {
                    words.extend(corner_words(frame));
                    words.extend(values(frame));
                }
                words.extend(index_words());
                words.extend(EXECUTED.as_flattened());
                words.extend(BEFORE);
            }
        }
        words
    }
}

impl Case for OrderProbes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(self.entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        let words: Vec<u8> = (self.words().iter())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        inputs.push(Input::bytes("words", &words));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        match side.order_probe(self.probe, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}
