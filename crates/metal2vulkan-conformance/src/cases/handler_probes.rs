//! What a handler that does not return holds back, the order a queue's handlers run in, and the
//! calls a program makes inside one ([`crate::handler_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`BEHIND_COMPLETED`] | a completed handler blocks: whether a command buffer committed behind it on its queue, and one of another queue, run on the GPU, which statuses they and the blocked one read, which of their handlers run and whether `waitUntilCompleted` returns before the handler does; and the order of every handler once it is let go |
//! | [`BEHIND_SCHEDULED`] | the same behind a scheduled handler that blocks |
//! | [`IN_ORDER`] | eight command buffers of one queue, a scheduled and two completed handlers each: each kind runs in commit order, one at a time, a handler reads its own command buffer's status as reached, and a wait for the last returns after every completed handler |
//! | [`IN_SCHEDULED`] | the calls a program makes inside a scheduled handler: a command buffer of the same queue and one of another made and committed, a shared event's waits for what they signal and for a value nothing signals, both waits for the other queue's command buffer, a texture written and read, and a Managed buffer made and copied |
//! | [`IN_COMPLETED`] | the same inside a completed handler |
//! | [`IN_LISTENER`] | the same inside the block of a shared event's listener |

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::handler_probes::{
    Caller, HandlerProbe, Kind, COMMITTED_INSIDE, COMPLETED_EACH, FILL, FILLED_WITH, MANY, WRITTEN,
};
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const BEHIND_COMPLETED: &str = "behind-a-blocked-completed-handler";
pub const BEHIND_SCHEDULED: &str = "behind-a-blocked-scheduled-handler";
pub const IN_ORDER: &str = "handlers-of-one-queue-in-order";
pub const IN_SCHEDULED: &str = "calls-inside-a-scheduled-handler";
pub const IN_COMPLETED: &str = "calls-inside-a-completed-handler";
pub const IN_LISTENER: &str = "calls-inside-a-listener-block";

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family.
pub struct HandlerProbes {
    name: &'static str,
    probe: HandlerProbe,
}

/// The family.
pub fn all() -> [HandlerProbes; 6] {
    let within = |kind| HandlerProbe::CallsIn(Caller::Handler(kind));
    [
        (BEHIND_COMPLETED, HandlerProbe::Behind(Kind::Completed)),
        (BEHIND_SCHEDULED, HandlerProbe::Behind(Kind::Scheduled)),
        (IN_ORDER, HandlerProbe::InOrder),
        (IN_SCHEDULED, within(Kind::Scheduled)),
        (IN_COMPLETED, within(Kind::Completed)),
        (IN_LISTENER, HandlerProbe::CallsIn(Caller::Listener)),
    ]
    .map(|(name, probe)| HandlerProbes { name, probe })
}

impl Case for HandlerProbes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let program = format!("{:?}", self.probe);
        let mut numbers = FILL.to_le_bytes().to_vec();
        match self.probe {
            HandlerProbe::Behind(_) => numbers.extend(FILLED_WITH),
            HandlerProbe::InOrder => numbers.extend([MANY as u8, COMPLETED_EACH as u8]),
            HandlerProbe::CallsIn(_) => {
                numbers.extend(COMMITTED_INSIDE);
                numbers.extend(WRITTEN);
            }
        }
        Ok(vec![
            Input::bytes("program", program.as_bytes()),
            Input::bytes("numbers", &numbers),
        ])
    }

    fn answers_vary(&self) -> bool {
        true
    }

    fn record_runs(&self) -> u32 {
        // Each answer is an order of the implementation's threads.
        5
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match side.handler_probe(self.probe) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}
