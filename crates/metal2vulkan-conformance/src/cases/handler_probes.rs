//! What a handler that does not return holds back, and the order a queue's handlers run in
//! ([`crate::handler_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`BEHIND_COMPLETED`] | a completed handler blocks: whether a command buffer committed behind it on its queue, and one of another queue, run on the GPU, which statuses they and the blocked one read, which of their handlers run and whether `waitUntilCompleted` returns before the handler does; and the order of every handler once it is let go |
//! | [`BEHIND_SCHEDULED`] | the same behind a scheduled handler that blocks |
//! | [`IN_ORDER`] | eight command buffers of one queue, a scheduled and two completed handlers each: each kind runs in commit order, one at a time, a handler reads its own command buffer's status as reached, and a wait for the last returns after every completed handler |

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::handler_probes::{HandlerProbe, Kind, COMPLETED_EACH, FILL, FILLED_WITH, MANY};
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const BEHIND_COMPLETED: &str = "behind-a-blocked-completed-handler";
pub const BEHIND_SCHEDULED: &str = "behind-a-blocked-scheduled-handler";
pub const IN_ORDER: &str = "handlers-of-one-queue-in-order";

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family.
pub struct HandlerProbes {
    name: &'static str,
    probe: HandlerProbe,
}

/// The family.
pub fn all() -> [HandlerProbes; 3] {
    [
        (BEHIND_COMPLETED, HandlerProbe::Behind(Kind::Completed)),
        (BEHIND_SCHEDULED, HandlerProbe::Behind(Kind::Scheduled)),
        (IN_ORDER, HandlerProbe::InOrder),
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
