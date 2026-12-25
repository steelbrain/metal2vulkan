//! The order one queue's command buffers show, and the times of one an event holds back
//! ([`crate::queue_orders`]).
//!
//! - [`ENQUEUE_ORDER`]: `enqueue` reserves a command buffer's place, so two enqueued in one order
//!   and committed in the other run, and call their completed handlers, in the order they were
//!   enqueued;
//! - [`WAITS_DURING_A_HANDLER`]: `waitUntilCompleted` of a queue's earlier command buffer, and a
//!   host wait for an event another queue signals, both answer while a later command buffer's
//!   completed handler has not returned;
//! - [`FAR_EVENT_VALUES`]: the GPU signals and waits for a shared event's values 2^32 and more
//!   apart, up to one past 63 bits;
//! - [`HELD_TIMES`]: what the four times of a command buffer tell while it waits for an event the
//!   host has not signalled, and what a long one's tell in its scheduled handler and while the GPU
//!   still runs it;
//! - [`ENCODERS_TIME`]: `GPUEndTime` less `GPUStartTime` of a command buffer of eight encoders is
//!   the time the same encoders take in a command buffer each, summed, and holds nothing of the
//!   time the host takes between them to encode the next.
//!
//! Each probe fills a few bytes, the long command buffers 1 GiB and 4 GiB in 16 and 64 fills of one
//! buffer, and [`ENCODERS_TIME`]'s nine runs 512 MiB each; a command buffer the host holds back is
//! released before the probe returns, and every wait of the probe's own has a bound.

use crate::case::{Abort, Answer, Case, Input, MetalSource, Side};
use crate::event_orders::HELD_FOR;
use crate::queue_orders::{
    BOUND, ENCODERS, ENCODER_BYTES, FAR_VALUES, FILL, FILLS_AHEAD, RUNNING_BYTES, RUNNING_FILLS,
};
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const ENQUEUE_ORDER: &str = "enqueue-order-against-commit-order";
pub const WAITS_DURING_A_HANDLER: &str = "waits-during-a-completed-handler";
pub const FAR_EVENT_VALUES: &str = "event-values-far-apart";
pub const HELD_TIMES: &str = "times-of-a-held-command-buffer";
pub const ENCODERS_TIME: &str = "gpu-time-of-several-encoders";

/// The site every case's node sits at.
const AT: &str = "order";

/// A case of the family: a probe and the node it answers.
pub struct QueueOrders {
    name: &'static str,
    probe: fn(&mut dyn Side) -> Answer<Node>,
}

/// The family.
pub fn all() -> [QueueOrders; 5] {
    [
        QueueOrders {
            name: ENQUEUE_ORDER,
            probe: |side| Ok(side.enqueue_order()?.node(AT)),
        },
        QueueOrders {
            name: WAITS_DURING_A_HANDLER,
            probe: |side| Ok(side.waits_during_a_handler()?.node(AT)),
        },
        QueueOrders {
            name: FAR_EVENT_VALUES,
            probe: |side| Ok(side.far_event_values()?.node(AT)),
        },
        QueueOrders {
            name: HELD_TIMES,
            probe: |side| Ok(side.held_times()?.node(AT)),
        },
        QueueOrders {
            name: ENCODERS_TIME,
            probe: |side| Ok(side.encoders_time()?.node(AT)),
        },
    ]
}

impl Case for QueueOrders {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let millis = |bound: std::time::Duration| (bound.as_millis() as u64).to_le_bytes();
        let values: Vec<u8> = FAR_VALUES.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut inputs = vec![
            Input::bytes("fill-bytes", &FILL.to_le_bytes()),
            Input::bytes("event-values", &values),
            Input::bytes("wait-bound-millis", &millis(BOUND)),
            Input::bytes("held-for-millis", &millis(HELD_FOR)),
        ];
        let running = match self.name {
            HELD_TIMES => RUNNING_BYTES * u64::from(RUNNING_FILLS),
            WAITS_DURING_A_HANDLER => RUNNING_BYTES * u64::from(FILLS_AHEAD),
            ENCODERS_TIME => ENCODER_BYTES * ENCODERS as u64,
            _ => 0,
        };
        if running > 0 {
            inputs.push(Input::bytes("running-bytes", &running.to_le_bytes()));
        }
        Ok(inputs)
    }

    fn answers_vary(&self) -> bool {
        true
    }

    fn record_runs(&self) -> u32 {
        // Each answer is an order or a bounded wait of the implementation's threads.
        5
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match (self.probe)(side) {
            Ok(node) => sites.push(node),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}
