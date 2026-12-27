//! For a build under `--cfg m2v_draws_checked` alone, which tests run whole programs through: each
//! draw recorded through what the last one left ([`RenderCommandEncoder::draw_again`]) is followed by
//! the draw that asks everything, of the same call, as though the encoder had found nothing yet. It
//! finds the content, the facts, the push bytes, the vertex buffers and the dynamic state from what
//! is set and bound, and what the pass owes; the driver records none of it. Where the first left all
//! as the second would, the second has the draw alone left to record, and changes nothing of what
//! the encoder and its command buffer note. Anything else stops the program.

use super::{recording, Call, LastDraw, RenderCommandEncoder, ALL, TABLES};
use crate::command;
use crate::recorded_calls::during_unrecorded;
use crate::render::RenderCompiled;
use crate::shadow::Area;
use crate::unordered::Early;
use ash::vk;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// The draws compared, of every device of the process.
static CHECKED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The thread records a draw again, to compare it.
    static CHECKS: Cell<bool> = const { Cell::new(false) };
}

/// Whether the thread records a draw again, to compare it: nothing of it is counted.
pub(crate) fn checks() -> bool {
    CHECKS.get()
}

/// Prints how many draws were compared, as a device ends.
pub(crate) fn report() {
    let checked = CHECKED.load(Ordering::Relaxed);
    eprintln!("draws checked: {checked} recorded after another as one that asks everything");
}

impl RenderCommandEncoder {
    /// Checks the draw of `call` just recorded.
    pub(super) fn check_drawn_again(
        &mut self,
        primitives: (vk::PrimitiveTopology, bool),
        call: Call<'_>,
        instances: Option<[u32; 2]>,
    ) {
        // Where a test records what its draws record, it compares them itself.
        if crate::recorded_calls::records() {
            return;
        }
        let (settled, dirty, before) = (self.settled, self.dirty, self.standing());
        let filled = self.push_filled;
        let (push, blocks) = (self.push.clone(), self.blocks.clone());
        let device = recording(&mut self.building).device.clone();
        // What the device tests read of the last draw.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let (pushed, logged) = {
            let building = recording(&mut self.building);
            (building.last_draw_push.clone(), building.loop_log.len())
        };
        self.facts.held = false;
        self.push_filled = false;
        self.dirty_offsets = [0; TABLES];
        self.dirty = ALL;
        recording(&mut self.building).last_draw = LastDraw::default();
        let mut drawn = Ok(());
        CHECKS.set(true);
        let recorded = during_unrecorded(&device, || {
            drawn = self.draw::<true>(primitives, call, instances);
        });
        CHECKS.set(false);
        drawn.expect("a draw that asks everything, after one that did not");
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let building = recording(&mut self.building);
            building.last_draw_push = pushed;
            building.loop_log.truncate(logged);
        }
        self.settled = settled;
        // A draw of nothing records no state and fills no push bytes: what is set waits for the next.
        if recorded.is_empty() {
            (self.dirty, self.push_filled) = (dirty, filled);
        }
        let state = self.pipeline.as_ref().expect("a content");
        let made = &state.inner.compiled.draws.blocks;
        // A spilled block is written again elsewhere in the ring, and its address pushed.
        let mut held = push;
        for (block, made) in blocks.iter().zip(made) {
            let Some((_, at)) = *made else { continue };
            let at = at as usize..at as usize + 8;
            let address = u64::from_le_bytes(held[at.clone()].try_into().expect("eight bytes"));
            let there = (device.core().ring).bytes_at(|own| {
                (address.checked_sub(own.address)).filter(|offset| *offset < own.len)
            });
            let there = there.expect("a spilled block's address in the ring");
            let shown = block.len().min(there.len());
            assert_eq!(there[..shown], block[..shown], "a spilled block's bytes");
            held[at.clone()].copy_from_slice(&self.push[at]);
        }
        let spills = *made != [None; TABLES];
        let more: Vec<&String> = (recorded.iter())
            .filter(|line| !line.starts_with("\"vkCmdDraw"))
            .filter(|line| !(spills && line.starts_with("\"vkCmdPushConstants\"")))
            .collect();
        assert!(
            more.is_empty(),
            "a short draw left {more:#?} to one that asks everything"
        );
        assert_eq!(held, self.push, "a short draw's push bytes");
        assert_eq!(blocks, self.blocks, "a short draw's spilled blocks");
        let differs = before.differs(&self.standing());
        assert!(
            differs.is_empty(),
            "a short draw left {differs:?} other than one that asks everything"
        );
        CHECKED.fetch_add(1, Ordering::Relaxed);
    }

    /// What the encoder and its command buffer note of the draws so far.
    fn standing(&self) -> Standing {
        let building = self.building.as_deref().expect("an encoder that records");
        let content = self.pipeline.as_ref().expect("a content");
        Standing {
            content: std::ptr::from_ref(&*content.inner.compiled),
            vertex: self.facts.vertex.clone(),
            facts: (self.facts.host, self.facts.nil),
            state: (self.primitives, self.hidden, self.dirty),
            early: self.early,
            ordered: [
                self.wrote,
                self.drew,
                self.pass_drew,
                self.follows,
                self.read_before,
                self.owed,
                self.pixel_owed,
            ],
            colors: [
                self.cleared,
                self.unordered,
                self.read_alone,
                self.sampled_alone,
                self.read_beyond,
                u8::from(self.beyond_owed),
            ],
            drawn_since: self.drawn_since.clone(),
            building: building.standing(),
        }
    }
}

/// What an encoder and its command buffer note of the draws so far.
struct Standing {
    content: *const RenderCompiled,
    vertex: Vec<(u32, vk::Buffer, u64, u64)>,
    facts: (bool, super::Owns),
    state: ((vk::PrimitiveTopology, Option<bool>), bool, u32),
    early: Option<Early>,
    /// What wrote and drew, and what a barrier owes.
    ordered: [bool; 7],
    colors: [u8; 6],
    drawn_since: Vec<Area>,
    building: command::Standing,
}

impl Standing {
    /// The parts of which it differs from `other`.
    fn differs(&self, other: &Standing) -> Vec<&'static str> {
        let (a, b) = (&self.building, &other.building);
        [
            ("the content", self.content == other.content),
            ("the vertex buffers found", self.vertex == other.vertex),
            ("the facts", self.facts == other.facts),
            ("the state", self.state == other.state),
            ("the stages that wait", self.early == other.early),
            ("what the pass owes", self.ordered == other.ordered),
            ("the colours", self.colors == other.colors),
            ("where it drew", self.drawn_since == other.drawn_since),
            ("the memory reached", a.reached == b.reached),
            ("the memory written", a.written == b.written),
            ("the pipeline bound", a.bound == b.bound),
            ("the planes bound", a.planes == b.planes),
            ("the index buffer", a.index == b.index),
            ("the vertex buffers", a.vertex == b.vertex),
            ("the unordered writes", a.unordered == b.unordered),
            ("the dynamic state", a.dynamic == b.dynamic),
            ("the segment", a.numbers == b.numbers),
            ("what is kept", a.kept == b.kept),
            ("the textures over buffers", a.overs == b.overs),
        ]
        .into_iter()
        .filter_map(|(what, alike)| (!alike).then_some(what))
        .collect()
    }
}
