//! The runtime's hand-overs of memory another API shares, against its documented contract
//! (`docs/REPLAY-STREAM.md`, section 10, the `hand-over` line): for each frame, the acquires and
//! releases the runtime counted (`Metrics::external_acquires`, `Metrics::external_releases`)
//! beside those its contract at this commit gives for what the frame's records did, as the
//! backend counts it (`new_runtime::exported`): the submission parts that used an exported
//! surface's textures (`handover_parts`), the surfaces whose making a submission carried
//! (`handover_makings`) and the pictures landed (`handover_landings`). A frame in which the CPU
//! uploaded into or read such a texture (`handover_unjudged`), whose submissions the backend does
//! not see, is not judged.
//!
//! The contract is the runtime's `Metrics` docs: an acquire for each `vkQueueSubmit2` whose
//! command buffers or uploads use memory another API shares, at its head, and a release for each
//! such call, at its end, and one more for each submission that carries the making of exported
//! memory (`metal2vulkan-runtime`'s `counters.rs`, `external_acquires` and `external_releases`).
//! A landing (`Surface::external_writes_done`) records nothing of its own in place. The player
//! waits for every command buffer after its commit, so each commit is a submission of its own.

use super::new_runtime::{LANDINGS, MAKINGS, PARTS, UNJUDGED};
use super::player::Counts;

/// The contract at this commit, in the line's words.
const CONTRACT: &str = "acquires = parts, releases = parts + makings";

/// The acquires and releases the contract gives a frame of `parts`, `makings` and `landings`.
fn expected(parts: u64, makings: u64, _landings: u64) -> (u64, u64) {
    (parts, parts + makings)
}

/// The report's `hand-over` line, where any frame used, made or landed in memory another API
/// shares: the frames whose acquires and releases agree with the contract, those that differ, and
/// those not judged, and the first that differs.
pub(super) fn line(frames: &[Counts]) -> Option<String> {
    let of = |counts: &Counts, key: &str| counts.executed.get(key).copied().unwrap_or(0);
    let shared = |c: &Counts| of(c, PARTS) + of(c, MAKINGS) + of(c, LANDINGS) + of(c, UNJUDGED);
    if !frames.iter().any(|frame| shared(frame) > 0) {
        return None;
    }
    let (mut agree, mut differ, mut unjudged) = (0, 0, 0);
    let mut first = None;
    for (at, frame) in frames.iter().enumerate() {
        if of(frame, UNJUDGED) > 0 {
            unjudged += 1;
            continue;
        }
        let (acquires, releases) = (
            of(frame, "external_acquires"),
            of(frame, "external_releases"),
        );
        let want = expected(of(frame, PARTS), of(frame, MAKINGS), of(frame, LANDINGS));
        match (acquires, releases) == want {
            true => agree += 1,
            false => {
                differ += 1;
                first.get_or_insert((at, acquires, want.0, releases, want.1));
            }
        }
    }
    let first = first.map_or(String::new(), |(at, a, wa, r, wr)| {
        format!(
            "; the first that differs: frame {at} acquires {a} want {wa}, releases {r} want {wr}"
        )
    });
    Some(format!(
        "hand-over against the runtime's contract ({CONTRACT}): {agree} frames agree, {differ} \
         differ, {unjudged} not judged{first}"
    ))
}
