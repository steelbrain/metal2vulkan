//! Set 1's stack-first sampler lists (`crate::arrays`): a placement keeps its entries inline
//! and, where the sampler arrays are displaced, appends each array it does not name with no
//! sampler; a placement and a changed list past `SAMPLER_ARRAYS` entries spill to the heap with
//! every entry kept in order.

use crate::arrays::{InlineChanged, InlineSamplers};
use crate::floor::SAMPLER_ARRAYS;
use ash::vk::{self, Handle};

#[test]
fn placement_stays_inline_and_appends_missing_defaults_when_displaced() {
    let s0 = vk::Sampler::from_raw(10);
    let s2 = vk::Sampler::from_raw(20);
    let input = [(0, Some(s0)), (2, Some(s2))];

    let kept = InlineSamplers::placement(&input, false);
    assert!(kept.spilled.is_none());
    assert_eq!(kept.as_slice(), &input);

    let replaced = InlineSamplers::placement(&input, true);
    assert!(replaced.spilled.is_none());
    assert_eq!(
        replaced.as_slice(),
        &[(0, Some(s0)), (2, Some(s2)), (1, None)]
    );
}

#[test]
fn placement_and_changed_spill_cleanly_past_sampler_arrays() {
    let s = |id| vk::Sampler::from_raw(id);
    let extra = [
        (0, Some(s(1))),
        (1, Some(s(2))),
        (2, Some(s(3))),
        (0, Some(s(4))),
    ];
    let placed = InlineSamplers::placement(&extra, false);
    assert!(placed.spilled.is_some());
    assert_eq!(placed.as_slice(), &extra);

    let mut changed = InlineChanged::new();
    assert!(changed.is_empty());
    for i in 0..SAMPLER_ARRAYS as usize + 2 {
        changed.push((i % SAMPLER_ARRAYS as usize, s(i as u64 + 1)));
    }
    assert!(changed.spilled.is_some());
    assert_eq!(changed.as_slice().len(), SAMPLER_ARRAYS as usize + 2);
}
