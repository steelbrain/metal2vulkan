//! The stack-first list of a pass's image memory barriers (`crate::render_encoder`): up to
//! `INLINE_BARRIERS` it holds them inline, past that it spills to the heap, every barrier kept in
//! push order.

use crate::render_encoder::{InlineBarriers, INLINE_BARRIERS};
use ash::vk;

#[test]
fn inline_and_spilled_preserve_order_without_losing_items() {
    let mut buf = InlineBarriers::new();
    assert!(buf.is_empty());
    assert!(buf.as_slice().is_empty());

    for i in 0..INLINE_BARRIERS as u32 {
        let b = vk::ImageMemoryBarrier2::default().src_queue_family_index(i);
        buf.push(b);
    }
    assert!(buf.spilled.is_none());
    assert_eq!(buf.as_slice().len(), INLINE_BARRIERS);

    // Spill past the stack capacity and keep pushing.
    for i in INLINE_BARRIERS as u32..(INLINE_BARRIERS as u32 + 5) {
        let b = vk::ImageMemoryBarrier2::default().src_queue_family_index(i);
        buf.push(b);
    }
    assert!(buf.spilled.is_some());
    let got: Vec<u32> = buf
        .as_slice()
        .iter()
        .map(|b| b.src_queue_family_index)
        .collect();
    let want: Vec<u32> = (0..(INLINE_BARRIERS as u32 + 5)).collect();
    assert_eq!(got, want);
}
