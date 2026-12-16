// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
use super::{with_input_writes, InPlace, IN_PLACE_COLORS};
use crate::pass::MAX_COLOR_ATTACHMENTS;
use ash::vk::{self, Handle};

#[test]
fn in_place_reads_keep_each_metal_colour_and_the_texture_slots() {
    for mask in 0..1u32 << MAX_COLOR_ATTACHMENTS {
        let mut reads = InPlace::default();
        for color in (0..MAX_COLOR_ATTACHMENTS as u32).rev() {
            if mask & (1 << color) != 0 {
                reads.read_color(color);
            }
        }
        assert_eq!(reads.reads(), mask != 0);
        for color in 0..MAX_COLOR_ATTACHMENTS as u32 {
            assert_eq!(reads.reads_color(color), mask & (1 << color) != 0);
        }
        assert!(!reads.reads_color(MAX_COLOR_ATTACHMENTS as u32));
        assert!(!reads.reads_color(u32::MAX));
    }
    let mut reads = InPlace::default();
    reads.slots.push((4, 1));
    assert!(reads.reads());
    assert!(!reads.reads_color(1));
}

#[test]
fn input_writes_keep_the_binding_of_each_view_past_holes() {
    let set = vk::DescriptorSet::from_raw(71);
    for mask in 0..1u32 << IN_PLACE_COLORS {
        let views = (0..IN_PLACE_COLORS).map(|color| {
            (mask & (1 << color) != 0).then(|| vk::ImageView::from_raw(100 + u64::from(color)))
        });
        let mut calls = 0;
        with_input_writes(set, views, |writes| {
            calls += 1;
            assert_eq!(writes.len(), mask.count_ones() as usize);
            let colors = (0..IN_PLACE_COLORS).filter(|color| mask & (1 << color) != 0);
            for (w, color) in writes.iter().zip(colors) {
                assert_eq!(w.dst_set, set);
                assert_eq!(w.dst_binding, color);
                assert_eq!(w.dst_array_element, 0);
                assert_eq!(w.descriptor_count, 1);
                assert_eq!(
                    w.descriptor_type.as_raw(),
                    vk::DescriptorType::INPUT_ATTACHMENT.as_raw()
                );
                assert!(w.p_next.is_null());
                assert!(!w.p_image_info.is_null());
                // SAFETY: with_input_writes holds one image info per write through this call.
                let info = unsafe { &*w.p_image_info };
                assert_eq!(info.image_view.as_raw(), 100 + u64::from(color));
                assert_eq!(
                    info.image_layout.as_raw(),
                    vk::ImageLayout::GENERAL.as_raw()
                );
                assert_eq!(info.sampler, vk::Sampler::null());
            }
        });
        assert_eq!(calls, 1);
    }
}
