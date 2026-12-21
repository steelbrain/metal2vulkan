//! A render encoder's argument tables (`crate::render_encoder`): clearing them keeps each table's
//! slots and allocation and resets the count of copied textures and the memoryless slots; default
//! tables hold no slots.

use crate::encoder::{BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS};
use crate::render_encoder::Tables;

#[test]
fn clear_preserves_backing_allocations_and_resets_flags() {
    let mut table = Tables::new();
    let b_ptr = table.buffers.as_ptr();
    let t_ptr = table.textures.as_ptr();
    let s_ptr = table.samplers.as_ptr();
    table.copied = 3;
    table.memoryless = 0b101;
    table.clear();
    assert_eq!(table.buffers.len(), BUFFER_SLOTS as usize);
    assert_eq!(table.textures.len(), TEXTURE_SLOTS as usize);
    assert_eq!(table.samplers.len(), SAMPLER_SLOTS as usize);
    assert_eq!(table.buffers.as_ptr(), b_ptr);
    assert_eq!(table.textures.as_ptr(), t_ptr);
    assert_eq!(table.samplers.as_ptr(), s_ptr);
    assert_eq!(table.copied, 0);
    assert_eq!(table.memoryless, 0);
    assert!(Tables::default().buffers.is_empty());
}
