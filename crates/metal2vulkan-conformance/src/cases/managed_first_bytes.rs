//! What the first command to use a new Managed buffer reads, where the program wrote the bytes after
//! another command buffer was committed and named no range of them
//! ([`crate::case::Side::managed_first_bytes`]).
//!
//! # What Metal says of it
//!
//! `MTLBuffer.h` asks a `didModifyRange:` after a write into a Managed buffer's `contents`, so the
//! order is not one it promises an answer for; programs write a new buffer so all the same, and the
//! oracle reads the bytes written. It keeps one copy of the buffer. A device that keeps two must take
//! the new buffer's bytes at the commit that first uses it to answer the same: one that takes them at
//! the next commit of any command buffer reads the zeros the buffer was made with.
//!
//! # The buffer's form on the runtime
//!
//! The runtime's side makes the buffer with all of its bytes the program's
//! (`Device::new_managed_buffer` with `copied` its length), as a consumer makes one whose bytes a
//! program may write at any time after. The suite's other Managed buffers are made with `copied` 0
//! ([`crate::case::Side::managed_buffer`], [`crate::managed_naming`]): their device copy is zeros
//! until a range is named, so they owe no first bytes and show nothing of this.
//!
//! # Why it is safe
//!
//! A fill of a Shared buffer and a copy between two buffers of [`LENGTH`] bytes, each waited for.

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites};

/// The case's name.
pub const MANAGED_FIRST_BYTES: &str = "managed-new-buffer-written-after-another-commit";

/// The buffer's bytes.
pub const LENGTH: usize = 256;

/// The site of the bytes the blit read.
const READ: &str = "read";

/// What the program writes: no byte of it is zero.
fn written() -> Vec<u8> {
    (0..LENGTH).map(|at| (at % 251) as u8 + 1).collect()
}

/// [`MANAGED_FIRST_BYTES`].
pub struct ManagedFirstBytes;

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(ManagedFirstBytes)]
}

impl Case for ManagedFirstBytes {
    fn name(&self) -> &'static str {
        MANAGED_FIRST_BYTES
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("written", &written())])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match side.managed_first_bytes(&written()) {
            Ok(read) => {
                let layout = ByteLayout::buffer(0, read.len() as u64, Element::U8);
                sites.push(Node::leaf(READ, Observed::bytes(read, layout)));
            }
            Err(failure) => sites.push(Node::leaf(READ, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One case, whose bytes differ from a new buffer's zeros in every place.
    #[test]
    fn every_byte_written_differs_from_a_new_buffer_s() {
        let cases = all();
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].name(), MANAGED_FIRST_BYTES);
        assert_eq!(written().len(), LENGTH);
        assert!(written().iter().all(|&byte| byte != 0));
        assert!(cases[0].allowances().is_empty());
    }
}
