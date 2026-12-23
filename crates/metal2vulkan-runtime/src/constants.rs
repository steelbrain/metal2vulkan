//! The constant data a pipeline holds for a stage (the translator's `StageModule::constant_data`):
//! the program-scope constants of a function that has more than 16 KiB of them, or one its function
//! reads through a pointer that may also hold an address loaded from memory.
//!
//! Metal keeps such data once, in memory of the pipeline's own, and so does the runtime: the first
//! dispatch or draw that reads it copies it into memory of the ring's type (`crate::ring`), which
//! the GPU reads by address with no copy of its own, a chunk of the ring where it fits one and a
//! block of its own where it does not. Every dispatch and draw pushes that address (the
//! translator's `PushField::ConstantDataAddress`), nothing writes the memory again, and the
//! content's drop gives it back.

use crate::device::Core;
use crate::error::Error;
use crate::ring::Writes;
use std::sync::{Arc, OnceLock};

/// A stage's constant data, and the memory that holds it once a dispatch or a draw read it.
pub(crate) struct Constants {
    bytes: Arc<[u8]>,
    held: OnceLock<Held>,
}

/// Where the data lies.
struct Held {
    address: u64,
    writes: Writes,
}

/// Two are equal where their data is.
impl PartialEq for Constants {
    fn eq(&self, other: &Constants) -> bool {
        self.bytes == other.bytes
    }
}

impl Constants {
    pub(crate) fn new(bytes: Arc<[u8]>) -> Constants {
        Constants {
            bytes,
            held: OnceLock::new(),
        }
    }

    /// Puts the data in memory, where no call has.
    ///
    /// Err: as [`Writes::write`].
    pub(crate) fn hold(&self, core: &Core) -> Result<(), Error> {
        if self.held.get().is_some() {
            return Ok(());
        }
        let mut writes = Writes::default();
        let address = writes.write(core, &self.bytes)?.address;
        // Another thread's call held it first: this one's memory, which no work reads, goes back.
        if let Err(beside) = self.held.set(Held { address, writes }) {
            beside.writes.give_back(core);
        }
        Ok(())
    }

    /// The data's address, a multiple of 16; 0 before [`hold`](Self::hold).
    pub(crate) fn address(&self) -> u64 {
        self.held.get().map_or(0, |held| held.address)
    }

    /// Gives the memory back, once no work that reads it is left.
    pub(crate) fn release(&mut self, core: &Core) {
        if let Some(held) = self.held.take() {
            held.writes.give_back(core);
        }
    }
}
