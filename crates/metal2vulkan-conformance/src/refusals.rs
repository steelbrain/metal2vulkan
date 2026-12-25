//! Creations Metal refuses, and host waits that end with nothing signalled, each beside the
//! nearest ones it takes.
//!
//! Two programs, each answered as [`Facts`] under names both sides state:
//!
//! - [`RefusalProbe::PastTheirMemory`]: the textures of [`PLACES`] over buffers and a texture
//!   buffer in a placement heap, one of each pair inside the memory and one past it;
//! - [`RefusalProbe::UnsignalledWaits`]: `waitUntilSignaledValue:timeoutMS:` for values the event
//!   has not reached and has, alone and from two threads.

use crate::api_probes::Facts;
use std::time::Duration;

/// Which program [`crate::case::Side::refusal_probe`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalProbe {
    PastTheirMemory,
    UnsignalledWaits,
}

/// The bytes of a row of the 2D textures, and the bytes from one row to the next: 64 texels of
/// `RGBA8Unorm`.
pub const ROW: u64 = 256;

/// The texels of a row.
pub const TEXELS: u32 = 64;

/// A buffer whose length is its whole allocation on an Apple GPU, which allocates in 16 KiB.
pub const WHOLE: u64 = 16384;

/// A buffer an Apple GPU allocates 32768 bytes for.
pub const SHORT: u64 = 20000;

/// What a texture over a buffer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// A texture buffer of so many texels.
    Texels(u32),
    /// A 2D texture of so many rows.
    Rows(u32),
}

/// One `newTextureWithDescriptor:offset:bytesPerRow:` of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub name: &'static str,
    /// The buffer's length.
    pub length: u64,
    pub shape: Shape,
    pub offset: u64,
}

impl Place {
    /// `bytesPerRow`.
    pub const fn pitch(self) -> u64 {
        match self.shape {
            Shape::Texels(texels) => texels as u64 * 4,
            Shape::Rows(_) => ROW,
        }
    }

    /// The byte after the texture's last texel.
    pub const fn end(self) -> u64 {
        let rows = match self.shape {
            Shape::Texels(_) => 1,
            Shape::Rows(rows) => rows as u64,
        };
        self.offset + rows * self.pitch()
    }
}

/// The textures over buffers. None ends past its buffer's length and inside its allocation: those
/// are [`crate::cases::buffer_tails`]'.
pub const PLACES: [Place; 6] = [
    Place {
        name: "texels/to-the-last-byte",
        length: WHOLE,
        shape: Shape::Texels(TEXELS),
        offset: WHOLE - ROW,
    },
    Place {
        name: "texels/past-the-last-byte",
        length: WHOLE,
        shape: Shape::Texels(2 * TEXELS),
        offset: WHOLE - ROW,
    },
    Place {
        name: "rows/to-the-last-byte",
        length: WHOLE,
        shape: Shape::Rows(63),
        offset: ROW,
    },
    Place {
        name: "rows/one-past-the-last-byte",
        length: WHOLE,
        shape: Shape::Rows(64),
        offset: ROW,
    },
    Place {
        name: "rows/inside-a-short-buffer",
        length: SHORT,
        shape: Shape::Rows(78),
        offset: 0,
    },
    Place {
        name: "rows/past-a-short-buffers-allocation",
        length: SHORT,
        shape: Shape::Rows(129),
        offset: 0,
    },
];

/// The place whose texture is read back once every other one was made or refused.
pub const READ_BACK: Place = PLACES[2];

/// The bytes the read-back holds.
pub const READ_BYTES: u64 = READ_BACK.end() - READ_BACK.offset;

/// The bytes of the placement heap.
pub const HEAP_BYTES: u64 = 64 << 10;

/// The texels of the heap's texture buffer.
pub const HEAP_TEXELS: u32 = 1024;

/// The bytes each buffer holds: byte `i` is `i % 251 + 1`, never 0.
pub fn pattern(length: u64) -> Vec<u8> {
    (0..length).map(|i| (i % 251) as u8 + 1).collect()
}

/// The offset of the last texture of `size` bytes that fits the heap at a multiple of `align`.
pub fn last_place(size: u64, align: u64) -> u64 {
    (HEAP_BYTES - size) / align * align
}

/// The timeout of the wait that ends with its value not reached.
pub const SHORT_WAIT: Duration = Duration::from_millis(20);

/// What the host's waits of [`RefusalProbe::UnsignalledWaits`] ask of an event, the same calls on
/// both sides.
pub trait Waited: Sync {
    fn set(&self, value: u64);
    /// A command buffer that signals `value`, committed.
    fn signalled_by_the_gpu(&self, value: u64) -> crate::case::Answer<()>;
    fn value(&self) -> u64;
    fn wait(&self, value: u64, timeout: Duration) -> bool;
}

/// The waits, on a new event.
pub fn unsignalled_waits(event: &dyn Waited, bound: Duration) -> crate::case::Answer<Facts> {
    let mut facts = Facts::new()
        .truth("new/no-timeout/for-1", event.wait(1, Duration::ZERO))
        .truth("new/short/for-1", event.wait(1, SHORT_WAIT))
        .count("new/value", event.value());
    event.set(1);
    facts = facts
        .truth("at-1/no-timeout/for-1", event.wait(1, Duration::ZERO))
        .truth("at-1/no-timeout/for-2", event.wait(2, Duration::ZERO));
    let (of_2, of_3, held) = std::thread::scope(|scope| {
        let (told_2, hears_2) = std::sync::mpsc::channel();
        let (told_3, hears_3) = std::sync::mpsc::channel();
        scope.spawn(move || told_2.send(event.wait(2, bound)));
        scope.spawn(move || told_3.send(event.wait(3, bound)));
        event.set(2);
        let of_2 = hears_2.recv() == Ok(true);
        let held = hears_3.try_recv().is_err();
        event.set(3);
        (of_2, hears_3.recv() == Ok(true), held)
    });
    facts = facts
        .truth("two-threads/for-2/at-2", of_2)
        .truth("two-threads/for-3/still-waits-at-2", held)
        .truth("two-threads/for-3/at-3", of_3);
    event.signalled_by_the_gpu(4)?;
    Ok(facts
        .truth("signalled-by-the-gpu/for-4", event.wait(4, bound))
        .truth("at-4/no-timeout/for-5", event.wait(5, Duration::ZERO))
        .count("at-4/value", event.value()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every place ends inside its buffer or past its allocation on an Apple GPU.
    #[test]
    fn no_place_ends_in_its_buffers_tail() {
        for place in PLACES {
            let allocated = place.length.next_multiple_of(16384);
            let end = place.end();
            assert!(end <= place.length || end > allocated, "{}", place.name);
        }
        assert!(READ_BACK.end() == READ_BACK.length);
    }

    /// The heap's last place fits and the next one does not.
    #[test]
    fn the_last_place_is_the_last() {
        for (size, align) in [(4096, 16), (4096, 4096), (16384, 16384), (4160, 256)] {
            let at = last_place(size, align);
            assert!(at + size <= HEAP_BYTES && at + align + size > HEAP_BYTES);
        }
    }
}
