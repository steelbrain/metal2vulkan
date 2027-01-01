//! What `getBytes` reads of a texture ahead of the program.
//!
//! Metal answers `getBytes:` from memory the CPU reaches, so programs call it once a row, or once a
//! texel: WebKit's `gl.readPixels` reads every row in a call of its own. Here each call that reads
//! the image submits a copy and waits for it, which costs more than the copy of a few rows does. A
//! call that reads the texels beside the last one's therefore copies more than it asks for, and
//! keeps them for the calls that follow.
//!
//! # What may be kept
//!
//! Metal's contract is that the program has waited for the work that writes the texture, and a
//! write it waited for may have come between two calls. So the texels kept answer a call only
//! while the device was given nothing since their copy: no submission and no upload
//! ([`Moment`]). Work committed and not yet submitted is work no program has waited for. What was
//! submitted before the copy, of whichever queue, and may still run as the call is made, is in the
//! texels: the device has one `VkQueue`, and the copy runs behind every earlier command of it. Only
//! an image nothing else names is kept: no texture over a buffer, in a heap's bytes, or in a
//! surface's or another API's memory, whose bytes change with no work of the device's. (A Shared
//! heap's texture has an image of its own on a device without unified memory.) Texels kept stay right
//! once the device is lost, and answer a call then, which needs no work of the device.
//!
//! # How much is read
//!
//! [`widened`]: a call beside the last box read takes that box's whole width and
//! [`GROWTH`] times its rows, in the direction the program goes, or, beside it in the same rows,
//! the level's whole width; at most a band ([`BAND_LEN`](crate::staging::BAND_LEN)). Where the
//! kept texels are out of date, the next call starts again with what it asks for. So no program
//! makes more submissions than one a call, and one that reads rows while others submit copies
//! five rows for two it reads. One that reads two boxes side by side and no more copies their
//! rows whole for them: for two texels at most 256 KiB, 16,384 texels of 16 bytes.
//!
//! # How much is held
//!
//! A device keeps one [`RowsAhead`] between calls, whose allocation is at most a band, as what it
//! holds is ([`RowsAhead::room`]), and gives it back once quiet
//! ([`Gauges::read_ahead_bytes`](crate::Gauges::read_ahead_bytes)). A call takes it for its time, so
//! that no call waits for another's copy: of calls made at the same time each holds its own, of at
//! most a band too, and the last to return leaves its in the device.

use crate::counters::{Counters, Gauge};
use crate::submit::Moment;
use crate::texture::{CopyUnit, Image, Placed};
use std::sync::{Arc, Weak};

/// How many times the rows of the last box the next one holds.
const GROWTH: u32 = 4;

/// The last box read of an image, and its texels while they may be current.
pub(crate) struct RowsAhead {
    /// The image, which another at the same address is not while this is held.
    image: Weak<Image>,
    /// The image's box that was read, and its unit.
    read: Option<(Placed, CopyUnit)>,
    /// The box's rows, packed, where they were kept: their bytes, and when they were read.
    pub(crate) bytes: Vec<u8>,
    kept: Option<Moment>,
    /// The device's, whose [`Gauge::ReadAheadBytes`] counts the allocation of `bytes`.
    counters: Counters,
}

impl Drop for RowsAhead {
    fn drop(&mut self) {
        self.let_go();
    }
}

/// What a call does.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Read {
    /// Its texels are kept: the offset of its first in them, and the bytes from one of their rows
    /// to the next.
    Kept { offset: usize, row: usize },
    /// It copies this box, its own or more.
    Copy(Placed),
}

impl RowsAhead {
    /// Nothing read yet, of the device that `counters` counts.
    pub(crate) fn new(counters: &Counters) -> RowsAhead {
        RowsAhead {
            image: Weak::new(),
            read: None,
            bytes: Vec::new(),
            kept: None,
            counters: counters.clone(),
        }
    }

    /// Frees the allocation of the bytes.
    fn let_go(&mut self) {
        (self.counters).fall_by(Gauge::ReadAheadBytes, self.bytes.capacity() as u64);
        self.bytes = Vec::new();
    }

    /// How a call that reads `asked` of `image`, in blocks of `unit`, gets its texels, where the
    /// level is `level` texels large and `most` bytes may be read at once. `now` answers what the
    /// device was given so far, and is asked only where texels are kept that would do.
    pub(crate) fn read(
        &self,
        image: &Arc<Image>,
        asked: &Placed,
        unit: &CopyUnit,
        level: [u32; 2],
        most: u64,
        now: impl FnOnce() -> Moment,
    ) -> Read {
        if !std::ptr::eq(self.image.as_ptr(), Arc::as_ptr(image)) {
            return Read::Copy(*asked);
        }
        let Some((last, as_unit)) = &self.read else {
            return Read::Copy(*asked);
        };
        let same = as_unit == unit
            && (last.level, last.layer) == (asked.level, asked.layer)
            && last.size[2] == 1
            && asked.size[2] == 1
            && last.origin[2] == asked.origin[2];
        if !same {
            return Read::Copy(*asked);
        }
        if let (Some(kept), true) = (self.kept, holds(last, asked)) {
            if now() != kept {
                return Read::Copy(*asked);
            }
            let [x, y] = [0, 1]
                .map(|axis| ((asked.origin[axis] - last.origin[axis]) / unit.block[axis]) as usize);
            let row = row_bytes(last.size[0], unit) as usize;
            return Read::Kept {
                offset: y * row + x * unit.bytes as usize,
                row,
            };
        }
        Read::Copy(widened(last, asked, unit, level, most))
    }

    /// Room for `len` bytes, to read a box into: what was kept is gone. No more is allocated than
    /// the longest box took, where a vector that grows doubles what it has.
    pub(crate) fn room(&mut self, len: usize) -> &mut [u8] {
        self.kept = None;
        if self.bytes.capacity() < len {
            // The old bytes are of no use: they go before the new ones are made.
            self.let_go();
            self.bytes.reserve_exact(len);
            (self.counters).rise_by(Gauge::ReadAheadBytes, self.bytes.capacity() as u64);
        }
        self.bytes.resize(len, 0);
        &mut self.bytes
    }

    /// `read` of `image` was read, its packed rows in [`bytes`](Self::bytes) where `kept`.
    pub(crate) fn was_read(
        &mut self,
        image: &Arc<Image>,
        read: Placed,
        unit: CopyUnit,
        kept: Option<Moment>,
    ) {
        self.image = Arc::downgrade(image);
        self.read = Some((read, unit));
        self.kept = kept;
        if kept.is_none() {
            self.let_go();
        }
    }
}

/// Whether every texel of `asked` is one of `last`'s, both of one slice.
pub(crate) fn holds(last: &Placed, asked: &Placed) -> bool {
    (0..2).all(|axis| {
        asked.origin[axis] >= last.origin[axis]
            && asked.origin[axis] + asked.size[axis] <= last.origin[axis] + last.size[axis]
    })
}

/// The bytes of a row of blocks `width` texels wide.
fn row_bytes(width: u32, unit: &CopyUnit) -> u64 {
    u64::from(width.div_ceil(unit.block[0])) * u64::from(unit.bytes)
}

/// The box a call that asks for `asked` copies after one that copied `last` of the same slice: more
/// than `asked` where it lies beside `last`, of at most `most` bytes, inside the level.
pub(crate) fn widened(
    last: &Placed,
    asked: &Placed,
    unit: &CopyUnit,
    level: [u32; 2],
    most: u64,
) -> Placed {
    let end = |of: &Placed, axis: usize| of.origin[axis] + of.size[axis];
    let within = asked.origin[0] >= last.origin[0] && end(asked, 0) <= end(last, 0);
    let mut wide = *asked;
    if within && (asked.origin[1] == end(last, 1) || end(asked, 1) == last.origin[1]) {
        // Above or below it: the next rows that way.
        let block = unit.block[1];
        (wide.origin[0], wide.size[0]) = (last.origin[0], last.size[0]);
        let fit = (most / row_bytes(last.size[0], unit)).min(u64::from(u32::MAX)) as u32;
        let rows = (last.size[1].div_ceil(block).saturating_mul(GROWTH)).min(fit);
        let texels = rows.saturating_mul(block).max(asked.size[1]);
        if asked.origin[1] == end(last, 1) {
            wide.size[1] = texels.min(level[1] - asked.origin[1]);
        } else {
            let bottom = end(asked, 1).next_multiple_of(block);
            wide.origin[1] = bottom.saturating_sub(texels);
            wide.size[1] = end(asked, 1) - wide.origin[1];
        }
    } else if (asked.origin[1], asked.size[1]) == (last.origin[1], last.size[1])
        && (asked.origin[0] == end(last, 0) || end(asked, 0) == last.origin[0])
    {
        // Beside it in the same rows: those rows whole.
        (wide.origin[0], wide.size[0]) = (0, level[0]);
    }
    let bytes = row_bytes(wide.size[0], unit) * u64::from(wide.size[1].div_ceil(unit.block[1]));
    match bytes <= most {
        true => wide,
        false => *asked,
    }
}
