//! Staging: the bytes a copy between a texture and the CPU passes through.
//!
//! The device stages copies in regions of [`REGION_LEN`] bytes, each an allocation of the Shared
//! type of its own, at most [`REGIONS`] of them, 64 MiB in all. The first copy makes the first
//! region on its own thread ([`Work::make_region`](crate::submit::Work::make_region)); a copy that
//! comes while a make runs waits for it, so one region is made at a time. The first region is kept
//! while the device is in use, and through a quiet second (`crate::memory::QUIET_NANOS`) while the
//! device holds a block of the pool, so a copy that fits it allocates no memory, and given back
//! once the device is quiet and holds no block, where no span of it is live. A copy that finds no
//! room in the regions made takes a further region, on its own thread, while fewer than
//! [`REGIONS`] are made, so no copy waits for the GPU before 64 MiB of staging are live; past
//! them it waits for the oldest span's submission ([`Work::stage`](crate::submit::Work::stage)).
//! A further region is given back once no span of it has been live for the quiet time, whether
//! or not the first region is in use, where the device is short of memory, and once the device
//! is quiet ([`Work::idle_region`](crate::submit::Work::idle_region)); the next copy that finds no
//! room makes one again. Each region is a ring: each copy takes a span, which the host writes
//! before the copy is recorded (`replace_region`) or reads once the copy has completed
//! (`get_bytes`), every row packed, so nothing reads a byte of a span that its own copy's writer
//! did not write, and a region's bytes are never zeroed. A span is free again once the submission
//! that carries its copy has completed and no host reads it. The next span goes after the last
//! one taken, or back at the start where the end has no room and the start is free; with no span
//! live the ring starts again at 0. The uploads not yet submitted go without a wait once their
//! spans take half a region, so the GPU copies while the host writes the rest. A copy longer than
//! [`BAND_LEN`] goes in bands of whole rows ([`bands`]), each a span of its own taken once the band
//! before it is recorded: a write's bands go as the half rule sends them, so the GPU copies one
//! band while the host writes the next, and a read's band is copied, waited for and read out
//! before the next is taken. So no copy, of any length, allocates memory past the regions.

use crate::coherence::Range;
use crate::counters::Gauge;
use crate::device::Core;
use crate::error::Error;
use crate::memory::{Loose, Mapping};
use crate::own_buffer::{OwnBuffer, OwnKind};
use ash::vk;
use std::collections::VecDeque;

/// The alignment of every span: a multiple of every texel block's bytes, of the 4 a depth or
/// stencil copy needs, and of every device's optimal copy offset alignment.
pub(crate) const SPAN_ALIGN: u64 = 256;

/// A staging region's bytes.
pub(crate) const REGION_LEN: u64 = 16 << 20;

/// The staging regions a device holds at most: the first, and the further ones copies that find
/// no room take, [`REGION_LEN`] bytes each, 64 MiB in all.
pub(crate) const REGIONS: usize = 4;

/// The longest band of a copy ([`bands`]): a quarter of a region, so two bands the GPU copies
/// and two the host writes meanwhile fit one together.
pub(crate) const BAND_LEN: u64 = REGION_LEN / 4;

/// A band of a copy between a texture and bytes: whole rows of its region, staged in one span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Band {
    /// Its first image of the region (a 3D region's slice) and the images it holds.
    pub(crate) image: u64,
    pub(crate) images: u64,
    /// Its first row of elements in each of its images and the rows it holds.
    pub(crate) row: u64,
    pub(crate) rows: u64,
}

/// The bands of a copy of `images` images of `rows` rows of `row` bytes each, none empty, in
/// order: as many whole images as [`BAND_LEN`] holds, where one image fits it; else, image by
/// image, as many rows as it holds. Each band is a box of the region, one copy region, of at most
/// `BAND_LEN` bytes but where one row is longer, which no texture's is (a row of 16,384 elements
/// of 16 bytes is 256 KiB).
pub(crate) fn bands(row: u64, rows: u64, images: u64) -> impl Iterator<Item = Band> {
    let image = row * rows;
    let (band_images, band_rows) = match image <= BAND_LEN {
        true => (BAND_LEN / image, rows),
        false => (1, (BAND_LEN / row).max(1)),
    };
    (0..images)
        .step_by(band_images as usize)
        .flat_map(move |first| {
            let held = band_images.min(images - first);
            (0..rows).step_by(band_rows as usize).map(move |at| Band {
                image: first,
                images: held,
                row: at,
                rows: band_rows.min(rows - at),
            })
        })
}

/// The ring's arithmetic: its spans, oldest first, each with the progress value at which it is
/// free.
pub(crate) struct Ring {
    len: u64,
    spans: VecDeque<Span>,
    /// The number of the front span; spans are numbered in the order they were taken.
    front: u64,
}

struct Span {
    start: u64,
    end: u64,
    at: At,
    /// A host reads its bytes ([`Texture::get_bytes`](crate::Texture::get_bytes)).
    read: bool,
}

/// Where a span's copy is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum At {
    /// Taken: its bytes are being written, or its copy is being recorded.
    Taken,
    /// Its copy is in an upload not yet submitted.
    Recorded,
    /// Its copy is in the submission of this progress value.
    Submitted(u64),
    /// Given up with no copy recorded.
    Done,
}

/// What frees the ring's oldest span, for a caller that finds no room.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Oldest {
    /// The submission of this progress value completing.
    Submitted(u64),
    /// The uploads not yet submitted going, and then completing.
    Pending,
    /// Another thread finishing its call: writing the span's bytes, or reading them.
    Busy,
}

impl Ring {
    pub(crate) fn new(len: u64) -> Ring {
        Ring {
            len,
            spans: VecDeque::new(),
            front: 0,
        }
    }

    /// For the tests: the ring's bytes.
    #[cfg(test)]
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// Frees the spans at the front that are done: given up, or carried by a submission at or
    /// before `completed` with no host reading them.
    pub(crate) fn reclaim(&mut self, completed: u64) {
        while let Some(span) = self.spans.front() {
            let free = !span.read
                && match span.at {
                    At::Done => true,
                    At::Submitted(value) => value <= completed,
                    At::Taken | At::Recorded => false,
                };
            if !free {
                break;
            }
            self.spans.pop_front();
            self.front += 1;
        }
    }

    /// A span of `len` bytes (at most the ring's) at a multiple of [`SPAN_ALIGN`]: its number and
    /// its offset, where there is room.
    pub(crate) fn take(&mut self, len: u64, read: bool) -> Option<(u64, u64)> {
        debug_assert!(len <= self.len);
        // The end of the last span taken, with none live 0.
        let head = self.spans.back().map_or(0, |span| span.end);
        let after = head.next_multiple_of(SPAN_ALIGN);
        let start = match self.spans.front().map(|span| span.start) {
            None => 0,
            // The live spans lie in `tail..head`: after them, else from the start.
            Some(tail) if head > tail => match after.checked_add(len) {
                Some(end) if end <= self.len => after,
                _ if len <= tail => 0,
                _ => return None,
            },
            // The live spans wrap: the room is `head..tail`.
            Some(tail) => match after.checked_add(len) {
                Some(end) if end <= tail => after,
                _ => return None,
            },
        };
        self.spans.push_back(Span {
            start,
            end: start + len,
            at: At::Taken,
            read,
        });
        Some((self.front + self.spans.len() as u64 - 1, start))
    }

    fn span(&mut self, number: u64) -> Option<&mut Span> {
        let index = number.checked_sub(self.front)?;
        self.spans.get_mut(usize::try_from(index).ok()?)
    }

    /// Moves span `number` on to `at`. Nothing for a span no longer live.
    pub(crate) fn set(&mut self, number: u64, at: At) {
        if let Some(span) = self.span(number) {
            span.at = at;
        }
    }

    /// The host no longer reads span `number`.
    pub(crate) fn unread(&mut self, number: u64) {
        if let Some(span) = self.span(number) {
            span.read = false;
        }
    }

    /// What frees the oldest span; `None` with no span live.
    pub(crate) fn oldest(&self) -> Option<Oldest> {
        let span = self.spans.front()?;
        Some(match span.at {
            At::Submitted(value) if !span.read => Oldest::Submitted(value),
            At::Recorded => Oldest::Pending,
            At::Taken | At::Submitted(_) | At::Done => Oldest::Busy,
        })
    }

    /// For the tests: every live span's offsets and where its copy is.
    #[cfg(test)]
    pub(crate) fn live(&self) -> Vec<(u64, u64, At)> {
        (self.spans.iter())
            .map(|span| (span.start, span.end, span.at))
            .collect()
    }
}

/// One of the device's staging regions, of [`REGION_LEN`] bytes: its buffer on memory of its own,
/// mapped, and its ring.
pub(crate) struct Region {
    pub(crate) own: OwnBuffer,
    pub(crate) ring: Ring,
    /// For a further region: the idle rule's clock (`crate::memory::Pool::clock`) when its pass
    /// first found no span of it live, since when none has been taken; `None` while one is.
    pub(crate) empty_since: Option<u64>,
}

impl Region {
    /// A region, its bytes as the driver leaves them: each user writes a span before it reads it.
    ///
    /// Err: what [`OwnBuffer::make`] returns.
    pub(crate) fn new(core: &Core) -> Result<Region, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let park = crate::device::lock(&core.stands.park_region).take();
            if let Some(park) = park {
                park.wait();
                park.wait();
            }
        }
        Ok(Region {
            own: OwnBuffer::make(core, OwnKind::Staging, REGION_LEN)?,
            ring: Ring::new(REGION_LEN),
            empty_since: None,
        })
    }

    /// The host address of the byte at `offset`, at most the region's length.
    pub(crate) fn host(&self, offset: u64) -> Mapping {
        debug_assert!(offset <= self.own.len);
        // SAFETY: the mapping spans the region, and `offset` is in it or one past its end.
        Mapping::new(unsafe { self.own.host().at(offset) })
    }

    /// It, out of the device's regions, to free.
    pub(crate) fn into_loose(self) -> Loose {
        Loose::Buffer(self.own, Some((Gauge::StagingBytes, REGION_LEN)))
    }
}

/// Where a copy's bytes are staged: span `number` of the region in slot `region` of the device's
/// regions, of `len` bytes at `offset` in its buffer, which spans its allocation `memory` of
/// `size` bytes, at `host` on the host.
pub(crate) struct Stage {
    pub(crate) region: usize,
    pub(crate) number: u64,
    pub(crate) len: u64,
    pub(crate) buffer: vk::Buffer,
    pub(crate) offset: u64,
    pub(crate) host: Mapping,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
}

impl Stage {
    /// The span's bytes, widened to whole atoms of `atom` bytes: what the host's writes before
    /// the copy are flushed over, and its reads after it invalidated over (`crate::coherence`).
    /// The memory is mapped whole, of the Shared type.
    pub(crate) fn range(&self, atom: u64) -> Option<Range> {
        Range::widened(self.memory, self.offset, self.len, self.size, atom)
    }
}
