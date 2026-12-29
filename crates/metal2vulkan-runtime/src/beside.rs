//! The bytes a command buffer's draws read as words of a buffer and as texels of a linear image
//! over it, on a driver of [`DriverBug::WordsBesideTexels`](crate::floor::DriverBug::WordsBesideTexels):
//! there one of the two can come out of a cache in the other's order where no barrier stands between
//! them, though nothing wrote the bytes and Vulkan asks for none.
//!
//! Such images are rare, so nothing is noted until a draw reads one. The first draw that reads an
//! image meets every buffer the command buffer keeps so far, whenever it was used; from there on each
//! draw says which of the images' bytes it reads, and either way. One that turns to the other way of
//! reading an image's bytes first ends the rendering for a barrier
//! (`RenderCommandEncoder::reads_beside`), which orders the bytes of every image. A draw that reads
//! the same bytes both ways itself takes none, as no barrier stands inside a draw.

use crate::over::Span;

/// The images a command buffer holds; for one more, a draw takes a barrier and those it does not
/// read are let go.
const HELD: usize = 32;

/// The bytes a cache line holds, of the longest measured.
const LINE: u64 = 128;

/// The ways of reading bytes.
const TEXELS: u8 = 1;
const WORDS: u8 = 2;

/// An image that a draw read.
struct Image {
    /// The cache lines its texels lie in.
    lines: Span,
    /// How its bytes were read since the last barrier between the two ways, and how the draw at hand
    /// reads them.
    read: u8,
    now: u8,
}

/// The images over buffers a command buffer's draws read, and how each one's bytes were read.
#[derive(Default)]
pub(crate) struct Beside {
    images: Vec<Image>,
    /// A draw read one: from there on each says what it reads.
    looks: bool,
}

impl Beside {
    /// Whether each draw says what it reads.
    pub(crate) fn looks(&self) -> bool {
        self.looks
    }

    /// A draw reads `texels` of images and `words` of buffers: whether a barrier goes before it.
    /// `kept` says whether a buffer used so far in the command buffer lies over bytes of a span,
    /// asked for each image once.
    pub(crate) fn read(
        &mut self,
        texels: impl Iterator<Item = Span>,
        words: impl Iterator<Item = Span>,
        kept: impl Fn(Span) -> bool,
    ) -> bool {
        let mut full = false;
        for span in texels {
            let lines = Span {
                start: span.start / LINE * LINE,
                end: span.end.next_multiple_of(LINE),
                ..span
            };
            if let Some(image) = self.images.iter_mut().find(|image| image.lines == lines) {
                image.now = TEXELS;
                continue;
            }
            self.looks = true;
            if self.images.len() >= HELD && !full {
                self.images.retain(|image| image.now != 0);
                full = true;
            }
            self.images.push(Image {
                lines,
                read: if kept(lines) { WORDS } else { 0 },
                now: TEXELS,
            });
        }
        for span in words {
            for image in &mut self.images {
                if image.lines.meets(span) {
                    image.now |= WORDS;
                }
            }
        }
        let turns = |image: &Image| match image.now {
            TEXELS => image.read & WORDS != 0,
            WORDS => image.read & TEXELS != 0,
            _ => false,
        };
        let met = full || self.images.iter().any(turns);
        for image in &mut self.images {
            image.read = if met {
                image.now
            } else {
                image.read | image.now
            };
            image.now = 0;
        }
        met
    }

    /// The command buffer begins.
    pub(crate) fn begin(&mut self) {
        self.looks = false;
        self.images.clear();
    }
}
