//! The bytes a command buffer's draws read as words of a buffer and as texels of a linear image
//! over it, on a driver of [`DriverBug::WordsBesideTexels`](crate::floor::DriverBug::WordsBesideTexels):
//! there one of the two can come out of a cache in the other's order where no barrier stands between
//! them, though nothing wrote the bytes and Vulkan asks for none.
//!
//! Such images are rare, so nothing is noted until an encoder binds one, or is told a draw reads
//! one; each is held from there on. The first look at one meets every buffer the command buffer
//! keeps so far, whenever it was used. Buffers over such an image's bytes are rarer still, so while
//! no draw read words of any image's bytes, each image counts as read as texels, and a draw is asked
//! one thing: whether the words it reads meet an image ([`Beside::apart`]). From the first that do,
//! each draw says which images' bytes it reads, and either way ([`Beside::read`]). One that turns to
//! the other way of reading an image's bytes first ends the rendering for a barrier
//! (`RenderCommandEncoder::reads_beside`), which orders the bytes of every image. A draw that reads
//! the same bytes both ways itself takes none, as no barrier stands inside a draw.

use crate::memory::BlockId;
use crate::over::Span;

/// The bytes a cache line holds, of the longest measured.
const LINE: u64 = 128;

/// The ways of reading bytes.
const TEXELS: u8 = 1;
const WORDS: u8 = 2;

/// An image bound, or declared read.
struct Image {
    /// The cache lines its texels lie in.
    lines: Span,
    /// How its bytes were read since the last barrier between the two ways, which says nothing
    /// while no image's were read as words ([`Beside::words`]), and how the draw at hand reads them.
    read: u8,
    now: u8,
}

/// The images over buffers a command buffer's draws may read, and how each one's bytes were read.
#[derive(Default)]
pub(crate) struct Beside {
    /// In the order of the lines' block, start and end, each once.
    images: Vec<Image>,
    /// Where the first image starts and the last of them ends, and the bytes of the longest.
    hull: Option<[(BlockId, u64); 2]>,
    longest: u64,
    /// Whether an image's bytes were read as words since the last barrier. While not, each image
    /// counts as read as texels.
    words: bool,
    /// The places in `images` of those the draw at hand reads.
    reads: Vec<usize>,
}

impl Beside {
    /// Whether each draw says what it reads.
    pub(crate) fn looks(&self) -> bool {
        self.hull.is_some()
    }

    /// Holds the image of `texels`, which draws may read from here on. `kept` says whether a buffer
    /// used so far in the command buffer lies over bytes of a span.
    pub(crate) fn hold(&mut self, texels: Span, kept: impl FnOnce(Span) -> bool) {
        let lines = lines(texels);
        let Err(at) = self.place(lines) else {
            return;
        };
        let read = match kept(lines) {
            true => {
                self.wake();
                WORDS
            }
            false => 0,
        };
        self.images.insert(
            at,
            Image {
                lines,
                read,
                now: 0,
            },
        );
        self.longest = self.longest.max(lines.end - lines.start);
        let (start, end) = ((lines.block, lines.start), (lines.block, lines.end));
        self.hull = Some(match self.hull {
            Some([first, last]) => [first.min(start), last.max(end)],
            None => [start, end],
        });
    }

    /// Whether a draw that reads `words` of buffers, and texels of any image held, leaves all as it
    /// is: no image's bytes were read as words, and none is now.
    #[inline]
    pub(crate) fn apart(&self, mut words: impl Iterator<Item = Span>) -> bool {
        !self.words && !words.any(|span| self.meets(span))
    }

    /// Whether an image holds a byte of `span`.
    #[inline]
    fn meets(&self, span: Span) -> bool {
        let meets = |[first, last]: [(BlockId, u64); 2]| {
            (span.block, span.start) < last && first < (span.block, span.end)
        };
        self.hull.is_some_and(meets) && self.over(span).any(|at| self.images[at].lines.meets(span))
    }

    /// The places of the images that may hold a byte of `span`.
    fn over(&self, span: Span) -> std::ops::Range<usize> {
        let place = |start: u64| {
            (self.images).partition_point(|image| {
                (image.lines.block, image.lines.start) < (span.block, start)
            })
        };
        place(span.start.saturating_sub(self.longest))..place(span.end)
    }

    /// The place of the image of `lines`, or, where none is held, the one it goes to.
    fn place(&self, lines: Span) -> Result<usize, usize> {
        let key = |span: Span| (span.block, span.start, span.end);
        (self.images).binary_search_by_key(&key(lines), |image| key(image.lines))
    }

    /// Notes from here on how each image's bytes are read: so far as texels.
    fn wake(&mut self) {
        if !self.words {
            self.words = true;
            for image in &mut self.images {
                image.read = TEXELS;
            }
        }
    }

    /// A draw reads `texels` of images held and `words` of buffers, and leaves not all as it is
    /// ([`apart`](Self::apart)): whether a barrier goes before it.
    pub(crate) fn read(
        &mut self,
        texels: impl Iterator<Item = Span>,
        words: impl Iterator<Item = Span>,
    ) -> bool {
        self.wake();
        self.reads.clear();
        for span in texels {
            let place = self.place(lines(span));
            debug_assert!(place.is_ok(), "a draw reads an image that is not held");
            if let Ok(at) = place {
                self.reads.push(at);
                self.images[at].now = TEXELS;
            }
        }
        for span in words {
            for at in self.over(span) {
                let image = &mut self.images[at];
                if image.lines.meets(span) {
                    self.reads.push(at);
                    image.now |= WORDS;
                }
            }
        }
        let turns = |&at: &usize| match self.images[at].now {
            TEXELS => self.images[at].read & WORDS != 0,
            WORDS => self.images[at].read & TEXELS != 0,
            _ => false,
        };
        let met = self.reads.iter().any(turns);
        if met {
            self.words = (self.reads.iter()).any(|&at| self.images[at].now & WORDS != 0);
            for image in &mut self.images {
                image.read = 0;
            }
        }
        for &at in &self.reads {
            let image = &mut self.images[at];
            image.read |= image.now;
        }
        for &at in &self.reads {
            self.images[at].now = 0;
        }
        met
    }
}

/// The cache lines the bytes of `span` lie in.
fn lines(span: Span) -> Span {
    Span {
        start: span.start / LINE * LINE,
        end: span.end.next_multiple_of(LINE),
        ..span
    }
}
