//! The copy form of attachment reads: what a draw that reads, through a texture, an attachment its
//! own pass renders copies first into the image's shadow, on a device that reads attachments
//! without the attachment feedback loop (`floor::Capabilities::feedback_loop`).
//!
//! An image a draw may read so has one shadow, an image of its format, extent, levels and layers
//! whose home is shader-read-only, made at the first draw that reads it and freed with it. A
//! texture that reaches the rendered level and layer reads the shadow through its second element
//! (`crate::arrays`); one that reaches neither reads the image itself, at home. A draw copies into
//! the shadow what it reads that the shadow does not hold, with no look-ahead: everything it reads
//! at the pass's first draw that reads the image, and later only what is new, as one area of each
//! read where what is new is one. Consecutive passes reading a whole pyramid can keep levels
//! neither renders across their first draws ([`Held::pyramid`]).
//!
//! The pass's draws render the attachment only inside the scissors they record, on its level and
//! layer, so what the shadow holds goes out of date only there: for each shadow, the encoder keeps
//! the areas the draws rendered since the last memory barrier ([`Held::drew`]). A memory barrier
//! after draws, which orders what they rendered before later reads, leaves those areas out of date
//! in what the shadow holds ([`Held::barrier`]), so the next draw that reads the image copies
//! what it reads of them again, beside what it reads past what the shadow holds; a copy brings
//! what it copies up to date. Until the next barrier, a read inside what a copy since the barrier
//! brought up to date copies nothing of what is out of date there, though an area out of date
//! still reaches it where what is left of that area is no one area (a draw over the whole level,
//! then a copy of part of it). Where a draw since the barrier may have written the image other
//! than as its attachment (a draw that writes memory, an indirect command buffer's execution, a
//! copy of the runtime's inside the pass, or an end of the rendering where the pass resolves into
//! the image), the barrier leaves the shadow holding nothing ([`Held::written`]), so the next draw
//! that reads the image copies all it reads again. The rendered areas and those out of date are
//! each at most [`HELD`]; past them, the one area bounding them stands for them. So are the areas
//! brought up to date since the barrier; past them the oldest is forgotten, which may cost a later
//! read a copy, never a stale texel.
//!
//! A draw's copies into one shadow are the regions of one `vkCmdCopyImage`, which share no texel:
//! where two would, the area bounding both stands for them.
//!
//! Where the pass cleared the attachment and the draw is the pass's first, the rendered level and
//! layer holds only the clear colour inside Metal's render area: where every read of that level
//! and layer lies in it alone and inside that area, the shadow's is cleared to the same colour
//! (the pass's clear value, where the shadow matches its format or is an equivalent
//! 8-bit sRGB/UNORM twin endpoint clear) in place of the copy, and the rest of what the draw
//! reads is copied. A draw of the pass recorded before, of any pipeline, leaves the copy.
//!
//! A slot the fragment function reads only at its own pixel (`StageModule::own_pixel_textures`)
//! reads the rectangle of the draw's scissor, a pixel wider each way for its helper invocations,
//! clamped into its level; any other slot reads every level and layer its texture reaches.
//!
//! The copies' bytes are counted by read (at the fragment's own pixel, or all a texture reaches)
//! and by when they come ([`Moment`]).

/// The most areas each list of a shadow's [`Held`] keeps: past them it forgets the oldest it
/// holds, which a later read copies again, and the oldest brought up to date since the barrier,
/// which a later read may copy again, and the one area bounding the areas rendered, or out of
/// date, stands for them.
const HELD: usize = 8;

/// A box of an image's texels: one level, a range of its layers, and a rectangle of the level,
/// each `[first, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Area {
    pub(crate) level: u32,
    pub(crate) layers: [u32; 2],
    pub(crate) x: [u32; 2],
    pub(crate) y: [u32; 2],
}

impl Area {
    /// Whether it holds no texel.
    pub(crate) fn is_empty(&self) -> bool {
        [self.layers, self.x, self.y]
            .iter()
            .any(|&[first, end]| first >= end)
    }

    /// Its texels.
    pub(crate) fn texels(&self) -> u64 {
        [self.layers, self.x, self.y]
            .iter()
            .map(|&[first, end]| u64::from(end.saturating_sub(first)))
            .product()
    }

    /// Whether it holds a texel of level `level`'s layer `layer`.
    pub(crate) fn reaches(&self, (level, layer): (u32, u32)) -> bool {
        !self.is_empty() && self.level == level && self.layers[0] <= layer && layer < self.layers[1]
    }

    /// Whether it holds every texel of `other`.
    fn contains(&self, other: &Area) -> bool {
        self.level == other.level
            && covers(self.layers, other.layers)
            && covers(self.x, other.x)
            && covers(self.y, other.y)
    }

    /// What it shares with `other`, of its level: empty where they share no texel.
    pub(crate) fn meet(&self, other: &Area) -> Area {
        let span = |a: [u32; 2], b: [u32; 2]| [a[0].max(b[0]), a[1].min(b[1])];
        Area {
            level: self.level,
            layers: match self.level == other.level {
                true => span(self.layers, other.layers),
                false => [0, 0],
            },
            x: span(self.x, other.x),
            y: span(self.y, other.y),
        }
    }

    /// The least area of its level that holds it and `other`, an area of the same level.
    fn bound(&self, other: &Area) -> Area {
        let span = |a: [u32; 2], b: [u32; 2]| [a[0].min(b[0]), a[1].max(b[1])];
        Area {
            level: self.level,
            layers: span(self.layers, other.layers),
            x: span(self.x, other.x),
            y: span(self.y, other.y),
        }
    }

    /// What of it to copy where `held` is copied already: what is left of it past `held` where
    /// that is one area (empty where `held` holds all of it), else all of it.
    fn past(&self, held: &Area) -> Area {
        if held.level != self.level || !covers(held.layers, self.layers) {
            return *self;
        }
        match (covers(held.x, self.x), covers(held.y, self.y)) {
            (true, _) => less(self.y, held.y).map_or(*self, |y| Area { y, ..*self }),
            (false, true) => less(self.x, held.x).map_or(*self, |x| Area { x, ..*self }),
            (false, false) => *self,
        }
    }
}

/// Whether `outer` holds every value of `inner`.
fn covers(outer: [u32; 2], inner: [u32; 2]) -> bool {
    outer[0] <= inner[0] && inner[1] <= outer[1]
}

/// `a` but `b`, where what is left is one range, empty where `b` covers `a`; `None` where `b`
/// lies inside `a` and leaves a range on each side.
fn less(a: [u32; 2], b: [u32; 2]) -> Option<[u32; 2]> {
    let [first, end] = a;
    if b[1] <= first || end <= b[0] {
        return Some(a);
    }
    match (b[0] <= first, end <= b[1]) {
        (true, true) => Some([first, first]),
        (true, false) => Some([b[1], end]),
        (false, true) => Some([first, b[0]]),
        (false, false) => None,
    }
}

/// What a draw reads through a slot its fragment function reads only at its own pixel, of a
/// texture whose first level and layer are `level` and `layer` of its image, that level `size`
/// texels: the rectangle bounding the draw's `scissor` (per axis `[first, end)`), a pixel wider
/// each way for its helper invocations, clamped into the level as the read's coordinate is.
/// Empty for an empty scissor, which draws no fragment.
pub(crate) fn own_pixel(level: u32, layer: u32, size: [u32; 2], scissor: [[u32; 2]; 2]) -> Area {
    let span = |[first, end]: [u32; 2], size: u32| match first < end && size > 0 {
        true => {
            let last = size - 1;
            [first.saturating_sub(1).min(last), end.min(last) + 1]
        }
        false => [0, 0],
    };
    let (x, y) = (span(scissor[0], size[0]), span(scissor[1], size[1]));
    let layers = match x[0] < x[1] && y[0] < y[1] {
        true => [layer, layer + 1],
        false => [layer, layer],
    };
    Area {
        level,
        layers,
        x,
        y,
    }
}

/// The width and height of mip `level` for a root image of extent `base`.
pub(crate) fn mip_extent(base: [u32; 2], level: u32) -> [u32; 2] {
    [(base[0] >> level).max(1), (base[1] >> level).max(1)]
}

/// What a draw reads through any other slot: every level and layer of a texture whose first
/// level and layer are `level` and `layer` of its image, of `levels` levels and `layers` layers,
/// the image's first level `size` texels. One area a level.
pub(crate) fn whole(level: u32, levels: u32, layer: u32, layers: u32, size: [u32; 2]) -> Vec<Area> {
    (level..level + levels)
        .map(|level| {
            let [w, h] = mip_extent(size, level);
            Area {
                level,
                layers: [layer, layer + layers],
                x: [0, w],
                y: [0, h],
            }
        })
        .collect()
}

/// Whether a clear of `rendered`, the level and layer a pass cleared that no draw of the pass has
/// rendered since, gives the shadow what the image holds of each of `areas` that reaches it: one
/// does, and each such lies in that level and layer alone and inside Metal's render area `area`
/// (`[width, height]` from the level's origin), which holds only the clear colour.
pub(crate) fn clears(areas: &[Area], rendered: (u32, u32), area: [u32; 2]) -> bool {
    let layer = rendered.1;
    let mut reaching = areas.iter().filter(|a| a.reaches(rendered)).peekable();
    reaching.peek().is_some()
        && reaching
            .all(|a| a.layers == [layer, layer + 1] && a.x[1] <= area[0] && a.y[1] <= area[1])
}

/// Joins sorted or unsorted `(level, [first, end])` subresource ranges where they meet or
/// overlap on the same mip level.
fn join_ranges(mut ranges: Vec<(u32, [u32; 2])>) -> Vec<(u32, [u32; 2])> {
    ranges.sort_unstable();
    let mut joined: Vec<(u32, [u32; 2])> = Vec::new();
    for (level, layers) in ranges {
        if layers[0] >= layers[1] {
            continue;
        }
        match joined.last_mut() {
            Some((last, span)) if *last == level && layers[0] <= span[1] => {
                span[1] = span[1].max(layers[1]);
            }
            _ => joined.push((level, layers)),
        }
    }
    joined
}

/// The subresources `areas` reach, each a level and a range of its layers, the ranges of one level
/// joined where they meet or overlap: what a copy's barriers move, each subresource once.
pub(crate) fn ranges(areas: &[Area]) -> Vec<(u32, [u32; 2])> {
    join_ranges(
        (areas.iter())
            .filter(|area| !area.is_empty())
            .map(|area| (area.level, area.layers))
            .collect(),
    )
}

/// Subresource ranges from `copied` that overwrite their entire mip level (`[0, mip_w) × [0, mip_h)`)
/// and any cleared color subresource `cleared`, safe to transition from `VK_IMAGE_LAYOUT_UNDEFINED`
/// before the clear/copy writes them.
pub(crate) fn full_overwrite_ranges(
    copied: &[Area],
    base: [u32; 2],
    cleared: Option<(u32, u32)>,
) -> Vec<(u32, [u32; 2])> {
    let mut full: Vec<(u32, [u32; 2])> = copied
        .iter()
        .filter(|area| {
            !area.is_empty() && {
                let [w, h] = mip_extent(base, area.level);
                area.x == [0, w] && area.y == [0, h]
            }
        })
        .map(|area| (area.level, area.layers))
        .collect();
    if let Some((level, layer)) = cleared {
        full.push((level, [layer, layer + 1]));
    }
    join_ranges(full)
}

/// Splits each subresource range in `ranges` into contiguous `(discard_from_undefined, range)`
/// runs according to whether each layer is completely overwritten in `full`.
pub(crate) fn away_ranges(
    ranges: &[(u32, [u32; 2])],
    full: &[(u32, [u32; 2])],
) -> Vec<(bool, (u32, [u32; 2]))> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(level, [first, end]) in ranges {
        if first >= end {
            continue;
        }
        let mut cursor = first;
        for &(f_level, [f_first, f_end]) in full {
            if f_level != level || f_end <= cursor || f_first >= end {
                continue;
            }
            if f_first > cursor {
                out.push((false, (level, [cursor, f_first])));
            }
            let hi = f_end.min(end);
            out.push((true, (level, [cursor.max(f_first), hi])));
            cursor = hi;
            if cursor >= end {
                break;
            }
        }
        if cursor < end {
            out.push((false, (level, [cursor, end])));
        }
    }
    out
}

/// `ranges` parted at the rendered `level` and `layer`: whether one of them holds it, and the
/// rest of them without it, which lie at home.
pub(crate) fn parted(
    ranges: &[(u32, [u32; 2])],
    (level, layer): (u32, u32),
) -> (bool, Vec<(u32, [u32; 2])>) {
    let mut rendered = false;
    let mut rest = Vec::new();
    for &(at, [first, end]) in ranges {
        if at == level && (first..end).contains(&layer) {
            rendered = true;
            rest.extend(
                [[first, layer], [layer + 1, end]]
                    .into_iter()
                    .filter(|[first, end]| first < end)
                    .map(|span| (at, span)),
            );
        } else {
            rest.push((at, [first, end]));
        }
    }
    (rendered, rest)
}

/// When a draw copies into a shadow, for its copies' counters
/// ([`Metrics::attachment_read_copy_bytes_first_in_pass`](crate::Metrics::attachment_read_copy_bytes_first_in_pass)
/// and the two beside it), each copy ([`Planned`]) its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moment {
    /// The shadow has held nothing since its pass began.
    FirstInPass,
    /// What a memory barrier after draws, or a draw that reads a colour attachment at its own
    /// pixel after draws, left out of date of what the shadow holds; or what is read after such a
    /// barrier left it holding nothing, a draw before it having maybe written the image other
    /// than as its attachment.
    AfterBarrier,
    /// It holds something, and the draw reads what it does not hold.
    BeyondHeld,
}

/// The bytes of a draw's copies into its pass's shadows, parted for their counters: by read and by
/// [`Moment`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Copied {
    /// Of reads at the fragment's own pixel ([`own_pixel`]).
    pub(crate) own_pixel: u64,
    /// Of reads of all a texture reaches ([`whole`]).
    pub(crate) whole_texture: u64,
    /// Of each [`Moment`].
    pub(crate) first_in_pass: u64,
    pub(crate) after_barrier: u64,
    pub(crate) beyond_held: u64,
}

impl Copied {
    /// A copy of `bytes` for a read at the fragment's own pixel or not, at `moment`.
    pub(crate) fn add(&mut self, bytes: u64, own_pixel: bool, moment: Moment) {
        *match own_pixel {
            true => &mut self.own_pixel,
            false => &mut self.whole_texture,
        } += bytes;
        *match moment {
            Moment::FirstInPass => &mut self.first_in_pass,
            Moment::AfterBarrier => &mut self.after_barrier,
            Moment::BeyondHeld => &mut self.beyond_held,
        } += bytes;
    }

    /// All the copies' bytes.
    pub(crate) fn bytes(&self) -> u64 {
        self.own_pixel + self.whole_texture
    }
}

/// A copy a draw makes into a shadow first ([`Held::plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    pub(crate) area: Area,
    /// Every read it serves is at the fragment's own pixel.
    pub(crate) own_pixel: bool,
    pub(crate) moment: Moment,
}

/// What a shadow holds of its image since the pass's first copy into it, and what of that the
/// pass's draws left out of date: areas it holds, each copied whole, at most [`HELD`] of them; the
/// areas the draws rendered since the last memory barrier, and those barriers left out of date in
/// what it holds, each at most [`HELD`] areas of the rendered level and layer; the areas copies
/// brought up to date since the last barrier, at most [`HELD`]; whether a draw since the barrier
/// may have written the image other than as its attachment; and, for the copies' counters,
/// whether a barrier left it holding nothing since it last held something.
#[derive(Debug, Default)]
pub(crate) struct Held {
    areas: Vec<Area>,
    /// Rendered since the last barrier, while it held something.
    rendered: Vec<Area>,
    /// Out of date in what it holds: rendered before a barrier, after what it holds there was
    /// copied.
    stale: Vec<Area>,
    /// Up to date in what it holds: copied since the last barrier. What of an area out of date
    /// lies inside one is not copied again, though the area out of date, where what is left of it
    /// is no one area, still reaches it.
    fresh: Vec<Area>,
    /// A draw since the last barrier may have written the image other than as its attachment.
    written: bool,
    /// The first draw brought the whole pyramid up to date and nothing could have
    /// changed it since except rendering its attachment level. A barrier cannot restore it.
    pub(crate) pyramid: bool,
    /// A barrier left it holding nothing, and it has held nothing since.
    dropped: bool,
}

impl Held {
    /// The copies a draw that reads `reads` of the image, each with whether it is at the
    /// fragment's own pixel, makes first: for each read, what of it the shadow does not hold, the
    /// least area one held area leaves of it, or all of it, and what of it lies in each area out
    /// of date, but what a copy since the last barrier brought up to date. The copies share no
    /// texel: where two would, the area bounding both stands for them, of reads at the
    /// fragment's own pixel where both are, after a barrier where either is. The shadow holds
    /// every read from then, up to date where the copies reach.
    pub(crate) fn plan(&mut self, reads: &[(Area, bool)]) -> Vec<Planned> {
        let new = self.moment();
        let mut copies = Vec::new();
        for &(read, own_pixel) in reads.iter().filter(|(read, _)| !read.is_empty()) {
            let past = (self.areas.iter())
                .map(|held| read.past(held))
                .min_by_key(Area::texels)
                .unwrap_or(read);
            if !past.is_empty() {
                join(
                    &mut copies,
                    Planned {
                        area: past,
                        own_pixel,
                        moment: new,
                    },
                );
            }
            for stale_area in &self.stale {
                let piece = read.meet(stale_area);
                if !piece.is_empty() && !self.fresh.iter().any(|fresh| fresh.contains(&piece)) {
                    join(
                        &mut copies,
                        Planned {
                            area: piece,
                            own_pixel,
                            moment: Moment::AfterBarrier,
                        },
                    );
                }
            }
            if !past.is_empty() {
                keep(&mut self.areas, read);
            }
        }
        for copy in &copies {
            for areas in [&mut self.stale, &mut self.rendered] {
                areas.retain_mut(|area| {
                    *area = area.past(&copy.area);
                    !area.is_empty()
                });
            }
            keep(&mut self.fresh, copy.area);
        }
        if !self.areas.is_empty() {
            self.dropped = false;
        }
        copies
    }

    /// A draw of the pass rendered `area` of the image, the bounds of its scissors on the
    /// attachment's level and layer: while the shadow holds something, what it holds there is out
    /// of date from the next barrier.
    pub(crate) fn drew(&mut self, area: Area) {
        if !area.is_empty() && !self.areas.is_empty() {
            add(&mut self.rendered, area);
        }
    }

    /// A draw of the pass may have written the image other than as its attachment, or the pass
    /// wrote it outside its draws: the next barrier leaves the shadow holding nothing.
    pub(crate) fn written(&mut self) {
        self.written = true;
        self.pyramid = false;
    }

    /// A memory barrier after draws, or a draw that reads a colour attachment at its own pixel
    /// after draws: what the draws rendered is out of date in what the shadow holds, and where
    /// one may have written the image other than as its attachment, it holds nothing. What copies
    /// brought up to date before it counts no longer.
    pub(crate) fn barrier(&mut self) {
        if self.written {
            self.written = false;
            if !self.areas.is_empty() {
                self.dropped = true;
            }
            self.areas.clear();
            self.rendered.clear();
            self.stale.clear();
            self.fresh.clear();
            return;
        }
        for area in self.rendered.drain(..) {
            add(&mut self.stale, area);
        }
        self.fresh.clear();
    }

    /// When a draw's copies of what is new to the shadow come, taken before the draw plans them.
    fn moment(&self) -> Moment {
        match (self.areas.is_empty(), self.dropped) {
            (false, _) => Moment::BeyondHeld,
            (true, false) => Moment::FirstInPass,
            (true, true) => Moment::AfterBarrier,
        }
    }
}

/// `area` into `areas`, each held whole: an area inside it is dropped, and past [`HELD`] the
/// oldest, which only forgets what is held.
fn keep(areas: &mut Vec<Area>, area: Area) {
    areas.retain(|held| !area.contains(held));
    if areas.len() == HELD {
        areas.remove(0);
    }
    areas.push(area);
}

/// `copy` into `copies`, which share no texel: each copy it shares a texel with goes, and the
/// area bounding both stands for them, until it shares none.
fn join(copies: &mut Vec<Planned>, mut copy: Planned) {
    while let Some(at) = (copies.iter()).position(|c| !c.area.meet(&copy.area).is_empty()) {
        let met = copies.remove(at);
        copy = Planned {
            area: copy.area.bound(&met.area),
            own_pixel: copy.own_pixel && met.own_pixel,
            moment: match copy.moment == met.moment {
                true => copy.moment,
                false => Moment::AfterBarrier,
            },
        };
    }
    copies.push(copy);
}

/// `area` into `areas`, areas of one level and layer: nothing where one of them holds it, else
/// those it holds go; past [`HELD`], the one area bounding them all stands for them.
fn add(areas: &mut Vec<Area>, area: Area) {
    if areas.iter().any(|held| held.contains(&area)) {
        return;
    }
    areas.retain(|held| !area.contains(held));
    match areas.len() == HELD {
        true => {
            let bound = areas.iter().fold(area, |bound, held| bound.bound(held));
            areas.clear();
            areas.push(bound);
        }
        false => areas.push(area),
    }
}

#[cfg(test)]
mod away_ranges_tests {
    use super::{away_ranges, full_overwrite_ranges, mip_extent, ranges, Area};

    fn box_area(level: u32, layers: [u32; 2], x: [u32; 2], y: [u32; 2]) -> Area {
        Area {
            level,
            layers,
            x,
            y,
        }
    }

    #[test]
    fn full_clear_and_full_copies_transition_from_undefined_while_partials_preserve() {
        let base = [101, 55];
        assert_eq!(mip_extent(base, 0), [101, 55]);
        assert_eq!(mip_extent(base, 1), [50, 27]);

        // Full clear on layer 0 only -> single UNDEFINED range.
        let cleared = [box_area(0, [0, 1], [0, 32], [0, 32])];
        let full = full_overwrite_ranges(&[], base, Some((0, 0)));
        assert_eq!(
            away_ranges(&ranges(&cleared), &full),
            vec![(true, (0, [0, 1]))]
        );

        // Cleared layer 0 + partial copy on layer 1 -> split into UNDEFINED + preserved.
        let mixed = [
            box_area(0, [0, 1], [0, 32], [0, 32]),
            box_area(0, [1, 2], [4, 16], [4, 16]),
        ];
        let full_mixed = full_overwrite_ranges(&mixed[1..], base, Some((0, 0)));
        assert_eq!(
            away_ranges(&ranges(&mixed), &full_mixed),
            vec![(true, (0, [0, 1])), (false, (0, [1, 2]))]
        );

        // Full copy on middle layer 2 inside [0, 5) splits cleanly into false / true / false.
        let full_mid = full_overwrite_ranges(
            &[box_area(0, [2, 3], [0, 101], [0, 55])],
            base,
            None,
        );
        assert_eq!(
            away_ranges(&[(0, [0, 5])], &full_mid),
            vec![
                (false, (0, [0, 2])),
                (true, (0, [2, 3])),
                (false, (0, [3, 5])),
            ]
        );

        // Odd mip level 1 full copy matches shifted extent [50, 27], while two disjoint partials
        // that together span [0, 50) stay conservative (false).
        let mip_full = box_area(1, [0, 3], [0, 50], [0, 27]);
        let two_halves = [
            box_area(1, [3, 4], [0, 25], [0, 27]),
            box_area(1, [3, 4], [25, 50], [0, 27]),
        ];
        let full_mip = full_overwrite_ranges(
            &[mip_full, two_halves[0], two_halves[1]],
            base,
            None,
        );
        assert_eq!(
            away_ranges(&[(1, [0, 4])], &full_mip),
            vec![(true, (1, [0, 3])), (false, (1, [3, 4]))]
        );
    }
}
