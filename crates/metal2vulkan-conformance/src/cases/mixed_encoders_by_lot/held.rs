//! What the commands of a row leave in its images and buffers, worked out beside the device.

use super::blocks::{along, decoded, word_of_a_block};
use super::deep::{beside, FAR};
use super::places::Holders;
use super::queues::{Touched, Unit};
use super::stores::{Stage, Stores};
use super::*;

/// The shader's `numbers`.
pub(super) fn numbers(from: [u32; 4], salt: u32) -> [u32; 4] {
    [0, 1, 2, 3].map(|lane| from[lane].wrapping_add(salt * (2 * lane as u32 + 1)))
}

/// The shader's `word`.
pub(super) fn word(n: [u32; 4]) -> u32 {
    n[0].wrapping_mul(0x9e37_79b1).wrapping_add(n[1])
}

/// The shader's `of_a_word`.
pub(super) fn of_a_word(word: u32) -> [u32; 4] {
    [0, 8, 16, 24].map(|by| word >> by & 255)
}

/// What a texel of `format` holds of the shader's numbers `n`.
pub(super) fn told(format: usize, n: [u32; 4]) -> [u32; 4] {
    match format {
        CODES => n.map(|n| n & 252),
        FLOATS => n.map(|n| (n & 31) * 64),
        _ => [word(n), 0, 0, 0],
    }
}

/// The shader's `of_a_depth`, of `depth` 64ths.
fn of_a_depth(depth: u32) -> [u32; 4] {
    [depth, depth ^ 21, depth * 5, 255 - depth]
}

/// The bits of `whole` as a 16-bit float, where it is one.
pub(super) fn half(whole: u32) -> Option<u16> {
    let Some(power) = whole.checked_ilog2() else {
        return Some(0);
    };
    if power > 15 || whole.trailing_zeros() + 10 < power {
        return None;
    }
    Some(((power + 15) << 10 | (whole << 10 >> power) & 0x3ff) as u16)
}

/// The whole number a 16-bit float of `bits` is, where it is one.
pub(super) fn whole(bits: u32) -> Option<u32> {
    if bits == 0 {
        return Some(0);
    }
    let (exponent, fraction) = (bits >> 10, bits & 0x3ff | 0x400);
    match exponent {
        15..25 if fraction.trailing_zeros() >= 25 - exponent => Some(fraction >> (25 - exponent)),
        25..31 => Some(fraction << (exponent - 25)),
        _ => None,
    }
}

/// The words of `texel`.
pub(super) fn packed(format: usize, texel: [u32; 4]) -> Vec<u32> {
    match format {
        CODES => vec![texel.iter().rev().fold(0, |word, code| word << 8 | code)],
        FLOATS => {
            let [r, g, b, a] = texel.map(|lane| u32::from(half(lane).expect("a float of 16 bits")));
            vec![r | g << 16, b | a << 16]
        }
        DEPTHS => vec![(texel[0] as f32 / FAR as f32).to_bits()],
        _ => vec![texel[0]],
    }
}

/// The texel of `words`; none where a float of it is no whole number.
pub(super) fn unpacked(format: usize, words: &[u32]) -> Option<[u32; 4]> {
    match format {
        CODES => Some(of_a_word(words[0])),
        FLOATS => {
            let halves = [words[0], words[0] >> 16, words[1], words[1] >> 16];
            let [r, g, b, a] = halves.map(|bits| whole(bits & 0xffff));
            Some([r?, g?, b?, a?])
        }
        _ => Some([words[0], 0, 0, 0]),
    }
}

/// `over` blended with `under`, or alone; none where that is no number of the format.
pub(super) fn blended(
    format: usize,
    blend: Option<BlendOperation>,
    over: [u32; 4],
    under: Option<[u32; 4]>,
) -> Option<[u32; 4]> {
    let Some(blend) = blend else {
        return Some(over);
    };
    let under = under?;
    let mut lanes = [0; 4];
    for (lane, into) in lanes.iter_mut().enumerate() {
        let (over, under) = (over[lane], under[lane]);
        let whole = match blend {
            BlendOperation::Add => over + under,
            BlendOperation::Min => over.min(under),
            BlendOperation::Max => over.max(under),
            _ => under.saturating_sub(over),
        };
        *into = match format {
            CODES => whole.min(255),
            _ => half(whole).map(|_| whole)?,
        };
    }
    Some(lanes)
}

/// A command that reads what is undefined.
pub(super) struct Undefined;

/// What a texel holds, where that is defined.
pub(super) type Texel = Option<[u32; 4]>;

/// What every image and every buffer holds.
#[derive(Clone)]
pub(super) struct Held {
    pub(super) kinds: Kinds,
    /// The images but [`LAID`]'s.
    pub(super) images: Vec<(Image, Vec<Texel>)>,
    pub(super) buffers: Vec<Vec<Option<u32>>>,
    /// The words of the compressed images' blocks.
    packed: Vec<(Image, Vec<Option<[u32; 4]>>)>,
    /// The images the last pass that rendered them did not store.
    dropped: Vec<Image>,
    /// What the draws of the last pass read and stored, in a row whose vertex functions store.
    pub(super) stores: Stores,
    /// Whether a command so far uses each buffer, in a row of several queues.
    used: [bool; BUFFERS],
    /// What holds each place of a heap, in a row whose resources take them by turns.
    pub(super) holders: Holders,
}

/// The words a buffer has first: any, or two 16-bit floats each that are whole numbers, so that
/// floats are copied out of a buffer too. In a row of compressed textures the shared one holds blocks.
pub(super) fn first_words(kinds: Kinds, buffer: usize) -> Vec<u32> {
    if kinds.blocks && buffer == SHARED {
        return host_words(kinds, buffer, 0, WORDS, 0);
    }
    let any = (0..WORDS).map(|n| (n + 1 + buffer as u32 * WORDS).wrapping_mul(0x9e37_79b1));
    match buffer {
        SHARED | UNDER => any.collect(),
        _ => any.map(two_floats).collect(),
    }
}

/// The words the host writes into `buffer`.
pub(super) fn host_words(
    kinds: Kinds,
    buffer: usize,
    first: u32,
    count: u32,
    salt: u32,
) -> Vec<u32> {
    if kinds.blocks && buffer == SHARED {
        return (first..first + count)
            .map(|at| word_of_a_block(at, salt))
            .collect();
    }
    let any = (first..first + count).map(|n| (n + 1 + salt).wrapping_mul(0x85eb_ca6b));
    match buffer {
        SHARED => any.collect(),
        _ => any.map(two_floats).collect(),
    }
}

/// Two 16-bit floats of `any`, multiples of 64 below 2,048.
pub(super) fn two_floats(any: u32) -> u32 {
    let [low, high] = [any >> 8, any >> 24]
        .map(|any| u32::from(half((any & 31) * 64).expect("a float of 16 bits")));
    low | high << 16
}

impl Held {
    pub(super) fn new(kinds: Kinds) -> Self {
        let own = images(kinds)
            .into_iter()
            .filter(|image| image.texture != LAID && image.texture < PACKED)
            .map(|image| (image, vec![None; (image.side() * image.side()) as usize]))
            .collect();
        Self {
            kinds,
            images: own,
            packed: (images(kinds).into_iter())
                .filter(|image| image.texture >= PACKED)
                .map(|image| (image, vec![None; (along(image) * along(image)) as usize]))
                .collect(),
            dropped: Vec::new(),
            stores: Stores::default(),
            used: [false; BUFFERS],
            holders: Holders::default(),
            buffers: (0..BUFFERS)
                .map(|buffer| match (kinds.places, buffer) {
                    (Some(_), PRIVATE | UNDER) => vec![None; WORDS as usize],
                    _ => first_words(kinds, buffer).into_iter().map(Some).collect(),
                })
                .collect(),
        }
    }

    /// What they hold behind `turns`.
    pub(super) fn behind(kinds: Kinds, turns: &[Turn]) -> Result<Self, Undefined> {
        let mut held = Self::new(kinds);
        for turn in turns {
            if let Some(encoder) = &turn.drawn {
                held.takes(encoder, &turn.sets)?;
            }
        }
        Ok(held)
    }

    pub(super) fn texel(&self, image: Image, x: u32, y: u32) -> Texel {
        if image.texture == LAID {
            return self.buffers[UNDER][(y * PITCH + x) as usize].map(of_a_word);
        }
        if image.texture >= PACKED {
            let held = self.packed.iter().find(|(held, _)| *held == image);
            let at = (y / 4 * along(image) + x / 4) as usize;
            let block = held.expect("a compressed image").1[at]?;
            return decoded(image.texture - PACKED, block, x, y);
        }
        let held = self.images.iter().find(|(held, _)| *held == image);
        held.expect("an image").1[(y * image.side() + x) as usize]
    }

    /// The words of the block of a compressed `image` that many blocks from its first.
    fn block(&mut self, image: Image, across: u32, down: u32) -> &mut Option<[u32; 4]> {
        let held = self.packed.iter_mut().find(|(held, _)| *held == image);
        &mut held.expect("a compressed image").1[(down * along(image) + across) as usize]
    }

    pub(super) fn put(&mut self, image: Image, x: u32, y: u32, texel: Texel) {
        if image.texture == LAID {
            self.buffers[UNDER][(y * PITCH + x) as usize] =
                texel.map(|texel| packed(CODES, texel)[0]);
            return;
        }
        let held = self.images.iter_mut().find(|(held, _)| *held == image);
        held.expect("an image").1[(y * image.side() + x) as usize] = texel;
    }

    /// The shader's `found`.
    pub(super) fn found(&self, from: At, x: u32, y: u32) -> Result<[u32; 4], Undefined> {
        Ok(match from {
            At::Place => [x, y, x ^ y, x + y],
            At::Texels(Bound { image, .. }) | At::Sampled(Bound { image, .. }) | At::Own(image) => {
                let last = image.side() - 1;
                let texel = self.texel(image, x & last, y & last).ok_or(Undefined)?;
                match image.format() {
                    CODES | FLOATS | PACK.. => texel,
                    DEPTHS => of_a_depth(texel[0]),
                    _ => of_a_word(texel[0]),
                }
            }
            At::Words(buffer, first) => {
                of_a_word(self.buffers[buffer][(first + y * SIDE + x) as usize].ok_or(Undefined)?)
            }
        })
    }

    /// The bytes of `image`.
    pub(super) fn bytes(&self, image: Image) -> Vec<Option<u32>> {
        let mut words = Vec::new();
        if image.texture >= PACKED {
            let wide = wide(image.format()) as usize;
            let held = self.packed.iter().find(|(held, _)| *held == image);
            for block in &held.expect("a compressed image").1 {
                words.extend((0..wide).map(|lane| block.map(|words| words[lane])));
            }
            return words;
        }
        for y in 0..image.side() {
            for x in 0..image.side() {
                match self.texel(image, x, y) {
                    Some(texel) => {
                        words.extend(packed(image.format(), texel).into_iter().map(Some));
                    }
                    None => words.extend(vec![None; wide(image.format()) as usize]),
                }
            }
        }
        words
    }

    pub(super) fn takes(
        &mut self,
        encoder: &Encoder,
        commands: &[Command],
    ) -> Result<(), Undefined> {
        self.takes_places(encoder, commands)?;
        if self.kinds.queues {
            // The host writes as a command buffer is encoded, whatever another queue is at.
            match encoder {
                Encoder::Host { buffer, .. } if self.used[*buffer] => return Err(Undefined),
                Encoder::Anew(Object::Buffer) => self.used[SHARED] = false,
                _ => {}
            }
            for unit in Touched::of(encoder, commands).all() {
                if let Unit::Buffer(buffer) = unit {
                    self.used[buffer] = true;
                }
            }
        }
        match encoder {
            Encoder::Pass {
                level,
                targets,
                deep,
                ..
            } => self.pass(*level, (targets, deep.as_ref()), commands),
            Encoder::Kernels { .. } | Encoder::Blits => commands
                .iter()
                .try_for_each(|command| self.command(command)),
            Encoder::Host {
                buffer,
                first,
                count,
                salt,
            } => {
                let words = host_words(self.kinds, *buffer, *first, *count, *salt);
                for (at, word) in (*first as usize..).zip(words) {
                    self.buffers[*buffer][at] = Some(word);
                }
                Ok(())
            }
            Encoder::Anew(Object::Texture) => {
                self.over(Image::LOOSE, SIDE, |_| None);
                Ok(())
            }
            Encoder::Anew(Object::Buffer) => {
                self.buffers[SHARED].fill(Some(u32::MAX));
                Ok(())
            }
        }
    }

    pub(super) fn pass(
        &mut self,
        level: u32,
        (targets, deep): (&[Option<Target>; 3], Option<&Deep>),
        draws: &[Command],
    ) -> Result<(), Undefined> {
        let colors = (targets.iter().flatten()).map(|target| (target.into.image, target.load));
        let planes =
            (deep.iter().flat_map(|deep| deep.planes())).map(|(image, kept)| (image, kept.load));
        for (image, load) in colors.chain(planes) {
            self.attaches(image, load)?;
        }
        self.begins(level, (targets, deep));
        for command in draws {
            match command {
                Command::Draw { .. } => self.draw((targets, deep), command)?,
                command => self.command(command)?,
            }
        }
        let side = SIDE >> level;
        let colors = (targets.iter().flatten()).map(|target| (target.into.image, target.stored));
        let planes = (deep.iter())
            .flat_map(|deep| deep.planes())
            .map(|(image, kept)| (image, kept.stored));
        for (image, stored) in colors.chain(planes) {
            self.dropped.retain(|dropped| *dropped != image);
            if !stored {
                self.dropped.push(image);
                self.over(image, side, |_| None);
            }
        }
        Ok(())
    }

    /// What a pass that asks for `load` begins `image` with: a clear in place of a load of what the
    /// last pass did not store, which Metal's validation names, whatever wrote it since.
    pub(super) fn loads(&self, image: Image, load: LoadAction) -> LoadAction {
        match load {
            LoadAction::Load if self.dropped.contains(&image) || !self.loadable(image) => {
                LoadAction::Clear
            }
            load => load,
        }
    }

    /// The attachments of a pass as its first draw meets them.
    pub(super) fn begins(
        &mut self,
        level: u32,
        (targets, deep): (&[Option<Target>; 3], Option<&Deep>),
    ) {
        let side = SIDE >> level;
        self.stores = Stores::default();
        for (image, kept) in deep.iter().flat_map(|deep| deep.planes()) {
            let begins = match kept.load {
                LoadAction::Load => continue,
                LoadAction::Clear => Some([kept.clear, 0, 0, 0]),
                LoadAction::DontCare => None,
            };
            self.over(image, side, |_| begins);
        }
        for target in targets.iter().flatten() {
            let begins = match target.load {
                LoadAction::Load => continue,
                LoadAction::Clear => Some(target.clear),
                LoadAction::DontCare => None,
            };
            self.over(target.into.image, side, |_| begins);
        }
    }

    /// A draw of a pass over what the ones before it left.
    pub(super) fn draw(
        &mut self,
        (targets, deep): (&[Option<Target>; 3], Option<&Deep>),
        draw: &Command,
    ) -> Result<(), Undefined> {
        let Command::Draw {
            from,
            told: tells,
            salt,
            blend,
            masked,
            area,
            keeps,
            tests,
        } = *draw
        else {
            unreachable!("a draw")
        };
        let salt = salt + tells.map_or(Ok(0), |tells| self.told(tells))?;
        for (x, y) in area.texels() {
            self.reads(from, Stage::Fragment, x, y)?;
            let n = numbers(self.found(from, x, y)?, salt);
            let passes = match (tests, deep) {
                (Some(tests), Some(deep)) => tests.meet(self, deep, x, y),
                _ => Some(true),
            };
            if passes == Some(false) {
                continue;
            }
            if let Some((buffer, first)) = keeps {
                self.buffers[buffer][(first + y * SIDE + x) as usize] = Some(word(n));
            }
            for (format, target) in targets.iter().enumerate() {
                let Some(target) = target else { continue };
                let under = self.texel(target.into.image, x, y);
                let blend = blends(format, blend);
                let mut texel = blended(format, blend, told(format, n), under);
                if masked && format != 2 {
                    texel = texel
                        .zip(under)
                        .map(|(over, under)| [over[0], under[1], over[2], under[3]]);
                }
                // Whether the draw passes is not known.
                texel = texel.filter(|_| passes.is_some());
                self.put(target.into.image, x, y, texel);
            }
        }
        Ok(())
    }

    /// Each texel of `image` as `of` its own.
    pub(super) fn over(&mut self, image: Image, side: u32, of: impl Fn(Texel) -> Texel) {
        for y in 0..side {
            for x in 0..side {
                let texel = of(self.texel(image, x, y));
                self.put(image, x, y, texel);
            }
        }
    }

    /// The step of a dispatch at `x`, `y`, or of a draw whose vertex function stores.
    pub(super) fn step(
        &mut self,
        (from, into): (At, At),
        salt: u32,
        x: u32,
        y: u32,
    ) -> Result<(), Undefined> {
        let n = numbers(self.found(from, x, y)?, salt);
        match into {
            At::Place | At::Own(_) | At::Sampled(_) => unreachable!("a step writes memory"),
            At::Texels(Bound { image, .. }) => {
                self.put(image, x, y, Some(told(image.format(), n)));
            }
            At::Words(buffer, first) => {
                self.buffers[buffer][(first + y * SIDE + x) as usize] = Some(word(n));
            }
        }
        Ok(())
    }

    pub(super) fn command(&mut self, command: &Command) -> Result<(), Undefined> {
        match *command {
            Command::Draw { .. } => unreachable!("a draw is a pass's"),
            Command::Dispatch {
                from,
                salt,
                into,
                area,
            } => {
                self.writes_at(into, area)?;
                for (x, y) in area.texels() {
                    self.step((from, into), salt, x, y)?;
                }
            }
            Command::Store {
                from,
                salt,
                into,
                area,
            } => {
                self.writes_at(into, area)?;
                self.store((from, into), salt, area)?;
            }
            Command::Barrier { of, before } => self.barrier(of, before),
            Command::Bytes { from, into, count } => {
                for n in 0..count {
                    let word = self.buffers[from.0][(from.1 + n) as usize];
                    self.buffers[into.0][(into.1 + n) as usize] = word;
                }
            }
            Command::Fill {
                buffer: (buffer, first),
                count,
                value,
            } => {
                let word = Some(u32::from_le_bytes([value; 4]));
                self.buffers[buffer][first as usize..(first + count) as usize].fill(word);
            }
            Command::Rows {
                buffer: (buffer, first),
                pitch,
                image: Bound { image, .. },
                area,
                inward,
            } if image.texture >= PACKED => {
                let wide = wide(image.format()) as usize;
                let [across, down] = area.size.map(|size| size.div_ceil(4));
                for (row, column) in (0..down).flat_map(|row| (0..across).map(move |at| (row, at)))
                {
                    let at = (first + row * pitch) as usize + column as usize * wide;
                    let [x, y] = area.origin.map(|at| at / 4);
                    let (x, y) = (x + column, y + row);
                    if inward {
                        let mut words = Some([0; 4]);
                        for lane in 0..wide {
                            let held = self.buffers[buffer][at + lane];
                            words = words.zip(held).map(|(mut words, held)| {
                                words[lane] = held;
                                words
                            });
                        }
                        *self.block(image, x, y) = words;
                    } else {
                        let block = *self.block(image, x, y);
                        for lane in 0..wide {
                            self.buffers[buffer][at + lane] = block.map(|words| words[lane]);
                        }
                    }
                }
            }
            Command::Rows {
                buffer: (buffer, first),
                pitch,
                image: Bound { image, .. },
                area,
                inward,
            } => {
                if inward {
                    self.writes(image, area)?;
                }
                let (format, wide) = (image.format(), wide(image.format()));
                for (x, y) in area.texels() {
                    let [column, row] = [x - area.origin[0], y - area.origin[1]];
                    let at = (first + row * pitch + column * wide) as usize;
                    let words = at..at + wide as usize;
                    if inward {
                        let held: Option<Vec<u32>> =
                            self.buffers[buffer][words].iter().copied().collect();
                        let texel = match held {
                            // The bits of a float that is no whole number are not followed.
                            Some(held) => Some(unpacked(format, &held).ok_or(Undefined)?),
                            None => None,
                        };
                        self.put(image, x, y, texel);
                    } else {
                        let texel = self.texel(image, x, y).map(|texel| packed(format, texel));
                        for (lane, at) in words.enumerate() {
                            self.buffers[buffer][at] = texel.as_ref().map(|words| words[lane]);
                        }
                    }
                }
            }
            Command::Across {
                from,
                area,
                into,
                origin,
            } if from.image.texture >= PACKED => {
                let [across, down] = area.size.map(|size| size.div_ceil(4));
                for (row, column) in (0..down).flat_map(|row| (0..across).map(move |at| (row, at)))
                {
                    let [x, y] = area.origin.map(|at| at / 4);
                    let block = *self.block(from.image, x + column, y + row);
                    let [x, y] = origin.map(|at| at / 4);
                    *self.block(into.image, x + column, y + row) = block;
                }
            }
            Command::Across {
                from,
                area,
                into,
                origin,
            } => {
                let mut planes = vec![(from.image, into.image)];
                if from.image.texture == BOTH {
                    planes.push((beside(from.image), beside(into.image)));
                }
                for (from, into) in planes {
                    self.writes(into, Area { origin, ..area })?;
                    for (x, y) in area.texels() {
                        let texel = self.texel(from, x, y);
                        let [column, row] = [x - area.origin[0], y - area.origin[1]];
                        self.put(into, origin[0] + column, origin[1] + row, texel);
                    }
                }
            }
            Command::Mipmaps(texture) => {
                for (level, slice) in
                    (1..LEVELS).flat_map(|level| (0..SLICES).map(move |slice| (level, slice)))
                {
                    let into = Image {
                        texture,
                        level,
                        slice,
                    };
                    let from = Image {
                        level: level - 1,
                        ..into
                    };
                    self.writes(into, Area::whole(into))?;
                    for (x, y) in Area::whole(into).texels() {
                        let four = [(0, 0), (1, 0), (0, 1), (1, 1)]
                            .map(|(right, down)| self.texel(from, 2 * x + right, 2 * y + down));
                        let texel = mean(four).filter(|mean| {
                            texture == CODES || mean.iter().all(|&lane| half(lane).is_some())
                        });
                        self.put(into, x, y, texel);
                    }
                }
            }
        }
        Ok(())
    }
}

/// The mean of four texels, where each is defined and each lane's is a whole number, and so are the
/// means of any two neighbors: a device may average two and two, and round in between.
pub(super) fn mean(four: [Texel; 4]) -> Texel {
    let mut lanes = [[0; 4]; 4];
    for (at, texel) in four.into_iter().enumerate() {
        for (lane, held) in lanes.iter_mut().zip(texel?) {
            lane[at] = held;
        }
    }
    let whole = |lane: [u32; 4]| {
        lane.iter().all(|one| one % 2 == lane[0] % 2) && lane.iter().sum::<u32>() % 4 == 0
    };
    (lanes.iter().all(|&lane| whole(lane))).then(|| lanes.map(|lane| lane.iter().sum::<u32>() / 4))
}
