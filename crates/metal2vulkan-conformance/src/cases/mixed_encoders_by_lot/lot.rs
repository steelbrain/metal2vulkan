//! The commands of a row, drawn by lot.

use super::blocks::{a_blit_of_blocks, a_pack};
use super::deep::Kept;
use super::queues::{Touched, Unit};
use super::stores::{Among, Stage, Told};
use super::*;

impl At {
    /// Whether a draw that reads it, and `told` in its vertex function, reads the bytes under a
    /// texture as texels and as words itself. None does: a Radeon reads some of them in another order
    /// now and then, which is the driver's fault, and no barrier stands inside a draw
    /// (docs/runtime/TEXTURE-GAPS.md).
    pub(super) fn both_ways(self, told: Option<Told>) -> bool {
        self.is_laid() && matches!(told, Some((At::Words(UNDER, _), _)))
    }

    /// Whether it reads the bytes under [`LAID`] as texels, or as words; `None` for other bytes.
    pub(super) fn is_under(self) -> Option<bool> {
        match self {
            At::Words(UNDER, _) => Some(false),
            _ => self.is_laid().then_some(true),
        }
    }

    /// Whether it is texels of [`LAID`].
    pub(super) fn is_laid(self) -> bool {
        matches!(self, At::Texels(bound) if bound.image == Image::LAID)
    }
}

impl Area {
    pub(super) fn whole(image: Image) -> Self {
        Self {
            origin: [0; 2],
            size: [image.side(); 2],
        }
    }

    pub(super) fn texels(self) -> impl Iterator<Item = (u32, u32)> {
        let [x, y] = self.origin;
        let [width, height] = self.size;
        (y..y + height).flat_map(move |y| (x..x + width).map(move |x| (x, y)))
    }

    /// A box of an image of `side` texels a side, the whole of it one time in three.
    pub(super) fn drawn(lot: &mut Lot, side: u32) -> Self {
        if lot.one_in(3) {
            return Self {
                origin: [0; 2],
                size: [side; 2],
            };
        }
        let mut along = || {
            let size = 1 + lot.below(side);
            (lot.below(side - size + 1), size)
        };
        let ((x, width), (y, height)) = (along(), along());
        Self {
            origin: [x, y],
            size: [width, height],
        }
    }
}

/// An image of `level`, or of any, of a texture of that format.
pub(super) fn an_image(lot: &mut Lot, formats: &[usize], level: Option<u32>) -> Bound {
    let format = lot.of(formats);
    let level = level.unwrap_or_else(|| lot.below(LEVELS));
    if format != 2 && level == 0 && lot.one_in(2) {
        return Bound {
            image: [Image::LAID, Image::LOOSE][format],
            viewed: true,
        };
    }
    Bound {
        image: Image {
            texture: format,
            level,
            slice: lot.below(SLICES),
        },
        viewed: lot.one_in(2),
    }
}

/// An image of depths or of stencils.
fn a_deep_image(lot: &mut Lot) -> Bound {
    let images: Vec<_> = (images(DEEP).into_iter())
        .filter(|image| image.format() >= FORMATS.len())
        .collect();
    Bound {
        image: lot.of(&images),
        viewed: lot.one_in(2),
    }
}

/// What a pass begins an attachment with.
pub(super) fn an_action(lot: &mut Lot) -> LoadAction {
    lot.of(&[
        LoadAction::Load,
        LoadAction::Load,
        LoadAction::Load,
        LoadAction::Clear,
        LoadAction::Clear,
        LoadAction::DontCare,
    ])
}

/// A buffer and the first of 256 words of it.
pub(super) fn a_part(lot: &mut Lot) -> (usize, u32) {
    let buffer = lot.below(BUFFERS as u32) as usize;
    (buffer, lot.below(WORDS - SIDE * SIDE + 1))
}

/// What a step of a pass keeps apart from, or one of no pass.
#[derive(Clone, Copy, Default)]
pub(super) struct Apart<'a> {
    /// What no step reads. The first is what a dispatch writes itself.
    pub(super) written: &'a [Memory],
    /// The textures none reads but by `own`, at any level.
    pub(super) rendered: &'a [usize],
    /// The targets a draw may read at the pixel itself.
    pub(super) own: &'a [Image],
    /// The pass's depth attachment. No draw reads its texture whole where the pass loads a plane of
    /// it, which the runtime refuses in a draw that may write one, whichever level the draw reads
    /// (`AttachmentRead`, docs/runtime/RENDER-ENCODER-GAPS.md); a pass that loads none of them has
    /// its draws read the texture's other levels and slices.
    pub(super) deep: Option<&'a Deep>,
    /// The stage that reads, in a pass whose vertex functions store.
    pub(super) stage: Option<Stage>,
    /// How no draw reads the bytes under a texture any more: as texels, or as words.
    pub(super) turned: Option<bool>,
}

impl Apart<'_> {
    /// Whether the step may read `from` over `area`, and `held` knows it there.
    pub(super) fn allows(&self, held: &Held, from: At, area: Area) -> bool {
        if let At::Texels(Bound {
            image,
            viewed: false,
        }) = from
        {
            let loaded = |(plane, kept): (Image, Kept)| {
                plane.texture == image.texture && kept.load == LoadAction::Load
            };
            if self.deep.is_some_and(|deep| deep.planes().any(loaded)) {
                return false;
            }
        }
        let left_out = match from {
            At::Texels(bound) | At::Sampled(bound) => self.rendered.contains(&bound.image.texture),
            _ => false,
        };
        let apart = !(from.memory()).is_some_and(|memory| self.written.contains(&memory));
        let ordered = || match self.stage.filter(|_| held.kinds.barriers) {
            Some(stage) => {
                let mut held = held.clone();
                (area.texels()).all(|(x, y)| held.reads(from, stage, x, y).is_ok())
            }
            None => true,
        };
        apart
            && !left_out
            && (self.turned.is_none() || self.turned != from.is_under())
            && (area.texels()).all(|(x, y)| held.found(from, x, y).is_ok())
            && ordered()
    }
}

/// Something to read over `area` that `apart` allows.
pub(super) fn a_source(lot: &mut Lot, held: &Held, apart: &Apart<'_>, area: Area) -> At {
    let own = apart.own;
    // The steps of compressed textures come first and leave fewer to depths.
    let deep_steps = match held.kinds.blocks {
        true => 2,
        false => 3,
    };
    loop {
        let from = match lot.below(8) {
            _ if !own.is_empty() && lot.one_in(3) => At::Own(lot.of(own)),
            0 => At::Place,
            1..6 if held.kinds.blocks && lot.one_in(2) => At::Texels(a_pack(lot)),
            1..6 if held.kinds.blocks && lot.one_in(2) => At::Sampled(match lot.one_in(2) {
                true => a_pack(lot),
                false => an_image(lot, &[CODES, FLOATS], None),
            }),
            1..6 if held.kinds.deep && lot.one_in(deep_steps) => At::Texels(a_deep_image(lot)),
            1..6 => At::Texels(an_image(lot, &[0, 1, 2], None)),
            _ => {
                let (buffer, first) = a_part(lot);
                At::Words(buffer, first)
            }
        };
        if apart.allows(held, from, area) {
            return from;
        }
    }
}

pub(super) fn a_pass(lot: &mut Lot, held: &Held) -> (Encoder, Vec<Command>) {
    let level = lot.of(&[0, 0, 1, 2]);
    let mut targets = [None; 3];
    while targets == [None; 3] {
        for (format, target) in targets.iter_mut().enumerate() {
            if lot.one_in(2) {
                let clear = [0; 4].map(|_| match format {
                    CODES => 4 * lot.below(64),
                    FLOATS => 64 * lot.below(32),
                    _ => 0,
                });
                let into = an_image(lot, &[format], Some(level));
                *target = Some(Target {
                    into,
                    load: held.loads(into.image, an_action(lot)),
                    clear: match format {
                        2 => [lot.below(1 << 20), 0, 0, 0],
                        _ => clear,
                    },
                    stored: !lot.one_in(8),
                });
            }
        }
    }
    let deep = (held.kinds.deep && !lot.one_in(3)).then(|| {
        let mut deep = Deep::drawn(lot, level);
        deep.depth.load = held.loads(deep.into.image, deep.depth.load);
        if let Some(stencil) = &mut deep.stencil {
            stencil.load = held.loads(super::deep::beside(deep.into.image), stencil.load);
        }
        deep
    });
    // A pass of depths alone, whose pipelines have no fragment function.
    let alone = deep.is_some() && lot.one_in(5);
    if alone {
        targets = [None; 3];
    }
    let mut written: Vec<Memory> = (targets.iter().flatten().map(|target| target.into.image))
        .chain(deep.iter().map(|deep| deep.into.image))
        .map(Memory::of)
        .collect();
    // Metal's validation calls it a conflict where a draw reads a texture the pass renders,
    // whichever level: a colour target's in every draw, a depth and stencil attachment's from the
    // first draw on that writes it.
    let mut rendered: Vec<_> = (targets.iter().flatten())
        .map(|target| target.into.image.texture)
        .collect();
    let own: Vec<_> = (targets.iter().flatten())
        .map(|target| target.into.image)
        .filter(|_| held.kinds.own)
        .collect();
    // A pass that draws nothing clears something.
    let clears = (targets.iter().flatten().map(|target| target.load))
        .chain(
            deep.iter()
                .flat_map(Deep::planes)
                .map(|(_, kept)| kept.load),
        )
        .any(|load| load == LoadAction::Clear);
    let draws = match lot.below(5) {
        0 if !clears => 1,
        draws => draws + u32::from(held.kinds.barriers),
    };
    let keeping = lot.below(10);
    let kept = loop {
        let part = a_part(lot);
        let there = held.holds(Unit::Buffer(part.0));
        if there && !written.contains(&Memory::Buffer(part.0)) {
            break part;
        }
    };
    // A fragment function that writes a buffer runs before the tests or behind them.
    let keeps = keeping < draws && deep.is_none();
    if keeps {
        written.push(Memory::Buffer(kept.0));
    }
    let mut held = held.clone();
    let attached = (targets.iter().flatten().map(|target| target.into.image))
        .chain(deep.iter().map(|deep| deep.into.image));
    held.take_places(attached.map(Unit::of));
    held.begins(level, (&targets, deep.as_ref()));
    let children = match held.kinds.children && lot.one_in(2) {
        true => 1 + lot.below(draws.max(1)) as usize,
        false => 0,
    };
    // Behind a pipeline without a colour target lavapipe (Mesa 26.2.6) blends each target as the
    // first, so in a row with such pipelines codes and floats blend alike.
    let blends = match held.kinds.deep && targets[CODES].is_some() && targets[FLOATS].is_some() {
        true => BLENDS.len() - 1,
        false => BLENDS.len(),
    };
    let side = SIDE >> level;
    let mut among = Among::default();
    let mut commands = Vec::new();
    // How the last draw that read the bytes under a texture did, and how one before it did.
    let mut under = [None; 2];
    for at in 0..draws {
        let apart = Apart {
            written: &written,
            rendered: &rendered,
            own: &own,
            deep: deep.as_ref(),
            stage: Some(Stage::Fragment),
            turned: None,
        };
        if held.kinds.barriers {
            among.stores(lot, &mut held, &apart, &mut commands);
            let again = lot.one_in(2).then(|| among.again(lot, &held, &apart, side));
            if let Some(draw) = again.flatten() {
                let drawn = held.draw((&targets, deep.as_ref()), &draw);
                assert!(drawn.is_ok(), "a draw's source is known");
                commands.push(draw);
                continue;
            }
        }
        let mut area = Area::drawn(lot, side);
        let tests = deep.map(|deep| Tests::drawn(lot, deep.stencil.is_some()));
        if tests.is_some_and(|tests| tests.may_write()) {
            let planes = deep.iter().flat_map(Deep::planes);
            rendered.extend(planes.map(|(image, _)| image.texture));
        }
        let apart = Apart {
            written: &written,
            rendered: &rendered,
            own: &own,
            deep: deep.as_ref(),
            stage: Some(Stage::Fragment),
            turned: match held.kinds.one_table() {
                Some(true) => under[0].map(|way: bool| !way),
                Some(false) => under[1],
                None => None,
            },
        };
        let mut from = None;
        let mut told = None;
        if held.kinds.barriers && !alone {
            let stored = lot.one_in(2).then(|| among.source(lot, side)).flatten();
            if let Some((stored, over)) =
                stored.filter(|(at, area)| apart.allows(&held, *at, *area))
            {
                (from, area) = (Some(stored), over);
            }
            told = among.told(lot, &held, &apart);
        }
        let from = from.unwrap_or_else(|| match alone {
            true => At::Place,
            false => a_source(lot, &held, &apart, area),
        });
        if from.is_under().is_some() && from.is_under() != under[0] {
            under = [from.is_under(), under[0]];
        }
        let draw = Command::Draw {
            from,
            // The fragment function that takes what its vertex function read reads these alone.
            told: told.filter(|told| from.kind() < 8 && !from.both_ways(Some(*told))),
            salt: lot.below(256),
            blend: match lot.one_in(2) {
                true => 0,
                false => lot.below(blends as u32) as usize,
            },
            masked: lot.one_in(5),
            area,
            keeps: (keeps && at == keeping).then_some(kept),
            tests,
        };
        let drawn = held.draw((&targets, deep.as_ref()), &draw);
        assert!(drawn.is_ok(), "a draw's source is known");
        among.draw = Some(draw);
        commands.push(draw);
    }
    if held.kinds.barriers {
        let apart = Apart {
            written: &written,
            rendered: &rendered,
            ..Apart::default()
        };
        among.stores(lot, &mut held, &apart, &mut commands);
    }
    let pass = Encoder::Pass {
        level,
        targets,
        deep,
        children,
    };
    (pass, commands)
}

pub(super) fn a_dispatch(lot: &mut Lot, held: &Held) -> Command {
    let into = match lot.one_in(3) {
        true => {
            let (buffer, first) = a_part(lot);
            At::Words(buffer, first)
        }
        false => At::Texels(an_image(lot, &[0, 1, 2], None)),
    };
    let side = match into {
        At::Texels(bound) => bound.image.side(),
        _ => SIDE,
    };
    let written: Vec<_> = into.memory().into_iter().collect();
    let area = Area::drawn(lot, side);
    let apart = Apart {
        written: &written,
        ..Apart::default()
    };
    Command::Dispatch {
        from: a_source(lot, held, &apart, area),
        salt: lot.below(256),
        into,
        area,
    }
}

/// A command of a blit encoder that reads nothing undefined of what is `held`.
pub(super) fn a_blit(lot: &mut Lot, held: &Held) -> Command {
    loop {
        let made = match lot.below(10) {
            _ if held.kinds.deep && lot.one_in(4) => Some(a_deep_blit(lot)),
            _ if held.kinds.blocks && lot.one_in(2) => Some(a_blit_of_blocks(lot)),
            0 => {
                let ((from, first), (into, second)) = (a_part(lot), a_part(lot));
                let count = 1 + lot.below(SIDE * SIDE);
                (from != into).then_some(Command::Bytes {
                    from: (from, first),
                    into: (into, second),
                    count,
                })
            }
            1 => Some(Command::Fill {
                buffer: a_part(lot),
                count: 1 + lot.below(SIDE * SIDE),
                value: lot.below(256) as u8,
            }),
            2..5 => {
                let image = an_image(lot, &[0, 1, 2], None);
                let area = Area::drawn(lot, image.image.side());
                let wide = wide(image.image.format());
                let pitch = lot.of(&[PITCH, wide * area.size[0]]);
                let long = pitch * area.size[1];
                let inward = lot.one_in(2);
                let buffer = match inward && image.image.format() == FLOATS {
                    true => lot.of(&[PRIVATE, MANAGED]),
                    false => lot.below(BUFFERS as u32) as usize,
                };
                let first = lot.below((WORDS - long) / wide + 1) * wide;
                (Memory::of(image.image) != Memory::Buffer(buffer)).then_some(Command::Rows {
                    buffer: (buffer, first),
                    pitch,
                    image,
                    area,
                    inward,
                })
            }
            5..8 => {
                let format = lot.below(FORMATS.len() as u32) as usize;
                let [from, into] = [0; 2].map(|_| an_image(lot, &[format], None));
                let area = Area::drawn(lot, from.image.side().min(into.image.side()));
                let origin = area
                    .size
                    .map(|size| lot.below(into.image.side() - size + 1));
                (from.image != into.image).then_some(Command::Across {
                    from,
                    area,
                    into,
                    origin,
                })
            }
            _ => Some(Command::Mipmaps(lot.of(&[CODES, FLOATS]))),
        };
        let sound = |made: &Command| {
            let mut held = held.clone();
            let touched = Touched::of(&Encoder::Blits, std::slice::from_ref(made));
            held.take_places(touched.written());
            held.command(made).is_ok()
        };
        if let Some(made) = made.filter(sound) {
            return made;
        }
    }
}

/// Depths whole into a buffer, or into another image, with their stencils where they have any.
fn a_deep_blit(lot: &mut Lot) -> Command {
    let image = loop {
        let bound = a_deep_image(lot);
        if bound.image.format() == DEPTHS {
            break bound;
        }
    };
    let area = Area::whole(image.image);
    if lot.one_in(2) {
        return Command::Rows {
            buffer: a_part(lot),
            pitch: area.size[0],
            image,
            area,
            inward: false,
        };
    }
    let into = Image {
        slice: SLICES - 1 - image.image.slice,
        ..image.image
    };
    Command::Across {
        from: image,
        area,
        into: Bound {
            image: into,
            viewed: lot.one_in(2),
        },
        origin: [0; 2],
    }
}

/// An encoder and its commands, behind what left `held`.
pub(super) fn an_encoder(lot: &mut Lot, held: &Held) -> (Encoder, Vec<Command>) {
    match lot.below(22) {
        0..9 => a_pass(lot, held),
        9..13 => {
            let concurrent = lot.one_in(2);
            let dispatches = 1 + lot.below(4);
            let dispatches = (0..dispatches).map(|_| a_dispatch(lot, held)).collect();
            (Encoder::Kernels { concurrent }, dispatches)
        }
        13..19 => {
            let blits = 1 + lot.below(4);
            (
                Encoder::Blits,
                (0..blits).map(|_| a_blit(lot, held)).collect(),
            )
        }
        19 | 20 => {
            let object = lot.of(&[Object::Texture, Object::Buffer]);
            (Encoder::Anew(object), Vec::new())
        }
        _ => {
            let count = 1 + lot.below(64);
            let host = Encoder::Host {
                buffer: lot.of(&[SHARED, MANAGED]),
                first: lot.below(WORDS - count + 1),
                count,
                salt: lot.below(1 << 16),
            };
            (host, Vec::new())
        }
    }
}

/// The encoders of a row, each beginning a command buffer or not.
pub(super) fn turns(row: u32, kinds: Kinds) -> Vec<Turn> {
    let lot = &mut Lot::of_row(row);
    let mut held = Held::new(kinds.of_row(row));
    let mut turns = Vec::new();
    for at in 0..ENCODERS {
        let (encoder, commands) = loop {
            let (encoder, commands) = an_encoder(lot, &held);
            let mut next = held.clone();
            let sound = next.takes(&encoder, &commands).is_ok();
            // A place is taken in every other encoder that may, so that what lies there is read too.
            let taken = next.holders.taken > held.holders.taken;
            if sound && (!taken || lot.one_in(2)) {
                held = next;
                break (encoder, commands);
            }
        };
        turns.push(Turn {
            at,
            begins: at == 0 || lot.one_in(5),
            sets: commands,
            drawn: Some(encoder),
        });
    }
    turns
}
