//! Attachments drawn by lot: what a pass finds in its targets, what it leaves of them, and who reads it
//! next.
//!
//! - `attachments-drawn-by-lot`: twenty-seven rows, each a fixed chance order of twenty-four
//!   encoders over ten textures, most of them passes. A pass has one sample or four and up to three colour
//!   targets (8-bit codes, 16-bit floats, words) with a depth, alone or beside its stencil, in any slice
//!   and level. Each attachment loads, clears or takes what is there for nothing, and is stored,
//!   resolved, both or neither; two of the textures are memoryless. A draw covers a box of the pass in
//!   the samples it names, under one of six depth and stencil tests, and writes numbers of its place or
//!   of what a texture beside the pass holds there: another level or slice of a target too, one sample
//!   of a texture of four, or a depth. Between the passes, copies go from one image to another and
//!   kernels write. Every second row begins with passes that clear each image.
//!   Here a depth beside its stencil is resolved with it, into the first slice, a pass over a later level
//!   has no stencil, and no draw reads the texture its pass's depth is of.
//! - `attachments-with-depths-apart`: twelve rows of the same without those bounds, whose depths
//!   are resolved to the least and the greatest of their samples as well. A draw reads the texture
//!   its pass's depth is of where the pass clears that depth.
//!
//! The row shows a hash of each image, sample by sample. Beside the device, `Held` works them out.
//! Where the two part, the row takes encoders and command buffers' ends away one at a time while they
//! still do, and shows the fewest a wrong answer needs at `smallest`, which Metal's recording has no
//! place of.
//!
//! # Why every answer is exact
//!
//! What Metal leaves undefined is known texel by texel, and never shown, read or tested against: an
//! attachment loaded or stored with `DontCare` and not drawn over since, and what was never written.
//! No pass loads a texture that an earlier one of its row stored with `DontCare`, over whichever image:
//! the validation layer keeps one store action a texture, and may still hold an earlier command
//! buffer's. A pass that resolves both a depth and its stencil stores both or neither, as Metal asks,
//! and so does one without a draw: an M3 Max leaves other bits in a depth that such a pass stores beside
//! a stencil it drops. The eighth row is left out: in it an M3 Max gives a later pass other bits than
//! the clear that a pass without a draw stored, beside targets that pass had not cleared.
//! Codes are multiples of four and floats whole multiples of four below 1,024, so the mean of four
//! samples is a code or a float of the format. Depths are sixteenths, and a triangle lies at one.
//!
//! # Why this family is safe
//!
//! A draw is one triangle and a pass has at most three; no function loops, every read lies inside its
//! texture, and no draw reads an image its pass renders or resolves into.

use super::by_lot::{shrunk, Lot, Turn as AnyTurn};
use super::sample_words::SampleWords;
use crate::case::{Abort, Handle};
use crate::compute_pass::{ComputeStep, Dispatching};
use crate::render::{
    AttachmentPlace, BlitPass, BlitStep, ColorState, PassColor, PassDepth, PassStencil, Plane,
    Queued, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    TargetShape, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::{LoadAction, MultisampleDepthResolveFilter, StoreAction};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("attachments-drawn-by-lot", |b| attachments(b, &DRAWN)),
        Scene::new("attachments-with-depths-apart", |b| attachments(b, &APART)),
    ]
}

const FIXTURE: &str = "shader_programs/attachments_by_lot";
/// A case's rows.
struct Rows {
    rows: fn() -> Vec<u32>,
    /// The filters its depths are resolved by.
    filters: &'static [MultisampleDepthResolveFilter],
    /// Whether a depth and its stencil are resolved apart and into any slice, a pass has a stencil at a
    /// later level, and a draw reads other images of the texture its pass's depth is of.
    apart: bool,
}
const DRAWN: Rows = Rows {
    rows: || (0..28).filter(|&row| row != 7).collect(),
    filters: &[MultisampleDepthResolveFilter::Sample0],
    apart: false,
};
const APART: Rows = Rows {
    rows: || (100..112).collect(),
    filters: &[
        MultisampleDepthResolveFilter::Sample0,
        MultisampleDepthResolveFilter::Min,
        MultisampleDepthResolveFilter::Max,
    ],
    apart: true,
};
const ENCODERS: u32 = 24;
/// The texels along each side of a texture's first level.
const SIDE: u32 = 16;
/// The levels and the slices of a texture of one sample.
const LEVELS: u32 = 2;
const SLICES: u32 = 2;
/// The formats: the three colours, and the depth beside its stencil.
const FORMATS: [PixelFormat; 4] = [
    PixelFormat::RGBA8Unorm,
    PixelFormat::RGBA16Float,
    PixelFormat::R32Uint,
    PixelFormat::Depth32FloatStencil8,
];
const DEEP: usize = 3;
/// The textures: one of each format of one sample, one of each of four, and two of four that are
/// memoryless.
const TEXTURES: [usize; 10] = [0, 1, 2, DEEP, 0, 1, 2, DEEP, 0, DEEP];
const SAMPLED: usize = 4;
const MEMORYLESS: usize = 8;
/// What a depth is counted in.
const STEPS: u32 = 16;

type Turn = AnyTurn<(), Work>;

/// One level of one slice of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Image {
    texture: usize,
    level: u32,
    slice: u32,
}

impl Image {
    /// Which of [`FORMATS`] it is of.
    fn format(self) -> usize {
        TEXTURES[self.texture]
    }

    fn samples(self) -> u32 {
        samples(self.texture)
    }

    fn side(self) -> u32 {
        SIDE >> self.level
    }

    fn read_at(self) -> ReadAt {
        ReadAt::new(self.level, self.slice)
    }
}

fn samples(texture: usize) -> u32 {
    match texture < SAMPLED {
        true => 1,
        false => 4,
    }
}

/// Every image that lasts beyond a pass.
fn images() -> Vec<Image> {
    let mut images = Vec::new();
    for texture in 0..MEMORYLESS {
        let (levels, slices) = match samples(texture) {
            1 => (LEVELS, SLICES),
            _ => (1, 1),
        };
        for level in 0..levels {
            images.extend((0..slices).map(|slice| Image {
                texture,
                level,
                slice,
            }));
        }
    }
    images
}

/// A pass's attachment: its actions, the number it clears to and the image it resolves into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Attached {
    load: LoadAction,
    clear: [u32; 4],
    store: StoreAction,
    resolve: Option<Image>,
}

impl Attached {
    fn stores(&self) -> bool {
        matches!(
            self.store,
            StoreAction::Store | StoreAction::StoreAndMultisampleResolve
        )
    }

    /// The same resolved into `resolve`, or into nothing.
    fn resolved(self, resolve: Option<Image>) -> Self {
        Self { resolve, ..self }.stored(self.stores())
    }

    /// The same, stored or not.
    fn stored(self, stores: bool) -> Self {
        let store = match (stores, self.resolve.is_some()) {
            (true, true) => StoreAction::StoreAndMultisampleResolve,
            (true, false) => StoreAction::Store,
            (false, true) => StoreAction::MultisampleResolve,
            (false, false) => StoreAction::DontCare,
        };
        Self { store, ..self }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Pass {
    samples: u32,
    level: u32,
    colors: [Option<(Image, Attached)>; 3],
    depth: Option<(Image, Attached, MultisampleDepthResolveFilter)>,
    /// The stencil beside the depth, in its image and into its resolve's.
    stencil: Option<Attached>,
    draws: Vec<Draw>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Draw {
    /// Which of [`TESTS`] stands.
    test: usize,
    reference: u32,
    salt: u32,
    /// The samples it covers.
    mask: u32,
    depth: u32,
    /// The image it reads and the sample of it.
    from: Option<(Image, u32)>,
    area: Area,
}

/// A box of texels: its first and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    origin: [u32; 2],
    size: [u32; 2],
}

/// An encoder.
#[derive(Clone, Debug, PartialEq)]
enum Work {
    Pass(Box<Pass>),
    /// A box of one image into another of its format, at the last place.
    Copy(Image, Area, Image, [u32; 2]),
    /// A kernel's numbers of a salt into an image, from its first texel on.
    Fill(Image, [u32; 2], u32),
}

/// A depth and stencil test: the depth's, whether it writes, and the stencil's with what it does
/// where the stencil fails, the depth fails and both pass.
struct Test {
    depth: CompareFunction,
    writes: bool,
    stencil: CompareFunction,
    does: [StencilOperation; 3],
}

const TESTS: [Test; 6] = {
    use CompareFunction as C;
    use StencilOperation as S;
    const fn test(
        depth: CompareFunction,
        writes: bool,
        stencil: CompareFunction,
        does: [StencilOperation; 3],
    ) -> Test {
        Test {
            depth,
            writes,
            stencil,
            does,
        }
    }
    [
        test(C::Always, true, C::Always, [S::Keep, S::Keep, S::Replace]),
        test(C::Always, true, C::Always, [S::Keep, S::Keep, S::Keep]),
        test(C::Less, true, C::Always, [S::Keep, S::Invert, S::Replace]),
        test(
            C::Greater,
            false,
            C::Always,
            [S::Keep, S::Zero, S::IncrementWrap],
        ),
        test(
            C::Always,
            true,
            C::Equal,
            [S::DecrementClamp, S::Keep, S::Keep],
        ),
        test(
            C::LessEqual,
            false,
            C::NotEqual,
            [S::Replace, S::Keep, S::Invert],
        ),
    ]
};

fn passes(compare: CompareFunction, new: u32, kept: u32) -> bool {
    match compare {
        CompareFunction::Always => true,
        CompareFunction::Less => new < kept,
        CompareFunction::Greater => new > kept,
        CompareFunction::LessEqual => new <= kept,
        CompareFunction::Equal => new == kept,
        CompareFunction::NotEqual => new != kept,
        other => unreachable!("no test of the family is {other:?}"),
    }
}

/// What `operation` leaves of a stencil; none where that is not known.
fn stencil(operation: StencilOperation, kept: Option<u32>, reference: u32) -> Option<u32> {
    match operation {
        StencilOperation::Keep => kept,
        StencilOperation::Zero => Some(0),
        StencilOperation::Replace => Some(reference),
        StencilOperation::Invert => kept.map(|kept| !kept & 0xff),
        StencilOperation::IncrementWrap => kept.map(|kept| (kept + 1) & 0xff),
        StencilOperation::DecrementClamp => kept.map(|kept| kept.saturating_sub(1)),
        other => unreachable!("no test of the family does {other:?}"),
    }
}

/// The shader's `numbers`.
fn numbers(from: [u32; 4], salt: u32) -> [u32; 4] {
    [0, 1, 2, 3].map(|lane| from[lane] + salt * (2 * lane as u32 + 1))
}

/// The shader's `placed`.
fn placed([x, y]: [u32; 2]) -> [u32; 4] {
    [x, y, x ^ y, x + y]
}

/// What a texel of `format` holds of the shader's numbers `n`.
fn told(format: usize, n: [u32; 4]) -> [u32; 4] {
    match format {
        0 => n.map(|n| n & 252),
        1 => n.map(|n| n & 1020),
        _ => [n[0].wrapping_mul(0x9e37_79b1).wrapping_add(n[1]), 0, 0, 0],
    }
}

/// The numbers a function makes of a texel of `format`: the shader's `of_a_code` and its kin.
fn read(format: usize, texel: [u32; 4]) -> [u32; 4] {
    match format {
        0 | 1 => texel,
        2 => [0, 8, 16, 24].map(|by| texel[0] >> by & 255),
        _ => [0, 2, 4, 6].map(|by| (texel[0] * 1024 / STEPS) >> by),
    }
}

/// The samples of an image, a texel's one after another: a colour's channels or a depth, and the
/// stencil; none where Metal leaves them undefined.
#[derive(Clone, PartialEq)]
struct Texels {
    first: Vec<Option<[u32; 4]>>,
    stencil: Vec<Option<u32>>,
}

impl Texels {
    fn unknown(image: Image) -> Self {
        let length = (image.side() * image.side() * image.samples()) as usize;
        Self {
            first: vec![None; length],
            stencil: vec![None; length],
        }
    }
}

/// An encoder that loads, reads or tests what is undefined.
struct Undefined;

/// What every image holds, and the textures' planes, `true` a stencil, that a pass has dropped.
#[derive(Clone)]
struct Held {
    images: Vec<(Image, Texels)>,
    dropped: Vec<(usize, bool)>,
}

impl Held {
    fn new() -> Self {
        let images = images().into_iter();
        Self {
            images: images
                .map(|image| (image, Texels::unknown(image)))
                .collect(),
            dropped: Vec::new(),
        }
    }

    fn behind(turns: &[Turn]) -> Result<Self, Undefined> {
        let mut held = Self::new();
        for work in turns.iter().filter_map(|turn| turn.drawn.as_ref()) {
            held.takes(work)?;
        }
        Ok(held)
    }

    fn at(&self, image: Image) -> &Texels {
        let held = self.images.iter().find(|(held, _)| *held == image);
        &held.expect("an image that lasts").1
    }

    fn at_mut(&mut self, image: Image) -> &mut Texels {
        let held = self.images.iter_mut().find(|(held, _)| *held == image);
        &mut held.expect("an image that lasts").1
    }

    fn takes(&mut self, work: &Work) -> Result<(), Undefined> {
        match work {
            Work::Pass(pass) => return self.pass(pass),
            Work::Copy(from, area, into, place) => {
                let source = self.at(*from).clone();
                let target = self.at_mut(*into);
                for y in 0..area.size[1] {
                    for x in 0..area.size[0] {
                        let at = (area.origin[1] + y) * from.side() + area.origin[0] + x;
                        let to = (place[1] + y) * into.side() + place[0] + x;
                        target.first[to as usize] = source.first[at as usize];
                        target.stencil[to as usize] = source.stencil[at as usize];
                    }
                }
            }
            Work::Fill(into, size, salt) => {
                let target = self.at_mut(*into);
                for y in 0..size[1] {
                    for x in 0..size[0] {
                        let told = told(into.format(), numbers(placed([x, y]), *salt));
                        target.first[(y * into.side() + x) as usize] = Some(told);
                    }
                }
            }
        }
        Ok(())
    }

    /// What an attachment's image holds as its pass begins.
    fn loaded(&self, image: Image) -> Texels {
        match image.texture < MEMORYLESS {
            true => self.at(image).clone(),
            false => Texels::unknown(image),
        }
    }

    /// Notes which textures' planes `pass` drops; it may load none that a pass has.
    fn dropped(&mut self, pass: &Pass) -> Result<(), Undefined> {
        let colors = pass.colors.iter().flatten();
        let colors = colors.map(|&(image, attached)| ((image.texture, false), attached));
        let depth =
            (pass.depth.iter()).map(|&(image, attached, _)| ((image.texture, false), attached));
        let stencil = (pass.depth.iter().zip(&pass.stencil))
            .map(|((image, ..), &attached)| ((image.texture, true), attached));
        for (plane, attached) in colors.chain(depth).chain(stencil) {
            if attached.load == LoadAction::Load && self.dropped.contains(&plane) {
                return Err(Undefined);
            }
            if !attached.stores() {
                self.dropped.push(plane);
            }
        }
        Ok(())
    }

    fn pass(&mut self, pass: &Pass) -> Result<(), Undefined> {
        self.dropped(pass)?;
        let mut colors = pass.colors.map(|color| {
            color.map(|(image, attached)| {
                let mut texels = self.loaded(image);
                match attached.load {
                    LoadAction::Load => {}
                    LoadAction::Clear => texels.first.fill(Some(attached.clear)),
                    LoadAction::DontCare => texels.first.fill(None),
                }
                texels
            })
        });
        let mut deep = pass.depth.map(|(image, attached, _)| {
            let mut texels = self.loaded(image);
            match attached.load {
                LoadAction::Load => {}
                LoadAction::Clear => texels.first.fill(Some(attached.clear)),
                LoadAction::DontCare => texels.first.fill(None),
            }
            match pass.stencil.map(|stencil| (stencil.load, stencil.clear)) {
                Some((LoadAction::Clear, clear)) => texels.stencil.fill(Some(clear[0])),
                Some((LoadAction::DontCare, _)) => texels.stencil.fill(None),
                _ => {}
            }
            texels
        });
        let side = SIDE >> pass.level;
        for draw in &pass.draws {
            let source = draw
                .from
                .map(|(image, sample)| (self.at(image), image, sample));
            for y in draw.area.origin[1]..draw.area.origin[1] + draw.area.size[1] {
                for x in draw.area.origin[0]..draw.area.origin[0] + draw.area.size[0] {
                    let from = match source {
                        None => placed([x, y]),
                        Some((texels, image, sample)) => {
                            let last = image.side() - 1;
                            let texel = (y & last) * image.side() + (x & last);
                            let at = texel * image.samples() + sample;
                            read(image.format(), texels.first[at as usize].ok_or(Undefined)?)
                        }
                    };
                    let n = numbers(from, draw.salt);
                    for sample in (0..pass.samples).filter(|sample| draw.mask >> sample & 1 == 1) {
                        let at = ((y * side + x) * pass.samples + sample) as usize;
                        if let Some(deep) = &mut deep {
                            if !tested(draw, pass.stencil.is_some(), deep, at)? {
                                continue;
                            }
                        }
                        for (format, color) in colors.iter_mut().enumerate() {
                            if let Some(color) = color {
                                color.first[at] = Some(told(format, n));
                            }
                        }
                    }
                }
            }
        }
        for (color, texels) in pass.colors.iter().zip(colors) {
            if let (Some((image, attached)), Some(texels)) = (color, texels) {
                if let Some(into) = attached.resolve {
                    let resolved =
                        texels.first.chunks(4).map(|samples| {
                            let known: Option<Vec<_>> = samples.iter().copied().collect();
                            let known = known?;
                            Some([0, 1, 2, 3].map(|lane| {
                                known.iter().map(|sample| sample[lane]).sum::<u32>() / 4
                            }))
                        });
                    self.at_mut(into).first = resolved.collect();
                }
                self.stored(*image, attached.stores().then_some(texels.first), None);
            }
        }
        if let (Some((image, attached, filter)), Some(texels)) = (pass.depth, deep) {
            if let Some(into) = attached.resolve {
                let resolved = texels.first.chunks(4).map(|samples| {
                    let known: Option<Vec<_>> = samples
                        .iter()
                        .map(|sample| sample.map(|[depth, ..]| depth))
                        .collect();
                    let depth = match filter {
                        MultisampleDepthResolveFilter::Sample0 => {
                            samples[0].map(|[depth, ..]| depth)
                        }
                        MultisampleDepthResolveFilter::Min => known?.into_iter().min(),
                        MultisampleDepthResolveFilter::Max => known?.into_iter().max(),
                    };
                    depth.map(|depth| [depth, 0, 0, 0])
                });
                self.at_mut(into).first = resolved.collect();
            }
            if let Some(into) = pass.stencil.and_then(|stencil| stencil.resolve) {
                self.at_mut(into).stencil =
                    texels.stencil.chunks(4).map(|samples| samples[0]).collect();
            }
            // A pass with no stencil attachment leaves the image's stencil as it was.
            let stencil = match pass.stencil {
                Some(stencil) if !stencil.stores() => vec![None; texels.stencil.len()],
                _ => texels.stencil,
            };
            let first = attached.stores().then_some(texels.first);
            self.stored(image, first, Some(stencil));
        }
        Ok(())
    }

    /// Keeps what a pass leaves in `image`; `first` is none where it is not stored.
    fn stored(
        &mut self,
        image: Image,
        first: Option<Vec<Option<[u32; 4]>>>,
        stencil: Option<Vec<Option<u32>>>,
    ) {
        if image.texture < MEMORYLESS {
            let held = self.at_mut(image);
            held.first = first.unwrap_or_else(|| vec![None; held.first.len()]);
            if let Some(stencil) = stencil {
                held.stencil = stencil;
            }
        }
    }

    /// The bytes of each plane of `image`, sample by sample.
    fn planes(&self, image: Image) -> Vec<Vec<Option<Vec<u8>>>> {
        let texels = self.at(image);
        let bytes = |held: [u32; 4]| -> Vec<u8> {
            match image.format() {
                0 => held.map(|code| code as u8).to_vec(),
                1 => (held.iter())
                    .flat_map(|&whole| half(whole).to_le_bytes())
                    .collect(),
                2 => held[0].to_le_bytes().to_vec(),
                _ => (held[0] as f32 / STEPS as f32).to_le_bytes().to_vec(),
            }
        };
        let mut planes = vec![texels.first.iter().map(|held| held.map(bytes)).collect()];
        if image.format() == DEEP {
            let stencil = texels.stencil.iter();
            planes.push(
                stencil
                    .map(|held| held.map(|code| vec![code as u8]))
                    .collect(),
            );
        }
        planes
    }
}

/// The bits of `whole`, below 2,048, as a 16-bit float.
fn half(whole: u32) -> u16 {
    match whole.checked_ilog2() {
        None => 0,
        Some(power) => ((power + 15) << 10 | (whole << 10 >> power) & 0x3ff) as u16,
    }
}

/// Runs `draw`'s tests on a sample; whether its colours are written.
fn tested(draw: &Draw, stencils: bool, deep: &mut Texels, at: usize) -> Result<bool, Undefined> {
    let test = &TESTS[draw.test];
    let kept = |known: Option<u32>, compare: CompareFunction| match compare {
        CompareFunction::Always => Ok(0),
        _ => known.ok_or(Undefined),
    };
    let depth = kept(deep.first[at].map(|[depth, ..]| depth), test.depth)?;
    let deeper = passes(test.depth, draw.depth, depth);
    let mut does = test.does[1 + usize::from(deeper)];
    let mut both = deeper;
    if stencils {
        let code = kept(deep.stencil[at], test.stencil)?;
        if !passes(test.stencil, draw.reference, code) {
            (does, both) = (test.does[0], false);
        }
        deep.stencil[at] = stencil(does, deep.stencil[at], draw.reference);
    }
    if both && test.writes {
        deep.first[at] = Some([draw.depth, 0, 0, 0]);
    }
    Ok(both)
}

impl Lot {
    fn area(&mut self, side: u32) -> Area {
        if self.one_in(3) {
            return Area {
                origin: [0; 2],
                size: [side; 2],
            };
        }
        let mut along = || {
            let size = 1 + self.below(side);
            (self.below(side - size + 1), size)
        };
        let ((x, width), (y, height)) = (along(), along());
        Area {
            origin: [x, y],
            size: [width, height],
        }
    }

    /// One image of one sample of `format`.
    fn single(&mut self, format: usize) -> Image {
        Image {
            texture: format,
            level: self.below(LEVELS),
            slice: self.below(SLICES),
        }
    }

    /// The actions of an attachment of `texture`.
    fn attached(&mut self, texture: usize, clear: [u32; 4], resolved: u32) -> Attached {
        use StoreAction::{
            DontCare, MultisampleResolve as Resolve, Store, StoreAndMultisampleResolve as Both,
        };
        let format = TEXTURES[texture];
        let load = match texture < MEMORYLESS {
            true => self.of(&[
                LoadAction::Load,
                LoadAction::Load,
                LoadAction::Load,
                LoadAction::Clear,
                LoadAction::Clear,
                LoadAction::DontCare,
            ]),
            false => self.of(&[LoadAction::Clear, LoadAction::Clear, LoadAction::DontCare]),
        };
        let store = match (samples(texture), texture < MEMORYLESS) {
            (_, false) => self.of(&[Resolve, Resolve, Resolve, DontCare]),
            // A target of whole numbers has no mean.
            (4, _) if format != 2 => self.of(&[Store, Store, Both, Both, Resolve, DontCare]),
            _ => self.of(&[Store, Store, Store, Store, Store, Store, DontCare]),
        };
        Attached {
            load,
            clear,
            store,
            resolve: matches!(store, Resolve | Both).then_some(Image {
                texture: format,
                level: 0,
                slice: resolved,
            }),
        }
    }

    fn pass(&mut self, rows: &Rows) -> Pass {
        let samples = self.of(&[1, 4]);
        let level = match samples {
            1 => self.below(LEVELS),
            _ => 0,
        };
        let image = |lot: &mut Lot, format: usize| match samples {
            1 => Image {
                texture: format,
                level,
                slice: lot.below(SLICES),
            },
            _ => {
                let lasts = [SAMPLED, SAMPLED + 1, SAMPLED + 2, SAMPLED + DEEP][format];
                let memoryless = [Some(MEMORYLESS), None, None, Some(MEMORYLESS + 1)][format];
                Image {
                    texture: memoryless.filter(|_| lot.one_in(3)).unwrap_or(lasts),
                    level: 0,
                    slice: 0,
                }
            }
        };
        let mut colors = [None; 3];
        for (format, color) in colors.iter_mut().enumerate() {
            if !self.one_in(3) {
                let image = image(self, format);
                let clear = [0; 4].map(|_| 4 * self.below([64, 256, 1][format]));
                let clear = match format {
                    2 => [self.below(1 << 20), 0, 0, 0],
                    _ => clear,
                };
                let slice = self.below(SLICES);
                *color = Some((image, self.attached(image.texture, clear, slice)));
            }
        }
        let (mut depth, mut stencil) = (None, None);
        if self.one_in(2) || colors == [None; 3] {
            let image = image(self, DEEP);
            let slice = match rows.apart {
                true => self.below(SLICES),
                false => 0,
            };
            let clear = [self.below(STEPS + 1), 0, 0, 0];
            let mut attached = self.attached(image.texture, clear, slice);
            let filter = self.of(rows.filters);
            if (rows.apart || level == 0) && !self.one_in(4) {
                let clear = [self.below(256), 0, 0, 0];
                stencil = Some(self.attached(image.texture, clear, slice));
            }
            if !rows.apart {
                attached = attached.resolved(attached.resolve.filter(|_| stencil.is_some()));
                stencil = stencil.map(|stencil| stencil.resolved(attached.resolve));
            }
            depth = Some((image, attached, filter));
        }
        let mut pass = Pass {
            samples,
            level,
            colors,
            depth,
            stencil,
            draws: Vec::new(),
        };
        for _ in 0..self.below(4) {
            let draw = self.draw(&pass, rows.apart);
            pass.draws.push(draw);
        }
        // Metal allows no pass that resolves both and stores one of them alone; an M3 Max loses the
        // depth of one without a draw that stores it alone.
        if let (Some((_, depth, _)), Some(stencil)) = (pass.depth, &mut pass.stencil) {
            if depth.resolve.is_some() && stencil.resolve.is_some() || pass.draws.is_empty() {
                *stencil = stencil.stored(depth.stores());
            }
        }
        pass
    }

    /// Passes that clear every image a pass can.
    fn cleared(&mut self, rows: &Rows) -> Vec<Work> {
        let mut places = vec![(4, 0, 0)];
        places
            .extend((0..LEVELS).flat_map(|level| (0..SLICES).map(move |slice| (1, level, slice))));
        let pass = |lot: &mut Lot, (samples, level, slice)| {
            let whole = |format: usize, clear: [u32; 4]| {
                let texture = match samples {
                    1 => format,
                    _ => SAMPLED + format,
                };
                let image = Image {
                    texture,
                    level,
                    slice,
                };
                let attached = Attached {
                    load: LoadAction::Clear,
                    clear,
                    store: StoreAction::Store,
                    resolve: None,
                };
                (image, attached)
            };
            let colors = [64, 256, 1 << 18].map(|below| [0; 4].map(|_| 4 * lot.below(below)));
            let [code, float, [word, ..]] = colors;
            let (image, depth) = whole(DEEP, [lot.below(STEPS + 1), 0, 0, 0]);
            let (_, stencil) = whole(DEEP, [lot.below(256), 0, 0, 0]);
            Pass {
                samples,
                level,
                colors: [
                    Some(whole(0, code)),
                    Some(whole(1, float)),
                    Some(whole(2, [word, 0, 0, 0])),
                ],
                depth: Some((image, depth, MultisampleDepthResolveFilter::Sample0)),
                stencil: (rows.apart || level == 0).then_some(stencil),
                draws: Vec::new(),
            }
        };
        places
            .into_iter()
            .map(|place| Work::Pass(Box::new(pass(self, place))))
            .collect()
    }

    fn draw(&mut self, pass: &Pass, apart: bool) -> Draw {
        // The depth's own texture is read where the pass clears it: a loaded one is a known gap.
        let deep = (pass.depth)
            .filter(|(_, attached, _)| !apart || attached.load != LoadAction::Clear)
            .map(|(deep, ..)| deep.texture);
        let from = match self.one_in(2) {
            true => None,
            false => loop {
                let image = self.of(&images());
                if !pass.holds(image) && deep != Some(image.texture) {
                    break Some((image, self.below(image.samples())));
                }
            },
        };
        let every = (1 << pass.samples) - 1;
        Draw {
            test: self.below(TESTS.len() as u32) as usize,
            reference: self.below(256),
            salt: self.below(256),
            mask: match self.one_in(2) {
                true => every,
                false => self.below(every + 1).max(1),
            },
            depth: self.below(STEPS + 1),
            from,
            area: self.area(SIDE >> pass.level),
        }
    }

    fn work(&mut self, rows: &Rows) -> Work {
        match self.below(12) {
            0..9 => Work::Pass(Box::new(self.pass(rows))),
            9 | 10 => {
                let format = self.below(FORMATS.len() as u32) as usize;
                let from = self.single(format);
                if format == DEEP {
                    // A whole image, both planes of it.
                    let area = Area {
                        origin: [0; 2],
                        size: [from.side(); 2],
                    };
                    let slice = SLICES - 1 - from.slice;
                    return Work::Copy(from, area, Image { slice, ..from }, [0; 2]);
                }
                let into = loop {
                    let into = self.single(format);
                    if into != from {
                        break into;
                    }
                };
                let area = self.area(from.side().min(into.side()));
                let place = area.size.map(|size| self.below(into.side() - size + 1));
                Work::Copy(from, area, into, place)
            }
            _ => {
                let format = 1 + self.below(2) as usize;
                let into = self.single(format);
                let Area { size, .. } = self.area(into.side());
                Work::Fill(into, size, self.below(256))
            }
        }
    }
}

impl Pass {
    /// Whether the pass renders or resolves into `image`.
    fn holds(&self, image: Image) -> bool {
        let colors = self.colors.iter().flatten().copied();
        let depth = self
            .depth
            .iter()
            .map(|&(image, attached, _)| (image, attached));
        let resolved = self.stencil.and_then(|stencil| stencil.resolve);
        resolved == Some(image)
            || (colors.chain(depth))
                .any(|(held, attached)| held == image || attached.resolve == Some(image))
    }
}

/// The encoders of a row, each beginning a command buffer or not.
fn turns(row: u32, rows: &Rows) -> Vec<Turn> {
    let lot = &mut Lot::of_row(row);
    let mut held = Held::new();
    let mut turns = Vec::new();
    let mut first = match row % 2 {
        1 => lot.cleared(rows),
        _ => Vec::new(),
    }
    .into_iter();
    for at in 0..first.len() as u32 + ENCODERS {
        let work = loop {
            let work = first.next().unwrap_or_else(|| lot.work(rows));
            let mut next = held.clone();
            if next.takes(&work).is_ok() {
                held = next;
                break work;
            }
        };
        turns.push(Turn {
            at,
            begins: at == 0 || lot.one_in(4),
            sets: Vec::new(),
            drawn: Some(work),
        });
    }
    turns
}

/// What a pipeline is made by: its fragment function, the colours, the depth and the stencil of its
/// pass, and the samples.
type Made = (&'static str, [bool; 3], [bool; 2], u32);

/// A row's objects.
struct Table {
    textures: Vec<Handle>,
    /// [`TESTS`] of a pass with a depth alone, whose states name no stencil, and with both.
    tests: [Vec<Handle>; 2],
    /// What writes the floats and the words.
    fills: [Handle; 2],
    pipelines: Vec<(Made, Handle)>,
    /// What reads the samples of each plane of each texture of four.
    readers: Vec<Vec<SampleWords>>,
}

/// The planes of a texture of `format`: each with its elements and how many a texel has.
fn planes(format: usize) -> &'static [(Plane, Element, u32)] {
    match format {
        0 => &[(Plane::Whole, Element::U8, 4)],
        1 => &[(Plane::Whole, Element::F16, 4)],
        2 => &[(Plane::Whole, Element::U32, 1)],
        _ => &[
            (Plane::Depth, Element::F32, 1),
            (Plane::Stencil, Element::U8, 1),
        ],
    }
}

/// `steps` without the states that already stand, of an encoder that begins with `first`.
fn changed(first: RenderStep, steps: Vec<RenderStep>) -> Vec<RenderStep> {
    let mut states = vec![first];
    let changes = |step: &RenderStep| {
        let kind = std::mem::discriminant(step);
        let state = (states.iter_mut()).find(|state| std::mem::discriminant(*state) == kind);
        match state {
            _ if matches!(step, RenderStep::Draw { .. }) => return true,
            Some(state) if state == step => return false,
            Some(state) => *state = step.clone(),
            None => states.push(step.clone()),
        }
        true
    };
    steps.into_iter().filter(changes).collect()
}

impl Table {
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        let (mut textures, mut readers) = (Vec::new(), Vec::new());
        for (texture, format) in TEXTURES.into_iter().enumerate() {
            let size = [SIDE; 2];
            let made = match (samples(texture), texture < MEMORYLESS) {
                (1, _) => {
                    let mut spec = TargetSpec::read(FORMATS[format], size)
                        .shaped(TargetShape::array(SLICES).leveled(LEVELS));
                    spec.shader_write = matches!(format, 1 | 2);
                    spec
                }
                (samples, true) => TargetSpec::read(FORMATS[format], size)
                    .viewed()
                    .multisampled(samples),
                (samples, false) => TargetSpec::plain(FORMATS[format], size)
                    .memoryless()
                    .multisampled(samples),
            };
            let made = b.target(&made)?;
            textures.push(made);
            if (SAMPLED..MEMORYLESS).contains(&texture) {
                let mut of = Vec::new();
                for &(plane, element, lanes) in planes(format) {
                    let width = (element.size() * lanes) as usize;
                    of.push(SampleWords::of(b, made, (plane, width))?);
                }
                readers.push(of);
            }
        }
        let mut tests = [const { Vec::new() }; 2];
        for test in &TESTS {
            let mut face = StencilDescriptor::default();
            face.stencil_compare_function = test.stencil;
            [
                face.stencil_failure_operation,
                face.depth_failure_operation,
                face.depth_stencil_pass_operation,
            ] = test.does;
            let mut state = DepthStencilDescriptor::default();
            state.depth_compare_function = test.depth;
            state.depth_write_enabled = test.writes;
            tests[0].push(b.depth_state(&state)?);
            state.front_face_stencil = face;
            state.back_face_stencil = face;
            tests[1].push(b.depth_state(&state)?);
        }
        Ok(Self {
            textures,
            tests,
            fills: [
                b.kernel(FIXTURE, "into_halves")?,
                b.kernel(FIXTURE, "into_words")?,
            ],
            pipelines: Vec::new(),
            readers,
        })
    }

    fn texture(&self, image: Image) -> Handle {
        self.textures[image.texture]
    }

    fn pipeline(&mut self, b: &mut Bench<'_>, pass: &Pass, draw: &Draw) -> Result<Handle, Abort> {
        let entry = match draw.from {
            None => "of_the_place",
            Some((image, _)) => [
                ["of_codes", "of_halves", "of_words", "of_depths"],
                [
                    "of_code_samples",
                    "of_half_samples",
                    "of_word_samples",
                    "of_depth_samples",
                ],
            ][usize::from(image.samples() > 1)][image.format()],
        };
        let deep = [pass.depth.is_some(), pass.stencil.is_some()];
        let made = (
            entry,
            pass.colors.map(|color| color.is_some()),
            deep,
            pass.samples,
        );
        if let Some((_, held)) = self.pipelines.iter().find(|(held, _)| *held == made) {
            return Ok(*held);
        }
        let colors: Vec<_> = (made.1.into_iter().zip(FORMATS))
            .map(|(there, format)| there.then(|| ColorState::new(format)))
            .collect();
        let [depth, stencil] = deep.map(|there| there.then_some(FORMATS[DEEP]));
        let spec = RenderPipelineSpec::new("over_all", entry, &colors)
            .depth_stencil(depth, stencil)
            .multisampled(pass.samples);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        self.pipelines.push((made, pipeline));
        Ok(pipeline)
    }

    fn encoded(&mut self, b: &mut Bench<'_>, work: &Work) -> Result<RenderWork, Abort> {
        let place = |image: Image, origin| TexelPlace {
            at: image.read_at(),
            origin,
        };
        Ok(match work {
            Work::Pass(pass) => RenderWork::Pass(self.pass(b, pass)?),
            Work::Copy(from, area, into, origin) => {
                RenderWork::Blit(BlitPass::new(vec![BlitStep::Across {
                    from: self.texture(*from),
                    from_place: place(*from, area.origin),
                    size: area.size,
                    into: self.texture(*into),
                    into_place: place(*into, *origin),
                }]))
            }
            Work::Fill(into, [width, height], salt) => RenderWork::Compute {
                dispatching: Dispatching::Serial,
                steps: vec![
                    ComputeStep::Pipeline(self.fills[into.format() - 1]),
                    ComputeStep::Texture {
                        texture: self.texture(*into),
                        index: 0,
                    },
                    ComputeStep::Bytes {
                        bytes: step([*salt, 0, 0, 0, into.level, into.slice, 0]),
                        index: 0,
                    },
                    ComputeStep::DispatchThreads {
                        grid: [*width, *height, 1],
                        threads: [4, 4, 1],
                    },
                ],
            },
        })
    }

    fn pass(&mut self, b: &mut Bench<'_>, pass: &Pass) -> Result<RenderPass, Abort> {
        let place = |image: Image, attached: &Attached| AttachmentPlace {
            level: image.level,
            slice: image.slice,
            resolve_slice: attached.resolve.map_or(0, |into| into.slice),
            ..AttachmentPlace::BASE
        };
        let colors = (pass.colors.iter().enumerate()).map(|(format, color)| {
            let Some((image, attached)) = color else {
                return PassColor::none();
            };
            let clear = attached.clear.map(|channel| match format {
                0 => f64::from(channel) / 255.0,
                _ => f64::from(channel),
            });
            let mut color = PassColor::cleared(self.texture(*image), clear);
            color.load = attached.load;
            color.store = attached.store;
            color.resolve = attached.resolve.map(|into| self.texture(into));
            color.placed(place(*image, attached))
        });
        let mut made = RenderPass::clearing(colors.collect());
        if let Some((image, attached, filter)) = &pass.depth {
            let clear = f64::from(attached.clear[0]) / f64::from(STEPS);
            let mut depth = PassDepth::cleared(self.texture(*image), clear);
            depth.load = attached.load;
            depth.store = attached.store;
            depth.resolve = attached.resolve.map(|into| self.texture(into));
            depth.filter = *filter;
            made = made.with_depth(depth.placed(place(*image, attached)));
            if let Some(attached) = &pass.stencil {
                let mut stencil = PassStencil::cleared(self.texture(*image), attached.clear[0]);
                stencil.load = attached.load;
                stencil.store = attached.store;
                stencil.resolve = attached.resolve.map(|into| self.texture(into));
                made = made.with_stencil(stencil.placed(place(*image, attached)));
            }
        }
        let mut steps = Vec::new();
        for draw in &pass.draws {
            steps.push(RenderStep::Pipeline(self.pipeline(b, pass, draw)?));
            if pass.depth.is_some() {
                let stencils = pass.stencil.is_some();
                let tests = &self.tests[usize::from(stencils)];
                steps.push(RenderStep::DepthStencilState(tests[draw.test]));
                if stencils {
                    steps.push(RenderStep::StencilReference(draw.reference));
                }
            }
            let mut words = [draw.salt, draw.mask, 0, 0, 0, 0, 0];
            words[2] = (draw.depth as f32 / STEPS as f32).to_bits();
            if let Some((image, sample)) = draw.from {
                words[3..].copy_from_slice(&[image.side() - 1, image.level, image.slice, sample]);
                steps.push(RenderStep::FragmentTexture {
                    texture: self.texture(image),
                    index: 0,
                });
            }
            let bytes = step(words);
            steps.push(RenderStep::VertexBytes {
                bytes: bytes.clone(),
                index: 0,
            });
            steps.push(RenderStep::FragmentBytes { bytes, index: 0 });
            let Area { origin, size } = draw.area;
            let [x, y, width, height] = [origin[0], origin[1], size[0], size[1]].map(u64::from);
            steps.push(RenderStep::Scissor(ScissorBox::new(x, y, width, height)));
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            });
        }
        let side = u64::from(SIDE >> pass.level);
        let whole = RenderStep::Scissor(ScissorBox::new(0, 0, side, side));
        Ok(made.drawing(changed(whole, steps)))
    }

    /// The bytes of each image's planes behind `turns`, what is undefined as zeros.
    fn left(
        &mut self,
        b: &mut Bench<'_>,
        turns: &[Turn],
        held: &Held,
    ) -> Result<Vec<Vec<u8>>, Abort> {
        let mut queued: Vec<Queued> = Vec::new();
        for turn in turns {
            if turn.begins || queued.is_empty() {
                queued.push(Queued {
                    other: false,
                    work: Vec::new(),
                });
            }
            if let Some(work) = &turn.drawn {
                let work = self.encoded(b, work)?;
                (queued.last_mut().expect("one at least").work).push(work);
            }
        }
        queued.retain(|queued| !queued.work.is_empty());
        if !queued.is_empty() {
            b.render_on_queues(&queued)?;
        }
        let mut left = Vec::new();
        for image in images() {
            let size = [image.side(); 2];
            let known = held.planes(image);
            for (at, &(plane, element, lanes)) in planes(image.format()).iter().enumerate() {
                let mut bytes = match image.samples() {
                    1 => {
                        let place = (image.read_at(), plane);
                        b.texels_at(self.texture(image), place, size, element, lanes)?
                    }
                    samples => self.readers[image.texture - SAMPLED][at].read(b, size, samples)?,
                };
                let each = bytes.chunks_mut((element.size() * lanes) as usize);
                for (bytes, known) in each.zip(&known[at]) {
                    if known.is_none() {
                        bytes.fill(0);
                    }
                }
                left.push(bytes);
            }
        }
        Ok(left)
    }
}

/// The bytes of the shader's `Step`.
fn step(words: [u32; 7]) -> Vec<u8> {
    let words = words.into_iter().chain([0]);
    words.flat_map(u32::to_le_bytes).collect()
}

/// The planes [`Table::left`] would read of `held`.
fn right(held: &Held) -> Vec<Vec<u8>> {
    let mut right = Vec::new();
    for image in images() {
        for (known, &(_, element, lanes)) in held.planes(image).iter().zip(planes(image.format())) {
            let zeros = vec![0; (element.size() * lanes) as usize];
            let samples = known
                .iter()
                .flat_map(|known| known.as_ref().unwrap_or(&zeros));
            right.push(samples.copied().collect());
        }
    }
    right
}

/// A line of each plane: which it is, and `of` its bytes.
fn lines(planes_of: &[Vec<u8>], of: impl Fn(&[u8]) -> String) -> Vec<String> {
    let names = images().into_iter().flat_map(|image| {
        (planes(image.format()).iter()).map(move |(plane, ..)| format!("{image:?} {plane:?}"))
    });
    (names.zip(planes_of))
        .map(|(name, bytes)| format!("{name} {}", of(bytes)))
        .collect()
}

/// The hash of `bytes` (FNV-1a).
fn hashed(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

fn attachments(b: &mut Bench<'_>, rows: &Rows) {
    for row in (rows.rows)() {
        b.lone_row(&format!("attachments-{row}"), |b| {
            let turns = turns(row, rows);
            let sound = |turns: &[Turn]| Held::behind(turns).ok();
            let held = sound(&turns).expect("every encoder of a row is sound");
            let mut table = Table::new(b)?;
            let left = table.left(b, &turns, &held)?;
            b.shows_value("held", Value::Lines(lines(&left, hashed)));
            if let Some(parted) = b.parted(&left, || Some(right(&held))) {
                let smallest = shrunk(
                    parted,
                    turns,
                    |fewer| sound(fewer).is_some(),
                    |fewer| {
                        let held = sound(fewer).expect("only sound ones are asked");
                        Ok::<_, Abort>(table.left(b, fewer, &held)? != right(&held))
                    },
                )?;
                let mut shown: Vec<_> = (smallest.iter())
                    .map(|turn| format!("{} {:?}", turn.begins, turn.drawn))
                    .collect();
                let held = sound(&smallest).expect("only sound ones are kept");
                let (left, right) = (table.left(b, &smallest, &held)?, right(&held));
                let parted: Vec<_> = (left.iter().zip(&right))
                    .map(|(left, right)| {
                        let at = (0..left.len()).find(|&at| left[at] != right[at]);
                        at.map_or(Vec::new(), |at| {
                            let to = (at + 16).min(left.len());
                            [&at.to_le_bytes()[..4], &left[at..to], &right[at..to]].concat()
                        })
                    })
                    .collect();
                let told = lines(&parted, |bytes| format!("{bytes:02x?}"));
                shown.extend(told.into_iter().filter(|line| !line.ends_with("[]")));
                b.shows_value("smallest", Value::Lines(shown));
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The rows reach each action of each attachment, each test, each kind of source and each way to
    /// resolve, and most of what they leave is known.
    #[test]
    fn the_rows_reach_every_action_and_source() {
        let mut met: BTreeSet<String> = BTreeSet::new();
        let (mut known, mut all) = (0, 0);
        let cases =
            [&DRAWN, &APART].map(|case| (case.rows)().into_iter().map(move |row| (row, case)));
        for (row, rows) in cases.into_iter().flatten() {
            let turns = turns(row, rows);
            let held = Held::behind(&turns).ok().expect("a sound row");
            for image in images() {
                for plane in held.planes(image) {
                    known += plane.iter().flatten().count();
                    all += plane.len();
                }
            }
            for work in turns.iter().filter_map(|turn| turn.drawn.as_ref()) {
                let pass = match work {
                    Work::Pass(pass) => pass,
                    Work::Copy(from, ..) => {
                        met.insert(format!("copy {}", from.format()));
                        continue;
                    }
                    Work::Fill(into, ..) => {
                        met.insert(format!("fill {}", into.format()));
                        continue;
                    }
                };
                for (image, attached) in pass.colors.iter().flatten() {
                    met.insert(format!("{} {:?}", image.texture, attached.load));
                    met.insert(format!("{} {:?}", image.texture, attached.store));
                }
                if let Some((image, attached, filter)) = &pass.depth {
                    met.insert(format!("{} {:?}", image.texture, attached.load));
                    met.insert(format!("{} {:?}", image.texture, attached.store));
                    if attached.resolve.is_some() {
                        met.insert(format!("filter {filter:?}"));
                    }
                    let stencil = pass.stencil.map(|stencil| (stencil.load, stencil.store));
                    met.insert(format!("{} stencil {stencil:?}", image.texture));
                }
                for draw in &pass.draws {
                    if let Some((image, _)) = draw.from {
                        let beside = (pass.colors.iter().flatten())
                            .any(|(held, _)| held.texture == image.texture);
                        met.insert(format!("from {} {beside}", image.texture));
                    }
                    if pass.depth.is_some() {
                        met.insert(format!("test {} {}", draw.test, pass.stencil.is_some()));
                    }
                }
            }
        }
        let must = |what: String| assert!(met.contains(&what), "no row has {what}: {met:#?}");
        for (texture, format) in TEXTURES.into_iter().enumerate() {
            if texture < MEMORYLESS {
                must(format!("{texture} Load"));
                must(format!("{texture} Store"));
                must(format!("from {texture} false"));
            }
            must(format!("{texture} Clear"));
            must(format!("{texture} DontCare"));
            if texture >= SAMPLED && format != 2 {
                must(format!("{texture} MultisampleResolve"));
            }
        }
        for format in 0..SAMPLED - 1 {
            must(format!("from {format} true"));
        }
        for format in 0..FORMATS.len() {
            must(format!("copy {format}"));
        }
        must("fill 1".into());
        must("fill 2".into());
        for test in 0..TESTS.len() {
            must(format!("test {test} true"));
            must(format!("test {test} false"));
        }
        for filter in ["Sample0", "Min", "Max"] {
            must(format!("filter {filter}"));
        }
        assert!(2 * known > all, "{known} of {all} are known");
    }

    #[test]
    fn a_half_is_its_number() {
        assert_eq!([0, 4, 1020].map(half), [0, 0x4400, 0x63f8]);
    }
}
