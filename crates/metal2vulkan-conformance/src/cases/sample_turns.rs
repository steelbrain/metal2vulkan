//! What the samples of a texture, and each half of a depth and stencil texture, hold for the
//! commands behind the one that wrote them.
//!
//! - `samples-from-each-writer-then-used`: four samples of colour cleared, drawn, drawn and resolved,
//!   or copied, and then resolved, read a sample at a time by a kernel, drawn over or copied.
//! - `depth-samples-from-each-writer-then-used`: the same of depth, resolved by each filter, and
//!   tested by a draw.
//! - `samples-used-by-turns`: one texture of colour samples and one of depth samples through all of
//!   these in one command buffer, and in a command buffer for each step.
//! - `one-aspect-written-and-the-other-kept`: the depth or the stencil of a texture of both cleared,
//!   drawn or uploaded, with the other attached and loaded or not attached, and then tested, copied
//!   out or read.
//!
//! A draw writes the samples its fragment function's mask names, and no two draws leave a pixel with
//! two samples of each of two colours, so a resolve of eight bits a channel lies near its code. Every
//! depth is exact, and every edge lies between pixels.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a sample, or a triangle over the target cut to a
//! rectangle inside it. The attachments of a pass are of one size and one count of samples.

use super::frame_steps::{adding, depth_state};
use super::frame_targets::{loaded, pass};
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, PassStencil, Plane, Queued, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::{LoadAction, MultisampleDepthResolveFilter};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("samples-from-each-writer-then-used", colors),
        Scene::new("depth-samples-from-each-writer-then-used", depths),
        Scene::new("samples-used-by-turns", by_turns),
        Scene::new("one-aspect-written-and-the-other-kept", one_aspect)
            .announcing(&[Degradation::HalfOutputPrecision]),
    ]
}

/// The fixture of the triangle over the whole target and of the fragment functions.
const DRAWS: &str = "smw_writers";
const SAMPLES: u32 = 4;
const SIZE: [u32; 2] = [16, 8];
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
/// The format of what a draw that tests a depth leaves.
const TESTED: PixelFormat = PixelFormat::RGBA16Float;

/// A half4 of whole channels.
fn tint(b: &mut Bench<'_>, channels: [bool; 4]) -> Result<Handle, Abort> {
    let bytes: Vec<u8> = channels
        .iter()
        .flat_map(|&on| if on { 0x3c00u16 } else { 0 }.to_le_bytes())
        .collect();
    b.buffer(&bytes)
}

/// What one draw writes: the samples of `mask` in `over`, at a colour and a depth.
#[derive(Clone, Copy)]
struct Layer {
    over: ScissorBox,
    mask: u32,
    color: [bool; 4],
    depth: f32,
}

/// The draws of a writer, the second over a part of the first.
const LAID: [Layer; 2] = [
    Layer {
        over: ScissorBox::new(2, 1, 7, 5),
        mask: 0b0001,
        color: [true, false, false, true],
        depth: 0.25,
    },
    Layer {
        over: ScissorBox::new(5, 3, 8, 4),
        mask: 0b1110,
        color: [false, true, false, true],
        depth: 0.5,
    },
];
/// The draw over what a writer left, beside its draws.
const AGAIN: Layer = Layer {
    over: ScissorBox::new(13, 1, 3, 6),
    mask: 0b0100,
    color: [true, false, true, true],
    depth: 0.125,
};
/// A draw that writes no sample: Metal's validation asks a pass that loads for some work.
const NOTHING: Layer = Layer { mask: 0, ..AGAIN };
/// The depth a draw tests at: nearer than the clear and the second draw of a writer.
const TESTED_AT: f32 = 0.375;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    Clear,
    Draw,
    /// A draw whose pass resolves the samples as well as keeping them.
    Resolved,
    /// `copyFromTexture:toTexture:` from samples a draw wrote.
    Copy,
}

const WRITERS: [(&str, Writer); 4] = [
    ("a-clear", Writer::Clear),
    ("a-draw", Writer::Draw),
    ("a-resolving-draw", Writer::Resolved),
    ("a-copy", Writer::Copy),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// A pass that loads the samples, writes none and resolves them.
    Resolve(MultisampleDepthResolveFilter),
    /// A kernel reads each sample.
    Kernel,
    /// A draw over the samples, loaded; a kernel reads them behind it.
    Draw,
    /// `copyFromTexture:toTexture:`; a kernel reads the copy.
    Copy,
    /// A draw tested against the depth, which it does not write.
    Test,
}

const USES: [(&str, Use); 7] = [
    (
        "resolved",
        Use::Resolve(MultisampleDepthResolveFilter::Sample0),
    ),
    ("read", Use::Kernel),
    ("drawn-over", Use::Draw),
    ("copied", Use::Copy),
    ("tested", Use::Test),
    (
        "resolved-to-the-least",
        Use::Resolve(MultisampleDepthResolveFilter::Min),
    ),
    (
        "resolved-to-the-most",
        Use::Resolve(MultisampleDepthResolveFilter::Max),
    ),
];

/// What a use leaves for the host.
#[derive(Clone, Copy)]
enum Left {
    /// A texture of one sample, and its format.
    Texture(Handle, PixelFormat),
    /// Each sample's words, as a kernel read them.
    Words(Handle),
}

/// A texture of four samples.
#[derive(Clone, Copy)]
struct Held {
    format: PixelFormat,
    texture: Handle,
}

impl Held {
    fn new(b: &mut Bench<'_>, format: PixelFormat) -> Result<Self, Abort> {
        let spec = TargetSpec::read(format, SIZE).multisampled(SAMPLES);
        let texture = b.target(&spec)?;
        Ok(Self { format, texture })
    }

    fn is_depth(&self) -> bool {
        self.format == DEPTH
    }

    /// The floats a kernel reads a sample as.
    fn lanes(&self) -> u32 {
        if self.is_depth() {
            1
        } else {
            4
        }
    }

    /// The pass over the samples, cleared or loaded, resolved into `resolve` where there is one.
    fn pass(
        &self,
        clears: bool,
        resolve: Option<(Handle, MultisampleDepthResolveFilter)>,
        steps: Vec<RenderStep>,
    ) -> RenderWork {
        if self.is_depth() {
            let depth = match clears {
                true => PassDepth::cleared(self.texture, 0.75),
                false => loaded(self.texture),
            };
            let depth = match resolve {
                Some((into, filter)) => depth.resolving(into, filter),
                None => depth,
            };
            return pass(Vec::new(), Some(depth), steps);
        }
        let color = match clears {
            true => PassColor::cleared(self.texture, [0.0, 0.0, 1.0, 1.0]),
            false => PassColor::loaded(self.texture),
        };
        let color = match resolve {
            Some((into, _)) => color.resolving(into),
            None => color,
        };
        pass(vec![color], None, steps)
    }

    fn steps(&self, b: &mut Bench<'_>, layers: &[Layer]) -> Result<Vec<RenderStep>, Abort> {
        let state = [Some(ColorState::new(self.format))];
        let colors = if self.is_depth() { &[][..] } else { &state[..] };
        let spec = RenderPipelineSpec::new("smw_full", "smw_mask", colors)
            .multisampled(SAMPLES)
            .depth_stencil(self.is_depth().then_some(self.format), None);
        let mut steps = vec![RenderStep::Pipeline(b.pipeline(DRAWS, &spec)?)];
        if self.is_depth() {
            let writes = depth_state(b, CompareFunction::Always, true)?;
            steps.push(RenderStep::DepthStencilState(writes));
        }
        for layer in layers {
            steps.extend([
                RenderStep::vertex_buffer(b.floats(&[layer.depth])?, 0),
                RenderStep::fragment_buffer(tint(b, layer.color)?, 0),
                RenderStep::fragment_buffer(b.words(&[layer.mask])?, 1),
                RenderStep::Scissor(layer.over),
                draw(PrimitiveType::Triangle, 3),
            ]);
        }
        Ok(steps)
    }

    /// A texture of one sample for a resolve.
    fn single(&self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        b.target(&TargetSpec::plain(self.format, SIZE))
    }

    fn written(&self, b: &mut Bench<'_>, writer: Writer) -> Result<Vec<RenderWork>, Abort> {
        Ok(match writer {
            Writer::Clear => vec![self.pass(true, None, Vec::new())],
            Writer::Draw => vec![self.pass(true, None, self.steps(b, &LAID)?)],
            Writer::Resolved => {
                let into = (self.single(b)?, MultisampleDepthResolveFilter::Sample0);
                vec![self.pass(true, Some(into), self.steps(b, &LAID)?)]
            }
            Writer::Copy => {
                let from = Self::new(b, self.format)?;
                let mut work = from.written(b, Writer::Draw)?;
                work.push(self.copied(from.texture));
                work
            }
        })
    }

    /// The copy of every sample of `from` into the texture.
    fn copied(&self, from: Handle) -> RenderWork {
        RenderWork::CopyTexture {
            from,
            from_origin: [0, 0],
            size: SIZE,
            into: self.texture,
            into_origin: [0, 0],
        }
    }

    fn read(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Left), Abort> {
        let words = b.zeroed(self.length())?;
        let mut buffers = vec![(words, 0)];
        let (fixture, entry) = match self.is_depth() {
            true => {
                buffers.push((b.words(&[SIZE[0], SAMPLES, 1])?, 0));
                ("sample_fill", "sample_read_depth")
            }
            false => ("pull_model_interpolants", "pm_read_samples"),
        };
        let work = RenderWork::Dispatch(Dispatch {
            pipeline: b.kernel(fixture, entry)?,
            buffers,
            textures: vec![self.texture],
            grid: [SIZE[0], SIZE[1], SAMPLES],
            threads: [1, 1, 1],
        });
        Ok((work, Left::Words(words)))
    }

    fn length(&self) -> usize {
        (4 * self.lanes() * SAMPLES * SIZE[0] * SIZE[1]) as usize
    }

    fn used(&self, b: &mut Bench<'_>, use_: Use) -> Result<(Vec<RenderWork>, Left), Abort> {
        Ok(match use_ {
            Use::Resolve(filter) => {
                let into = self.single(b)?;
                let steps = self.steps(b, &[NOTHING])?;
                let work = self.pass(false, Some((into, filter)), steps);
                (vec![work], Left::Texture(into, self.format))
            }
            Use::Kernel => {
                let (work, left) = self.read(b)?;
                (vec![work], left)
            }
            Use::Draw => {
                let draws = self.pass(false, None, self.steps(b, &[AGAIN])?);
                let (reads, left) = self.read(b)?;
                (vec![draws, reads], left)
            }
            Use::Copy => {
                let into = Self::new(b, self.format)?;
                let (reads, left) = into.read(b)?;
                (vec![into.copied(self.texture), reads], left)
            }
            Use::Test => {
                let colors = [Some(ColorState::new(TESTED))];
                let spec = RenderPipelineSpec::new("smw_full", "smw_plain", &colors)
                    .multisampled(SAMPLES)
                    .depth_stencil(Some(self.format), None);
                let steps = vec![
                    RenderStep::Pipeline(b.pipeline(DRAWS, &spec)?),
                    RenderStep::DepthStencilState(depth_state(b, CompareFunction::Less, false)?),
                    RenderStep::vertex_buffer(b.floats(&[TESTED_AT])?, 0),
                    RenderStep::fragment_buffer(tint(b, [true; 4])?, 0),
                    draw(PrimitiveType::Triangle, 3),
                ];
                let samples = b.target(&TargetSpec::plain(TESTED, SIZE).multisampled(SAMPLES))?;
                let into = b.target(&TargetSpec::plain(TESTED, SIZE))?;
                let color = PassColor::cleared(samples, [0.0; 4]).resolving(into);
                let work = pass(vec![color], Some(loaded(self.texture)), steps);
                (vec![work], Left::Texture(into, TESTED))
            }
        })
    }

    fn shows(&self, b: &mut Bench<'_>, name: &str, left: Left) -> Result<(), Abort> {
        match left {
            Left::Texture(texture, format) => {
                let (element, lanes) = match format {
                    DEPTH => (Element::F32, 1),
                    PixelFormat::RGBA8Unorm => (Element::U8, 4),
                    _ => (Element::F16, 4),
                };
                b.shows_texels(name, texture, SIZE, element, lanes)
            }
            Left::Words(words) => {
                let bytes = b.read(words, self.length())?;
                b.shows(name, bytes, Element::F32, self.lanes() * SAMPLES * SIZE[0]);
                Ok(())
            }
        }
    }
}

/// A row for each writer of samples of `format` and for each of `uses`.
fn each(b: &mut Bench<'_>, form: &str, format: PixelFormat, uses: &[(&str, Use)]) {
    for (writer_name, writer) in WRITERS {
        for &(name, use_) in uses {
            b.row(&format!("{form}/{writer_name}/{name}"), |b| {
                let held = Held::new(b, format)?;
                let mut work = held.written(b, writer)?;
                let (uses, left) = held.used(b, use_)?;
                work.extend(uses);
                b.render(&work)?;
                held.shows(b, "used", left)
            });
        }
    }
}

fn colors(b: &mut Bench<'_>) {
    each(b, "rgba16float", PixelFormat::RGBA16Float, &USES[..4]);
    each(b, "rgba8unorm", PixelFormat::RGBA8Unorm, &USES[..4]);
}

fn depths(b: &mut Bench<'_>) {
    each(b, "depth32float", DEPTH, &USES);
}

fn by_turns(b: &mut Bench<'_>) {
    let resolved = Use::Resolve(MultisampleDepthResolveFilter::Sample0);
    for (form, format) in [
        ("rgba16float", PixelFormat::RGBA16Float),
        ("depth32float", DEPTH),
    ] {
        for (name, apart) in [("in-one-command-buffer", false), ("in-one-each", true)] {
            b.row(&format!("{form}/{name}"), |b| {
                let held = Held::new(b, format)?;
                let mut pieces = vec![held.written(b, Writer::Draw)?];
                let mut left = Vec::new();
                for (use_, then) in [
                    (resolved, None),
                    (Use::Kernel, None),
                    (Use::Draw, None),
                    (resolved, Some(Writer::Clear)),
                    (Use::Copy, None),
                    (Use::Draw, Some(Writer::Copy)),
                    (resolved, None),
                    (Use::Draw, Some(Writer::Resolved)),
                    (Use::Kernel, None),
                ] {
                    let (uses, seen) = held.used(b, use_)?;
                    pieces.push(uses);
                    left.push(seen);
                    if held.is_depth() {
                        let (tests, seen) = held.used(b, Use::Test)?;
                        pieces.push(tests);
                        left.push(seen);
                    }
                    if let Some(writer) = then {
                        pieces.push(held.written(b, writer)?);
                    }
                }
                if apart {
                    let queued: Vec<Queued> = (pieces.into_iter())
                        .map(|work| Queued { other: false, work })
                        .collect();
                    b.render_on_queues(&queued)?;
                } else {
                    b.render(&pieces.concat())?;
                }
                for (turn, seen) in left.into_iter().enumerate() {
                    held.shows(b, &format!("turn-{turn}"), seen)?;
                }
                Ok(())
            });
        }
    }
}

/// The two halves of a depth and stencil texture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Aspect {
    Depth,
    Stencil,
}

/// How one half is written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Half {
    /// A pass that clears it, and draws nothing.
    Clear,
    /// A draw over what it holds.
    Draw,
    /// `copyFromBuffer:toTexture:options:`.
    Upload,
}

const BOTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
const WIDE: [u32; 2] = [32, 16];

/// A depth and a stencil in one texture.
struct Pair {
    texture: Handle,
}

impl Pair {
    /// A pass over the halves asked for, loaded where no value clears them.
    fn pass(
        &self,
        depth: Option<Option<f64>>,
        stencil: Option<Option<u32>>,
        colors: Vec<PassColor>,
        steps: Vec<RenderStep>,
    ) -> RenderWork {
        let mut pass = RenderPass::clearing(colors);
        if let Some(clear) = depth {
            pass = pass.with_depth(match clear {
                Some(clear) => PassDepth::cleared(self.texture, clear),
                None => loaded(self.texture),
            });
        }
        if let Some(clear) = stencil {
            let mut stencil = PassStencil::cleared(self.texture, clear.unwrap_or(0));
            if clear.is_none() {
                stencil.load = LoadAction::Load;
            }
            pass = pass.with_stencil(stencil);
        }
        RenderWork::Pass(pass.drawing(steps))
    }

    /// The steps that write `depth` and `stencil`, each where it is there, over `over`, in a pass
    /// that attaches `attached`.
    fn steps(
        &self,
        b: &mut Bench<'_>,
        attached: [bool; 2],
        depth: Option<f32>,
        stencil: Option<u32>,
        over: ScissorBox,
    ) -> Result<Vec<RenderStep>, Abort> {
        let format = |on: bool| on.then_some(BOTH);
        let spec = RenderPipelineSpec::of(StageFunction::named("smw_full"), None, &[])
            .depth_stencil(format(attached[0]), format(attached[1]));
        let mut state = DepthStencilDescriptor::default();
        state.depth_write_enabled = depth.is_some();
        if stencil.is_some() {
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
            }
        }
        Ok(vec![
            RenderStep::Pipeline(b.pipeline(DRAWS, &spec)?),
            RenderStep::DepthStencilState(b.depth_state(&state)?),
            RenderStep::StencilReference(stencil.unwrap_or(0)),
            RenderStep::vertex_buffer(b.floats(&[depth.unwrap_or(0.0)])?, 0),
            RenderStep::Scissor(over),
            draw(PrimitiveType::Triangle, 3),
        ])
    }

    /// The first pass: both cleared, and both drawn in a rectangle.
    fn drawn(&self, b: &mut Bench<'_>) -> Result<RenderWork, Abort> {
        let over = ScissorBox::new(3, 2, 15, 9);
        let steps = self.steps(b, [true; 2], Some(0.25), Some(5), over)?;
        Ok(self.pass(Some(Some(1.0)), Some(Some(0)), Vec::new(), steps))
    }

    /// What writes `aspect` alone, the other attached and loaded where `with_the_other`.
    fn written(
        &self,
        b: &mut Bench<'_>,
        aspect: Aspect,
        half: Half,
        with_the_other: bool,
    ) -> Result<RenderWork, Abort> {
        const OVER: [u32; 4] = [11, 5, 17, 8];
        const GROUND: (f32, u32) = (0.625, 5);
        const INK: (f32, u32) = (0.125, 6);
        let is_depth = aspect == Aspect::Depth;
        if half == Half::Upload {
            let mut bytes = Vec::new();
            for at in 0..WIDE[0] * WIDE[1] {
                let (x, y) = (at % WIDE[0], at / WIDE[0]);
                let inside = (OVER[0]..OVER[0] + OVER[2]).contains(&x)
                    && (OVER[1]..OVER[1] + OVER[3]).contains(&y);
                let (depth, stencil) = if inside { INK } else { GROUND };
                match aspect {
                    Aspect::Depth => bytes.extend(depth.to_le_bytes()),
                    Aspect::Stencil => bytes.push(stencil as u8),
                }
            }
            return Ok(RenderWork::WriteTexturePlane {
                from: b.buffer(&bytes)?,
                offset: 0,
                row_pitch: WIDE[0] * if is_depth { 4 } else { 1 },
                size: WIDE,
                texture: self.texture,
                plane: if is_depth {
                    Plane::Depth
                } else {
                    Plane::Stencil
                },
                at: ReadAt::BASE,
            });
        }
        let attached = [is_depth || with_the_other, !is_depth || with_the_other];
        let clears = half == Half::Clear;
        let steps = match clears {
            true => Vec::new(),
            false => {
                let [left, top, width, height] = OVER.map(u64::from);
                let over = ScissorBox::new(left, top, width, height);
                let depth = is_depth.then_some(INK.0);
                self.steps(b, attached, depth, (!is_depth).then_some(INK.1), over)?
            }
        };
        let depth = (clears && is_depth).then_some(GROUND.0.into());
        let stencil = (clears && !is_depth).then_some(GROUND.1);
        Ok(self.pass(
            attached[0].then_some(depth),
            attached[1].then_some(stencil),
            Vec::new(),
            steps,
        ))
    }

    /// The pass whose first draw adds red where the depth lies behind 0.5, and whose second adds
    /// green where the stencil is 5.
    fn tested(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Handle), Abort> {
        let into = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, WIDE))?;
        let colors = [Some(adding(ColorState::new(PixelFormat::RGBA8Unorm)))];
        let spec = RenderPipelineSpec::new("smw_full", "smw_plain", &colors)
            .depth_stencil(Some(BOTH), Some(BOTH));
        let nearer = depth_state(b, CompareFunction::Less, false)?;
        let mut equal = DepthStencilDescriptor::default();
        for face in [&mut equal.front_face_stencil, &mut equal.back_face_stencil] {
            face.stencil_compare_function = CompareFunction::Equal;
        }
        let equal = b.depth_state(&equal)?;
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(DRAWS, &spec)?),
            RenderStep::StencilReference(5),
            RenderStep::vertex_buffer(b.floats(&[0.5])?, 0),
        ];
        for (state, color) in [
            (nearer, [true, false, false, true]),
            (equal, [false, true, false, true]),
        ] {
            steps.extend([
                RenderStep::DepthStencilState(state),
                RenderStep::fragment_buffer(tint(b, color)?, 0),
                draw(PrimitiveType::Triangle, 3),
            ]);
        }
        let color = PassColor::cleared(into, [0.0; 4]);
        let work = self.pass(Some(None), Some(None), vec![color], steps);
        Ok((work, into))
    }

    /// The pass whose fragment function reads the depth.
    fn read(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Handle), Abort> {
        const READS: &str = "attached_depth_reads";
        const FLOATS: PixelFormat = PixelFormat::RGBA32Float;
        let into = b.target(&TargetSpec::plain(FLOATS, WIDE))?;
        let colors = [Some(ColorState::new(FLOATS))];
        let spec = RenderPipelineSpec::new("adr_vertex", "adr_depth", &colors);
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(READS, &spec)?),
            RenderStep::vertex_buffer(b.floats(&[0.5])?, 0),
            RenderStep::FragmentTexture {
                texture: self.texture,
                index: 0,
            },
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(into, [0.0; 4]);
        Ok((pass(vec![color], None, steps), into))
    }

    /// Each half copied out, and the two buffers.
    fn copied_out(&self, b: &mut Bench<'_>) -> Result<(Vec<RenderWork>, [Handle; 2]), Abort> {
        let texels = (WIDE[0] * WIDE[1]) as usize;
        let into = [b.zeroed(4 * texels)?, b.zeroed(texels)?];
        let work = [(Plane::Depth, 4), (Plane::Stencil, 1)]
            .into_iter()
            .zip(into)
            .map(|((plane, texel), into)| RenderWork::ReadTexture {
                texture: self.texture,
                into,
                offset: 0,
                row_pitch: WIDE[0] * texel,
                size: WIDE,
                plane,
                at: ReadAt::BASE,
            })
            .collect();
        Ok((work, into))
    }
}

fn one_aspect(b: &mut Bench<'_>) {
    for (aspect_name, aspect) in [("depth", Aspect::Depth), ("stencil", Aspect::Stencil)] {
        for (half_name, half, with_the_other) in [
            ("cleared", Half::Clear, true),
            ("cleared-alone", Half::Clear, false),
            ("drawn", Half::Draw, true),
            ("drawn-alone", Half::Draw, false),
            ("uploaded", Half::Upload, false),
        ] {
            for name in ["tested", "copied-out", "read"] {
                b.row(&format!("{aspect_name}-{half_name}/{name}"), |b| {
                    let pair = Pair {
                        texture: b.target(&TargetSpec::read(BOTH, WIDE))?,
                    };
                    let mut work = vec![
                        pair.drawn(b)?,
                        pair.written(b, aspect, half, with_the_other)?,
                    ];
                    // The use asked for comes first, and both halves are copied out behind it.
                    let seen = match name {
                        "tested" => {
                            let (tests, into) = pair.tested(b)?;
                            work.push(tests);
                            Some((into, Element::U8))
                        }
                        "read" => {
                            let (reads, into) = pair.read(b)?;
                            work.push(reads);
                            Some((into, Element::F32))
                        }
                        _ => None,
                    };
                    let (copies, left) = pair.copied_out(b)?;
                    work.extend(copies);
                    b.render(&work)?;
                    if let Some((into, element)) = seen {
                        b.shows_texels(name, into, WIDE, element, 4)?;
                    }
                    let texels = (WIDE[0] * WIDE[1]) as usize;
                    let depth = b.read(left[0], 4 * texels)?;
                    b.shows("depth", depth, Element::F32, WIDE[0]);
                    let stencil = b.read(left[1], texels)?;
                    b.shows("stencil", stencil, Element::U8, WIDE[0]);
                    Ok(())
                });
            }
        }
    }
}
