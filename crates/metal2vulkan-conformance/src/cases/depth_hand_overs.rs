//! What a depth or a stencil holds for the draws behind the command that wrote it: written by a blit,
//! by a kernel through a buffer, by a copy, by a draw or by a clear, and then tested, read and loaded
//! again, by fragment functions whose tests run before them, after them or where the GPU likes.
//!
//! - `depth-from-each-writer-then-tested`: six writers of a depth of 32 bits and five fragment
//!   functions: one that declares early tests and counts its runs, one of a plain colour, one that
//!   discards, one that discards and writes memory, and one that returns its depth.
//! - `depth16-from-each-writer-then-tested`, `stencil-from-each-writer-then-tested`: the same of a
//!   depth of 16 bits and of a stencil, with the first three functions.
//! - `depth-and-stencil-from-each-writer-then-tested`: both in one texture, drawn, copied or cleared.
//! - `depth-written-in-part-then-tested`: a part of a drawn depth written over.
//! - `depth-from-each-writer-read-then-tested`: a fragment function reads the depth before the draws
//!   that test it, and reads it while the pass attaches it.
//! - `depth-from-a-command-buffer-of-its-own-then-tested`: the writer in the command buffer before.
//! - `depth-left-by-one-command-buffer-written-by-the-next`: a clear or a draw in one command buffer,
//!   and a blit or a copy over the whole of it in the next, with the draws in that one or in a third.
//! - `depth-copied-behind-a-pass-over-another-part-then-tested`: a texture of two slices or of two
//!   levels: a pass clears or draws the second one, a copy writes the first one from it, from another
//!   texture or from a buffer, and the draws test what was copied, as a cascade's kept casters are
//!   laid under the moving ones. The first one held another depth or stencil from the command buffer
//!   before.
//! - `depth-uploaded-then-tested-at-each-size`: targets from one texel to 130 by 70.
//! - `depth-copied-from-and-into-odd-places`: a depth of 16 bits and a stencil uploaded from, and
//!   copied out into, a buffer at an offset and with rows that are whole texels and not whole words.
//!
//! The written depth is 0.75 and 0.25 by turns from column to column. The first pass draws at 0.375
//! where that is nearer, and writes it. The second loads the same depth and draws at 0.3125, writing
//! nothing, so it covers every texel but those of 0.25. The depth is copied out after both.
//!
//! Every colour is a code, every 32-bit depth is exact, and no depth of 16 bits lies halfway between
//! two codes.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word, or a triangle over the target. A blit's rows
//! lie inside its buffer, and a fragment function writes one word it was bound.

use super::frame_steps::{depth_state, over_words};
use super::frame_targets::{loaded, pass};
use super::surface_composites::SIZE;
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, BlitPass, BlitStep, ColorState, PassColor, PassDepth, PassStencil, Plane,
    Queued, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    StageFunction, TargetShape, TargetSpec, TexelPlace,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::LoadAction;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    /// The notice of a blit into a 32-bit float depth.
    const UPLOADS: &[Degradation] = &[Degradation::RestrictedDepthUpload];
    vec![
        Scene::new("depth-from-each-writer-then-tested", depths).announcing(UPLOADS),
        Scene::new("depth16-from-each-writer-then-tested", depths_of_16),
        Scene::new("stencil-from-each-writer-then-tested", stencils),
        Scene::new("depth-and-stencil-from-each-writer-then-tested", both),
        Scene::new("depth-written-in-part-then-tested", in_part).announcing(UPLOADS),
        Scene::new("depth-from-each-writer-read-then-tested", read_first).announcing(UPLOADS),
        Scene::new(
            "depth-from-a-command-buffer-of-its-own-then-tested",
            on_its_own,
        )
        .announcing(UPLOADS),
        Scene::new(
            "depth-left-by-one-command-buffer-written-by-the-next",
            over_the_last,
        )
        .announcing(UPLOADS),
        // Row: none, core Metal
        Scene::new(
            "depth-copied-behind-a-pass-over-another-part-then-tested",
            behind_another_part,
        )
        .announcing(UPLOADS),
        Scene::new("depth-uploaded-then-tested-at-each-size", at_each_size).announcing(UPLOADS),
        Scene::new("depth-copied-from-and-into-odd-places", odd_places),
    ]
}

/// The fixture of the fragment functions and of the triangle they are drawn with.
const DRAWS: &str = "smw_writers";
/// The format of every colour target.
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
/// The depths of the even and of the odd columns, and what the two passes draw at.
const STRIPES: [f32; 2] = [FAR, 0.25];
const FAR: f32 = 0.75;
const DRAWN: f32 = 0.375;
const BEHIND: f32 = 0.3125;

/// What writes a depth or a stencil.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    /// `copyFromBuffer:toTexture:`.
    Blit,
    /// A kernel into the buffer a blit copies from.
    Kernel,
    /// `copyFromTexture:toTexture:` from a texture a blit wrote.
    Copy,
    /// A draw, its values from a buffer.
    Draw,
    /// A pass that clears, and draws nothing: every column as the even ones.
    Clear,
    /// A blit over what such a pass cleared.
    BlitOverClear,
}

impl Writer {
    const EVERY: [(&'static str, Self); 6] = [
        ("a-blit", Self::Blit),
        ("a-kernel", Self::Kernel),
        ("a-copy", Self::Copy),
        ("a-draw", Self::Draw),
        ("a-clear", Self::Clear),
        ("a-blit-over-a-clear", Self::BlitOverClear),
    ];
}

/// The fragment function of the first pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fragment {
    /// It declares early tests and counts its runs.
    Early,
    /// A colour and nothing else.
    Plain,
    /// It discards every fourth column.
    Discard,
    /// The same, and writes memory.
    Store,
    /// It returns the depth the test takes.
    Depth,
}

impl Fragment {
    const EVERY: [(&'static str, Self); 5] = [
        ("early", Self::Early),
        ("plain", Self::Plain),
        ("discard", Self::Discard),
        ("store", Self::Store),
        ("depth", Self::Depth),
    ];

    const fn entry(self) -> &'static str {
        match self {
            Self::Early => "smw_early",
            Self::Plain => "smw_plain",
            Self::Discard => "smw_discard",
            Self::Store => "smw_store",
            Self::Depth => "smw_depth",
        }
    }
}

/// A half4 of whole channels.
fn tint(b: &mut Bench<'_>, channels: [bool; 4]) -> Result<Handle, Abort> {
    let bytes: Vec<u8> = channels
        .iter()
        .flat_map(|&on| if on { 0x3c00u16 } else { 0 }.to_le_bytes())
        .collect();
    b.buffer(&bytes)
}

/// A depth texture, and what a case writes there.
struct Held {
    format: PixelFormat,
    size: [u32; 2],
    texture: Handle,
    /// The slice and the level a clear and a draw write.
    place: AttachmentPlace,
    /// Whether a blit, a kernel and a copy write the columns the other way round.
    odd_first: bool,
}

impl Held {
    fn new(b: &mut Bench<'_>, format: PixelFormat, size: [u32; 2]) -> Result<Self, Abort> {
        Ok(Self {
            format,
            size,
            texture: b.target(&TargetSpec::read(format, size))?,
            place: AttachmentPlace::BASE,
            odd_first: false,
        })
    }

    /// The bytes of a texel.
    fn texel(&self) -> u32 {
        match self.format {
            PixelFormat::Depth32Float => 4,
            PixelFormat::Depth16Unorm => 2,
            _ => 1,
        }
    }

    fn row(&self) -> u32 {
        self.size[0] * self.texel()
    }

    fn length(&self) -> usize {
        (self.row() * self.size[1]) as usize
    }

    /// The columns' bytes, those of the even ones first where `odd_first` is not asked for.
    fn stripes(&self, odd_first: bool) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.length());
        for at in 0..self.size[0] * self.size[1] {
            let odd = (at % self.size[0]) % 2 == 1;
            let depth = STRIPES[usize::from(odd != odd_first)];
            match self.format {
                PixelFormat::Depth32Float => bytes.extend(depth.to_le_bytes()),
                PixelFormat::Depth16Unorm => bytes.extend(code(depth).to_le_bytes()),
                _ => bytes.push(if depth == FAR { 1 } else { 5 }),
            }
        }
        // A kernel copies whole words.
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        bytes
    }

    fn upload(&self, from: Handle) -> RenderWork {
        RenderWork::WriteTexture {
            from,
            offset: 0,
            row_pitch: self.row(),
            size: self.size,
            texture: self.texture,
        }
    }

    fn copied_out(&self, into: Handle) -> RenderWork {
        RenderWork::ReadTexture {
            texture: self.texture,
            into,
            offset: 0,
            row_pitch: self.row(),
            size: self.size,
            plane: Plane::Whole,
            at: ReadAt::BASE,
        }
    }

    fn shows(&self, b: &mut Bench<'_>, name: &str, from: Handle) -> Result<(), Abort> {
        let bytes = b.read(from, self.length())?;
        let element = match self.format {
            PixelFormat::Depth32Float => Element::F32,
            PixelFormat::Depth16Unorm => Element::U16,
            _ => Element::U8,
        };
        b.shows(name, bytes, element, self.size[0]);
        Ok(())
    }

    /// What `writer` does to write the stripes.
    fn written(&self, b: &mut Bench<'_>, writer: Writer) -> Result<Vec<RenderWork>, Abort> {
        let bytes = self.stripes(self.odd_first);
        let stripes = b.buffer(&bytes)?;
        Ok(match writer {
            Writer::Blit => vec![self.upload(stripes)],
            Writer::Kernel => {
                let copies = b.kernel("compute_orders", "copy_words")?;
                let made = b.zeroed(bytes.len())?;
                let words = bytes.len() as u32 / 4;
                vec![
                    over_words(copies, vec![(stripes, 0), (made, 0)], words),
                    self.upload(made),
                ]
            }
            Writer::Copy => {
                let from = Self::new(b, self.format, self.size)?;
                vec![from.upload(stripes), self.copy_of(from.texture)]
            }
            Writer::Draw => vec![self.drawn(b)?],
            Writer::Clear => vec![self.cleared()],
            Writer::BlitOverClear => vec![self.cleared(), self.upload(stripes)],
        })
    }

    fn copy_of(&self, from: Handle) -> RenderWork {
        RenderWork::CopyTexture {
            from,
            from_origin: [0, 0],
            size: self.size,
            into: self.texture,
            into_origin: [0, 0],
        }
    }

    fn cleared(&self) -> RenderWork {
        self.cleared_to(FAR.into(), 1)
    }

    fn cleared_to(&self, depth: f64, stencil: u32) -> RenderWork {
        let mut pass = RenderPass::clearing(Vec::new());
        if self.format != PixelFormat::Stencil8 {
            pass = pass.with_depth(PassDepth::cleared(self.texture, depth).placed(self.place));
        }
        if matches!(
            self.format,
            PixelFormat::Stencil8 | PixelFormat::Depth32FloatStencil8
        ) {
            pass =
                pass.with_stencil(PassStencil::cleared(self.texture, stencil).placed(self.place));
        }
        RenderWork::Pass(pass)
    }

    /// The pass that draws a depth's stripes, or a stencil's halves: 5, and 1 in the left one.
    fn drawn(&self, b: &mut Bench<'_>) -> Result<RenderWork, Abort> {
        const FILLS: &str = "depth_fill";
        let with_depth = self.format != PixelFormat::Stencil8;
        let with_stencil = matches!(
            self.format,
            PixelFormat::Stencil8 | PixelFormat::Depth32FloatStencil8
        );
        let depth = with_depth.then_some(self.format);
        let stencil = with_stencil.then_some(self.format);
        let fragment = with_depth.then_some(StageFunction::named("depth_fill_fragment"));
        let spec = RenderPipelineSpec::of(StageFunction::named("depth_fill_vertex"), fragment, &[])
            .depth_stencil(depth, stencil);
        let pipeline = b.pipeline(FILLS, &spec)?;
        let mut state = DepthStencilDescriptor::default();
        state.depth_write_enabled = with_depth;
        if with_stencil {
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
            }
        }
        let state = b.depth_state(&state)?;
        let values: Vec<f32> = (0..self.size[0] * self.size[1])
            .map(|at| STRIPES[((at % self.size[0]) % 2) as usize])
            .map(|depth| match self.format {
                PixelFormat::Depth16Unorm => f32::from(code(depth)) / 65535.0,
                _ => depth,
            })
            .collect();
        let whole = [self.size[0].into(), self.size[1].into()];
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::DepthStencilState(state),
        ];
        if with_depth {
            steps.extend([
                RenderStep::fragment_buffer(b.floats(&values)?, 0),
                RenderStep::fragment_buffer(b.words(&[self.size[0]])?, 1),
            ]);
        }
        for (reference, width) in [(5, whole[0]), (1, whole[0] / 2)] {
            steps.extend([
                RenderStep::StencilReference(reference),
                RenderStep::Scissor(ScissorBox::new(0, 0, width, whole[1])),
                draw(PrimitiveType::Triangle, 3),
            ]);
        }
        let mut pass = RenderPass::clearing(Vec::new());
        if with_depth {
            pass = pass.with_depth(PassDepth::cleared(self.texture, 1.0).placed(self.place));
        }
        if with_stencil {
            pass = pass.with_stencil(PassStencil::cleared(self.texture, 0).placed(self.place));
        }
        Ok(RenderWork::Pass(pass.drawing(steps)))
    }
}

/// The code of `depth` in a depth of 16 bits, the nearest.
fn code(depth: f32) -> u16 {
    (depth * 65535.0).round() as u16
}

/// The two passes behind a writer of `held`, the depth copied out behind them, and what they leave.
struct Tested {
    work: Vec<RenderWork>,
    targets: [Handle; 2],
    runs: Option<Handle>,
    left: Handle,
}

impl Tested {
    fn new(b: &mut Bench<'_>, held: &Held, fragment: Fragment) -> Result<Self, Abort> {
        let spec = TargetSpec::read(COLOR, held.size);
        let targets = [b.target(&spec)?, b.target(&spec)?];
        let runs = b.zeroed(4)?;
        let red = tint(b, [true, false, false, true])?;
        let green = tint(b, [false, true, false, true])?;
        let at = b.floats(&[DRAWN])?;
        let behind = b.floats(&[BEHIND])?;
        let farther = b.floats(&[0.875])?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let tests = depth_state(b, CompareFunction::Less, false)?;
        let mut pipelines = Vec::new();
        for fragment in [fragment, Fragment::Plain] {
            let colors = [Some(ColorState::new(COLOR))];
            let spec = RenderPipelineSpec::new("smw_full", fragment.entry(), &colors)
                .depth_stencil(Some(held.format), None);
            pipelines.push(b.pipeline(DRAWS, &spec)?);
        }
        // Buffer 1 is the depth one function returns, and the runs two of them count.
        let (z, second) = match fragment {
            Fragment::Depth => (farther, at),
            _ => (at, runs),
        };
        let first = vec![
            RenderStep::Pipeline(pipelines[0]),
            RenderStep::DepthStencilState(nearer),
            RenderStep::vertex_buffer(z, 0),
            RenderStep::fragment_buffer(red, 0),
            RenderStep::fragment_buffer(second, 1),
            draw(PrimitiveType::Triangle, 3),
        ];
        let again = vec![
            RenderStep::Pipeline(pipelines[1]),
            RenderStep::DepthStencilState(tests),
            RenderStep::vertex_buffer(behind, 0),
            RenderStep::fragment_buffer(green, 0),
            draw(PrimitiveType::Triangle, 3),
        ];
        let left = b.zeroed(held.length())?;
        let mut work = Vec::new();
        for (target, steps) in targets.into_iter().zip([first, again]) {
            work.push(pass(
                vec![PassColor::cleared(target, [0.0, 0.0, 1.0, 1.0])],
                Some(loaded(held.texture)),
                steps,
            ));
        }
        work.push(held.copied_out(left));
        Ok(Self {
            work,
            targets,
            runs: (fragment == Fragment::Early).then_some(runs),
            left,
        })
    }

    fn shows(&self, b: &mut Bench<'_>, held: &Held) -> Result<(), Abort> {
        for (name, target) in ["first", "second"].into_iter().zip(self.targets) {
            b.shows_texels(name, target, held.size, Element::U8, 4)?;
        }
        if let Some(runs) = self.runs {
            let bytes = b.read(runs, 4)?;
            b.shows("runs", bytes, Element::U32, 1);
        }
        held.shows(b, "depth", self.left)
    }
}

/// A row for each of `writers` and of `fragments`, over a depth of `format`.
fn each(b: &mut Bench<'_>, format: PixelFormat, fragments: &[(&str, Fragment)]) {
    for (writer_name, writer) in Writer::EVERY {
        for &(name, fragment) in fragments {
            b.row(&format!("{writer_name}/{name}"), |b| {
                let held = Held::new(b, format, SIZE)?;
                let mut work = held.written(b, writer)?;
                let tested = Tested::new(b, &held, fragment)?;
                work.extend(tested.work.iter().cloned());
                b.render(&work)?;
                tested.shows(b, &held)
            });
        }
    }
}

fn depths(b: &mut Bench<'_>) {
    each(b, PixelFormat::Depth32Float, &Fragment::EVERY);
}

fn depths_of_16(b: &mut Bench<'_>) {
    each(b, PixelFormat::Depth16Unorm, &Fragment::EVERY[..3]);
}

/// The stencil state that passes where the value equals the reference, and does `operation` there.
fn equal(
    b: &mut Bench<'_>,
    depth: CompareFunction,
    operation: StencilOperation,
) -> Result<Handle, Abort> {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = depth;
    for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
        face.stencil_compare_function = CompareFunction::Equal;
        face.depth_stencil_pass_operation = operation;
    }
    b.depth_state(&state)
}

/// Two passes over a stencil of ones and fives: red where it is 1, which becomes 2, and green where
/// it is 2. With a depth, both only where 0.375 is nearer.
fn by_stencil(
    b: &mut Bench<'_>,
    held: &Held,
    fragment: Fragment,
) -> Result<(Vec<RenderWork>, [Handle; 2]), Abort> {
    let with_depth = held.format != PixelFormat::Stencil8;
    let spec = TargetSpec::read(COLOR, held.size);
    let targets = [b.target(&spec)?, b.target(&spec)?];
    let runs = b.zeroed(4)?;
    let at = b.floats(&[DRAWN])?;
    let compare = match with_depth {
        true => CompareFunction::Less,
        false => CompareFunction::Always,
    };
    let mut kept = PassStencil::cleared(held.texture, 0);
    kept.load = LoadAction::Load;
    let mut work = Vec::new();
    for (pass, (target, fragment)) in (targets.into_iter())
        .zip([fragment, Fragment::Plain])
        .enumerate()
    {
        let colors = [Some(ColorState::new(COLOR))];
        let spec = RenderPipelineSpec::new("smw_full", fragment.entry(), &colors)
            .depth_stencil(with_depth.then_some(held.format), Some(held.format));
        let pipeline = b.pipeline(DRAWS, &spec)?;
        let operation = match pass {
            0 => StencilOperation::IncrementClamp,
            _ => StencilOperation::Keep,
        };
        let mut encoded = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
            .with_stencil(kept)
            .drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::DepthStencilState(equal(b, compare, operation)?),
                RenderStep::StencilReference(1 + pass as u32),
                RenderStep::vertex_buffer(at, 0),
                RenderStep::fragment_buffer(tint(b, [pass == 0, pass == 1, false, true])?, 0),
                RenderStep::fragment_buffer(runs, 1),
                draw(PrimitiveType::Triangle, 3),
            ]);
        if with_depth {
            encoded = encoded.with_depth(loaded(held.texture));
        }
        work.push(RenderWork::Pass(encoded));
    }
    Ok((work, targets))
}

fn stencils(b: &mut Bench<'_>) {
    for (writer_name, writer) in Writer::EVERY {
        for (name, fragment) in &Fragment::EVERY[..3] {
            b.row(&format!("{writer_name}/{name}"), |b| {
                let held = Held::new(b, PixelFormat::Stencil8, SIZE)?;
                let mut work = held.written(b, writer)?;
                let (passes, targets) = by_stencil(b, &held, *fragment)?;
                work.extend(passes);
                let left = b.zeroed(held.length())?;
                work.push(held.copied_out(left));
                b.render(&work)?;
                for (name, target) in ["first", "second"].into_iter().zip(targets) {
                    b.shows_texels(name, target, SIZE, Element::U8, 4)?;
                }
                held.shows(b, "stencil", left)
            });
        }
    }
}

fn both(b: &mut Bench<'_>) {
    for (writer_name, writer) in [
        ("a-draw", Writer::Draw),
        ("a-copy", Writer::Copy),
        ("a-clear", Writer::Clear),
    ] {
        for (name, fragment) in &Fragment::EVERY[..3] {
            b.row(&format!("{writer_name}/{name}"), |b| {
                let held = Held::new(b, PixelFormat::Depth32FloatStencil8, SIZE)?;
                let mut work = match writer {
                    // Both aspects of a texture a draw wrote.
                    Writer::Copy => {
                        let from = Held::new(b, held.format, SIZE)?;
                        vec![from.drawn(b)?, held.copy_of(from.texture)]
                    }
                    Writer::Clear => vec![held.cleared()],
                    _ => vec![held.drawn(b)?],
                };
                let (passes, targets) = by_stencil(b, &held, *fragment)?;
                work.extend(passes);
                b.render(&work)?;
                for (name, target) in ["first", "second"].into_iter().zip(targets) {
                    b.shows_texels(name, target, SIZE, Element::U8, 4)?;
                }
                Ok(())
            });
        }
    }
}

fn in_part(b: &mut Bench<'_>) {
    const AT: [u32; 2] = [6, 3];
    const PART: [u32; 2] = [13, 9];
    for (format_name, format) in [
        ("depth32float", PixelFormat::Depth32Float),
        ("depth16unorm", PixelFormat::Depth16Unorm),
    ] {
        for (writer_name, copied) in [("a-blit", false), ("a-copy", true)] {
            for (name, fragment) in &Fragment::EVERY[..2] {
                b.row(&format!("{format_name}/{writer_name}/{name}"), |b| {
                    let held = Held::new(b, format, SIZE)?;
                    // The part's columns the other way round.
                    let other = b.buffer(&held.stripes(true))?;
                    let mut work = vec![held.drawn(b)?];
                    if copied {
                        let from = Held::new(b, format, SIZE)?;
                        work.push(from.upload(other));
                        work.push(RenderWork::CopyTexture {
                            from: from.texture,
                            from_origin: AT,
                            size: PART,
                            into: held.texture,
                            into_origin: AT,
                        });
                    } else {
                        work.push(RenderWork::WriteTextureAt {
                            from: other,
                            offset: u64::from(AT[1] * held.row() + AT[0] * held.texel()),
                            row_pitch: held.row(),
                            size: PART,
                            texture: held.texture,
                            origin: AT,
                        });
                    }
                    let tested = Tested::new(b, &held, *fragment)?;
                    work.extend(tested.work.iter().cloned());
                    b.render(&work)?;
                    tested.shows(b, &held)
                });
            }
        }
    }
}

fn read_first(b: &mut Bench<'_>) {
    const READS: &str = "attached_depth_reads";
    const WIDE: PixelFormat = PixelFormat::RGBA32Float;
    for (writer_name, writer) in Writer::EVERY {
        for (name, attached) in [("before", false), ("while-attached", true)] {
            b.row(&format!("{writer_name}/{name}"), |b| {
                let held = Held::new(b, PixelFormat::Depth32Float, SIZE)?;
                let seen = b.target(&TargetSpec::read(WIDE, SIZE))?;
                let colors = [Some(ColorState::new(WIDE))];
                let spec = RenderPipelineSpec::new("adr_vertex", "adr_depth", &colors)
                    .depth_stencil(attached.then_some(held.format), None);
                let mut steps = vec![
                    RenderStep::Pipeline(b.pipeline(READS, &spec)?),
                    RenderStep::vertex_buffer(b.floats(&[DRAWN])?, 0),
                    RenderStep::FragmentTexture {
                        texture: held.texture,
                        index: 0,
                    },
                ];
                if attached {
                    let tests = depth_state(b, CompareFunction::Less, false)?;
                    steps.push(RenderStep::DepthStencilState(tests));
                }
                steps.push(draw(PrimitiveType::Triangle, 3));
                let mut work = held.written(b, writer)?;
                work.push(pass(
                    vec![PassColor::cleared(seen, [0.0; 4])],
                    attached.then_some(loaded(held.texture)),
                    steps,
                ));
                let tested = Tested::new(b, &held, Fragment::Early)?;
                work.extend(tested.work.iter().cloned());
                b.render(&work)?;
                b.shows_texels("read", seen, SIZE, Element::F32, 4)?;
                tested.shows(b, &held)
            });
        }
    }
}

fn on_its_own(b: &mut Bench<'_>) {
    for (writer_name, writer) in Writer::EVERY {
        b.row(writer_name, |b| {
            let held = Held::new(b, PixelFormat::Depth32Float, SIZE)?;
            let work = held.written(b, writer)?;
            let tested = Tested::new(b, &held, Fragment::Early)?;
            let queued = [work, tested.work.clone()].map(|work| Queued { other: false, work });
            b.render_on_queues(&queued)?;
            tested.shows(b, &held)
        });
    }
}

fn over_the_last(b: &mut Bench<'_>) {
    for (format_name, format) in [
        ("depth32float", PixelFormat::Depth32Float),
        ("depth16unorm", PixelFormat::Depth16Unorm),
        ("stencil8", PixelFormat::Stencil8),
    ] {
        for (left_name, left) in [("clear", Writer::Clear), ("draw", Writer::Draw)] {
            for (writer_name, writer) in [("blit", Writer::Blit), ("copy", Writer::Copy)] {
                for (name, apart) in [("with-the-draws", false), ("apart", true)] {
                    let row = format!("{format_name}/a-{writer_name}-over-a-{left_name}/{name}");
                    b.row(&row, |b| {
                        let mut held = Held::new(b, format, SIZE)?;
                        held.odd_first = left == Writer::Draw;
                        let first = held.written(b, left)?;
                        let next = held.written(b, writer)?;
                        if format == PixelFormat::Stencil8 {
                            let (passes, targets) = by_stencil(b, &held, Fragment::Early)?;
                            committed(b, first, next, passes, apart)?;
                            for (name, target) in ["first", "second"].into_iter().zip(targets) {
                                b.shows_texels(name, target, SIZE, Element::U8, 4)?;
                            }
                            return Ok(());
                        }
                        let tested = Tested::new(b, &held, Fragment::Early)?;
                        committed(b, first, next, tested.work.clone(), apart)?;
                        tested.shows(b, &held)
                    });
                }
            }
        }
    }
}

/// `first`, and `next` and `draws` in one command buffer or in two, with none waited for.
fn committed(
    b: &mut Bench<'_>,
    first: Vec<RenderWork>,
    mut next: Vec<RenderWork>,
    draws: Vec<RenderWork>,
    apart: bool,
) -> Result<(), Abort> {
    let mut buffers = vec![first];
    match apart {
        true => buffers.extend([next, draws]),
        false => {
            next.extend(draws);
            buffers.push(next);
        }
    }
    let queued: Vec<Queued> = (buffers.into_iter())
        .map(|work| Queued { other: false, work })
        .collect();
    b.render_on_queues(&queued)
}

/// What the copy into the first part reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Copied {
    ThatPart,
    Other,
    Buffer,
}

fn behind_another_part(b: &mut Bench<'_>) {
    /// The slices' and the first level's size.
    const WHOLE: [u32; 2] = [32, 16];
    const PARTS: [(&str, AttachmentPlace); 2] = [
        ("slice", AttachmentPlace::slice(1)),
        ("level", AttachmentPlace::level(1)),
    ];
    const COPIES: [(&str, Copied); 3] = [
        ("that-part", Copied::ThatPart),
        ("another-texture", Copied::Other),
        ("a-buffer", Copied::Buffer),
    ];
    // What the first part held before: the depth and the stencil that make each draw's answer the
    // other one, over a clear and over a drawing.
    for (format_name, format, held_before) in [
        ("depth32float", PixelFormat::Depth32Float, [(0.0, 0); 2]),
        ("depth16unorm", PixelFormat::Depth16Unorm, [(0.0, 0); 2]),
        ("stencil8", PixelFormat::Stencil8, [(0.0, 5), (0.0, 1)]),
        (
            "depth-of-both",
            PixelFormat::Depth32FloatStencil8,
            [(0.0, 1); 2],
        ),
        (
            "stencil-of-both",
            PixelFormat::Depth32FloatStencil8,
            [(FAR.into(), 5), (FAR.into(), 1)],
        ),
    ] {
        for (part_name, place) in PARTS {
            for ((left_name, left), (depth, stencil)) in
                [("cleared", Writer::Clear), ("drawn", Writer::Draw)]
                    .into_iter()
                    .zip(held_before)
            {
                for (from_name, from) in COPIES {
                    let both = format == PixelFormat::Depth32FloatStencil8;
                    // A buffer's rows hold one aspect, and a driver keeps the stencil a pass wrote
                    // past the first level of such a format from every copy (the runtime README's
                    // known gaps).
                    if both
                        && (from == Copied::Buffer || from == Copied::ThatPart && place.level > 0)
                    {
                        continue;
                    }
                    let row = format!("{format_name}/{left_name}-{part_name}/from-{from_name}");
                    b.row(&row, |b| {
                        let size = TargetShape::level_size(WHOLE, place.level);
                        let shape = match place.level {
                            0 => TargetShape::array(2),
                            _ => TargetShape::chain(2),
                        };
                        let texture = b.target(&TargetSpec::read(format, WHOLE).shaped(shape))?;
                        let of = |size, place| Held {
                            format,
                            size,
                            texture,
                            place,
                            odd_first: false,
                        };
                        let (first, second) = (of(WHOLE, AttachmentPlace::BASE), of(size, place));
                        let mut before = vec![first.cleared_to(depth, stencil)];
                        let mut work = second.written(b, left)?;
                        let onto = TexelPlace::first(ReadAt::BASE);
                        let across = |from: Handle, at: ReadAt| {
                            RenderWork::Blit(BlitPass::new(vec![BlitStep::Across {
                                from,
                                from_place: TexelPlace::first(at),
                                size,
                                into: texture,
                                into_place: onto,
                            }]))
                        };
                        work.push(match from {
                            Copied::ThatPart => {
                                across(texture, ReadAt::new(place.level, place.slice))
                            }
                            Copied::Other => {
                                let other = Held::new(b, format, size)?;
                                before.extend(other.written(b, left)?);
                                across(other.texture, ReadAt::BASE)
                            }
                            Copied::Buffer => {
                                let stripes = b.buffer(&second.stripes(false))?;
                                second.upload(stripes)
                            }
                        });
                        if format == PixelFormat::Stencil8 || both {
                            let (passes, targets) = by_stencil(b, &first, Fragment::Early)?;
                            committed(b, before, work, passes, false)?;
                            for (name, target) in ["first", "second"].into_iter().zip(targets) {
                                b.shows_texels(name, target, WHOLE, Element::U8, 4)?;
                            }
                            return Ok(());
                        }
                        let tested = Tested::new(b, &first, Fragment::Early)?;
                        committed(b, before, work, tested.work.clone(), false)?;
                        tested.shows(b, &first)
                    });
                }
            }
        }
    }
}

fn at_each_size(b: &mut Bench<'_>) {
    for size in [[1, 1], [2, 2], [16, 16], [64, 64], [130, 70]] {
        for (name, fragment) in &Fragment::EVERY[..2] {
            let [width, height] = size;
            b.row(&format!("{width}x{height}/{name}"), |b| {
                let held = Held::new(b, PixelFormat::Depth32Float, size)?;
                let mut work = held.written(b, Writer::Blit)?;
                let tested = Tested::new(b, &held, *fragment)?;
                work.extend(tested.work.iter().cloned());
                b.render(&work)?;
                tested.shows(b, &held)
            });
        }
    }
}

fn odd_places(b: &mut Bench<'_>) {
    const PART: [u32; 2] = [13, 9];
    for (format_name, format, texel) in [
        ("depth16unorm", PixelFormat::Depth16Unorm, 2),
        ("stencil8", PixelFormat::Stencil8, 1),
    ] {
        // Whole words apart from an odd offset, and rows of an odd length from a whole word.
        for (name, offset, row) in [
            ("offset", 4 + texel, 64),
            ("rows", 8, texel * (PART[0] + 2)),
            ("both", 4 + texel, texel * (PART[0] + 2)),
        ] {
            b.row(&format!("{format_name}/{name}"), |b| {
                let held = Held::new(b, format, PART)?;
                let length = (offset + row * PART[1]) as usize;
                let texels: Vec<u8> = (0..length as u32).map(|n| (n * 37 + n / 5) as u8).collect();
                let from = b.buffer(&texels)?;
                let into = b.zeroed(length)?;
                b.render(&[
                    RenderWork::WriteTexture {
                        from,
                        offset: offset.into(),
                        row_pitch: row,
                        size: PART,
                        texture: held.texture,
                    },
                    RenderWork::ReadTexture {
                        texture: held.texture,
                        into,
                        offset: offset.into(),
                        row_pitch: row,
                        size: PART,
                        plane: Plane::Whole,
                        at: ReadAt::BASE,
                    },
                ])?;
                let bytes = b.read(into, length)?;
                b.shows("copied-out", bytes, Element::U8, length as u32);
                Ok(())
            });
        }
    }
}
