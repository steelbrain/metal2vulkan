//! What a colour texture holds for the commands behind the one that wrote it: written by a clear, a
//! draw, a resolve, a blit, a copy or a kernel, and then read by a fragment function or a kernel,
//! blended over, copied or copied out, with nothing stated between the two.
//!
//! - `color-from-each-writer-then-used`: six writers and five uses, in five formats.
//! - `color-from-a-command-buffer-of-its-own-then-used`: the writer in the command buffer before.
//! - `color-written-again-behind-its-use`: a drawn texture read by a draw, written over whole, and
//!   used.
//! - `color-written-in-part-then-blended`: a part of a cleared or drawn texture written over, and
//!   the whole blended over.
//! - `color-written-in-one-level-or-slice-then-used`: the second of three levels or slices written
//!   over, read by a draw, blended over, and all three copied out.
//! - `color-written-in-one-plane-or-face-then-used`: the same of one of three planes of a 3D
//!   texture, and of one of a cube's faces.
//! - `color-used-by-turns`: one texture drawn, read, written by a kernel, copied, blended over and
//!   written by a blit, in one command buffer, and in a command buffer for each step.
//! - `color-handed-over-at-each-size`: targets from one texel to 256 by 128.
//!
//! A picture is one colour with a rectangle of another. Every channel is 0 or 1, or 2 where a blend
//! adds 1 to 1 in a format of floats, and every edge lies between pixels, so no answer rests on how
//! a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel, or two triangles over the target. A blit's
//! rows lie inside its buffer, and a kernel's grid inside its texture. A resolve's samples are of its
//! texture's size.

use super::frame_steps::{adding, filled, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::FIXTURE;
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, PassColor, Plane, Queued, ReadAt, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{PixelFormat, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("color-from-each-writer-then-used", from_each_writer),
        Scene::new(
            "color-from-a-command-buffer-of-its-own-then-used",
            on_its_own,
        ),
        Scene::new("color-written-again-behind-its-use", written_again),
        Scene::new("color-written-in-part-then-blended", in_part),
        Scene::new(
            "color-written-in-one-level-or-slice-then-used",
            in_one_level_or_slice,
        ),
        Scene::new(
            "color-written-in-one-plane-or-face-then-used",
            in_one_plane_or_face,
        ),
        Scene::new("color-used-by-turns", by_turns),
        Scene::new("color-handed-over-at-each-size", at_each_size),
    ]
}

pub(super) const SIZE: [u32; 2] = [32, 16];
/// The fixture of the kernels that read and write a texel a thread, as four floats.
const KERNELS: &str = "examples/texel_rows";
/// What a blend adds.
const ADDED: [f32; 4] = [1.0, 0.0, 1.0, 0.0];

/// A format, and how its texels are copied out.
#[derive(Clone, Copy)]
pub(super) struct Form {
    pub(super) name: &'static str,
    pub(super) format: PixelFormat,
    pub(super) texel: u32,
    element: Element,
}

pub(super) const FORMS: [Form; 5] = [
    RGBA8,
    Form {
        name: "rgba16float",
        format: PixelFormat::RGBA16Float,
        texel: 8,
        element: Element::F16,
    },
    Form {
        name: "r32float",
        format: PixelFormat::R32Float,
        texel: 4,
        element: Element::F32,
    },
    Form {
        name: "rgb10a2unorm",
        format: PixelFormat::RGB10A2Unorm,
        texel: 4,
        element: Element::U32,
    },
    Form {
        name: "rg11b10float",
        format: PixelFormat::RG11B10Float,
        texel: 4,
        element: Element::U32,
    },
];
const RGBA8: Form = Form {
    name: "rgba8unorm",
    format: PixelFormat::RGBA8Unorm,
    texel: 4,
    element: Element::U8,
};

impl Form {
    /// The bytes of a texel whose channels are 0 or 1.
    fn encoded(self, channels: [f32; 4]) -> Vec<u8> {
        let [red, green, blue, alpha] = channels.map(|channel| channel != 0.0);
        let bits = |on: bool, bits: u32| if on { bits } else { 0 };
        match self.format {
            PixelFormat::RGBA16Float => [red, green, blue, alpha]
                .iter()
                .flat_map(|&on| if on { 0x3c00u16 } else { 0 }.to_le_bytes())
                .collect(),
            PixelFormat::R32Float => channels[0].to_le_bytes().to_vec(),
            PixelFormat::RGB10A2Unorm => (bits(red, 0x3ff)
                | bits(green, 0x3ff << 10)
                | bits(blue, 0x3ff << 20)
                | bits(alpha, 3 << 30))
            .to_le_bytes()
            .to_vec(),
            PixelFormat::RG11B10Float => {
                (bits(red, 0x3c0) | bits(green, 0x3c0 << 11) | bits(blue, 0x1e0 << 22))
                    .to_le_bytes()
                    .to_vec()
            }
            _ => [red, green, blue, alpha]
                .map(|on| if on { 0xff } else { 0 })
                .to_vec(),
        }
    }
}

/// One colour, and a rectangle of another.
#[derive(Clone, Copy)]
pub(super) struct Picture {
    ground: [f32; 4],
    over: [u32; 4],
    ink: [f32; 4],
}

/// What a texture holds before a writer of the family, and what the writer writes.
pub(super) const BEFORE: Picture = Picture {
    ground: [1.0, 0.0, 1.0, 1.0],
    over: [3, 2, 9, 7],
    ink: [0.0, 0.0, 1.0, 1.0],
};
pub(super) const AFTER: Picture = Picture {
    ground: [0.0, 1.0, 0.0, 1.0],
    over: [14, 5, 11, 8],
    ink: [1.0, 1.0, 0.0, 0.0],
};
/// The rectangle a blend adds to: left, top, width, height.
const BLENDED: [u32; 4] = [8, 4, 13, 7];

impl Picture {
    fn texel(&self, at: [u32; 2]) -> [f32; 4] {
        let [left, top, width, height] = self.over;
        let inside = (left..left + width).contains(&at[0]) && (top..top + height).contains(&at[1]);
        if inside {
            self.ink
        } else {
            self.ground
        }
    }

    fn texels(&self, size: [u32; 2]) -> impl Iterator<Item = [f32; 4]> + '_ {
        (0..size[0] * size[1]).map(move |at| self.texel([at % size[0], at / size[0]]))
    }
}

/// The part of `box_` that lies in `size`, or nothing.
fn cut([left, top, width, height]: [u32; 4], size: [u32; 2]) -> Option<ScissorBox> {
    if left >= size[0] || top >= size[1] {
        return None;
    }
    let (width, height) = (width.min(size[0] - left), height.min(size[1] - top));
    Some(ScissorBox::new(
        left.into(),
        top.into(),
        width.into(),
        height.into(),
    ))
}

/// What writes a texture.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Writer {
    /// A pass that clears, and draws nothing.
    Clear,
    /// A pass that clears and draws a rectangle.
    Draw,
    /// Such a pass over four samples, resolved.
    Resolve,
    /// `copyFromBuffer:toTexture:`.
    Blit,
    /// `copyFromTexture:toTexture:` from a texture a blit wrote.
    Copy,
    /// A kernel, a thread a texel.
    Kernel,
}

impl Writer {
    const EVERY: [(&'static str, Self); 6] = [
        ("a-clear", Self::Clear),
        ("a-draw", Self::Draw),
        ("a-resolve", Self::Resolve),
        ("a-blit", Self::Blit),
        ("a-copy", Self::Copy),
        ("a-kernel", Self::Kernel),
    ];
}

/// What takes the texels behind a writer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Use {
    /// A fragment function reads them.
    Read,
    /// A kernel reads them.
    Kernel,
    /// A draw blends over a part of them, loaded.
    Blend,
    /// `copyFromTexture:toTexture:`.
    Copy,
    /// `copyFromTexture:toBuffer:`.
    CopyOut,
}

impl Use {
    const EVERY: [(&'static str, Self); 5] = [
        ("read-by-a-draw", Self::Read),
        ("read-by-a-kernel", Self::Kernel),
        ("blended-over", Self::Blend),
        ("copied", Self::Copy),
        ("copied-out", Self::CopyOut),
    ];
}

/// What a use leaves for the host.
#[derive(Clone, Copy)]
pub(super) enum Left {
    Texture(Handle),
    /// The texels as they were copied out.
    Texels(Handle),
    /// Four floats a texel.
    Floats(Handle),
}

/// A texture the commands hand from one to the next.
#[derive(Clone, Copy)]
pub(super) struct Held {
    pub(super) form: Form,
    pub(super) size: [u32; 2],
    pub(super) texture: Handle,
    /// The level and slice the commands write.
    pub(super) place: AttachmentPlace,
}

impl Held {
    /// A texture a kernel may write only where `written` says so.
    fn new(b: &mut Bench<'_>, form: Form, size: [u32; 2], written: bool) -> Result<Self, Abort> {
        let spec = TargetSpec::read(form.format, size);
        let spec = if written { spec.written() } else { spec };
        Ok(Self {
            form,
            size,
            texture: b.target(&spec)?,
            place: AttachmentPlace::BASE,
        })
    }

    pub(super) fn row(&self) -> u32 {
        self.size[0] * self.form.texel
    }

    fn length(&self) -> usize {
        (self.row() * self.size[1]) as usize
    }

    fn at(&self) -> ReadAt {
        ReadAt {
            level: self.place.level,
            slice: self.place.slice,
            depth_plane: self.place.depth_plane,
        }
    }

    pub(super) fn encoded(&self, picture: &Picture) -> Vec<u8> {
        (picture.texels(self.size))
            .flat_map(|texel| self.form.encoded(texel))
            .collect()
    }

    fn upload(&self, b: &mut Bench<'_>, picture: &Picture) -> Result<RenderWork, Abort> {
        let from = b.buffer(&self.encoded(picture))?;
        Ok(if self.place == AttachmentPlace::BASE {
            RenderWork::WriteTexture {
                from,
                offset: 0,
                row_pitch: self.row(),
                size: self.size,
                texture: self.texture,
            }
        } else {
            RenderWork::WriteTexturePlane {
                from,
                offset: 0,
                row_pitch: self.row(),
                size: self.size,
                texture: self.texture,
                plane: Plane::Whole,
                at: self.at(),
            }
        })
    }

    /// The steps that draw the rectangle of `picture` through a pipeline of `samples`.
    fn ink(
        &self,
        b: &mut Bench<'_>,
        picture: &Picture,
        samples: u32,
    ) -> Result<Vec<RenderStep>, Abort> {
        let Some(over) = cut(picture.over, self.size) else {
            return Ok(Vec::new());
        };
        let colors = [Some(ColorState::new(self.form.format))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
        let spec = if samples == 1 {
            spec
        } else {
            spec.multisampled(samples)
        };
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
        ];
        steps.extend(filled(b, picture.ink, over)?);
        Ok(steps)
    }

    /// What `writer` does to write `picture`: a clear, its ground alone.
    pub(super) fn written(
        &self,
        b: &mut Bench<'_>,
        writer: Writer,
        picture: &Picture,
    ) -> Result<Vec<RenderWork>, Abort> {
        let ground = picture.ground.map(f64::from);
        Ok(match writer {
            Writer::Clear => vec![pass(vec![self.cleared(ground)], None, Vec::new())],
            Writer::Draw => {
                let steps = self.ink(b, picture, 1)?;
                vec![pass(vec![self.cleared(ground)], None, steps)]
            }
            Writer::Resolve => {
                let spec = TargetSpec::plain(self.form.format, self.size).multisampled(4);
                let samples = b.target(&spec)?;
                let place = AttachmentPlace {
                    resolve_level: self.place.level,
                    resolve_slice: self.place.slice,
                    resolve_depth_plane: self.place.depth_plane,
                    ..AttachmentPlace::BASE
                };
                let color = PassColor::cleared(samples, ground)
                    .resolving(self.texture)
                    .placed(place)
                    .stored(StoreAction::MultisampleResolve);
                let steps = self.ink(b, picture, 4)?;
                vec![pass(vec![color], None, steps)]
            }
            Writer::Blit => vec![self.upload(b, picture)?],
            Writer::Copy => {
                let from = Self::new(b, self.form, self.size, false)?;
                vec![from.upload(b, picture)?, self.copied(from.texture)]
            }
            Writer::Kernel => vec![self.stored(b, picture, self.texture, self.size)?],
        })
    }

    fn cleared(&self, ground: [f64; 4]) -> PassColor {
        PassColor::cleared(self.texture, ground).placed(self.place)
    }

    /// The copy of the whole of `from` into the texture.
    fn copied(&self, from: Handle) -> RenderWork {
        RenderWork::CopyTexture {
            from,
            from_origin: [0, 0],
            size: self.size,
            into: self.texture,
            into_origin: [0, 0],
        }
    }

    /// The dispatch that writes the first `grid` texels of `picture` into `texture`, which is the
    /// texture or a view of it.
    fn stored(
        &self,
        b: &mut Bench<'_>,
        picture: &Picture,
        texture: Handle,
        grid: [u32; 2],
    ) -> Result<RenderWork, Abort> {
        let texels: Vec<f32> = picture.texels(self.size).flatten().collect();
        let buffers = vec![(b.floats(&texels)?, 0), (b.words(&[self.size[0]])?, 0)];
        over_texels(b, "rows_write", texture, buffers, grid)
    }

    /// The pass that adds [`ADDED`] to a part of what the texture holds.
    pub(super) fn blended(&self, b: &mut Bench<'_>) -> Result<RenderWork, Abort> {
        let colors = [Some(adding(ColorState::new(self.form.format)))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
        ];
        // A target too small for the rectangle is covered whole.
        let whole = [0, 0, self.size[0], self.size[1]];
        let over = cut(BLENDED, self.size).or_else(|| cut(whole, self.size));
        if let Some(over) = over {
            steps.extend(filled(b, ADDED, over)?);
        }
        let color = PassColor::loaded(self.texture).placed(self.place);
        Ok(pass(vec![color], None, steps))
    }

    /// The draw that reads the whole of `texture`, which is the texture or a view of it, and what
    /// it draws into.
    fn read_by_a_draw(
        &self,
        b: &mut Bench<'_>,
        texture: Handle,
    ) -> Result<(RenderWork, Handle), Abort> {
        let into = b.target(&TargetSpec::plain(self.form.format, self.size))?;
        let colors = [Some(ColorState::new(self.form.format))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
        let reads = (b.pipeline(FIXTURE, &spec)?, b.floats(&CORNERS)?);
        let whole = ScissorBox::new(0, 0, self.size[0].into(), self.size[1].into());
        let color = PassColor::cleared(into, [0.0; 4]);
        Ok((
            pass(vec![color], None, drawing(reads, texture, whole)),
            into,
        ))
    }

    fn copied_out(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Handle), Abort> {
        let into = b.zeroed(self.length())?;
        let work = RenderWork::ReadTexture {
            texture: self.texture,
            into,
            offset: 0,
            row_pitch: self.row(),
            size: self.size,
            plane: Plane::Whole,
            at: self.at(),
        };
        Ok((work, into))
    }

    pub(super) fn used(&self, b: &mut Bench<'_>, use_: Use) -> Result<(RenderWork, Left), Abort> {
        Ok(match use_ {
            Use::Read => {
                let (work, into) = self.read_by_a_draw(b, self.texture)?;
                (work, Left::Texture(into))
            }
            Use::Kernel => {
                let floats = b.zeroed((16 * self.size[0] * self.size[1]) as usize)?;
                let buffers = vec![(floats, 0), (b.words(&[self.size[0]])?, 0)];
                let work = over_texels(b, "rows_read", self.texture, buffers, self.size)?;
                (work, Left::Floats(floats))
            }
            Use::Blend => (self.blended(b)?, Left::Texture(self.texture)),
            Use::Copy => {
                let into = Self::new(b, self.form, self.size, false)?;
                (into.copied(self.texture), Left::Texture(into.texture))
            }
            Use::CopyOut => {
                let (work, into) = self.copied_out(b)?;
                (work, Left::Texels(into))
            }
        })
    }

    pub(super) fn shows(&self, b: &mut Bench<'_>, name: &str, left: Left) -> Result<(), Abort> {
        let (element, across) = (self.form.element, self.row() / self.form.element.size());
        match left {
            Left::Texture(texture) => {
                let lanes = self.form.texel / element.size();
                b.shows_texels(name, texture, self.size, element, lanes)?;
            }
            Left::Texels(buffer) => {
                let texels = b.read(buffer, self.length())?;
                b.shows(name, texels, element, across);
            }
            Left::Floats(buffer) => {
                let floats = b.read(buffer, (16 * self.size[0] * self.size[1]) as usize)?;
                b.shows(name, floats, Element::F32, 4 * self.size[0]);
            }
        }
        Ok(())
    }
}

/// The dispatch of [`KERNELS`]' `entry` over `grid` texels of `texture`.
fn over_texels(
    b: &mut Bench<'_>,
    entry: &str,
    texture: Handle,
    buffers: Vec<(Handle, u64)>,
    grid: [u32; 2],
) -> Result<RenderWork, Abort> {
    Ok(RenderWork::Dispatch(Dispatch {
        pipeline: b.kernel(KERNELS, entry)?,
        buffers,
        textures: vec![texture],
        grid: [grid[0], grid[1], 1],
        threads: [4, 4, 1],
    }))
}

/// `pieces`, a command buffer each, with none waited for.
pub(super) fn apart(b: &mut Bench<'_>, pieces: Vec<Vec<RenderWork>>) -> Result<(), Abort> {
    let queued: Vec<Queued> = (pieces.into_iter())
        .map(|work| Queued { other: false, work })
        .collect();
    b.render_on_queues(&queued)
}

/// A row for each of `forms`, for each writer and for each use.
fn each(
    b: &mut Bench<'_>,
    forms: &[Form],
    run: fn(&mut Bench<'_>, &Held, Writer, Use) -> Result<(), Abort>,
) {
    for form in forms {
        for (writer_name, writer) in Writer::EVERY {
            for (name, use_) in Use::EVERY {
                b.row(&format!("{}/{writer_name}/{name}", form.name), |b| {
                    let held = Held::new(b, *form, SIZE, writer == Writer::Kernel)?;
                    run(b, &held, writer, use_)
                });
            }
        }
    }
}

fn from_each_writer(b: &mut Bench<'_>) {
    each(b, &FORMS, |b, held, writer, use_| {
        let mut work = held.written(b, writer, &AFTER)?;
        let (uses, left) = held.used(b, use_)?;
        work.push(uses);
        b.render(&work)?;
        held.shows(b, "used", left)
    });
}

fn on_its_own(b: &mut Bench<'_>) {
    each(b, &FORMS[..1], |b, held, writer, use_| {
        let first = held.written(b, writer, &AFTER)?;
        let (uses, left) = held.used(b, use_)?;
        apart(b, vec![first, vec![uses]])?;
        held.shows(b, "used", left)
    });
}

fn written_again(b: &mut Bench<'_>) {
    each(b, &FORMS[..2], |b, held, writer, use_| {
        let mut work = held.written(b, Writer::Draw, &BEFORE)?;
        let (reads, before) = held.used(b, Use::Read)?;
        work.push(reads);
        work.extend(held.written(b, writer, &AFTER)?);
        let (uses, left) = held.used(b, use_)?;
        work.push(uses);
        b.render(&work)?;
        held.shows(b, "before", before)?;
        held.shows(b, "used", left)
    });
}

fn in_part(b: &mut Bench<'_>) {
    const PART: [u32; 2] = [13, 9];
    const AT: [u32; 2] = [6, 3];
    for form in FORMS {
        for (first_name, first) in &Writer::EVERY[..2] {
            for (name, writer) in &Writer::EVERY {
                if matches!(writer, Writer::Clear | Writer::Resolve) {
                    continue;
                }
                b.row(&format!("{}/{first_name}/{name}", form.name), |b| {
                    let held = Held::new(b, form, SIZE, *writer == Writer::Kernel)?;
                    let mut work = held.written(b, *first, &BEFORE)?;
                    let writes = match writer {
                        Writer::Blit => RenderWork::WriteTextureAt {
                            from: b.buffer(&held.encoded(&AFTER))?,
                            offset: u64::from(AT[1] * held.row() + AT[0] * form.texel),
                            row_pitch: held.row(),
                            size: PART,
                            texture: held.texture,
                            origin: AT,
                        },
                        Writer::Copy => {
                            let from = Held::new(b, form, SIZE, false)?;
                            work.push(from.upload(b, &AFTER)?);
                            RenderWork::CopyTexture {
                                from: from.texture,
                                from_origin: AT,
                                size: PART,
                                into: held.texture,
                                into_origin: AT,
                            }
                        }
                        // From the first texel.
                        Writer::Kernel => held.stored(b, &AFTER, held.texture, PART)?,
                        _ => {
                            let steps = held.ink(b, &AFTER, 1)?;
                            pass(vec![PassColor::loaded(held.texture)], None, steps)
                        }
                    };
                    work.push(writes);
                    let (reads, seen) = held.used(b, Use::Read)?;
                    work.extend([held.blended(b)?, reads]);
                    b.render(&work)?;
                    held.shows(b, "read", seen)?;
                    held.shows(b, "blended", Left::Texture(held.texture))
                });
            }
        }
    }
}

fn in_one_level_or_slice(b: &mut Bench<'_>) {
    const PLACES: u32 = 3;
    for form in &FORMS[..2] {
        for (shape_name, sliced) in [("level", false), ("slice", true)] {
            for (name, writer) in Writer::EVERY {
                if writer == Writer::Copy {
                    continue;
                }
                b.row(&format!("{}/{shape_name}/{name}", form.name), |b| {
                    let (shape, placed): (_, fn(u32) -> AttachmentPlace) = match sliced {
                        true => (TargetShape::array(PLACES), AttachmentPlace::slice),
                        false => (TargetShape::chain(PLACES), AttachmentPlace::level),
                    };
                    let spec = TargetSpec::read(form.format, SIZE).shaped(shape);
                    let texture = b.target(&match writer {
                        Writer::Kernel => spec.written(),
                        _ => spec,
                    })?;
                    let every = [0, 1, 2].map(|at| Held {
                        form: *form,
                        size: match sliced {
                            true => SIZE,
                            false => TargetShape::level_size(SIZE, at),
                        },
                        texture,
                        place: placed(at),
                    });
                    let held = every[1];
                    let of_one = ViewRequest {
                        call: ViewCall::LevelsSlices,
                        format: form.format,
                        texture_type: TextureType::Type2D,
                        first_level: held.place.level.into(),
                        level_count: 1,
                        first_slice: held.place.slice.into(),
                        slice_count: 1,
                        swizzle: TextureSwizzleChannels::DEFAULT,
                    };
                    let view = b.view(texture, &of_one)?;
                    let mut work = Vec::new();
                    for held in &every {
                        work.extend(held.written(b, Writer::Draw, &BEFORE)?);
                    }
                    work.extend(match writer {
                        Writer::Kernel => vec![held.stored(b, &AFTER, view, held.size)?],
                        _ => held.written(b, writer, &AFTER)?,
                    });
                    let (reads, seen) = held.read_by_a_draw(b, view)?;
                    work.extend([reads, held.blended(b)?]);
                    let mut left = Vec::new();
                    for held in &every {
                        let (copies, into) = held.copied_out(b)?;
                        work.push(copies);
                        left.push(into);
                    }
                    b.render(&work)?;
                    held.shows(b, "read", Left::Texture(seen))?;
                    for ((name, held), into) in ["first", "second", "third"]
                        .into_iter()
                        .zip(&every)
                        .zip(left)
                    {
                        held.shows(b, name, Left::Texels(into))?;
                    }
                    Ok(())
                });
            }
        }
    }
}

fn in_one_plane_or_face(b: &mut Bench<'_>) {
    const SIDE: [u32; 2] = [16, 16];
    /// The plane or face that is written again.
    const AGAIN: usize = 1;
    let cube = TargetShape {
        texture_type: TextureType::Cube,
        ..TargetShape::array(1)
    };
    for form in &FORMS[..2] {
        for (shape_name, shape, count) in [("plane", TargetShape::volume(3), 3), ("face", cube, 6)]
        {
            for (name, writer) in Writer::EVERY {
                if matches!(writer, Writer::Copy | Writer::Kernel) {
                    continue;
                }
                b.row(&format!("{}/{shape_name}/{name}", form.name), |b| {
                    let texture = b.target(&TargetSpec::read(form.format, SIDE).shaped(shape))?;
                    let every: Vec<Held> = (0..count)
                        .map(|at| Held {
                            form: *form,
                            size: SIDE,
                            texture,
                            place: match shape_name {
                                "plane" => AttachmentPlace {
                                    depth_plane: at,
                                    ..AttachmentPlace::BASE
                                },
                                _ => AttachmentPlace::slice(at),
                            },
                        })
                        .collect();
                    let held = every[AGAIN];
                    let mut work = Vec::new();
                    for held in &every {
                        work.extend(held.written(b, Writer::Draw, &BEFORE)?);
                    }
                    work.extend(held.written(b, writer, &AFTER)?);
                    // A face is read through a view of it alone.
                    let mut seen = None;
                    if shape_name == "face" {
                        let of_one = ViewRequest {
                            call: ViewCall::LevelsSlices,
                            format: form.format,
                            texture_type: TextureType::Type2D,
                            first_level: 0,
                            level_count: 1,
                            first_slice: held.place.slice.into(),
                            slice_count: 1,
                            swizzle: TextureSwizzleChannels::DEFAULT,
                        };
                        let view = b.view(texture, &of_one)?;
                        let (reads, into) = held.read_by_a_draw(b, view)?;
                        work.push(reads);
                        seen = Some(into);
                    }
                    work.push(held.blended(b)?);
                    let mut left = Vec::new();
                    for held in &every {
                        let (copies, into) = held.copied_out(b)?;
                        work.push(copies);
                        left.push(into);
                    }
                    b.render(&work)?;
                    if let Some(seen) = seen {
                        held.shows(b, "read", Left::Texture(seen))?;
                    }
                    for (at, (held, into)) in every.iter().zip(left).enumerate() {
                        held.shows(b, &format!("{shape_name}-{at}"), Left::Texels(into))?;
                    }
                    Ok(())
                });
            }
        }
    }
}

fn by_turns(b: &mut Bench<'_>) {
    for form in FORMS {
        for (name, each_apart) in [("in-one-command-buffer", false), ("in-one-each", true)] {
            b.row(&format!("{}/{name}", form.name), |b| {
                let held = Held::new(b, form, SIZE, true)?;
                let mut left = Vec::new();
                let mut pieces = vec![held.written(b, Writer::Draw, &BEFORE)?];
                for (use_, then) in [
                    (Use::Read, Some(Writer::Kernel)),
                    (Use::Kernel, None),
                    (Use::Blend, None),
                    (Use::Copy, Some(Writer::Blit)),
                    (Use::Blend, None),
                    (Use::CopyOut, Some(Writer::Resolve)),
                    (Use::Kernel, Some(Writer::Copy)),
                    (Use::Read, None),
                    (Use::Blend, Some(Writer::Kernel)),
                    (Use::CopyOut, Some(Writer::Clear)),
                    (Use::Read, None),
                ] {
                    let (uses, seen) = held.used(b, use_)?;
                    pieces.push(vec![uses]);
                    // What a blend leaves is written over before the host can read it.
                    if use_ == Use::Blend {
                        let (copies, into) = held.copied_out(b)?;
                        pieces.push(vec![copies]);
                        left.push(Left::Texels(into));
                    } else {
                        left.push(seen);
                    }
                    if let Some(writer) = then {
                        pieces.push(held.written(b, writer, &AFTER)?);
                    }
                }
                match each_apart {
                    true => apart(b, pieces)?,
                    false => b.render(&pieces.concat())?,
                }
                for (turn, seen) in left.into_iter().enumerate() {
                    held.shows(b, &format!("turn-{turn}"), seen)?;
                }
                Ok(())
            });
        }
    }
}

fn at_each_size(b: &mut Bench<'_>) {
    for size in [[1, 1], [2, 2], [16, 16], [64, 64], [130, 70], [256, 128]] {
        for (name, writer, use_) in [
            ("cleared-then-read", Writer::Clear, Use::Read),
            ("cleared-then-copied-out", Writer::Clear, Use::CopyOut),
            ("drawn-then-read", Writer::Draw, Use::Read),
            ("uploaded-then-blended-over", Writer::Blit, Use::Blend),
            ("resolved-then-read", Writer::Resolve, Use::Read),
            ("stored-then-blended-over", Writer::Kernel, Use::Blend),
        ] {
            let [width, height] = size;
            b.row(&format!("{width}x{height}/{name}"), |b| {
                let held = Held::new(b, RGBA8, size, writer == Writer::Kernel)?;
                // Drawn first, so the writer finds a texture in use.
                let mut work = held.written(b, Writer::Draw, &BEFORE)?;
                work.extend(held.written(b, writer, &AFTER)?);
                let (uses, left) = held.used(b, use_)?;
                work.push(uses);
                b.render(&work)?;
                held.shows(b, "used", left)
            });
        }
    }
}
