//! Frames as a window system, a page and a video player put them together: pictures kept from one frame
//! to the next, changed in part, and drawn at places of their own.
//!
//! - `three-screens-traded-with-what-changed`: seven frames over three screens by turns. Each draws the
//!   two windows inside the parts the last three frames changed, over what its screen held three frames
//!   before.
//! - `window-moved-over-a-reduced-backdrop`: what lies under a window copied out of the scene, reduced
//!   twice by a kernel and drawn back under the window's frame, at three places.
//! - `cursor-saved-under-and-put-back`: the pixels under a small picture copied aside before it is
//!   drawn, and copied back before it is drawn elsewhere.
//! - `page-tiles-scrolled-and-used-again`: tiles drawn at a page's offset, the one that has left the
//!   screen uploaded again for the row that comes in, while the frame before it may still draw it.
//! - `two-plane-pictures-from-a-pool`: three pictures of two planes by turns, the first of each written
//!   by the host and the rest by blits.
//! - `rows-woven-from-two-pictures`: the even rows of one picture and the odd ones of another, one of
//!   which each frame uploads again.
//!
//! Each frame is a command buffer, all committed with no wait between, and copied out at its end.
//!
//! A window's texels are opaque, or transparent and black, so a blend keeps one of its two operands. The
//! reduced picture's texels are small whole numbers, whose means a half holds. Every edge lies between
//! pixels and every sample at a texel's centre, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel, or a rectangle, over textures of 32 by 16
//! texels at most.

use super::frame_steps::{filled, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::{
    read, shows, surface, upload, window, FORMAT, LENGTH, SIZE, WHOLE,
};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, Plane, Queued, ReadAt, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("three-screens-traded-with-what-changed", traded),
        Scene::new("window-moved-over-a-reduced-backdrop", backdrop).announcing(PLACED),
        Scene::new("cursor-saved-under-and-put-back", cursor).announcing(PLACED),
        Scene::new("page-tiles-scrolled-and-used-again", scrolled).announcing(PLACED),
        Scene::new("two-plane-pictures-from-a-pool", pool),
        Scene::new("rows-woven-from-two-pictures", woven),
    ]
}

/// The notices of a draw through [`Placed`], whose samples lie at texels' centres.
pub(super) const PLACED: &[Degradation] = &[
    Degradation::DeviceInterpolation,
    Degradation::PixelSamplerScaling,
];

/// What draws a part of a picture at a place of the screen.
pub(super) struct Placed {
    pipeline: Handle,
    sampler: Handle,
}

impl Placed {
    pub(super) fn new(b: &mut Bench<'_>, state: ColorState) -> Result<Self, Abort> {
        let colors = [Some(state)];
        let spec = RenderPipelineSpec::new("apr_vertex", "apr_fragment", &colors);
        Self::of(b, &spec)
    }

    /// Through the pipeline `spec` of the two functions.
    pub(super) fn of(b: &mut Bench<'_>, spec: &RenderPipelineSpec<'_>) -> Result<Self, Abort> {
        Ok(Self {
            pipeline: b.pipeline("api_probes", spec)?,
            sampler: b.sampler(&SamplerSpec::new())?,
        })
    }

    /// The same, sampling through `sampler`.
    pub(super) fn sampling(mut self, sampler: Handle) -> Self {
        self.sampler = sampler;
        self
    }

    /// The steps that draw the `extent` texels at `from` of `texture`, which is `size` texels, with its
    /// first at pixel `at` of a target of `screen` pixels, each channel times `tint`'s. The place may
    /// lie past the target.
    pub(super) fn steps(
        &self,
        texture: (Handle, [u32; 2]),
        part: ([u32; 2], [u32; 2]),
        at: [i32; 2],
        onto: ([f32; 4], [u32; 2]),
    ) -> Vec<RenderStep> {
        self.enlarged(texture, part, (at, 1), onto)
    }

    /// [`Placed::steps`] with each texel `scale` pixels wide and high.
    pub(super) fn enlarged(
        &self,
        texture: (Handle, [u32; 2]),
        (from, extent): ([u32; 2], [u32; 2]),
        (at, scale): ([i32; 2], u32),
        onto: ([f32; 4], [u32; 2]),
    ) -> Vec<RenderStep> {
        let scale = scale as f32;
        let begins = [0, 1].map(|axis| at[axis] as f32 - scale * from[axis] as f32);
        let axes = [[scale, 0.0], [0.0, scale]];
        self.mapped(texture, (from, extent), (axes, begins), onto)
    }

    /// [`Placed::steps`] with the part turned clockwise by `quarters` quarter turns, and the corner
    /// that then lies at the top and the left at pixel `at`.
    pub(super) fn turned(
        &self,
        texture: (Handle, [u32; 2]),
        (from, extent): ([u32; 2], [u32; 2]),
        (at, quarters): ([i32; 2], u32),
        onto: ([f32; 4], [u32; 2]),
    ) -> Vec<RenderStep> {
        let [right, bottom] = [0, 1].map(|axis| (from[axis] + extent[axis]) as f32);
        let [left, top] = from.map(|n| n as f32);
        let (axes, [x, y]) = match quarters % 4 {
            0 => ([[1.0, 0.0], [0.0, 1.0]], [-left, -top]),
            1 => ([[0.0, 1.0], [-1.0, 0.0]], [bottom, -left]),
            2 => ([[-1.0, 0.0], [0.0, -1.0]], [right, bottom]),
            _ => ([[0.0, -1.0], [1.0, 0.0]], [-top, right]),
        };
        let begins = [at[0] as f32 + x, at[1] as f32 + y];
        self.mapped(texture, (from, extent), (axes, begins), onto)
    }

    /// The steps that draw the `extent` texels at `from`, texel (x, y) at the pixel `begins` moved by x
    /// of the first of `axes` and by y of the second.
    fn mapped(
        &self,
        (texture, size): (Handle, [u32; 2]),
        (from, extent): ([u32; 2], [u32; 2]),
        (axes, begins): ([[f32; 2]; 2], [f32; 2]),
        (tint, screen): ([f32; 4], [u32; 2]),
    ) -> Vec<RenderStep> {
        let [left, top, width, height] = [from[0], from[1], extent[0], extent[1]].map(|n| n as f32);
        let across = |x: f32| x / size[0] as f32;
        let down = |y: f32| y / size[1] as f32;
        let (u0, u1) = (across(left), across(left + width));
        let (v0, v1) = (down(top), down(top + height));
        let corners = [[u0, v0], [u1, v0], [u0, v1], [u1, v0], [u1, v1], [u0, v1]];
        // The columns of the matrix that takes a texel's place in the texture to the screen's.
        let half = screen.map(|side| side as f32 / 2.0);
        let mut uniforms = [0.0f32; 24];
        for (column, axis) in axes.into_iter().enumerate() {
            let side = size[column] as f32;
            uniforms[4 * column] = axis[0] * side / half[0];
            uniforms[4 * column + 1] = 0.0 - axis[1] * side / half[1];
        }
        uniforms[10] = 1.0;
        uniforms[12] = begins[0] / half[0] - 1.0;
        uniforms[13] = 1.0 - begins[1] / half[1];
        uniforms[15] = 1.0;
        let bytes =
            |floats: &[f32]| -> Vec<u8> { floats.iter().flat_map(|v| v.to_le_bytes()).collect() };
        vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::VertexBytes {
                bytes: bytes(corners.as_flattened()),
                index: 2,
            },
            RenderStep::VertexBytes {
                bytes: bytes(&uniforms),
                index: 3,
            },
            RenderStep::FragmentBytes {
                bytes: bytes(&tint),
                index: 1,
            },
            RenderStep::FragmentTexture { texture, index: 5 },
            RenderStep::FragmentSampler {
                sampler: self.sampler,
                index: 2,
            },
            draw(PrimitiveType::Triangle, 6),
        ]
    }
}

/// A tint that keeps every channel.
pub(super) const KEPT: [f32; 4] = [1.0; 4];

/// The source over the destination.
pub(super) fn over() -> ColorState {
    ColorState::new(FORMAT).blended(Blend::added(
        BlendFactor::One,
        BlendFactor::OneMinusSourceAlpha,
    ))
}

/// One command buffer a frame, committed one behind another, and what each leaves in its buffer.
pub(super) fn run(b: &mut Bench<'_>, frames: Vec<(Vec<RenderWork>, Handle)>) -> Result<(), Abort> {
    let (works, left): (Vec<_>, Vec<_>) = frames.into_iter().unzip();
    let queued: Vec<Queued> = works
        .into_iter()
        .map(|work| Queued { other: false, work })
        .collect();
    b.render_on_queues(&queued)?;
    for (at, frame) in left.into_iter().enumerate() {
        shows(b, &format!("frame-{at}"), frame)?;
    }
    Ok(())
}

fn traded(b: &mut Bench<'_>) {
    /// What each frame changes: which window, and the part's origin and size.
    const CHANGES: [(usize, [u32; 2], [u32; 2]); 7] = [
        (0, [0, 0], [32, 16]),
        (1, [4, 2], [9, 5]),
        (0, [2, 9], [12, 6]),
        (1, [20, 1], [11, 13]),
        (0, [8, 4], [15, 3]),
        (1, [0, 13], [32, 3]),
        (1, [13, 6], [6, 6]),
    ];
    b.row("seven-frames", |b| {
        let screens = [surface(b, 1)?, surface(b, 2)?, surface(b, 3)?];
        let windows = [surface(b, 4)?, surface(b, 5)?];
        let start = [b.buffer(&window(6))?, b.buffer(&window(7))?];
        let reads = (plain(b, "tob_read", over())?, b.floats(&CORNERS)?);
        let mut frames = Vec::new();
        for (frame, &(changed, origin, size)) in CHANGES.iter().enumerate() {
            let mut work = Vec::new();
            if frame == 0 {
                for (from, window) in start.into_iter().zip(windows) {
                    work.push(upload(from, [0, 0], SIZE, window));
                }
            }
            let contents = b.buffer(&window(8 + frame as u32))?;
            work.push(upload(contents, origin, size, windows[changed]));
            let mut steps = Vec::new();
            // A screen's first frame draws it whole.
            let whole = [(0, [0, 0], SIZE)];
            let parts = match frame {
                0..3 => &whole[..],
                _ => &CHANGES[frame - 2..=frame],
            };
            for &(_, [x, y], [width, height]) in parts {
                let [x, y, width, height] = [x, y, width, height].map(u64::from);
                let box_ = ScissorBox::new(x, y, width, height);
                steps.extend(filled_solid(b, box_)?);
                for window in windows {
                    steps.extend(drawing(reads, window, box_));
                }
            }
            let screen = screens[frame % 3];
            let onto = match frame {
                0..3 => PassColor::cleared(screen, [0.0, 1.0, 1.0, 1.0]),
                _ => PassColor::loaded(screen),
            };
            work.push(pass(vec![onto], None, steps));
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            frames.push((work, into));
        }
        run(b, frames)
    });
}

/// The steps that fill `box_` with blue, under the windows drawn there again.
fn filled_solid(b: &mut Bench<'_>, box_: ScissorBox) -> Result<Vec<RenderStep>, Abort> {
    let mut steps = vec![
        RenderStep::Pipeline(plain(b, "tob_solid", ColorState::new(FORMAT))?),
        RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
    ];
    steps.extend(filled(b, [0.0, 0.0, 1.0, 1.0], box_)?);
    Ok(steps)
}

fn backdrop(b: &mut Bench<'_>) {
    const HELD: PixelFormat = PixelFormat::RGBA16Float;
    /// 0 to 7 as halves; the mean of sixteen texels is a multiple of a sixteenth.
    const HALVES: [u16; 8] = [0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700];
    /// What of the scene lies under the window, and the two reductions.
    const UNDER: [u32; 2] = [16, 8];
    b.row("three-places", |b| {
        let texels: Vec<u8> = (0..SIZE[0] * SIZE[1] * 4)
            .flat_map(|at| HALVES[((at * 5 + at / 7 + at / 128) % 8) as usize].to_le_bytes())
            .collect();
        let contents = b.buffer(&texels)?;
        let behind = b.target(&TargetSpec::read(HELD, SIZE))?;
        let scene = b.target(&TargetSpec::read(HELD, SIZE))?;
        let under = b.target(&TargetSpec::read(HELD, UNDER))?;
        let half = b.target(&TargetSpec::read(HELD, UNDER.map(|side| side / 2)).written())?;
        let quarter = b.target(&TargetSpec::read(HELD, UNDER.map(|side| side / 4)).written())?;
        let means = b.kernel_with(
            "air_2_1_front_end",
            "a21_mip",
            &[ConstantValue::bool_at(0, true)],
        )?;
        let told = b.zeroed(12)?;
        let placed = Placed::new(b, ColorState::new(HELD))?;
        let solid = plain(b, "tob_solid", ColorState::new(HELD))?;
        let reads = plain(b, "tob_read", ColorState::new(HELD))?;
        let corners = b.floats(&CORNERS)?;
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for (frame, at) in [[3u32, 2], [9, 5], [15, 7]].into_iter().enumerate() {
            let mut work = Vec::new();
            if frame == 0 {
                work.push(RenderWork::WriteTexture {
                    from: contents,
                    offset: 0,
                    row_pitch: 8 * SIZE[0],
                    size: SIZE,
                    texture: behind,
                });
            }
            work.push(pass(
                vec![PassColor::cleared(scene, [0.0; 4])],
                None,
                drawing((reads, corners), behind, WHOLE),
            ));
            work.push(RenderWork::CopyTexture {
                from: scene,
                from_origin: at,
                size: UNDER,
                into: under,
                into_origin: [0, 0],
            });
            for (pair, by) in [([under, half], 2), ([half, quarter], 4)] {
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: means,
                    buffers: vec![(told, 0)],
                    textures: pair.to_vec(),
                    grid: [UNDER[0] / by, UNDER[1] / by, 1],
                    threads: [1, 1, 1],
                }));
            }
            // The scene again, the window's frame, and inside it the two reductions side by side.
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(corners, 0),
            ];
            let [x, y] = at.map(u64::from);
            steps.extend(filled(
                b,
                [9.0, 0.5, 0.25, 1.0],
                ScissorBox::new(x, y, 16, 8),
            )?);
            steps.push(RenderStep::Scissor(WHOLE));
            let inside = at.map(|n| n as i32 + 1);
            steps.extend(placed.steps((half, [8, 4]), ([0, 0], [8, 4]), inside, (KEPT, SIZE)));
            let beside = [inside[0] + 9, inside[1] + 2];
            let tint = [2.0, 1.0, 0.5, 1.0];
            steps.extend(placed.steps((quarter, [4, 2]), ([0, 0], [4, 2]), beside, (tint, SIZE)));
            work.push(pass(vec![PassColor::loaded(scene)], None, steps));
            let into = b.zeroed(2 * LENGTH)?;
            work.push(RenderWork::ReadTexture {
                texture: scene,
                into,
                offset: 0,
                row_pitch: 8 * SIZE[0],
                size: SIZE,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            queued.push(Queued { other: false, work });
            left.push(into);
        }
        b.render_on_queues(&queued)?;
        for (at, frame) in left.into_iter().enumerate() {
            let bytes = b.read(frame, 2 * LENGTH)?;
            b.shows(&format!("frame-{at}"), bytes, Element::U16, 4 * SIZE[0]);
        }
        Ok(())
    });
}

fn cursor(b: &mut Bench<'_>) {
    const CURSOR: [u32; 2] = [8, 8];
    b.row("five-places", |b| {
        let screen = surface(b, 1)?;
        let saved = b.target(&TargetSpec::read(FORMAT, CURSOR))?;
        let picture = b.target(&TargetSpec::read(FORMAT, CURSOR))?;
        // A triangle of the picture is opaque.
        let texels: Vec<u8> = (0..CURSOR[0] * CURSOR[1])
            .flat_map(|at| match at % CURSOR[0] <= at / CURSOR[0] {
                true => [(at * 3) as u8, 255 - at as u8, (at * 7) as u8, 255],
                false => [0; 4],
            })
            .collect();
        let texels = b.buffer(&texels)?;
        let behind = b.buffer(&window(2))?;
        let placed = Placed::new(b, over())?;
        let copy = |from, from_origin, into, into_origin| RenderWork::CopyTexture {
            from,
            from_origin,
            size: CURSOR,
            into,
            into_origin,
        };
        let places = [[2u32, 1], [5, 4], [5, 4], [22, 7], [16, 0]];
        let mut frames = Vec::new();
        for (frame, at) in places.into_iter().enumerate() {
            let mut work = match frame {
                0 => vec![
                    upload(behind, [0, 0], SIZE, screen),
                    RenderWork::WriteTexture {
                        from: texels,
                        offset: 0,
                        row_pitch: 4 * CURSOR[0],
                        size: CURSOR,
                        texture: picture,
                    },
                ],
                _ => vec![copy(saved, [0, 0], screen, places[frame - 1])],
            };
            work.push(copy(screen, at, saved, [0, 0]));
            let whole = ([0, 0], CURSOR);
            let steps = placed.steps((picture, CURSOR), whole, at.map(|n| n as i32), (KEPT, SIZE));
            work.push(pass(vec![PassColor::loaded(screen)], None, steps));
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            frames.push((work, into));
        }
        run(b, frames)
    });
}

fn scrolled(b: &mut Bench<'_>) {
    const TILE: [u32; 2] = [16, 8];
    /// The rows of two tiles kept: two and a half cover the screen's height.
    const ROWS: u32 = 3;
    b.row("eight-offsets", |b| {
        let mut tiles = Vec::new();
        for _ in 0..2 * ROWS {
            tiles.push(b.target(&TargetSpec::read(FORMAT, TILE))?);
        }
        let screen = surface(b, 1)?;
        let placed = Placed::new(b, ColorState::new(FORMAT))?;
        let mut frames = Vec::new();
        // The page's rows of tiles whose texels a tile holds so far.
        let mut held = [u32::MAX; ROWS as usize];
        for scroll in [0u32, 3, 7, 11, 16, 22, 18, 31] {
            let mut work = Vec::new();
            let mut steps = Vec::new();
            for row in scroll / TILE[1]..=(scroll + SIZE[1] - 1) / TILE[1] {
                let slot = (row % ROWS) as usize;
                let new = std::mem::replace(&mut held[slot], row) != row;
                for column in 0..2 {
                    let tile = tiles[2 * slot + column as usize];
                    if new {
                        let texels: Vec<u8> = (0..TILE[0] * TILE[1])
                            .flat_map(|at| {
                                let n = at + 128 * (row * 2 + column);
                                [n as u8, (n >> 8) as u8 * 40, (n * 11) as u8, 255]
                            })
                            .collect();
                        work.push(RenderWork::WriteTexture {
                            from: b.buffer(&texels)?,
                            offset: 0,
                            row_pitch: 4 * TILE[0],
                            size: TILE,
                            texture: tile,
                        });
                    }
                    let at = [
                        (column * TILE[0]) as i32,
                        (row * TILE[1]) as i32 - scroll as i32,
                    ];
                    steps.extend(placed.steps((tile, TILE), ([0, 0], TILE), at, (KEPT, SIZE)));
                }
            }
            let clear = PassColor::cleared(screen, [0.0; 4]);
            work.push(pass(vec![clear], None, steps));
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            frames.push((work, into));
        }
        run(b, frames)
    });
}

fn pool(b: &mut Bench<'_>) {
    const CHROMA: [u32; 2] = [16, 8];
    const POOL: usize = 3;
    /// The planes: format, extent and a texel's bytes.
    const PLANES: [(PixelFormat, [u32; 2], u32); 2] = [
        (PixelFormat::R8Unorm, SIZE, 1),
        (PixelFormat::RG8Unorm, CHROMA, 2),
    ];
    b.row("eight-pictures", |b| {
        let mut pictures = Vec::new();
        for _ in 0..POOL {
            let mut planes = Vec::new();
            for (format, size, _) in PLANES {
                planes.push(b.target(&TargetSpec::read(format, size).shared())?);
            }
            pictures.push(planes);
        }
        let corners = b.floats(&CORNERS)?;
        let mut reads = Vec::new();
        for (format, ..) in PLANES {
            reads.push(plain(b, "tob_read", ColorState::new(format))?);
        }
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for frame in 0..8 {
            let mut work = Vec::new();
            let mut draws = Vec::new();
            for (at, (format, size, texel)) in PLANES.into_iter().enumerate() {
                let texture = pictures[frame % POOL][at];
                let row_pitch = size[0] * texel;
                let bytes: Vec<u8> = (0..row_pitch * size[1])
                    .map(|n| (n * (2 * frame as u32 + 3) + n / 37 + frame as u32) as u8)
                    .collect();
                work.push(match frame < POOL {
                    true => RenderWork::ReplaceRegion {
                        texture,
                        origin: [0, 0],
                        size,
                        row_pitch,
                        bytes: bytes.clone(),
                    },
                    false => RenderWork::WriteTexture {
                        from: b.buffer(&bytes)?,
                        offset: 0,
                        row_pitch,
                        size,
                        texture,
                    },
                });
                let screen = b.target(&TargetSpec::read(format, size))?;
                let [width, height] = size.map(u64::from);
                draws.push(pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    None,
                    drawing(
                        (reads[at], corners),
                        texture,
                        ScissorBox::new(0, 0, width, height),
                    ),
                ));
                left.push((format!("frame-{frame}/plane-{at}"), screen, size, texel));
            }
            work.extend(draws);
            queued.push(Queued { other: false, work });
        }
        b.render_on_queues(&queued)?;
        for (name, screen, size, texel) in left {
            b.shows_texels(&name, screen, size, Element::U8, texel)?;
        }
        Ok(())
    });
}

fn woven(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let fields = [
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ];
        let screen = surface(b, 1)?;
        let reads = (
            plain(b, "tob_read", ColorState::new(FORMAT))?,
            b.floats(&CORNERS)?,
        );
        let mut frames = Vec::new();
        for frame in 0..6usize {
            let mut work = Vec::new();
            let changed = match frame {
                0 => &fields[..],
                _ => &fields[frame % 2..=frame % 2],
            };
            for (at, &field) in changed.iter().enumerate() {
                let contents = b.buffer(&window(3 + 2 * frame as u32 + at as u32))?;
                work.push(upload(contents, [0, 0], SIZE, field));
            }
            let mut steps = Vec::new();
            for row in 0..SIZE[1] {
                let box_ = ScissorBox::new(0, row.into(), SIZE[0].into(), 1);
                steps.extend(drawing(reads, fields[(row % 2) as usize], box_));
            }
            let clear = PassColor::cleared(screen, [0.0; 4]);
            work.push(pass(vec![clear], None, steps));
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            frames.push((work, into));
        }
        run(b, frames)
    });
}
