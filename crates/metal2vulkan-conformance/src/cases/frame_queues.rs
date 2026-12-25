//! What a frame hands from one queue to another: buffers, pictures, levels, samples and depths that
//! the command buffers of two queues make and read by turns, in an event's order, and no step waits
//! on the host.
//!
//! - `vertices-made-on-another-queue`: a kernel's rectangle and colour drawn by the main queue, and
//!   made again in the same buffer for the next frame.
//! - `parts-uploaded-on-another-queue`: blits into a texture the main queue draws between them.
//! - `depth-drawn-on-one-queue-compared-on-another`: a shadow map by turns.
//! - `one-target-by-two-queues-in-turn`: draws added to one target, eight turns.
//! - `target-changed-on-another-queue`: a target copied into a buffer, the buffer raised by a kernel
//!   and copied into a texture on one queue, and drawn back onto the target on the other.
//! - `samples-resolved-on-one-queue-drawn-on-another`: samples kept and resolved by each frame.
//! - `levels-made-on-another-queue`: a texture's levels reduced by kernels, and drawn.
//! - `two-queues-with-no-event`: each queue over targets of its own, both reading one picture.
//!
//! Each case but the last runs twice: the two queues' command buffers committed in the order they
//! run, and the second queue's all committed first, held by the event alone. Every frame is copied
//! out by the queue that drew it.
//!
//! Every colour is a code of its format or a half, every depth and every sum is exact, and every edge
//! lies between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Every value a command buffer waits for is signalled by another of the same call, none of which
//! waits for a later one of its own queue. Each command is a blit, a dispatch of a thread a word or a
//! texel, or a rectangle, over textures of 32 by 16 texels at most.

use super::frame_steps::{
    adding, at_depth, corners_of, depth_state, filled, over_words, plain, CORNERS,
};
use super::frame_targets::{depth_alone, drawing, pass};
use super::surface_composites::{
    picture, read, shows, upload, window, FIXTURE, FORMAT, LENGTH, ROW, SIZE, WHOLE,
};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, Queued, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, PrimitiveType, TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("vertices-made-on-another-queue", |b| {
            both_orders(b, vertices);
        }),
        Scene::new("parts-uploaded-on-another-queue", |b| {
            both_orders(b, parts);
        }),
        Scene::new("depth-drawn-on-one-queue-compared-on-another", |b| {
            both_orders(b, compared);
        })
        .announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::RestrictedDepthRange,
        ]),
        Scene::new("one-target-by-two-queues-in-turn", |b| {
            both_orders(b, one_target);
        }),
        Scene::new("target-changed-on-another-queue", |b| {
            both_orders(b, changed);
        }),
        Scene::new("samples-resolved-on-one-queue-drawn-on-another", |b| {
            both_orders(b, resolved);
        }),
        Scene::new("levels-made-on-another-queue", |b| {
            both_orders(b, levels);
        }),
        Scene::new("two-queues-with-no-event", no_event),
    ]
}

/// The two queues' turns, in the order they run, and the buffers they leave a picture in.
#[derive(Default)]
pub(super) struct Turns {
    /// Each turn: whether it is the second queue's, and its work.
    pub(super) turns: Vec<(bool, Vec<RenderWork>)>,
    /// Each picture's name, its buffer, its bytes, what an element is and how many lie in a row.
    pub(super) shown: Vec<(String, Handle, usize, Element, u32)>,
}

impl Turns {
    pub(super) fn main(&mut self, work: Vec<RenderWork>) {
        self.turns.push((false, work));
    }

    pub(super) fn other(&mut self, work: Vec<RenderWork>) {
        self.turns.push((true, work));
    }

    /// The copy of the whole of `texture`, which the case shows under `name`.
    fn copy_out(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        texture: Handle,
    ) -> Result<RenderWork, Abort> {
        let into = b.zeroed(LENGTH)?;
        self.shown.push((name, into, LENGTH, Element::U8, ROW));
        Ok(read(texture, into))
    }
}

/// Run what `build` states with the command buffers committed in their order, and with the second
/// queue's first. Each turn waits for the last one's value and signals its own.
pub(super) fn both_orders(
    b: &mut Bench<'_>,
    build: impl Fn(&mut Bench<'_>) -> Result<Turns, Abort>,
) {
    for (name, ahead) in [("in-order", false), ("second-queue-first", true)] {
        b.row(name, |b| {
            let Turns { turns, shown } = build(b)?;
            let mut queued = Vec::new();
            for (at, (other, steps)) in (0u64..).zip(turns) {
                let mut work = Vec::new();
                if at > 0 {
                    work.push(RenderWork::WaitForEvent(at));
                }
                work.extend(steps);
                work.push(RenderWork::SignalEvent(at + 1));
                queued.push(Queued { other, work });
            }
            if ahead {
                queued.sort_by_key(|queued| !queued.other);
            }
            b.render_on_queues(&queued)?;
            show(b, shown)
        });
    }
}

/// Emit what each buffer of [`Turns::shown`] holds.
pub(super) fn show(
    b: &mut Bench<'_>,
    shown: Vec<(String, Handle, usize, Element, u32)>,
) -> Result<(), Abort> {
    for (name, buffer, length, element, across) in shown {
        let bytes = b.read(buffer, length)?;
        b.shows(&name, bytes, element, across);
    }
    Ok(())
}

/// The attachment of `texture` that frame `at` draws on: cleared by the first.
fn onto(texture: Handle, at: usize) -> PassColor {
    match at {
        0 => PassColor::cleared(texture, [0.0, 0.0, 0.0, 1.0]),
        _ => PassColor::loaded(texture),
    }
}

fn vertices(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    /// The words from the corners to the colour, and of both.
    const COLOR: u32 = 64;
    const WORDS: u32 = COLOR + 4;
    let mut all = Turns::default();
    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let solid = plain(b, "tob_solid", ColorState::new(FORMAT))?;
    let copies = b.kernel("compute_orders", "copy_words")?;
    let made = b.zeroed(4 * WORDS as usize)?;
    for (frame, (at, size, color)) in [
        ([1, 1], [12, 9], [1.0, 0.0, 0.0, 1.0]),
        ([7, 4], [15, 10], [0.0, 1.0, 0.0, 1.0]),
        ([18, 0], [13, 7], [0.0, 0.0, 1.0, 1.0]),
        ([4, 6], [24, 3], [1.0, 1.0, 1.0, 1.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let mut laid = corners_of(at, size).to_vec();
        laid.resize(COLOR as usize, 0.0);
        laid.extend(color);
        let laid = b.floats(&laid)?;
        all.other(vec![over_words(copies, vec![(laid, 0), (made, 0)], WORDS)]);
        let copy = all.copy_out(b, format!("frame-{frame}"), screen)?;
        all.main(vec![
            pass(
                vec![onto(screen, frame)],
                None,
                vec![
                    RenderStep::Pipeline(solid),
                    RenderStep::vertex_buffer(made, 0),
                    RenderStep::FragmentBuffer {
                        buffer: made,
                        offset: 4 * u64::from(COLOR),
                        index: 0,
                    },
                    draw(PrimitiveType::Triangle, 6),
                ],
            ),
            copy,
        ]);
    }
    Ok(all)
}

fn parts(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    let mut all = Turns::default();
    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let texture = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let corners = b.floats(&CORNERS)?;
    let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
    for (frame, (origin, size, shown)) in [
        ([0, 0], SIZE, ScissorBox::new(0, 0, 20, 9)),
        ([5, 3], [13, 7], ScissorBox::new(3, 2, 21, 10)),
        ([14, 1], [17, 12], ScissorBox::new(11, 0, 9, 16)),
        ([0, 9], [32, 5], ScissorBox::new(0, 7, 32, 6)),
    ]
    .into_iter()
    .enumerate()
    {
        let contents = b.buffer(&window(4 + frame as u32))?;
        all.other(vec![upload(contents, origin, size, texture)]);
        let copy = all.copy_out(b, format!("frame-{frame}"), screen)?;
        let steps = drawing((reads, corners), texture, shown);
        all.main(vec![pass(vec![onto(screen, frame)], None, steps), copy]);
    }
    Ok(all)
}

fn compared(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    let mut all = Turns::default();
    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let map = b.target(&TargetSpec::read(DEPTH, SIZE))?;
    let corners = b.floats(&CORNERS)?;
    let casts = depth_alone(b, DEPTH)?;
    let nearer = depth_state(b, CompareFunction::Less, true)?;
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("pdc_vertex", "pdc_slot", &colors);
    let compares = b.pipeline("pdc_compare_clamp", &spec)?;
    let mut spec = SamplerSpec::new();
    spec.compare_function = CompareFunction::LessEqual;
    let sampler = b.sampler(&spec)?;
    // The first channel compares 0.375, the second 0.625.
    let references = b.floats(&[0.375, 0.625, 0.0, 0.0])?;
    for (frame, (clear, z)) in [(1.0, 0.5), (0.25, 0.5), (1.0, 0.75), (1.0, 0.25)]
        .into_iter()
        .enumerate()
    {
        all.other(vec![pass(
            Vec::new(),
            Some(PassDepth::cleared(map, clear)),
            vec![
                RenderStep::Pipeline(casts),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::DepthStencilState(nearer),
                at_depth(z),
                draw(PrimitiveType::Triangle, 6),
            ],
        )]);
        let copy = all.copy_out(b, format!("frame-{frame}"), screen)?;
        all.main(vec![
            pass(
                vec![onto(screen, frame)],
                None,
                vec![
                    RenderStep::Pipeline(compares),
                    RenderStep::FragmentTexture {
                        texture: map,
                        index: 1,
                    },
                    RenderStep::FragmentSampler { sampler, index: 2 },
                    RenderStep::fragment_buffer(references, 0),
                    RenderStep::Scissor(ScissorBox::new(8 * frame as u64, 1, 7, 13)),
                    RenderStep::triangle(),
                ],
            ),
            copy,
        ]);
    }
    Ok(all)
}

fn one_target(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    const TURNS: u32 = 8;
    let mut all = Turns::default();
    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let corners = b.floats(&CORNERS)?;
    let adds = plain(b, "tob_solid", adding(ColorState::new(FORMAT)))?;
    for turn in 0..TURNS {
        let code = |n: u32| n as f32 / 255.0;
        let color = [code(1 << turn), code(turn + 1), code(17), 0.0];
        let at = u64::from(turn);
        let mut steps = vec![
            RenderStep::Pipeline(adds),
            RenderStep::vertex_buffer(corners, 0),
        ];
        steps.extend(filled(b, color, ScissorBox::new(2 * at, at, 16, 8))?);
        let mut work = vec![pass(vec![onto(screen, turn as usize)], None, steps)];
        if turn + 2 >= TURNS {
            work.push(all.copy_out(b, format!("turn-{turn}"), screen)?);
        }
        all.turns.push((turn % 2 == 1, work));
    }
    Ok(all)
}

fn changed(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    let mut all = Turns::default();
    let screen = picture(b, 4)?;
    let texture = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let words = b.zeroed(LENGTH)?;
    let corners = b.floats(&CORNERS)?;
    let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
    let raises = b.kernel("compute_orders", "raise_words")?;
    for (frame, (by, shown)) in [
        (0x0001_0203, ScissorBox::new(3, 2, 17, 9)),
        (0x0400_0005, ScissorBox::new(11, 6, 18, 8)),
        (0x0030_2010, ScissorBox::new(0, 4, 12, 12)),
    ]
    .into_iter()
    .enumerate()
    {
        let by = b.words(&[by])?;
        all.other(vec![
            read(screen, words),
            over_words(raises, vec![(words, 0), (by, 0)], SIZE[0] * SIZE[1]),
            upload(words, [0, 0], SIZE, texture),
        ]);
        let copy = all.copy_out(b, format!("frame-{frame}"), screen)?;
        let steps = drawing((reads, corners), texture, shown);
        all.main(vec![
            pass(vec![PassColor::loaded(screen)], None, steps),
            copy,
        ]);
    }
    Ok(all)
}

fn resolved(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    const SAMPLES: u32 = 4;
    let mut all = Turns::default();
    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let samples = b.target(&TargetSpec::plain(FORMAT, SIZE).multisampled(SAMPLES))?;
    let into = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let corners = b.floats(&CORNERS)?;
    let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors).multisampled(SAMPLES);
    let solid = b.pipeline(FIXTURE, &spec)?;
    for (frame, (color, inside, shown)) in [
        (
            [1.0, 0.0, 0.0, 1.0],
            ScissorBox::new(2, 1, 17, 9),
            ScissorBox::new(0, 0, 14, 16),
        ),
        (
            [0.0, 1.0, 0.0, 1.0],
            ScissorBox::new(9, 4, 20, 8),
            ScissorBox::new(6, 3, 20, 7),
        ),
        (
            [1.0, 1.0, 1.0, 1.0],
            ScissorBox::new(14, 6, 8, 9),
            ScissorBox::new(12, 0, 20, 16),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let at = onto(samples, frame)
            .resolving(into)
            .stored(StoreAction::StoreAndMultisampleResolve);
        let mut steps = vec![
            RenderStep::Pipeline(solid),
            RenderStep::vertex_buffer(corners, 0),
        ];
        steps.extend(filled(b, color, inside)?);
        all.main(vec![pass(vec![at], None, steps)]);
        let copy = all.copy_out(b, format!("frame-{frame}"), screen)?;
        let steps = drawing((reads, corners), into, shown);
        all.other(vec![pass(vec![onto(screen, frame)], None, steps), copy]);
    }
    Ok(all)
}

fn levels(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    const KEPT: PixelFormat = PixelFormat::RGBA16Float;
    const SIDE: [u32; 2] = [16, 16];
    const LEVELS: u32 = 4;
    /// 0 to 7 as halves; the mean of a level's texels is one too, exactly.
    const HALVES: [u16; 8] = [0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700];
    let mut all = Turns::default();
    let shape = TargetShape::chain(LEVELS);
    let texture = b.target(&TargetSpec::read(KEPT, SIDE).written().shaped(shape))?;
    let mut views = Vec::new();
    for level in 0..LEVELS {
        views.push(b.view(
            texture,
            &ViewRequest {
                call: ViewCall::LevelsSlices,
                format: KEPT,
                texture_type: TextureType::Type2D,
                first_level: u64::from(level),
                level_count: 1,
                first_slice: 0,
                slice_count: 1,
                swizzle: TextureSwizzleChannels::DEFAULT,
            },
        )?);
    }
    // The mean of each quad's four texels: the kernel's `flip`, constant 0, asks for it.
    let flip = [ConstantValue::bool_at(0, true)];
    let means = b.kernel_with("air_2_1_front_end", "a21_mip", &flip)?;
    let reads = plain(b, "tob_read", ColorState::new(KEPT))?;
    let corners = b.floats(&CORNERS)?;
    let told = b.zeroed(12)?;
    for round in 0..3 {
        let texels: Vec<u8> = (0..SIDE[0] * SIDE[1] * 4)
            .flat_map(|at| HALVES[((at * (3 + round) + at / 9 + round) % 8) as usize].to_le_bytes())
            .collect();
        let mut work = vec![RenderWork::WriteTextureAt {
            from: b.buffer(&texels)?,
            offset: 0,
            row_pitch: 8 * SIDE[0],
            size: SIDE,
            texture,
            origin: [0, 0],
        }];
        for (level, pair) in (1..).zip(views.windows(2)) {
            let grid = TargetShape::level_size(SIDE, level);
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: means,
                buffers: vec![(told, 0)],
                textures: pair.to_vec(),
                grid: [grid[0], grid[1], 1],
                threads: [1, 1, 1],
            }));
        }
        all.other(work);
        let mut work = Vec::new();
        for level in 1..LEVELS {
            let size = TargetShape::level_size(SIDE, level);
            let target = b.target(&TargetSpec::read(KEPT, size))?;
            let whole = ScissorBox::new(0, 0, size[0].into(), size[1].into());
            let steps = drawing((reads, corners), views[level as usize], whole);
            work.push(pass(
                vec![PassColor::cleared(target, [0.0; 4])],
                None,
                steps,
            ));
            let length = (8 * size[0] * size[1]) as usize;
            let into = b.zeroed(length)?;
            work.push(RenderWork::ReadTexture {
                texture: target,
                into,
                offset: 0,
                row_pitch: 8 * size[0],
                size,
                plane: crate::render::Plane::Whole,
                at: crate::render::ReadAt::BASE,
            });
            let name = format!("round-{round}/level-{level}");
            all.shown
                .push((name, into, length, Element::U16, 4 * size[0]));
        }
        all.main(work);
    }
    Ok(all)
}

fn no_event(b: &mut Bench<'_>) {
    const FRAMES: u32 = 4;
    b.row("four-frames-each", |b| {
        let source = picture(b, 4)?;
        let targets = [
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ];
        let corners = b.floats(&CORNERS)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let adds = plain(b, "tob_solid", adding(ColorState::new(FORMAT)))?;
        let mut queued = Vec::new();
        let mut frames = Vec::new();
        for frame in 0..FRAMES {
            for (queue, target) in targets.into_iter().enumerate() {
                let at = u64::from(frame) + 3 * queue as u64;
                let shown = match frame {
                    0 => WHOLE,
                    _ => ScissorBox::new(4 * at, at, 7, 8),
                };
                let mut steps = drawing((reads, corners), source, shown);
                steps.push(RenderStep::Pipeline(adds));
                let color = [1.0 / 255.0, 0.0, queue as f32, 0.0];
                steps.extend(filled(b, color, ScissorBox::new(3 * at, 5, 9, 6))?);
                let into = b.zeroed(LENGTH)?;
                queued.push(Queued {
                    other: queue == 1,
                    work: vec![
                        pass(vec![onto(target, frame as usize)], None, steps),
                        read(target, into),
                    ],
                });
                frames.push((format!("queue-{queue}/frame-{frame}"), into));
            }
        }
        b.render_on_queues(&queued)?;
        for (name, into) in frames {
            shows(b, &name, into)?;
        }
        Ok::<(), Abort>(())
    });
}
