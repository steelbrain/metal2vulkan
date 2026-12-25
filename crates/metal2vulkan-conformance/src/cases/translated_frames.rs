//! Frames as a program makes them that runs another graphics interface's calls on Metal: what that
//! interface has and Metal has not is done by a kernel, a view or a rectangle in its place.
//!
//! - `pictures-of-three-bytes-unpacked-by-a-kernel`: a picture of three bytes a texel, from an odd
//!   address and at an odd pitch, written into a part of the atlas the last frame still reads.
//! - `pictures-of-fewer-channels-seen-through-swizzles`: one channel seen as grey and as alpha and two
//!   as grey and alpha, through views, over textures uploaded again before each frame.
//! - `fans-written-out-as-lists-by-a-kernel`: forty fans' 16-bit indices written out as a list's
//!   32-bit ones, whose first corner gives the triangle its colour.
//! - `queries-that-go-on-over-two-passes`: whether eight boxes are seen in either of two passes, each
//!   with a wall of its own, added by a kernel into the instances of eight draws.
//! - `parts-cleared-by-rectangles`: rectangles that clear some channels, the depth or the stencil of a
//!   part of a target between boxes that test and write all three.
//!
//! Each frame is a command buffer, committed as soon as it is encoded. Every box covers whole pixels
//! and every colour is a code of its format, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel, a triangle or a query, or a few rectangles
//! over 64 by 32 pixels, and each kernel's reads and writes lie in its buffers.

use super::frame_targets::{loaded, pass};
use super::gpu_frames::rectangles;
use super::stage_frames::Frames;
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, PassStencil, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, StageFunction, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::values::{LoadAction, VisibilityResultMode};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{
    ColorWriteMask, CompareFunction, IndexType, PixelFormat, PrimitiveType, StencilOperation,
    TextureSwizzle, TextureSwizzleChannels,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("pictures-of-three-bytes-unpacked-by-a-kernel", unpacked),
        Scene::new("pictures-of-fewer-channels-seen-through-swizzles", swizzled),
        Scene::new("fans-written-out-as-lists-by-a-kernel", fans),
        Scene::new("queries-that-go-on-over-two-passes", queried),
        Scene::new("parts-cleared-by-rectangles", cleared),
    ]
}

const FIXTURE: &str = "translate_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
const FRAMES: u32 = 5;

/// A number below 2^24 made of `n`.
const fn mixed(n: u32) -> u32 {
    n.wrapping_add(1).wrapping_mul(0x9e37_79b1) >> 8
}

/// The colour of `k`, opaque.
const fn color(k: u32) -> u32 {
    0xff00_0000 | mixed(k)
}

/// A box: its place, sides, colour and depth, and the picture's texel at its first pixel.
fn box_(at: [u32; 2], size: [u32; 2], color: u32, depth: f32, texel: [u32; 2]) -> [u32; 8] {
    let from = [0, 1].map(|axis| texel[axis].wrapping_sub(at[axis]));
    [
        at[0],
        at[1],
        size[0],
        size[1],
        color,
        depth.to_bits(),
        from[0],
        from[1],
    ]
}

/// The pipeline of a box and `fragment` over a target in the state `color`, and `depth`.
fn boxes_by(
    b: &mut Bench<'_>,
    fragment: &str,
    color: ColorState,
    [depth, stencil]: [Option<PixelFormat>; 2],
) -> Result<Handle, Abort> {
    let colors = [Some(color)];
    let spec = RenderPipelineSpec::new("trf_box", fragment, &colors).depth_stencil(depth, stencil);
    b.pipeline(FIXTURE, &spec)
}

/// The steps that bind `boxes` and the screen's size.
fn placed(b: &mut Bench<'_>, boxes: &[u32]) -> Result<[RenderStep; 2], Abort> {
    Ok([
        RenderStep::vertex_buffer(b.words(boxes)?, 0),
        RenderStep::vertex_buffer(b.words(&SCREEN)?, 1),
    ])
}

fn unpacked(b: &mut Bench<'_>) {
    b.row("five-frames", |b| {
        let unpacks = b.kernel(FIXTURE, "trf_unpack")?;
        let shows = boxes_by(b, "trf_texel", ColorState::new(FORMAT), [None; 2])?;
        let atlas = b.target(&TargetSpec::read(FORMAT, SCREEN).written())?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            // The first picture fills the atlas.
            let [size, origin] = match frame {
                0 => [SCREEN, [0, 0]],
                _ => [
                    [13 + 7 * frame, 5 + 3 * frame],
                    [3 * frame + 2, 11 - 2 * frame],
                ],
            };
            let first = 1 + 2 * frame;
            let pitch = 3 * size[0] + frame;
            let length = first + pitch * size[1];
            let bytes: Vec<u8> = (0..length.next_multiple_of(4))
                .map(|n| mixed(9000 * frame + n) as u8)
                .collect();
            let rows = b.words(&[first, pitch, origin[0], origin[1]])?;
            let mut steps = vec![
                RenderStep::Pipeline(shows),
                RenderStep::FragmentTexture {
                    texture: atlas,
                    index: 0,
                },
            ];
            steps.extend(placed(b, &box_([0, 0], SCREEN, 0, 0.0, [0, 0]))?);
            steps.push(rectangles(1));
            let work = vec![
                RenderWork::Dispatch(Dispatch {
                    pipeline: unpacks,
                    buffers: vec![(b.buffer(&bytes)?, 0), (rows, 0)],
                    textures: vec![atlas],
                    grid: [size[0], size[1], 1],
                    threads: [8, 4, 1],
                }),
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn swizzled(b: &mut Bench<'_>) {
    use TextureSwizzle::{Green, One, Red, Zero};
    b.row("five-frames", |b| {
        let shows = boxes_by(b, "trf_texel", ColorState::new(FORMAT), [None; 2])?;
        let mut pictures = Vec::new();
        for (format, channels) in [
            (PixelFormat::R8Unorm, [Red, Red, Red, One]),
            (PixelFormat::RG8Unorm, [Red, Red, Red, Green]),
            (PixelFormat::R8Unorm, [Zero, Zero, Zero, Red]),
        ] {
            let texture = b.target(&TargetSpec::read(format, SCREEN).viewed())?;
            let shape = ParentShape::texture_2d(format, 1);
            let mut view = ViewRequest::whole(ViewCall::Swizzled, &shape, format);
            let [red, green, blue, alpha] = channels;
            view.swizzle = TextureSwizzleChannels::new(red, green, blue, alpha);
            let bytes = if format == PixelFormat::R8Unorm { 1 } else { 2 };
            pictures.push((texture, b.view(texture, &view)?, bytes));
        }
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            let mut steps = vec![RenderStep::Pipeline(shows)];
            let mut boxes = Vec::new();
            for n in 0..9 {
                let k = 9 * frame + n;
                let size = [7 + k * 5 % 19, 4 + k * 7 % 15];
                let at = [k * 23 % (64 - size[0]), k * 11 % (32 - size[1])];
                let texel = [k * 13 % (64 - size[0]), k * 17 % (32 - size[1])];
                boxes.extend(box_(at, size, 0, 0.0, texel));
            }
            steps.extend(placed(b, &boxes)?);
            for (at, &(texture, view, bytes)) in (0u32..).zip(&pictures) {
                let row = SCREEN[0] * bytes;
                let texels: Vec<u8> = (0..row * SCREEN[1])
                    .map(|n| mixed(10_000 * (3 * frame + at) + n) as u8)
                    .collect();
                work.push(RenderWork::WriteTexture {
                    from: b.buffer(&texels)?,
                    offset: 0,
                    row_pitch: row,
                    size: SCREEN,
                    texture,
                });
                steps.extend([
                    RenderStep::FragmentTexture {
                        texture: view,
                        index: 0,
                    },
                    RenderStep::VertexBufferOffset {
                        offset: u64::from(96 * at),
                        index: 0,
                    },
                    rectangles(3),
                ]);
            }
            let clear = PassColor::cleared(screen, [1.0, 0.0, 1.0, 1.0]);
            work.push(pass(vec![clear], None, steps));
            work.push(frames.copy(b, format!("frame-{frame}"), screen)?);
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn fans(b: &mut Bench<'_>) {
    const FANS: u32 = 40;
    b.row("five-frames", |b| {
        let writes = b.kernel(FIXTURE, "trf_fan")?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("trf_corner", "trf_color", &colors);
        let draws = b.pipeline(FIXTURE, &spec)?;
        let list = b.zeroed(4 * 6 * FANS as usize)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut corners = Vec::new();
            let mut fans = Vec::new();
            for n in 0..FANS {
                let k = FANS * frame + n;
                let size = [3 + k * 5 % 17, 2 + k * 7 % 11];
                let at = [k * 23 % (65 - size[0]), k * 11 % (33 - size[1])];
                for (corner, [x, y]) in (0u32..).zip([[0, 0], [1, 0], [1, 1], [0, 1]]) {
                    let to = [at[0] + size[0] * x, at[1] + size[1] * y];
                    corners.extend([to[0], to[1], color(4 * k + corner), 0]);
                }
                // From another corner of another box each, either way round.
                let of = 4 * (n * 7 % FANS);
                let way = if n % 3 == 0 { 3 } else { 1 };
                fans.extend((0..4).map(|step| (of + (n + step * way) % 4) as u16));
            }
            let bytes: Vec<u8> = fans.into_iter().flat_map(u16::to_le_bytes).collect();
            let mut steps = vec![RenderStep::Pipeline(draws)];
            steps.extend(placed(b, &corners)?);
            steps.push(RenderStep::DrawIndexedInstanced {
                primitive: PrimitiveType::Triangle,
                count: 6 * FANS,
                index_type: IndexType::UInt32,
                indices: list,
                offset: 0,
                instances: 1,
            });
            let work = vec![
                RenderWork::Dispatch(Dispatch {
                    pipeline: writes,
                    buffers: vec![(b.buffer(&bytes)?, 0), (list, 0)],
                    textures: Vec::new(),
                    grid: [2 * FANS, 1, 1],
                    threads: [16, 1, 1],
                }),
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn queried(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const ASKS: u32 = 8;
    const PASSES: u32 = 2;
    b.row("five-frames", |b| {
        let spec = RenderPipelineSpec::of(StageFunction::named("trf_box"), None, &[])
            .depth_stencil(Some(DEPTH), None);
        let alone = b.pipeline(FIXTURE, &spec)?;
        let shows = boxes_by(b, "trf_color", ColorState::new(FORMAT), [None; 2])?;
        let adds = b.kernel(FIXTURE, "trf_count")?;
        let less = super::frame_steps::depth_state(b, CompareFunction::Less, true)?;
        let tests = super::frame_steps::depth_state(b, CompareFunction::Less, false)?;
        let words = b.zeroed((8 * ASKS * PASSES) as usize)?;
        let arguments = b.zeroed((16 * ASKS) as usize)?;
        let shape = b.words(&[PASSES, ASKS, 1, 0])?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let asked = |n: u32| {
                let k = ASKS * frame + n;
                let size = [3 + k * 5 % 9, 2 + k * 7 % 7];
                let at = [k * 23 % (64 - size[0]), k * 11 % (32 - size[1])];
                box_(at, size, color(500 + k), 0.5, [0, 0])
            };
            let boxes: Vec<u32> = (0..ASKS).flat_map(asked).collect();
            let boxes = placed(b, &boxes)?;
            let mut work = Vec::new();
            for turn in 0..PASSES {
                // A wall over most of the screen, elsewhere in each pass.
                let k = PASSES * frame + turn;
                let wall = box_([k * 7 % 20, k * 5 % 9], [44, 23], 0, 0.25, [0, 0]);
                let mut steps = vec![
                    RenderStep::Pipeline(alone),
                    RenderStep::DepthStencilState(less),
                ];
                steps.extend(placed(b, &wall)?);
                steps.extend([
                    RenderStep::VisibilityResultMode {
                        mode: VisibilityResultMode::Disabled,
                        offset: 0,
                    },
                    rectangles(1),
                    RenderStep::DepthStencilState(tests),
                ]);
                steps.extend(boxes.clone());
                for n in 0..ASKS {
                    steps.extend([
                        RenderStep::VisibilityResultMode {
                            mode: VisibilityResultMode::Boolean,
                            offset: u64::from(8 * (turn * ASKS + n)),
                        },
                        RenderStep::VertexBufferOffset {
                            offset: u64::from(32 * n),
                            index: 0,
                        },
                        rectangles(1),
                    ]);
                }
                let asks = RenderPass::clearing(Vec::new())
                    .with_depth(PassDepth::cleared(depth, 1.0))
                    .counting_into(words)
                    .drawing(steps);
                work.push(RenderWork::Pass(asks));
            }
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: adds,
                buffers: vec![(words, 0), (arguments, 0), (shape, 0)],
                textures: Vec::new(),
                grid: [ASKS, 1, 1],
                threads: [4, 1, 1],
            }));
            let mut steps = vec![RenderStep::Pipeline(shows)];
            steps.extend(boxes);
            steps.extend((0..ASKS).map(|n| RenderStep::DrawIndirect {
                primitive: PrimitiveType::Triangle,
                arguments,
                offset: u64::from(16 * n),
            }));
            work.push(pass(
                vec![PassColor::cleared(screen, [0.0; 4])],
                None,
                steps,
            ));
            work.push(frames.copy(b, format!("frame-{frame}/screen"), screen)?);
            let name = format!("frame-{frame}/arguments");
            work.push(frames.words(b, name, arguments, 4 * ASKS)?);
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

/// The state that lets every fragment pass or, where `nearer`, those nearer than the depth, whose
/// stencil is `equal` to the reference where that is asked, and that writes the depth and the
/// reference where `writes` says.
fn tested(
    b: &mut Bench<'_>,
    nearer: bool,
    equal: bool,
    [writes_depth, writes_stencil]: [bool; 2],
) -> Result<Handle, Abort> {
    let mut face = StencilDescriptor::default();
    if equal {
        face.stencil_compare_function = CompareFunction::Equal;
    }
    if writes_stencil {
        face.depth_stencil_pass_operation = StencilOperation::Replace;
    }
    let mut state = DepthStencilDescriptor::default();
    state.front_face_stencil = face;
    state.back_face_stencil = face;
    state.depth_write_enabled = writes_depth;
    state.depth_compare_function = match nearer {
        true => CompareFunction::Less,
        false => CompareFunction::Always,
    };
    b.depth_state(&state)
}

fn cleared(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
    const EACH: u32 = 24;
    b.row("five-frames", |b| {
        let both = [Some(DEPTH); 2];
        let some = ColorWriteMask::RED.union(ColorWriteMask::BLUE);
        let masked = |mask| ColorState::new(FORMAT).masked(mask);
        let draws = boxes_by(b, "trf_color", ColorState::new(FORMAT), both)?;
        let red_blue = boxes_by(b, "trf_color", masked(some), both)?;
        let nothing = boxes_by(b, "trf_color", masked(ColorWriteMask::empty()), both)?;
        let all = tested(b, true, false, [true, true])?;
        let none = tested(b, false, false, [false, false])?;
        let depth_alone = tested(b, false, false, [true, false])?;
        let stencil_alone = tested(b, false, false, [false, true])?;
        let where_marked = tested(b, false, true, [false, false])?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut boxes = Vec::new();
            let mut steps = Vec::new();
            for n in 0..EACH {
                let k = EACH * frame + n;
                let size = [9 + k * 5 % 31, 5 + k * 7 % 19];
                let at = [k * 23 % (65 - size[0]), k * 11 % (33 - size[1])];
                let (pipeline, state, z) = match n % 6 {
                    1 => (red_blue, none, 0.5),
                    3 => (nothing, depth_alone, 1.0),
                    5 => (nothing, stencil_alone, 0.5),
                    _ => (draws, all, (1 + k * 13 % 63) as f32 / 64.0),
                };
                boxes.extend(box_(at, size, color(900 + k), z, [0, 0]));
                steps.extend([
                    RenderStep::Pipeline(pipeline),
                    RenderStep::DepthStencilState(state),
                    RenderStep::StencilReference(k % 5),
                    RenderStep::VertexBufferOffset {
                        offset: u64::from(32 * n),
                        index: 0,
                    },
                    rectangles(1),
                ]);
            }
            // A stripe where the stencil holds 3.
            boxes.extend(box_([0, 6 * frame], [64, 5], color(1), 0.5, [0, 0]));
            steps.extend([
                RenderStep::Pipeline(draws),
                RenderStep::DepthStencilState(where_marked),
                RenderStep::StencilReference(3),
                RenderStep::VertexBufferOffset {
                    offset: u64::from(32 * EACH),
                    index: 0,
                },
                rectangles(1),
            ]);
            let mut all = Vec::from(placed(b, &boxes)?);
            // Set by the call that names a part, which here is the whole.
            let whole = ScissorBox::new(0, 0, SCREEN[0].into(), SCREEN[1].into());
            all.push(RenderStep::Scissor(whole));
            all.extend(steps);
            let (color, far, marks) = match frame {
                0 => (
                    PassColor::cleared(screen, [0.0; 4]),
                    PassDepth::cleared(depth, 1.0),
                    PassStencil::cleared(depth, 0),
                ),
                _ => {
                    let mut marks = PassStencil::cleared(depth, 0);
                    marks.load = LoadAction::Load;
                    (PassColor::loaded(screen), loaded(depth), marks)
                }
            };
            let drawn = RenderPass::clearing(vec![color])
                .with_depth(far)
                .with_stencil(marks)
                .drawing(all);
            let work = vec![
                RenderWork::Pass(drawn),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}
