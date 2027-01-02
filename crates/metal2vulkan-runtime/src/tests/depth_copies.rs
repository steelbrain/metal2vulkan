//! Draws tested against a depth their own command buffer copied, on every device of the cfg's
//! kind: every other copied column passes the test and takes the draw's colour.
//!
//! - Over an earlier command buffer's depth, `Depth32Float` and `Depth16Unorm`: the copied columns
//!   hold 0.25 and 0.75 in turn and a triangle over the whole target lies at 0.5, tested `Less`. The
//!   earlier writer leaves 0 everywhere, against which none would pass: the runtime's own zeroing
//!   of a new texture, a pass's clear, and a pass's draw, in the command buffer before. The copy is
//!   of a buffer or of another texture.
//! - Behind a pass over another slice or level of the same texture, in the draw's own command
//!   buffer, copied from that slice, from another texture and from a buffer.
//! - A stencil in the shapes of the first, its passes whole and cut.
//!
//! NVIDIA's driver (an RTX 3090 at 620.85.02, an RTX 5080 Laptop GPU at 615.71.09) lost the whole
//! draw where the two command buffers of the first shared a submit info, and in every shape of the
//! second, until an empty rendering went before the copy (`crate::blit::attach_copied`). It takes
//! no submit info of its own. On an RTX 2080 (620.85.02) it tested draws against the stencil from
//! before the copy in the third, for `Stencil8` at level 0 of slice 0, 256 texels a side, behind a
//! command buffer that drew the stencil, no pass cut.

use crate::tests::command::on_device::{each_device, finished, ran};
use crate::tests::draw::on_device::{descriptor, examples, floats, pass, state, Buffers};
use crate::{
    Buffer, BufferLayout, CommandBuffer, CommandQueue, CompareFunction, CullMode,
    DepthStencilDescriptor, DepthStencilState, Device, LoadAction, PixelFormat, PrimitiveType,
    Region, RenderPipelineState, StorageMode, StoreAction, Texture, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage, Viewport,
};

/// What leaves 0 in the depth before the copy.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Writer {
    Zeroing,
    Clear,
    Draw,
}

/// What the copy reads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Buffer,
    Texture,
}

struct Scene {
    state: RenderPipelineState,
    always: DepthStencilState,
    less: DepthStencilState,
    corners: Buffer,
    colors: Buffer,
}

impl Scene {
    /// Records a pass over `color` and `depth`, `side` texels a side: the colour cleared, the depth
    /// cleared to `clear` or loaded, and a triangle over the whole of both at `draw`, where given.
    #[track_caller]
    fn pass(
        &self,
        command_buffer: &CommandBuffer,
        to: [&Texture; 2],
        side: u32,
        clear: Option<f64>,
        draw: Option<(f64, &DepthStencilState)>,
    ) {
        self.pass_of(
            command_buffer,
            to,
            side,
            TexturePlace::default(),
            clear,
            draw,
        );
    }

    /// The same over the slice and the level of the depth that `part` names.
    #[track_caller]
    fn pass_of(
        &self,
        command_buffer: &CommandBuffer,
        [color, depth]: [&Texture; 2],
        side: u32,
        part: TexturePlace,
        clear: Option<f64>,
        draw: Option<(f64, &DepthStencilState)>,
    ) {
        let mut p = pass(color, None);
        p.color_attachments[0].load_action = LoadAction::Clear;
        p.color_attachments[0].store_action = StoreAction::Store;
        let z = &mut p.depth_attachment;
        z.texture = Some(depth.clone());
        z.level = part.level;
        z.slice = part.slice;
        z.load_action = match clear {
            Some(_) => LoadAction::Clear,
            None => LoadAction::Load,
        };
        z.clear_depth = clear.unwrap_or(1.0);
        z.store_action = StoreAction::Store;
        let mut e = (command_buffer.render_command_encoder(&p)).expect("a render encoder");
        if let Some((at, test)) = draw {
            e.set_cull_mode(CullMode::None);
            (e.set_depth_stencil_state(Some(test))).expect("the depth test");
            (e.set_render_pipeline_state(&self.state)).expect("the state");
            (e.set_vertex_buffer(Some(&self.corners), 0, 0)).expect("the corners");
            (e.set_vertex_buffer(Some(&self.colors), 0, 1)).expect("the colours");
            e.set_viewport(Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(side),
                height: f64::from(side),
                znear: at,
                zfar: at,
            })
            .expect("the viewport");
            (e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("a draw");
        }
        e.end_encoding();
    }
}

fn texture(device: &Device, format: PixelFormat, side: u32, storage: StorageMode) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = storage;
    device.new_texture_for_views(&d).expect("a texture")
}

/// The columns' depths, 0.25 and 0.75 in turn, as texels of `format`.
fn columns(format: PixelFormat, side: u32) -> Vec<u8> {
    let texel = |x: u32| -> Vec<u8> {
        let depth = [0.25_f32, 0.75][x as usize % 2];
        match format {
            PixelFormat::Depth16Unorm => ((depth * 65535.0) as u16).to_le_bytes().to_vec(),
            _ => depth.to_le_bytes().to_vec(),
        }
    };
    let row: Vec<u8> = (0..side).flat_map(texel).collect();
    row.repeat(side as usize)
}

fn copied(
    command_buffer: &CommandBuffer,
    (buffer, texture): (&Buffer, Option<&Texture>),
    side: u32,
    into: &Texture,
) {
    let size = [side, side, 1];
    let mut e = command_buffer.blit_command_encoder().expect("an encoder");
    match texture {
        Some(from) => e.copy_from_texture(
            from,
            TexturePlace::default(),
            size,
            into,
            TexturePlace::default(),
        ),
        None => {
            let layout = BufferLayout {
                bytes_per_row: buffer.length() / u64::from(side),
                ..BufferLayout::default()
            };
            e.copy_from_buffer(buffer, layout, size, into, TexturePlace::default())
        }
    }
    .expect("a copy");
    e.end_encoding();
}

/// The red of each texel of `texture`.
fn reds(texture: &Texture, side: u32) -> Vec<u8> {
    let row = side as usize * 4;
    let mut bytes = vec![0xee; row * side as usize];
    let len = bytes.len() as u64;
    let region = Region {
        origin: [0; 3],
        size: [side, side, 1],
    };
    (texture.get_bytes(&mut bytes, row as u64, len, region, 0, 0)).expect("get_bytes");
    bytes.iter().step_by(4).copied().collect()
}

/// A command buffer of `queue` that the queue holds a place for, made untimed: a new queue joins
/// two of these into one submission however long the device runs them, where it would send timed
/// ones that a loaded device ran long one by one.
fn enqueued(queue: &CommandQueue) -> CommandBuffer {
    let command_buffer = queue.untimed_command_buffer().expect("a command buffer");
    command_buffer.enqueue().expect("an enqueue");
    command_buffer
}

#[test]
fn every_device_tests_a_draw_against_the_depth_copied_before_it() {
    let library = examples();
    each_device(|name, _, device| {
        // The draw's coarse depth is wrong past 256 texels a side alone on the RTX 3090.
        const DRAWN: u32 = 1024;
        let mut buffers = Buffers::sized(&device, 8 << 20);
        let corners = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
        let colors = buffers.of(&device, &floats(&[1.0; 12]));
        let queue = device.new_command_queue(4).expect("a queue");
        let test = |compare| {
            let mut test = DepthStencilDescriptor::default();
            test.depth_compare_function = compare;
            test.depth_write_enabled = true;
            device.new_depth_stencil_state(&test)
        };
        for format in [PixelFormat::Depth32Float, PixelFormat::Depth16Unorm] {
            let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.depth_format = Some(format);
            let scene = Scene {
                state: state(name, &device, &d),
                always: test(CompareFunction::Always),
                less: test(CompareFunction::Less),
                corners: corners.clone(),
                colors: colors.clone(),
            };
            for (writer, side) in [
                (Writer::Zeroing, 64),
                (Writer::Clear, 64),
                (Writer::Draw, DRAWN),
            ] {
                let bytes = buffers.of(&device, &columns(format, side));
                let other = texture(&device, format, side, StorageMode::Private);
                let laid = queue.command_buffer().expect("a command buffer");
                copied(&laid, (&bytes, None), side, &other);
                ran(name, &laid);
                for from in [Source::Buffer, Source::Texture] {
                    let what = format!("{name}: {format:?} after {writer:?}, a copy of a {from:?}");
                    let color =
                        texture(&device, PixelFormat::RGBA8Unorm, side, StorageMode::Shared);
                    let depth = texture(&device, format, side, StorageMode::Private);
                    let to = [&color, &depth];
                    if writer != Writer::Zeroing {
                        let homes = queue.command_buffer().expect("a command buffer");
                        scene.pass(&homes, to, side, Some(1.0), None);
                        ran(&what, &homes);
                    }
                    let before = device.counters().metrics();
                    // Both enqueued and the later committed first, so that one submission takes
                    // both.
                    let pair = device.new_command_queue(2).expect("a queue");
                    let earlier = (writer != Writer::Zeroing).then(|| enqueued(&pair));
                    let later = enqueued(&pair);
                    let source = (from == Source::Texture).then_some(&other);
                    copied(&later, (&bytes, source), side, &depth);
                    scene.pass(&later, to, side, None, Some((0.5, &scene.less)));
                    later.commit().expect("a commit");
                    if let Some(earlier) = &earlier {
                        let draw = (writer == Writer::Draw).then_some((0.0, &scene.always));
                        let clear = [1.0, 0.0][usize::from(writer == Writer::Clear)];
                        scene.pass(earlier, to, side, Some(clear), draw);
                        ran(&what, earlier);
                    }
                    finished(&what, &later);
                    assert_eq!(later.error(), None, "{what}");
                    let after = device.counters().metrics();
                    assert_eq!(
                        (
                            after.submissions - before.submissions,
                            after.submit_infos - before.submit_infos
                        ),
                        (1, 1),
                        "{what}: the submission and its submit info"
                    );
                    let wrong = (reds(&color, side).iter().enumerate())
                        .filter(|&(i, &red)| red != [0, 255][i % 2])
                        .count();
                    assert_eq!(wrong, 0, "{what}: the texels unlike the copied depths'");
                }
            }
        }
    });
}

/// What the copy behind a pass over another part of the depth reads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Copied {
    ThatPart,
    Other,
    Buffer,
}

/// A depth of two slices, or of two levels: the first pass clears the second one to 0.75, the copy
/// writes the whole of the first one, and the second pass loads it and draws at 0.5, tested `Less`.
/// The first one held 0 from the submission before.
#[test]
fn every_device_tests_a_draw_against_the_depth_copied_behind_another_part_s_pass() {
    const SIDE: u32 = 64;
    let library = examples();
    each_device(|name, _, device| {
        let mut buffers = Buffers::sized(&device, 1 << 20);
        let corners = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
        let colors = buffers.of(&device, &floats(&[1.0; 12]));
        let queue = device.new_command_queue(4).expect("a queue");
        let test = |compare| {
            let mut test = DepthStencilDescriptor::default();
            test.depth_compare_function = compare;
            test.depth_write_enabled = true;
            device.new_depth_stencil_state(&test)
        };
        for format in [PixelFormat::Depth32Float, PixelFormat::Depth16Unorm] {
            let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.depth_format = Some(format);
            let scene = Scene {
                state: state(name, &device, &d),
                always: test(CompareFunction::Always),
                less: test(CompareFunction::Less),
                corners: corners.clone(),
                colors: colors.clone(),
            };
            let bytes = buffers.of(&device, &columns(format, SIDE));
            let other = texture(&device, format, SIDE, StorageMode::Private);
            let laid = queue.command_buffer().expect("a command buffer");
            copied(&laid, (&bytes, None), SIDE, &other);
            ran(name, &laid);
            for levels in [false, true] {
                for from in [Copied::ThatPart, Copied::Other, Copied::Buffer] {
                    let what = format!("{name}: {format:?}, levels {levels}, a copy of {from:?}");
                    // The second level's copy covers a quarter of the first.
                    let side = [SIDE, SIDE * 2][usize::from(levels)];
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
                    d.usage = TextureUsage::RENDER_TARGET;
                    d.storage_mode = StorageMode::Private;
                    let part = match levels {
                        true => {
                            d.mipmap_level_count = 2;
                            TexturePlace {
                                level: 1,
                                ..TexturePlace::default()
                            }
                        }
                        false => {
                            d.texture_type = TextureType::Type2DArray;
                            d.array_length = 2;
                            TexturePlace {
                                slice: 1,
                                ..TexturePlace::default()
                            }
                        }
                    };
                    let depth = device.new_texture_for_views(&d).expect("a texture");
                    let color =
                        texture(&device, PixelFormat::RGBA8Unorm, side, StorageMode::Shared);
                    let small =
                        texture(&device, PixelFormat::RGBA8Unorm, SIDE, StorageMode::Private);
                    let before = queue.command_buffer().expect("a command buffer");
                    scene.pass(&before, [&color, &depth], side, Some(0.0), None);
                    ran(&what, &before);

                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    scene.pass_of(
                        &command_buffer,
                        [&small, &depth],
                        SIDE,
                        part,
                        Some(0.75),
                        None,
                    );
                    match from {
                        Copied::ThatPart => {
                            let mut e = (command_buffer.blit_command_encoder()).expect("a blit");
                            let size = [SIDE, SIDE, 1];
                            e.copy_from_texture(
                                &depth,
                                part,
                                size,
                                &depth,
                                TexturePlace::default(),
                            )
                            .expect("a copy");
                            e.end_encoding();
                        }
                        Copied::Other => {
                            copied(&command_buffer, (&bytes, Some(&other)), SIDE, &depth);
                        }
                        Copied::Buffer => copied(&command_buffer, (&bytes, None), SIDE, &depth),
                    }
                    let draw = Some((0.5, &scene.less));
                    scene.pass(&command_buffer, [&color, &depth], side, None, draw);
                    ran(&what, &command_buffer);
                    let wrong = (reds(&color, side).iter().enumerate())
                        .filter(|&(i, &red)| {
                            let [x, y] = [i as u32 % side, i as u32 / side];
                            let passes =
                                x < SIDE && y < SIDE && (from == Copied::ThatPart || x % 2 == 1);
                            red != [0, 255][usize::from(passes)]
                        })
                        .count();
                    assert_eq!(wrong, 0, "{what}: the texels unlike the copied depths'");
                }
            }
        }
    });
}

/// How a stencil was written before the copy.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Marker {
    Zeroing,
    /// A clear to 5.
    Clear,
    /// A draw of 5 over a clear to 0.
    Draw,
    /// The same, and a draw of 1 in the left half.
    TwoDraws,
}

/// The passes of one submission's command buffers, each of which may go on in another: `pieces` hold a
/// place in the queue in their order.
struct Pieces<'a> {
    queue: &'a CommandQueue,
    pieces: Vec<CommandBuffer>,
}

impl Pieces<'_> {
    fn begin(&mut self) {
        self.pieces.push(enqueued(self.queue));
    }

    fn last(&self) -> &CommandBuffer {
        self.pieces.last().expect("a command buffer")
    }
}

/// A stencil target of `to`, its level and slice `part`, drawn over by the draws of `marks`: each one's
/// state, its reference and the width of its scissor; cut ahead of each where `cut` says so.
#[track_caller]
fn stencil_pass(
    pieces: &mut Pieces<'_>,
    (color, stencil, part): (&Texture, &Texture, TexturePlace),
    (state, corners, colors): (&RenderPipelineState, &Buffer, &Buffer),
    side: u32,
    clear: Option<u32>,
    marks: &[(&DepthStencilState, u32, u32)],
    cut: bool,
) {
    let mut p = pass(color, None);
    p.color_attachments[0].load_action = LoadAction::Clear;
    p.color_attachments[0].store_action = StoreAction::Store;
    let s = &mut p.stencil_attachment;
    s.texture = Some(stencil.clone());
    s.level = part.level;
    s.slice = part.slice;
    s.load_action = match clear {
        Some(_) => LoadAction::Clear,
        None => LoadAction::Load,
    };
    s.clear_stencil = clear.unwrap_or(0);
    s.store_action = StoreAction::Store;
    let mut e = (pieces.last().render_command_encoder(&p)).expect("a render encoder");
    for (test, reference, width) in marks {
        if cut {
            let next = enqueued(pieces.queue);
            let answer = e.continue_in(&next);
            assert!(matches!(answer, Ok(crate::PassCut::Cut)), "{answer:?}");
            pieces.pieces.push(next);
        }
        e.set_cull_mode(CullMode::None);
        (e.set_depth_stencil_state(Some(test))).expect("the stencil test");
        e.set_stencil_reference_value(*reference);
        (e.set_render_pipeline_state(state)).expect("the state");
        (e.set_vertex_buffer(Some(corners), 0, 0)).expect("the corners");
        (e.set_vertex_buffer(Some(colors), 0, 1)).expect("the colours");
        e.set_scissor_rect(crate::ScissorRect {
            x: 0,
            y: 0,
            width: u64::from(*width),
            height: u64::from(side),
        });
        (e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("a draw");
    }
    e.end_encoding();
}

/// A stencil of `Stencil8`, and of `Depth32Float_Stencil8`, written, copied over and tested by a draw in
/// the command buffers of one submission: every other column, or the left half, passes and takes the
/// draw's colour. The first command buffer leaves none that would: the runtime's zeroing, a pass's
/// clear, its draw, or two. The passes stay whole, or go on in another command buffer ahead of each
/// draw (`RenderCommandEncoder::continue_in`). Each at level 0 of slice 0, at another slice and at
/// another level.
#[test]
fn every_device_tests_a_draw_against_the_stencil_copied_before_it() {
    let library = examples();
    each_device(|name, _, device| {
        let (mut shapes, mut failed) = (0, Vec::new());
        let queue = device.new_command_queue(4).expect("a queue");
        let test = |compare, operation| {
            let mut test = DepthStencilDescriptor::default();
            for face in [&mut test.front_face_stencil, &mut test.back_face_stencil] {
                face.stencil_compare_function = compare;
                face.depth_stencil_pass_operation = operation;
            }
            device.new_depth_stencil_state(&test)
        };
        let replace = test(CompareFunction::Always, crate::StencilOperation::Replace);
        let equal = test(
            CompareFunction::Equal,
            crate::StencilOperation::IncrementClamp,
        );
        for format in [PixelFormat::Stencil8, PixelFormat::Depth32FloatStencil8] {
            let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.stencil_format = Some(format);
            let state = state(name, &device, &d);
            for side in [32_u32, 256] {
                let mut buffers = Buffers::sized(&device, 8 << 20);
                let corners = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
                let colors = buffers.of(&device, &floats(&[1.0; 12]));
                let with = (&state, &corners, &colors);
                let row: Vec<u8> = (0..side).map(|x| [5, 1][x as usize % 2]).collect();
                let bytes = buffers.of(&device, &row.repeat(side as usize));
                let color = texture(&device, PixelFormat::RGBA8Unorm, side, StorageMode::Shared);
                // The columns for a stencil alone, which a buffer lays; the left half for one beside a
                // depth, which draws lay.
                let other = texture(&device, format, side, StorageMode::Private);
                let columns = format == PixelFormat::Stencil8;
                if columns {
                    let laid = queue.command_buffer().expect("a command buffer");
                    copied(&laid, (&bytes, None), side, &other);
                    ran(name, &laid);
                } else {
                    let own = device.new_command_queue(2).expect("a queue");
                    let mut laid = Pieces {
                        queue: &own,
                        pieces: Vec::new(),
                    };
                    laid.begin();
                    let marks = [(&replace, 5, side), (&replace, 1, side / 2)];
                    let to = (&color, &other, TexturePlace::default());
                    stencil_pass(&mut laid, to, with, side, Some(0), &marks, false);
                    ran(name, laid.last());
                }
                let parts = [(0, 0), (0, 1), (1, 0)].map(|(level, slice)| TexturePlace {
                    level,
                    slice,
                    ..TexturePlace::default()
                });
                for part in parts {
                    let own_side = side << part.level;
                    for writer in [
                        Marker::Zeroing,
                        Marker::Clear,
                        Marker::Draw,
                        Marker::TwoDraws,
                    ] {
                        for from in [Source::Buffer, Source::Texture] {
                            if !columns && (from == Source::Buffer || writer == Marker::TwoDraws) {
                                continue;
                            }
                            for (writer_cut, draws_cut) in
                                [(false, false), (false, true), (true, false), (true, true)]
                            {
                                if writer_cut && !matches!(writer, Marker::Draw | Marker::TwoDraws)
                                {
                                    continue;
                                }
                                // Five command buffers, where a new queue's submission takes four
                                // (`crate::submit::UNSEEN_JOINS`).
                                if writer == Marker::TwoDraws && writer_cut && draws_cut {
                                    continue;
                                }
                                let mut d = TextureDescriptor::new(
                                    TextureType::Type2DArray,
                                    format,
                                    own_side,
                                    own_side,
                                );
                                d.array_length = 2;
                                d.mipmap_level_count = 2;
                                d.usage = TextureUsage::RENDER_TARGET;
                                d.storage_mode = StorageMode::Private;
                                let stencil = device.new_texture_for_views(&d).expect("a texture");
                                let to = (&color, &stencil, part);
                                if writer != Marker::Zeroing {
                                    // Its home and its zeroing.
                                    let own = device.new_command_queue(2).expect("a queue");
                                    let mut homes = Pieces {
                                        queue: &own,
                                        pieces: Vec::new(),
                                    };
                                    homes.begin();
                                    stencil_pass(&mut homes, to, with, side, Some(7), &[], false);
                                    ran(name, homes.last());
                                }
                                let before = device.counters().metrics();
                                let own = device.new_command_queue(16).expect("a queue");
                                let mut all = Pieces {
                                    queue: &own,
                                    pieces: Vec::new(),
                                };
                                let marks = [(&replace, 5, side), (&replace, 1, side / 2)];
                                let (clear, marks) = match writer {
                                    Marker::Zeroing => (None, None),
                                    Marker::Clear => (Some(5), Some(&marks[..0])),
                                    Marker::Draw => (Some(0), Some(&marks[..1])),
                                    Marker::TwoDraws => (Some(0), Some(&marks[..])),
                                };
                                if let Some(marks) = marks {
                                    all.begin();
                                    stencil_pass(
                                        &mut all, to, with, side, clear, marks, writer_cut,
                                    );
                                }
                                all.begin();
                                {
                                    let size = [side, side, 1];
                                    let mut e =
                                        all.last().blit_command_encoder().expect("an encoder");
                                    match from {
                                        Source::Texture => e.copy_from_texture(
                                            &other,
                                            TexturePlace::default(),
                                            size,
                                            &stencil,
                                            part,
                                        ),
                                        Source::Buffer => {
                                            let layout = BufferLayout {
                                                bytes_per_row: side.into(),
                                                ..BufferLayout::default()
                                            };
                                            e.copy_from_buffer(&bytes, layout, size, &stencil, part)
                                        }
                                    }
                                    .expect("a copy");
                                    e.end_encoding();
                                }
                                let marks = [(&equal, 1, side)];
                                stencil_pass(&mut all, to, with, side, None, &marks, draws_cut);
                                for piece in &all.pieces[1..] {
                                    piece.commit().expect("a commit");
                                }
                                all.pieces[0].commit().expect("a commit");
                                for piece in &all.pieces {
                                    finished(name, piece);
                                    assert_eq!(piece.error(), None, "{name}");
                                }
                                let after = device.counters().metrics();
                                let wrong = (reds(&color, side).iter().enumerate())
                                    .filter(|&(i, &red)| {
                                        let x = i as u32 % side;
                                        let passes = match columns {
                                            true => x % 2 == 1,
                                            false => x < side / 2,
                                        };
                                        red != [0, 255][usize::from(passes)]
                                    })
                                    .count();
                                let submissions = after.submissions - before.submissions;
                                assert_eq!(submissions, 1, "{name}: one submission takes all");
                                shapes += 1;
                                if wrong > 0 {
                                    failed.push(format!(
                                        "{format:?}, {side} a side, level {} of slice {}, {writer:?}, \
                                         a copy of a {from:?}, the first passes cut {writer_cut}, the \
                                         draw's {draws_cut}: {wrong} texels",
                                        part.level, part.slice
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("{name}: {shapes} shapes of a stencil copied before a draw");
        assert!(failed.is_empty(), "{name}:\n{}", failed.join("\n"));
    });
}

/// A stencil-only pass on a smaller mip must leave the base level, the other
/// slice and every depth texel intact. Reuse each level with a different clear.
#[test]
fn a_stencil_only_pass_keeps_the_other_levels_slices_and_depths() {
    use crate::tests::draw::on_device::bytes_of;
    use crate::BlitOption::{DepthFromDepthStencil as Depth, StencilFromDepthStencil as Stencil};
    each_device(|name, _, device| {
        let mut d = TextureDescriptor::new(
            TextureType::Type2DArray,
            PixelFormat::Depth32FloatStencil8,
            128,
            128,
        );
        d.array_length = 2;
        d.mipmap_level_count = 3;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Private;
        let target = device
            .new_texture_for_views(&d)
            .expect("a combined texture");
        let queue = device.new_command_queue(2).expect("a queue");
        let mut buffers = Buffers::sized(&device, 2 << 20);
        let parts = || (0..3).flat_map(|level| (0..2).map(move |slice| (level, slice)));
        let tag = |level: u32, slice: u32| 2 * level + slice + 1;
        for offset in [0, 16] {
            let cb = queue.command_buffer().expect("a command buffer");
            for (level, slice) in parts() {
                if offset == 0 {
                    let mut p = crate::RenderPassDescriptor::default();
                    let z = &mut p.depth_attachment;
                    z.texture = Some(target.clone());
                    z.level = level;
                    z.slice = slice;
                    z.load_action = LoadAction::Clear;
                    z.store_action = StoreAction::Store;
                    z.clear_depth = f64::from(tag(level, slice)) / 8.0;
                    cb.render_command_encoder(&p)
                        .expect("the depth")
                        .end_encoding();
                }
                let mut p = crate::RenderPassDescriptor::default();
                let s = &mut p.stencil_attachment;
                s.texture = Some(target.clone());
                s.level = level;
                s.slice = slice;
                s.load_action = LoadAction::Clear;
                s.store_action = StoreAction::Store;
                s.clear_stencil = offset + tag(level, slice);
                cb.render_command_encoder(&p)
                    .expect("the stencil")
                    .end_encoding();
            }
            let mut read = cb.blit_command_encoder().expect("a blit");
            let mut checks = Vec::new();
            for (level, slice) in parts() {
                let side = 128_u32 >> level;
                let place = TexturePlace {
                    level,
                    slice,
                    ..TexturePlace::default()
                };
                let n = tag(level, slice);
                let depth = (n as f32 / 8.0).to_le_bytes().to_vec();
                for (option, bytes) in [(Stencil, vec![(offset + n) as u8]), (Depth, depth)] {
                    let row = bytes.len() * side as usize;
                    let len = row * side as usize;
                    let out = buffers.of(&device, &vec![0xee; len]);
                    let layout = BufferLayout {
                        offset: 0,
                        bytes_per_row: row as u64,
                        bytes_per_image: len as u64,
                    };
                    read.copy_from_texture_to_buffer_with_options(
                        &target,
                        place,
                        [side, side, 1],
                        &out,
                        layout,
                        option,
                    )
                    .expect("a readback");
                    checks.push((out, bytes, level, slice, option, len));
                }
            }
            read.end_encoding();
            ran(name, &cb);
            for (out, expected, level, slice, option, len) in checks {
                let bytes = bytes_of(&out);
                assert_eq!(bytes.len(), len);
                assert!(
                    bytes.chunks_exact(expected.len()).all(|v| v == expected),
                    "{name} {level} {slice} {option:?}"
                );
            }
        }
        println!("{name}: two complete readbacks of three levels and two slices");
    });
}
