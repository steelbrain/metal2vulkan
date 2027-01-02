//! Where an encoder's indexed strips and lists restart (`RenderCommandEncoder::set_primitive_restart`), under
//! a device cfg on every device of the cfg's kind, with `VK_EXT_primitive_restart_index` where the
//! device has it and on a view of it without, and so with
//! `VK_EXT_primitive_topology_list_restart`. The owned fixture `engine/primitive_restart.ll`
//! places a vertex by the low four bits of its index, so the all-ones indices are vertices too, and
//! each band of a target is held, pixel by pixel, to the primitives the restart's rule gives.
//!
//! - At the all-ones index, at an index of each index type, at one past 16 bits, at none, and lists,
//!   which restart under none of these, direct and by an indirect draw. A device without the extension refuses an
//!   index of the type's own, the encoder as it was, and takes every other row.
//! - One encoder that sets one restart after another over one index buffer, an execution of an
//!   indirect command buffer between two draws of one restart index, a pass cut into another command
//!   buffer, and the next encoder, which starts at the all-ones index: every draw restarts by what
//!   is set at it, and the command buffer records an index where a bind took the last one away and
//!   where it changes.
//! - Under an index for lists too: lists of triangles, of lines and of points, and strips, of each
//!   index type, direct and by an indirect draw, one after another in one encoder, the index at a
//!   primitive's start, middle and end and before an incomplete last one. A device without the
//!   extension refuses it, the encoder as it was.
//! - One encoder that draws lists and strips in turn under it and under the other restarts, round a
//!   command whose list does not restart, a pass cut and the next encoder.
//! - An encoder that sets nothing, or only the all-ones index, records none.
//! - Commands of an indirect command buffer restart at the all-ones index under an index of the
//!   encoder's and under no restart, by generated commands and as draws over their records.
//! - The lists of an indirect command buffer that is executed first in its command buffer, behind
//!   one of the same submission that ended with a strip, restart nowhere: neither at index 0 nor at
//!   an all-ones index of 16 bits, whatever index buffer the strip read, if any. Nor do they behind a
//!   strip of the commands, or without indices.

use crate::floor::DriverBug;
use crate::tests::command::on_device::{each_device_and_without, finished, ran, Without, BODY_RUN};
use crate::tests::draw::on_device::{library, pass, state, texels_of, Buffers};
use crate::tests::indirect::on_device::{commands, descriptor, each_form, ok};
use crate::{
    Buffer, ColorAttachmentDescriptor, CommandBuffer, Device, DrawKind, Error, FunctionDescriptor,
    Gap, IndexBuffer, IndexType, IndirectCommandType, Instance, LoadAction, PassCut, PixelFormat,
    PrimitiveRestart, PrimitiveType, RenderCommandEncoder, RenderPipelineDescriptor,
    RenderPipelineState, Resource, ResourceUsage, StageSource, StorageMode, Texture,
    TextureDescriptor, TextureType, TextureUsage, Viewport,
};
use metal2vulkan::metal::PrimitiveTopologyClass;
use metal2vulkan_devtools::engine_dir;
use IndexType::{UInt16, UInt32};
use PrimitiveRestart::{AllOnes, AllOnesInLists, Index, IndexInLists, Never};

/// A band's sides: the fixture's target.
const WIDE: u32 = 32;
const HIGH: u32 = 8;
/// The bands of the target, one a draw.
const BANDS: u32 = 10;
const STRIP: PrimitiveType = PrimitiveType::TriangleStrip;
const LIST: PrimitiveType = PrimitiveType::Triangle;
const LINES: PrimitiveType = PrimitiveType::Line;
const POINTS: PrimitiveType = PrimitiveType::Point;

/// A strip over blocks 0 to 3.
const PLACES: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// A strip over the third block and half of the first, the all-ones index of 16 bits between.
const ONES: &[u32] = &[4, 5, 6, 7, 0xffff, 0, 1, 2];
/// As [`ONES`], in 32 bits.
const WIDE_ONES: &[u32] = &[4, 5, 6, 7, u32::MAX, 0, 1, 2];

/// The primitives of `kind` that `indices` make, restarting at `restart`: a run between two of it is
/// cut into whole primitives, and what is left of a list's last one is dropped.
fn primitives(kind: PrimitiveType, indices: &[u32], restart: Option<u32>) -> Vec<Vec<u32>> {
    /// `run` cut into whole primitives of `N` indices.
    fn whole<const N: usize>(run: &[u32]) -> Vec<Vec<u32>> {
        let (whole, _) = run.as_chunks::<N>();
        whole.iter().map(|primitive| primitive.to_vec()).collect()
    }
    let runs = indices.split(|&index| Some(index) == restart);
    runs.flat_map(|run| match kind {
        POINTS => whole::<1>(run),
        LINES => whole::<2>(run),
        LIST => whole::<3>(run),
        PrimitiveType::LineStrip => run.windows(2).map(<[u32]>::to_vec).collect(),
        STRIP => run.windows(3).map(<[u32]>::to_vec).collect(),
    })
    .collect()
}

/// Whether `primitive` covers the pixel at `x` and `y` of its band: `None` where the rules of ties
/// decide it, or a line's end, or a line askew within the pixels it spans. A triangle's places are a
/// pixel's corners, a line's and a point's a pixel's centre ([`into_band`]), each at the place before
/// its index ([`base_vertex`]).
fn covers(primitive: &[u32], [x, y]: [i64; 2]) -> Option<bool> {
    let before = u32::from(primitive.len() < 3);
    let place = |index: &u32| {
        let place = i64::from(index.wrapping_sub(before) & 15);
        [4 * (place / 2), place % 2]
    };
    match primitive {
        [point] => {
            let [column, low] = place(point);
            Some([x, y] == [column, 7 * low])
        }
        [a, b] => {
            let [[ax, ay], [bx, by]] = [a, b].map(|end| {
                let [column, low] = place(end);
                [column, 7 * low]
            });
            let within = |at: i64, a: i64, b: i64| a.min(b) <= at && at <= a.max(b);
            let end = [x, y] == [ax, ay] || [x, y] == [bx, by];
            match within(x, ax, bx) && within(y, ay, by) {
                true if end || (ax != bx && ay != by) => None,
                inside => Some(inside),
            }
        }
        corners => {
            // In half pixels, y down.
            let [x, y] = [2 * x + 1, 2 * y + 1];
            let corners: Vec<[i64; 2]> = (corners.iter())
                .map(|corner| {
                    let [column, low] = place(corner);
                    [2 * column, 16 * low]
                })
                .collect();
            let side = |[ax, ay]: [i64; 2], [bx, by]: [i64; 2], [x, y]: [i64; 2]| {
                (bx - ax) * (y - ay) - (by - ay) * (x - ax)
            };
            let [a, b, c] = [corners[0], corners[1], corners[2]];
            let area = side(a, b, c).signum();
            let sides = [side(a, b, [x, y]), side(b, c, [x, y]), side(c, a, [x, y])];
            let least = sides.map(|side| side * area).into_iter().min();
            match least {
                _ if area == 0 => Some(false),
                Some(0) => None,
                least => Some(least > Some(0)),
            }
        }
    }
}

/// The pixels, row by row, that `indices` cover of a band, restarting at `restart`: `None` where
/// the pixel lies in no primitive for sure and [`covers`] does not say of one.
fn covered(kind: PrimitiveType, indices: &[u32], restart: Option<u32>) -> Vec<Option<bool>> {
    let primitives = primitives(kind, indices, restart);
    (0..i64::from(WIDE * HIGH))
        .map(|at| {
            let pixel = [at % i64::from(WIDE), at / i64::from(WIDE)];
            let each = primitives.iter().map(|primitive| covers(primitive, pixel));
            let each: Vec<Option<bool>> = each.collect();
            match each.contains(&Some(true)) {
                true => Some(true),
                false if each.contains(&None) => None,
                false => Some(false),
            }
        })
        .collect()
}

struct Rig {
    state: RenderPipelineState,
    /// `state` of the point class, under which a point is 1 pixel wide.
    points: RenderPipelineState,
    color: Texture,
    bands: u32,
    buffers: Buffers,
}

impl Rig {
    fn new(name: &str, device: &Device) -> Rig {
        Rig::of(name, device, BANDS)
    }

    /// A rig whose target has `bands`.
    fn of(name: &str, device: &Device, bands: u32) -> Rig {
        let library = library(&engine_dir().join("primitive_restart.ll"));
        let stage = |function| {
            let function = library.function(function).expect("the function");
            StageSource::Function(FunctionDescriptor::new(function))
        };
        let mut d = RenderPipelineDescriptor::new(stage("primitive_restart_place"));
        d.fragment = Some(stage("primitive_restart_shade"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.support_indirect_command_buffers = true;
        let mut points = d.clone();
        points.input_primitive_topology = PrimitiveTopologyClass::Point;
        let mut t = TextureDescriptor::new(
            TextureType::Type2D,
            PixelFormat::RGBA32Uint,
            WIDE,
            HIGH * bands,
        );
        t.usage = TextureUsage::RENDER_TARGET;
        t.storage_mode = StorageMode::Shared;
        Rig {
            state: state(name, device, &d),
            points: state(name, device, &points),
            color: ok(name, device.new_texture_for_views(&t)),
            bands,
            buffers: Buffers::sized(device, 1 << 18),
        }
    }

    /// A buffer of `indices` in `index_type`.
    fn indices(&mut self, device: &Device, index_type: IndexType, indices: &[u32]) -> Buffer {
        let bytes: Vec<u8> = (indices.iter())
            .flat_map(|index| match index_type {
                UInt16 => index.to_le_bytes()[..2].to_vec(),
                UInt32 => index.to_le_bytes().to_vec(),
            })
            .collect();
        self.buffers.of(device, &bytes)
    }

    /// An encoder that draws into the target, cleared where `clear`.
    fn encoder(&self, name: &str, into: &CommandBuffer, clear: bool) -> RenderCommandEncoder {
        let mut d = pass(&self.color, None);
        if !clear {
            d.color_attachments[0].load_action = LoadAction::Load;
        }
        let mut e = ok(name, into.render_command_encoder(&d));
        ok(name, e.set_render_pipeline_state(&self.state));
        e
    }

    /// The first word of each texel of `band`: one more than the place its triangle's first vertex
    /// has, or 0.
    fn places(&self, band: u32) -> Vec<u8> {
        let whole = WIDE * HIGH * self.bands * 16;
        let texels = texels_of(&self.color, 0, 0, whole as usize);
        let band = &texels[(band * WIDE * HIGH * 16) as usize..][..(WIDE * HIGH * 16) as usize];
        band.chunks(16).map(|texel| texel[0]).collect()
    }

    /// `band` covers what `indices` of `kind` do where strips restart at `restart`.
    #[track_caller]
    fn holds(
        &self,
        what: &str,
        band: u32,
        kind: PrimitiveType,
        indices: &[u32],
        restart: Option<u32>,
    ) {
        let drawn: Vec<bool> = (self.places(band).iter())
            .map(|&place| place != 0)
            .collect();
        let wanted = covered(kind, indices, restart);
        assert!(wanted.contains(&Some(true)), "{what}: covers pixels");
        let map = |at: usize| {
            let row = &drawn[at..at + WIDE as usize];
            row.iter().map(|&on| if on { '#' } else { '.' }).collect()
        };
        let maps: Vec<String> = (0..drawn.len()).step_by(WIDE as usize).map(map).collect();
        for (at, (drawn, wanted)) in drawn.iter().zip(&wanted).enumerate() {
            assert!(
                wanted.is_none_or(|wanted| wanted == *drawn),
                "{what}: restart at {restart:?}: pixel {at}:\n{}",
                maps.join("\n")
            );
        }
    }
}

/// The base vertex of a draw of `kind`: one back for lines and points, whose odd indices, an all-ones
/// one among them, are then on the band's first row. The places of the last row lie on the
/// viewport's far edge, whose pixels an Intel GPU does not draw.
fn base_vertex(kind: PrimitiveType) -> i32 {
    match kind {
        LIST | STRIP => 0,
        LINES | POINTS | PrimitiveType::LineStrip => -1,
    }
}

/// The viewport of `band` for a draw of `kind`: the fixture's places on corners of pixels, or, for
/// lines and points, a sixteenth of a pixel off the centres of the band's first and last rows.
fn into_band(name: &str, e: &mut RenderCommandEncoder, band: u32, kind: PrimitiveType) {
    let (past, height) = match kind {
        LIST | STRIP => (0.0, f64::from(HIGH)),
        LINES | POINTS | PrimitiveType::LineStrip => (7.0 / 16.0, f64::from(HIGH) - 7.0 / 8.0),
    };
    let viewport = Viewport {
        origin_x: past,
        origin_y: f64::from(band * HIGH) + past,
        width: f64::from(WIDE),
        height,
        znear: 0.0,
        zfar: 1.0,
    };
    ok(name, e.set_viewport(viewport));
}

fn refused_as(result: Result<(), Error>, kind: DrawKind) -> bool {
    matches!(result, Err(Error::Unsupported(Gap::Draw { kind: k })) if k == kind)
}

fn refused(result: Result<(), Error>) -> bool {
    refused_as(result, DrawKind::PrimitiveRestartIndex)
}

/// Where KosmicKrisp (Mesa 26.3.1, on an Apple M3 Max) runs, told by its driver-bug row, a strip of
/// 32-bit indices restarts at all ones under no restart too, as every strip of the Metal below it
/// does: held to that, as docs/runtime/RENDER-ENCODER-GAPS.md says of it.
#[test]
fn every_device_restarts_a_strip_at_the_index_set() {
    /// What is set, a draw's kind and indices, and the index its strip restarts at.
    type Row = (
        PrimitiveRestart,
        PrimitiveType,
        IndexType,
        &'static [u32],
        Option<u32>,
    );
    let rows: [Row; 20] = [
        (AllOnes, STRIP, UInt16, PLACES, None),
        (AllOnes, STRIP, UInt16, ONES, Some(0xffff)),
        (AllOnes, STRIP, UInt32, WIDE_ONES, Some(u32::MAX)),
        (AllOnes, STRIP, UInt32, ONES, None),
        (Index(3), STRIP, UInt16, PLACES, Some(3)),
        (Index(3), STRIP, UInt32, PLACES, Some(3)),
        // The all-ones index is a vertex.
        (Index(9), STRIP, UInt16, ONES, None),
        (Index(9), STRIP, UInt32, WIDE_ONES, None),
        // Past 16 bits: the least of it and all ones.
        (Index(0x1_0003), STRIP, UInt16, PLACES, None),
        (Index(0x1_0003), STRIP, UInt16, ONES, Some(0xffff)),
        (Index(0xffff), STRIP, UInt16, ONES, Some(0xffff)),
        (Index(0xffff), STRIP, UInt32, ONES, Some(0xffff)),
        (Index(u32::MAX), STRIP, UInt32, WIDE_ONES, Some(u32::MAX)),
        (Never, STRIP, UInt16, PLACES, None),
        (Never, STRIP, UInt16, ONES, None),
        (Never, STRIP, UInt32, WIDE_ONES, None),
        // Lists do not restart.
        (Index(3), LIST, UInt16, PLACES, None),
        (Index(3), LIST, UInt32, PLACES, None),
        (AllOnes, LIST, UInt16, ONES, None),
        (Never, LIST, UInt16, ONES, None),
    ];
    each_device_and_without(Without::RestartIndex, |name, _, device| {
        let mut rig = Rig::new(name, &device);
        let takes = device.supports_primitive_restart_index();
        assert_eq!(takes, device.core().capabilities.primitive_restart_index);
        let bugs = &device.core().capabilities.driver_bugs;
        let kosmickrisp = bugs.contains(&DriverBug::IndirectPatchInstances);
        let queue = device.new_command_queue(4).expect("a queue");
        let (mut drew, mut none) = (0, 0);
        for (restart, kind, index_type, indices, at) in rows {
            let what = format!("{name}: {restart:?}, {kind:?} of {index_type:?} {indices:x?}");
            let at = match (kosmickrisp && restart == Never, kind, index_type) {
                (true, STRIP, UInt32) => Some(u32::MAX),
                _ => at,
            };
            let count = indices.len() as u32;
            let buffer = rig.indices(&device, index_type, indices);
            let of = IndexBuffer {
                buffer: &buffer,
                offset: 0,
                index_type,
            };
            let arguments: Vec<u8> = [count, 1, 0, 0, 0].map(u32::to_le_bytes).concat();
            let arguments = rig.buffers.of(&device, &arguments);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = rig.encoder(name, &command_buffer, true);
            let own = restart.own(index_type).is_some() && kind == STRIP;
            let set = e.set_primitive_restart(restart);
            let refuses = !takes && restart.own(UInt16).is_some();
            assert_eq!(refused(set), refuses, "{what}: set");
            for band in 0..2 {
                into_band(name, &mut e, band, kind);
                let drawn = match band {
                    0 => e.draw_indexed_primitives(kind, count, of, 1, 0, 0),
                    _ => e.draw_indexed_primitives_indirect(kind, of, &arguments, 0),
                };
                let refuses = !takes && own && !refuses;
                assert_eq!(refused(drawn), refuses, "{what}: draw {band}");
                if refuses {
                    // The encoder is as it was, and draws on.
                    ok(name, e.set_primitive_restart(AllOnes));
                    ok(name, e.draw_indexed_primitives(kind, count, of, 1, 0, 0));
                    ok(name, e.set_primitive_restart(restart));
                }
            }
            e.end_encoding();
            let recorded = command_buffer.restarts_for_test();
            ran(name, &command_buffer);
            // One bind, and one index after it, for both draws.
            let own = restart.own(index_type).filter(|_| own && takes);
            assert_eq!(recorded, Vec::from_iter(own), "{what}: recorded");
            let (at, indirect) = match (takes, restart.own(index_type)) {
                (false, Some(_)) if kind == STRIP => {
                    none += 1;
                    let ones = crate::restart::all_ones(index_type);
                    (Some(ones), "in a refused one's place")
                }
                _ => {
                    drew += 1;
                    (at, "indirect")
                }
            };
            rig.holds(&format!("{what}: direct"), 0, kind, indices, at);
            rig.holds(&format!("{what}: {indirect}"), 1, kind, indices, at);
        }
        println!("primitive_restart: {name}: {drew} rows drawn, {none} refused, index {takes}");
    });
}

#[test]
fn every_device_restarts_each_draw_by_what_is_set_at_it() {
    each_device_and_without(Without::RestartIndex, |name, _, device| {
        if !device.supports_primitive_restart_index() {
            // Held by the refusals of `every_device_restarts_a_strip_at_the_index_set`.
            crate::tests::skips::other_form(name, "no VK_EXT_primitive_restart_index");
            return;
        }
        let mut rig = Rig::new(name, &device);
        let buffer = rig.indices(&device, UInt16, ONES);
        let of = IndexBuffer {
            buffer: &buffer,
            offset: 0,
            index_type: UInt16,
        };
        let count = ONES.len() as u32;
        let executed = commands(name, &device, &descriptor(0, 0), 1);
        if let Some(commands) = &executed {
            let command = ok(name, commands.indirect_render_command(0));
            let encoded = command.draw_indexed_primitives(STRIP, count, of, 1, 0, 0);
            ok(name, encoded);
        }
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut e = rig.encoder(name, &command_buffer, true);
        let draw = |e: &mut RenderCommandEncoder, band, restart: Option<PrimitiveRestart>| {
            into_band(name, e, band, STRIP);
            if let Some(restart) = restart {
                ok(name, e.set_primitive_restart(restart));
            }
            let drawn = e.draw_indexed_primitives(STRIP, count, of, 1, 0, 0);
            ok(name, drawn);
        };
        draw(&mut e, 0, None);
        draw(&mut e, 1, Some(Index(7)));
        draw(&mut e, 2, Some(AllOnes));
        draw(&mut e, 3, Some(Index(7)));
        // Set and set back between two draws: nothing to record.
        ok(name, e.set_primitive_restart(Never));
        draw(&mut e, 4, Some(Index(7)));
        draw(&mut e, 5, Some(Index(6)));
        // The command's strip restarts at all ones, and leaves the encoder's restart.
        into_band(name, &mut e, 6, STRIP);
        if let Some(commands) = &executed {
            let read = ResourceUsage::READ;
            ok(name, e.use_resource(Resource::Buffer(&buffer), read));
            ok(name, e.execute_commands_in_buffer(commands, 0..1));
        }
        draw(&mut e, 7, None);
        // The rest of the pass in another command buffer.
        let first = command_buffer;
        let second = queue.command_buffer().expect("a command buffer");
        assert_eq!(ok(name, e.continue_in(&second)), PassCut::Cut, "{name}");
        draw(&mut e, 8, None);
        e.end_encoding();
        let mut e = rig.encoder(name, &second, false);
        draw(&mut e, 9, None);
        e.end_encoding();
        let recorded = [&first, &second].map(|held| held.restarts_for_test());
        ran(name, &first);
        ran(name, &second);
        println!("primitive_restart: {name}: restart indices recorded {recorded:?}");
        for (band, at) in [
            (0, 0xffff),
            (1, 7),
            (2, 0xffff),
            (3, 7),
            (4, 7),
            (5, 6),
            (6, 0xffff),
            (7, 6),
            (8, 6),
            (9, 0xffff),
        ] {
            if band != 6 || executed.is_some() {
                let what = format!("{name}: draw {band}");
                rig.holds(&what, band, STRIP, ONES, Some(at));
            }
        }
        // The execution binds index buffers of its own, so the draw after it sets the index again.
        let after: &[u32] = if executed.is_some() { &[6] } else { &[] };
        assert_eq!(recorded[0], [&[7, 7, 6], after].concat(), "{name}");
        assert_eq!(recorded[1], [6], "{name}");
    });
}

#[test]
fn every_device_executes_strips_that_restart_at_all_ones() {
    each_form(|name, _, device| {
        let mut rig = Rig::new(name, &device);
        let narrow = rig.indices(&device, UInt16, ONES);
        let wide = rig.indices(&device, UInt32, WIDE_ONES);
        let Some(commands) = commands(name, &device, &descriptor(0, 0), 2) else {
            return;
        };
        let strips = [(&narrow, UInt16, ONES), (&wide, UInt32, WIDE_ONES)];
        for (at, (buffer, index_type, indices)) in (0..).zip(strips) {
            let of = IndexBuffer {
                buffer,
                offset: 0,
                index_type,
            };
            let command = ok(name, commands.indirect_render_command(at));
            let count = indices.len() as u32;
            let encoded = command.draw_indexed_primitives(STRIP, count, of, 1, 0, 0);
            ok(name, encoded);
        }
        let restarts = match device.supports_primitive_restart_index() {
            true => &[AllOnes, Never, Index(7), Index(9)][..],
            false => &[AllOnes, Never],
        };
        let queue = device.new_command_queue(4).expect("a queue");
        for &restart in restarts {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = rig.encoder(name, &command_buffer, true);
            ok(name, e.set_primitive_restart(restart));
            for buffer in [&narrow, &wide] {
                let read = ResourceUsage::READ;
                ok(name, e.use_resource(Resource::Buffer(buffer), read));
            }
            for at in 0..2 {
                into_band(name, &mut e, at, STRIP);
                ok(name, e.execute_commands_in_buffer(&commands, at..at + 1));
            }
            // A strip of the encoder's own after them.
            into_band(name, &mut e, 2, STRIP);
            let of = IndexBuffer {
                buffer: &narrow,
                offset: 0,
                index_type: UInt16,
            };
            let count = ONES.len() as u32;
            ok(name, e.draw_indexed_primitives(STRIP, count, of, 1, 0, 0));
            e.end_encoding();
            ran(name, &command_buffer);
            for (at, (_, index_type, indices)) in (0..).zip(strips) {
                let ones = crate::restart::all_ones(index_type);
                let what = format!("{name}: {restart:?}: a command of {index_type:?}");
                rig.holds(&what, at, STRIP, indices, Some(ones));
            }
            let own = match restart {
                AllOnes | AllOnesInLists => Some(0xffff),
                Index(at) | IndexInLists(at) => Some(at),
                Never => None,
            };
            let what = format!("{name}: {restart:?}: the encoder's strip");
            rig.holds(&what, 2, STRIP, ONES, own);
            println!("primitive_restart: {name}: commands restart at all ones under {restart:?}");
        }
    });
}

/// The vertices of a list without indices that has more than an index of 16 bits counts. The last
/// triangle's first is vertex 0xffff.
const PAST: u32 = 0x1_0002;

/// Command buffers committed close together go in one submission, and what one leaves set reaches
/// the next where a driver takes a command buffer to begin with a state of its own: RADV (Mesa
/// 26.3.2) from GFX11 on, of whether draws restart and at which index.
#[test]
fn every_device_executes_whole_lists_behind_a_strip_of_the_same_submission() {
    /// The encoder's index, and commands, in order, each executed (true) or drawn outside the
    /// commands: 0 and 1 are the lists, 2 a strip and 3 a list without indices.
    type Behind = (PrimitiveRestart, &'static [(usize, bool)]);
    let behinds: [Behind; 6] = [
        (
            AllOnes,
            &[(0, true), (1, true), (0, false), (1, true), (0, false)],
        ),
        (
            AllOnes,
            &[(1, true), (0, true), (1, false), (0, true), (1, false)],
        ),
        (AllOnes, &[(2, true), (0, true), (1, true)]),
        (AllOnes, &[(3, true), (0, true), (3, false)]),
        // No list restarts at the index of its encoder's strips.
        (Index(0), &[(0, false), (1, false), (0, true)]),
        (Index(0), &[(0, true), (0, false), (1, false)]),
    ];
    each_form(|name, _, device| {
        let mut rig = Rig::new(name, &device);
        let wide = rig.indices(&device, UInt32, WIDE_ONES);
        let draws: [(PrimitiveType, &[u32]); 3] = [
            (LIST, &[0, 1, 2, 4, 5, 6]),
            (LIST, &[4, 5, 0xffff, 8, 10, 11]),
            (STRIP, ONES),
        ];
        let mut d = descriptor(0, 0);
        d.command_types = IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
        let Some(commands) = commands(name, &device, &d, 4) else {
            return;
        };
        let read = draws.map(|(_, indices)| rig.indices(&device, UInt16, indices));
        for (at, ((kind, indices), buffer)) in (0..).zip(draws.iter().zip(&read)) {
            let of = IndexBuffer {
                buffer,
                offset: 0,
                index_type: UInt16,
            };
            let command = ok(name, commands.indirect_render_command(at));
            let encoded = command.draw_indexed_primitives(*kind, indices.len() as u32, of, 1, 0, 0);
            ok(name, encoded);
        }
        let command = ok(name, commands.indirect_render_command(3));
        ok(name, command.draw_primitives(LIST, 0, PAST, 1, 0));
        let core = device.core();
        let queue = device.new_command_queue(4).expect("a queue");
        for left in [None, Some((&read[2], UInt16)), Some((&wide, UInt32))] {
            for (row, (restart, behinds)) in behinds.iter().enumerate() {
                if *restart != AllOnes && !device.supports_primitive_restart_index() {
                    continue;
                }
                let ahead = queue.command_buffer().expect("a command buffer");
                let mut e = rig.encoder(name, &ahead, true);
                into_band(name, &mut e, 0, STRIP);
                let drawn = match left {
                    None => e.draw_primitives(STRIP, 0, 4, 1, 0),
                    Some((buffer, index_type)) => {
                        let of = IndexBuffer {
                            buffer,
                            offset: 0,
                            index_type,
                        };
                        e.draw_indexed_primitives(STRIP, ONES.len() as u32, of, 1, 0, 0)
                    }
                };
                ok(name, drawn);
                e.end_encoding();
                let behind = queue.command_buffer().expect("a command buffer");
                let mut e = rig.encoder(name, &behind, false);
                for buffer in &read {
                    let read = ResourceUsage::READ;
                    ok(name, e.use_resource(Resource::Buffer(buffer), read));
                }
                ok(name, e.set_primitive_restart(*restart));
                for (band, &(at, executed)) in (1..).zip(*behinds) {
                    into_band(name, &mut e, band, LIST);
                    let drawn = match (executed, draws.get(at)) {
                        (true, _) => {
                            let at = at as u32;
                            e.execute_commands_in_buffer(&commands, at..at + 1)
                        }
                        (false, None) => e.draw_primitives(LIST, 0, PAST, 1, 0),
                        (false, Some(&(kind, indices))) => {
                            let of = IndexBuffer {
                                buffer: &read[at],
                                offset: 0,
                                index_type: UInt16,
                            };
                            e.draw_indexed_primitives(kind, indices.len() as u32, of, 1, 0, 0)
                        }
                    };
                    ok(name, drawn);
                }
                e.end_encoding();
                // A draw that does not restart sets no index to restart at, whatever its encoder's:
                // RADV compares that too, with 0 in a new command buffer, and would state nothing
                // for a list behind an index of 0.
                let set = behind.restarts_for_test();
                assert!(set.is_empty(), "{name}: {row}: no restart index is set");
                // A queue whose runs are short sends them together.
                ahead.queue().set_run_for_test(BODY_RUN);
                let submissions = || device.counters().metrics().submissions;
                let before = submissions();
                core.work.pause();
                ahead.commit().expect("a commit");
                behind.commit().expect("a commit");
                core.work.resume();
                for command_buffer in [&ahead, &behind] {
                    finished(name, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                }
                assert_eq!(submissions() - before, 1, "{name}: one submission");
                let left = left.map(|(_, index_type)| index_type);
                let mut past = Vec::new();
                for (band, &(at, _)) in (1..).zip(*behinds) {
                    let what = format!("{name}: a strip of {left:?}, then {row}: {at} at {band}");
                    match draws.get(at) {
                        Some(&(kind, indices)) => {
                            let restart = (kind == STRIP).then_some(0xffff);
                            rig.holds(&what, band, kind, indices, restart);
                        }
                        None => past.push(rig.places(band)),
                    }
                }
                // Each triangle leaves its first place, over those before it.
                if let [executed, drawn] = &past[..] {
                    assert_eq!(executed, drawn, "{name}: behind a strip of {left:?}");
                    assert!(drawn.contains(&16), "{name}: vertex 0xffff's triangle");
                }
            }
        }
        println!("primitive_restart: {name}: lists of commands behind a strip are whole");
    });
}

/// In [`DRAWS`], the index a draw restarts at.
const AT: u32 = 0x8000_0000;
/// Draws under an index that lists restart at too. Each covers other pixels where [`AT`] is a
/// vertex: at place 9, or at place 15, the all-ones indices'. Of a line or a point every index is odd,
/// so that every place is a high one ([`base_vertex`]).
const DRAWS: [(&str, PrimitiveType, &[u32]); 17] = [
    ("first", LIST, &[AT, 0, 1, 2, 4, 5, 6]),
    ("between two", LIST, &[0, 1, 2, AT, 4, 5, 6]),
    ("a second place", LIST, &[0, 1, 2, 4, AT, 8, 10, 11]),
    ("a third place", LIST, &[0, 1, 2, 4, 5, AT, 8, 10, 11]),
    ("before an incomplete one", LIST, &[0, 1, 2, AT, 4, 5]),
    ("a strip after lists", STRIP, &[4, 5, 6, 7, AT, 0, 1, 2]),
    ("first", LINES, &[AT, 1, 3, 5, 7]),
    ("between two", LINES, &[1, 3, AT, 5, 7]),
    ("a second place", LINES, &[1, 3, 5, AT, 11, 13]),
    ("before an incomplete one", LINES, &[1, 3, AT, 5]),
    (
        "a strip of lines",
        PrimitiveType::LineStrip,
        &[1, 3, AT, 5, 7],
    ),
    ("first", POINTS, &[AT, 3]),
    ("between two", POINTS, &[1, AT, 5]),
    ("last", POINTS, &[5, 7, AT]),
    ("twice", LIST, &[0, 1, 2, AT, AT, 4, 5, 6]),
    ("none", LIST, &[0, 1, 2, 4, 5, 6]),
    ("last", LIST, &[0, 1, 2, 4, 5, AT]),
];

/// `indices` of [`DRAWS`] with `at` for [`AT`].
fn at(indices: &[u32], at: u32) -> Vec<u32> {
    let set = |&index: &u32| if index == AT { at } else { index };
    indices.iter().map(set).collect()
}

#[test]
fn every_device_restarts_lists_at_the_index_set_for_them() {
    // What is set, the index type, the index drawn at each `AT`, and whether it restarts there.
    let sets = [
        (IndexInLists(9), UInt16, 9, true),
        (IndexInLists(9), UInt32, 9, true),
        (IndexInLists(0xffff), UInt16, 0xffff, true),
        // Past 16 bits: the least of it and all ones.
        (IndexInLists(0x1_0009), UInt16, 0xffff, true),
        (IndexInLists(0x1_0009), UInt16, 9, false),
        (IndexInLists(0xffff), UInt32, 0xffff, true),
        (IndexInLists(u32::MAX), UInt32, u32::MAX, true),
        (AllOnesInLists, UInt16, 0xffff, true),
        (AllOnesInLists, UInt32, u32::MAX, true),
        (AllOnesInLists, UInt32, 0xffff, false),
        // The all-ones index is a vertex.
        (IndexInLists(9), UInt16, 0xffff, false),
        (IndexInLists(9), UInt32, u32::MAX, false),
    ];
    let bands = 2 * DRAWS.len() as u32;
    let restarts_lists = |name: &str, _: &Instance, device: Device| {
        let mut rig = Rig::of(name, &device, bands);
        let takes = device.supports_primitive_restart_in_lists();
        let capabilities = &device.core().capabilities;
        assert_eq!(takes, capabilities.primitive_restart_in_lists, "{name}");
        // Without it, lists restart at their type's all ones alone.
        let index = device.supports_primitive_restart_index();
        let queue = device.new_command_queue(4).expect("a queue");
        let mut drew = 0;
        for (set, index_type, drawn, restarts) in sets {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = rig.encoder(name, &command_buffer, true);
            let result = e.set_primitive_restart(set);
            let refuses = match (takes, set.own(UInt16)) {
                (false, _) => Some(DrawKind::PrimitiveRestartInLists),
                (true, Some(_)) if !index => Some(DrawKind::PrimitiveRestartIndex),
                (true, _) => None,
            };
            if let Some(kind) = refuses {
                assert!(refused_as(result, kind), "{name}: {set:?}");
                // The encoder restarts where it did, its strips alone.
                let (_, kind, indices) = DRAWS[5];
                let indices = at(indices, 0xffff);
                let buffer = rig.indices(&device, UInt16, &indices);
                let of = IndexBuffer {
                    buffer: &buffer,
                    offset: 0,
                    index_type: UInt16,
                };
                let count = indices.len() as u32;
                for (band, kind) in [(0, kind), (1, LIST)] {
                    into_band(name, &mut e, band, kind);
                    ok(name, e.draw_indexed_primitives(kind, count, of, 1, 0, 0));
                }
                e.end_encoding();
                ran(name, &command_buffer);
                rig.holds(name, 0, kind, &indices, Some(0xffff));
                rig.holds(name, 1, LIST, &indices, None);
                continue;
            }
            ok(name, result);
            // An index of 32 bits that is all ones in 16 is refused at the draw.
            let late = !index && set.own(index_type).is_some();
            let held = |drawn: Result<(), Error>| match late {
                true => assert!(refused_as(drawn, DrawKind::PrimitiveRestartIndex), "{name}"),
                false => ok(name, drawn),
            };
            for (band, (_, kind, indices)) in (0..).step_by(2).zip(DRAWS) {
                let indices = at(indices, drawn);
                let count = indices.len() as u32;
                let buffer = rig.indices(&device, index_type, &indices);
                let of = IndexBuffer {
                    buffer: &buffer,
                    offset: 0,
                    index_type,
                };
                let base = base_vertex(kind);
                let arguments = [count, 1, 0, base as u32, 0].map(u32::to_le_bytes);
                let arguments = rig.buffers.of(&device, &arguments.concat());
                let state = match kind {
                    POINTS => &rig.points,
                    _ => &rig.state,
                };
                ok(name, e.set_render_pipeline_state(state));
                into_band(name, &mut e, band, kind);
                held(e.draw_indexed_primitives(kind, count, of, 1, base, 0));
                into_band(name, &mut e, band + 1, kind);
                held(e.draw_indexed_primitives_indirect(kind, of, &arguments, 0));
            }
            e.end_encoding();
            let recorded = command_buffer.restarts_for_test();
            ran(name, &command_buffer);
            if late {
                assert_eq!(recorded, [0u32; 0], "{name}: {set:?} of {index_type:?}");
                continue;
            }
            // One bind, and one index after it, for both draws of an index buffer.
            let own = set.own(index_type);
            let each = Vec::from_iter(own.into_iter().cycle().take(DRAWS.len()));
            assert_eq!(recorded, each, "{name}: {set:?} of {index_type:?}");
            for (band, (what, kind, indices)) in (0..).step_by(2).zip(DRAWS) {
                let what = format!("{name}: {set:?} of {index_type:?}: {kind:?}, {what}");
                let restart = restarts.then_some(drawn);
                let differ = |[a, b]: [&Option<bool>; 2]| a.is_some() && b.is_some() && a != b;
                let indices = at(indices, drawn);
                let [with, without] =
                    [Some(drawn), None].map(|restart| covered(kind, &indices, restart));
                let differs = with.iter().zip(&without).any(|(a, b)| differ([a, b]));
                assert_eq!(differs, indices.contains(&drawn), "{what}: the pictures");
                rig.holds(&format!("{what}: direct"), band, kind, &indices, restart);
                rig.holds(
                    &format!("{what}: indirect"),
                    band + 1,
                    kind,
                    &indices,
                    restart,
                );
                drew += 2;
            }
        }
        println!(
            "primitive_restart: {name}: {drew} draws under a value for lists, lists {takes}, index \
             {index}"
        );
    };
    each_device_and_without(Without::ListRestart, restarts_lists);
    each_device_and_without(Without::RestartIndex, restarts_lists);
}

#[test]
fn every_device_restarts_lists_under_the_value_for_them_alone() {
    each_device_and_without(Without::GeneratedCommands, |name, _, device| {
        let index = device.supports_primitive_restart_index();
        if !device.supports_primitive_restart_in_lists() || !index {
            // Held by the refusals of `every_device_restarts_lists_at_the_index_set_for_them`.
            crate::tests::skips::other_form(name, "no restart in lists at an index");
            return;
        }
        let mut rig = Rig::of(name, &device, 11);
        let list = at(DRAWS[1].2, 9);
        let strip = at(DRAWS[5].2, 9);
        let [lists, strips] = [&list, &strip].map(|of| rig.indices(&device, UInt16, of));
        let of = |buffer| IndexBuffer {
            buffer,
            offset: 0,
            index_type: UInt16,
        };
        let executed = commands(name, &device, &descriptor(0, 0), 1);
        if let Some(commands) = &executed {
            let command = ok(name, commands.indirect_render_command(0));
            let count = list.len() as u32;
            let encoded = command.draw_indexed_primitives(LIST, count, of(&lists), 1, 0, 0);
            ok(name, encoded);
        }
        // Each band's restart, set before it, its draw, and the index it restarts at.
        type Draw = (Option<PrimitiveRestart>, PrimitiveType, Option<u32>);
        const TURNS: [Draw; 11] = [
            (None, LIST, None),
            (Some(IndexInLists(9)), STRIP, Some(9)),
            (None, LIST, Some(9)),
            (Some(Index(9)), LIST, None),
            (None, STRIP, Some(9)),
            (Some(IndexInLists(9)), LIST, Some(9)),
            // The command's list, under the encoder's index.
            (None, LIST, None),
            (None, LIST, Some(9)),
            // The rest of the pass in another command buffer.
            (None, LIST, Some(9)),
            // The next encoder.
            (None, LIST, None),
            (Some(AllOnesInLists), LIST, None),
        ];
        let queue = device.new_command_queue(4).expect("a queue");
        let [first, second] = [0; 2].map(|_| queue.command_buffer().expect("a command buffer"));
        let mut e = rig.encoder(name, &first, true);
        for (band, (restart, kind, _)) in (0..).zip(TURNS) {
            match band {
                8 => assert_eq!(ok(name, e.continue_in(&second)), PassCut::Cut, "{name}"),
                9 => {
                    e.end_encoding();
                    e = rig.encoder(name, &second, false);
                }
                _ => {}
            }
            into_band(name, &mut e, band, kind);
            if let Some(restart) = restart {
                ok(name, e.set_primitive_restart(restart));
            }
            let (count, buffer) = match kind {
                STRIP => (strip.len() as u32, &strips),
                _ => (list.len() as u32, &lists),
            };
            if band != 6 {
                let drawn = e.draw_indexed_primitives(kind, count, of(buffer), 1, 0, 0);
                ok(name, drawn);
            } else if let Some(commands) = &executed {
                ok(
                    name,
                    e.use_resource(Resource::Buffer(&lists), ResourceUsage::READ),
                );
                ok(name, e.execute_commands_in_buffer(commands, 0..1));
            }
        }
        e.end_encoding();
        ran(name, &first);
        ran(name, &second);
        for (band, (restart, kind, at)) in (0..).zip(TURNS) {
            if band != 6 || executed.is_some() {
                let indices = if kind == STRIP { &strip } else { &list };
                let what = format!("{name}: draw {band}, set {restart:?}");
                rig.holds(&what, band, kind, indices, at);
            }
        }
        println!("primitive_restart: {name}: lists and strips in turn, one command's among them");
    });
}
