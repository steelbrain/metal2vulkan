//! Where an encoder's indexed strips restart (`RenderCommandEncoder::set_primitive_restart`), under
//! a device cfg on every device of the cfg's kind, with `VK_EXT_primitive_restart_index` where the
//! device has it and on a view of it without. The owned fixture `engine/primitive_restart.ll`
//! places a vertex by the low four bits of its index, so the all-ones indices are vertices too, and
//! each band of a target is held, pixel by pixel, to the triangles the strip's rule gives.
//!
//! - At the all-ones index, at an index of each index type, at one past 16 bits, at none, and lists,
//!   which never restart, direct and by an indirect draw. A device without the extension refuses an
//!   index of the type's own, the encoder as it was, and takes every other row.
//! - One encoder that sets one restart after another over one index buffer, an execution of an
//!   indirect command buffer between two draws of one restart index, a pass cut into another command
//!   buffer, and the next encoder, which starts at the all-ones index: every draw restarts by what
//!   is set at it, and the command buffer records an index where a bind took the last one away and
//!   where it changes.
//! - An encoder that sets nothing, or only the all-ones index, records none.
//! - Commands of an indirect command buffer restart at the all-ones index under an index of the
//!   encoder's and under no restart, by generated commands and as draws over their records.

use crate::tests::command::on_device::{each_device_and_without, ran, Without};
use crate::tests::draw::on_device::{library, pass, state, texels_of, Buffers};
use crate::tests::indirect::on_device::{commands, descriptor, each_form, ok};
use crate::{
    Buffer, ColorAttachmentDescriptor, CommandBuffer, Device, DrawKind, Error, FunctionDescriptor,
    Gap, IndexBuffer, IndexType, LoadAction, PassCut, PixelFormat, PrimitiveRestart, PrimitiveType,
    RenderCommandEncoder, RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage,
    StageSource, StorageMode, Texture, TextureDescriptor, TextureType, TextureUsage, Viewport,
};
use metal2vulkan_devtools::engine_dir;
use IndexType::{UInt16, UInt32};
use PrimitiveRestart::{AllOnes, Index, Never};

/// A band's sides: the fixture's target.
const WIDE: u32 = 32;
const HIGH: u32 = 8;
/// The bands of the target, one a draw.
const BANDS: u32 = 10;
const STRIP: PrimitiveType = PrimitiveType::TriangleStrip;
const LIST: PrimitiveType = PrimitiveType::Triangle;

/// A strip over blocks 0 to 3.
const PLACES: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// A strip over the third block and half of the first, the all-ones index of 16 bits between.
const ONES: &[u32] = &[4, 5, 6, 7, 0xffff, 0, 1, 2];
/// As [`ONES`], in 32 bits.
const WIDE_ONES: &[u32] = &[4, 5, 6, 7, u32::MAX, 0, 1, 2];

/// The pixels, row by row, that `indices` cover of a band, a strip restarting at `restart`: `None`
/// where a pixel's centre lies on an edge of a triangle and in no other one, which the rules of
/// ties decide.
fn covered(kind: PrimitiveType, indices: &[u32], restart: Option<u32>) -> Vec<Option<bool>> {
    // In half pixels, y down.
    let corner = |index: u32| {
        let place = i64::from(index & 15);
        [8 * (place / 2), if place % 2 == 0 { 0 } else { 16 }]
    };
    let triangles: Vec<[u32; 3]> = match kind {
        LIST => indices.as_chunks::<3>().0.to_vec(),
        _ => (indices.split(|&index| Some(index) == restart))
            .flat_map(|strip| strip.windows(3).map(|t| [t[0], t[1], t[2]]))
            .collect(),
    };
    (0..i64::from(WIDE * HIGH))
        .map(|at| {
            let [x, y] = [at % i64::from(WIDE), at / i64::from(WIDE)].map(|v| 2 * v + 1);
            let sides = triangles.iter().filter_map(|t| {
                let [a, b, c] = t.map(corner);
                let side = |[ax, ay]: [i64; 2], [bx, by]: [i64; 2]| {
                    (bx - ax) * (y - ay) - (by - ay) * (x - ax)
                };
                let sides = [side(a, b), side(b, c), side(c, a)];
                let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                let sides = sides.map(|side| side * area.signum());
                (area != 0 && sides.iter().all(|&side| side >= 0))
                    .then(|| sides.iter().all(|&side| side > 0))
            });
            let sides: Vec<bool> = sides.collect();
            match sides.contains(&true) {
                true => Some(true),
                false if sides.is_empty() => Some(false),
                false => None,
            }
        })
        .collect()
}

struct Rig {
    state: RenderPipelineState,
    color: Texture,
    buffers: Buffers,
}

impl Rig {
    fn new(name: &str, device: &Device) -> Rig {
        let library = library(&engine_dir().join("primitive_restart.ll"));
        let stage = |function| {
            let function = library.function(function).expect("the function");
            StageSource::Function(FunctionDescriptor::new(function))
        };
        let mut d = RenderPipelineDescriptor::new(stage("primitive_restart_place"));
        d.fragment = Some(stage("primitive_restart_shade"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.support_indirect_command_buffers = true;
        let mut t = TextureDescriptor::new(
            TextureType::Type2D,
            PixelFormat::RGBA32Uint,
            WIDE,
            HIGH * BANDS,
        );
        t.usage = TextureUsage::RENDER_TARGET;
        t.storage_mode = StorageMode::Shared;
        Rig {
            state: state(name, device, &d),
            color: ok(name, device.new_texture_for_views(&t)),
            buffers: Buffers::new(device),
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
        let texels = texels_of(&self.color, 0, 0, (WIDE * HIGH * BANDS * 16) as usize);
        let band = &texels[(band * WIDE * HIGH * 16) as usize..][..(WIDE * HIGH * 16) as usize];
        let drawn: Vec<bool> = band.chunks(16).map(|texel| texel[0] != 0).collect();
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

/// The viewport of `band`.
fn into_band(name: &str, e: &mut RenderCommandEncoder, band: u32) {
    let viewport = Viewport {
        origin_x: 0.0,
        origin_y: f64::from(band * HIGH),
        width: f64::from(WIDE),
        height: f64::from(HIGH),
        znear: 0.0,
        zfar: 1.0,
    };
    ok(name, e.set_viewport(viewport));
}

fn refused(result: Result<(), Error>) -> bool {
    let kind = DrawKind::PrimitiveRestartIndex;
    matches!(result, Err(Error::Unsupported(Gap::Draw { kind: k })) if k == kind)
}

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
        let queue = device.new_command_queue(4).expect("a queue");
        let (mut drew, mut none) = (0, 0);
        for (restart, kind, index_type, indices, at) in rows {
            let what = format!("{name}: {restart:?}, {kind:?} of {index_type:?} {indices:x?}");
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
                into_band(name, &mut e, band);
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
            into_band(name, e, band);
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
        into_band(name, &mut e, 6);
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
                into_band(name, &mut e, at);
                ok(name, e.execute_commands_in_buffer(&commands, at..at + 1));
            }
            // A strip of the encoder's own after them.
            into_band(name, &mut e, 2);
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
                AllOnes => Some(0xffff),
                Index(at) => Some(at),
                Never => None,
            };
            let what = format!("{name}: {restart:?}: the encoder's strip");
            rig.holds(&what, 2, STRIP, ONES, own);
            println!("primitive_restart: {name}: commands restart at all ones under {restart:?}");
        }
    });
}
