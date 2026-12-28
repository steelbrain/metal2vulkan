//! A draw that reads, through a texture, the depth its own pass attaches: the pass attaches it
//! read-only while its draws read it and none writes it (`crate::pass::Pass::set_still`), and ends
//! its rendering only where a draw reads what an earlier one, or the load, wrote, or writes after a
//! read. The conformance cases `attached_depth_reads` hold the values Metal answers; these hold how
//! often the rendering ends, and the reads Metal leaves open, which the runtime orders after the
//! draws and the load before them. A pass cut in two before each of its draws but the first
//! (`RenderCommandEncoder::continue_in`) holds the same colours.
//!
//! `engine/attached_depth_reads`' functions, which `llvm-as` assembles.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use super::command::on_device::{each_device_and_without, Without};
use super::draw::on_device::{floats, library, read, readable, state, Buffers, SIDE};
use crate::tests::command::on_device::ran;
use crate::{
    AttachmentReadCause, Buffer, ColorAttachmentDescriptor, CompareFunction,
    DepthStencilDescriptor, DrawKind, Error, FunctionDescriptor, Gap, IndexClass, LoadAction,
    PassCut, PixelFormat, PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor,
    ScissorRect, StageSource, StoreAction,
};
use metal2vulkan_devtools::engine_dir;

/// The colour target's index, then the depth attachment's.
const TEXTURE: u32 = 4096;

const COLOR: PixelFormat = PixelFormat::RGBA32Float;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;

/// The depth the pass clears to, and the depths its draws write.
const FAR: f32 = 0.75;
const NEAR: f32 = 0.25;
const NEARER: f32 = 0.125;

/// A draw of a pass over a half of the target, left or right.
#[derive(Clone, Copy, Debug)]
enum Draw {
    /// Writes its depth.
    Write { left: bool, depth: f32 },
    /// Reads the attached depth into the colour, writing no depth.
    Read { left: bool },
    /// Does neither.
    Neither { left: bool },
}
use Draw::{Neither, Read, Write};

/// A pass of each shape: its depth's load, its draws, the rendering interruptions it takes, and
/// what the colour holds after, the left half's and the right's (0 where no draw read).
struct Shape {
    what: &'static str,
    load: LoadAction,
    draws: &'static [Draw],
    interrupts: u64,
    colors: [f32; 2],
}

const SHAPES: [Shape; 6] = [
    Shape {
        what: "no read",
        load: LoadAction::Clear,
        draws: &[
            Write {
                left: true,
                depth: NEAR,
            },
            Write {
                left: false,
                depth: NEARER,
            },
        ],
        interrupts: 0,
        colors: [0.0; 2],
    },
    Shape {
        what: "a loaded depth, read twice",
        load: LoadAction::Load,
        draws: &[Read { left: true }, Read { left: false }],
        interrupts: 0,
        colors: [NEAR, NEARER],
    },
    Shape {
        what: "a cleared depth, read",
        load: LoadAction::Clear,
        draws: &[Read { left: true }, Read { left: false }],
        interrupts: 1,
        colors: [FAR; 2],
    },
    Shape {
        what: "a write, then reads",
        load: LoadAction::Clear,
        draws: &[
            Write {
                left: true,
                depth: NEAR,
            },
            Read { left: true },
            Read { left: false },
        ],
        interrupts: 1,
        colors: [NEAR, FAR],
    },
    Shape {
        what: "a read, a write, a read",
        load: LoadAction::Load,
        draws: &[
            Read { left: true },
            Write {
                left: false,
                depth: NEARER,
            },
            Read { left: false },
        ],
        interrupts: 2,
        colors: [NEAR, NEARER],
    },
    // The write differs from the draw before it by its depth state and its depth alone, so it is
    // recorded through what that draw left (`RenderCommandEncoder::draw_again`).
    Shape {
        what: "a read, a draw that does neither, a write by its depth state alone, a read",
        load: LoadAction::Load,
        draws: &[
            Read { left: true },
            Neither { left: false },
            Write {
                left: false,
                depth: FAR,
            },
            Read { left: false },
        ],
        interrupts: 2,
        colors: [NEAR, FAR],
    },
];

/// Each shape, on every device in its own form and without the attachment feedback loop, whole and
/// cut: its colour, whole its rendering interruptions, and no copy. Then a draw that reads the
/// depth it writes, which is refused, and leaves the encoder to draw on.
#[test]
fn every_device_reads_the_depth_its_pass_attaches() {
    let library = library(&engine_dir().join("attached_depth_reads.ll"));
    let without = Without::FeedbackLoop;
    each_device_and_without(without, |name, _, device| {
        let _grant = (device.grant_indices(IndexClass::Texture, TEXTURE, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let color = readable(&device, COLOR, 1, TEXTURE);
        let depth = readable(&device, DEPTH, 1, TEXTURE + 1);
        let pipeline = |fragment: &str| {
            let function = |entry: &str| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(entry).expect("the function"),
                ))
            };
            let mut d = RenderPipelineDescriptor::new(function("adr_vertex"));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(COLOR));
            d.depth_format = Some(DEPTH);
            state(name, &device, &d)
        };
        let (solid, reads) = (pipeline("adr_solid"), pipeline("adr_depth"));
        let tests = |write: bool| {
            let mut d = DepthStencilDescriptor::default();
            d.depth_compare_function = CompareFunction::Always;
            d.depth_write_enabled = write;
            device.new_depth_stencil_state(&d)
        };
        let (writing, still) = (tests(true), tests(false));
        let mut buffers = Buffers::new(&device);
        let mut at = |depth: f32| buffers.of(&device, &floats(&[depth]));
        let depths: [(f32, Buffer); 3] = [NEAR, NEARER, FAR].map(|z| (z, at(z)));
        let queue = device.new_command_queue(4).expect("a queue");
        let ok = |result: Result<(), Error>| {
            result.unwrap_or_else(|error| panic!("{name}: {error}"));
        };
        for (shape, cut) in SHAPES
            .iter()
            .flat_map(|shape| [(shape, false), (shape, true)])
        {
            let what = &format!("{}{}", shape.what, if cut { ", cut" } else { "" });
            // A target's colour is cleared, and a loaded depth is what the first shape left.
            if matches!(shape.load, LoadAction::Load) {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .render_command_encoder(&pass(&color, &depth, LoadAction::Clear))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for (left, z) in [(true, NEAR), (false, NEARER)] {
                    encode(&mut encoder, &depths, z, left, (&solid, &writing), &depth);
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
            }
            let before = device.counters().metrics();
            let mut command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .render_command_encoder(&pass(&color, &depth, shape.load))
                .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
            for (at, draw) in shape.draws.iter().enumerate() {
                if cut && at > 0 {
                    let next = queue.command_buffer().expect("a command buffer");
                    let answer = (encoder.continue_in(&next))
                        .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                    assert_eq!(answer, PassCut::Cut, "{name}: {what}");
                    ok(command_buffer.commit());
                    command_buffer = next;
                }
                match *draw {
                    Write { left, depth: z } => {
                        encode(&mut encoder, &depths, z, left, (&solid, &writing), &depth);
                    }
                    Read { left } => {
                        encode(&mut encoder, &depths, FAR, left, (&reads, &still), &depth);
                    }
                    Neither { left } => {
                        encode(&mut encoder, &depths, FAR, left, (&solid, &still), &depth);
                    }
                }
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            if !cut {
                assert_eq!(
                    after.rendering_interrupts - before.rendering_interrupts,
                    shape.interrupts,
                    "{name}: {what}: the pass's rendering interruptions"
                );
            }
            assert_eq!(
                after.attachment_read_copies - before.attachment_read_copies,
                0,
                "{name}: {what}: copies"
            );
            let texels = read(&color, 16);
            for (i, texel) in texels.as_chunks::<16>().0.iter().enumerate() {
                let left = (i as u32 % SIDE) < SIDE / 2;
                let drew = shape.draws.iter().rev().find_map(|draw| match *draw {
                    Read { left: at } if at == left => {
                        Some([shape.colors[usize::from(!left)], 5.0, 6.0, 7.0])
                    }
                    Write { left: at, .. } | Neither { left: at } if at == left => {
                        Some([1.0, 2.0, 3.0, 4.0])
                    }
                    _ => None,
                });
                assert_eq!(
                    texel.as_slice(),
                    floats(&drew.expect("a draw of each shape covers each half")),
                    "{name}: {what}: texel {i}"
                );
            }
        }
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer
            .render_command_encoder(&pass(&color, &depth, LoadAction::Load))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        ok(encoder.set_vertex_buffer(Some(&depths[0].1), 0, 0));
        ok(encoder.set_fragment_texture(Some(&depth), 0));
        ok(encoder.set_render_pipeline_state(&reads));
        ok(encoder.set_depth_stencil_state(Some(&writing)));
        let refused = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
        let kind = DrawKind::AttachmentRead {
            cause: AttachmentReadCause::DepthStencil,
        };
        assert!(
            matches!(&refused, Err(Error::Unsupported(Gap::Draw { kind: k })) if *k == kind),
            "{name}: a draw that reads the depth it writes: {refused:?}"
        );
        ok(encoder.set_depth_stencil_state(Some(&still)));
        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
    });
}

/// A pass over `color`, cleared, and `depth`, by `load`, cleared to [`FAR`].
fn pass(color: &crate::Texture, depth: &crate::Texture, load: LoadAction) -> RenderPassDescriptor {
    let mut d = super::draw::on_device::pass(color, None);
    let z = &mut d.depth_attachment;
    z.texture = Some(depth.clone());
    z.load_action = load;
    z.store_action = StoreAction::Store;
    z.clear_depth = f64::from(FAR);
    d
}

/// A draw at depth `z` over a half of the target, under a pipeline and a depth state, the
/// attachment at the fragment function's texture 0.
fn encode(
    encoder: &mut crate::RenderCommandEncoder,
    depths: &[(f32, Buffer)],
    z: f32,
    left: bool,
    (pipeline, tests): (&crate::RenderPipelineState, &crate::DepthStencilState),
    attached: &crate::Texture,
) {
    let ok = |result: Result<(), Error>| result.unwrap_or_else(|error| panic!("{error}"));
    let (_, buffer) = (depths.iter().find(|(depth, _)| *depth == z)).expect("a depth of the test");
    let half = u64::from(SIDE / 2);
    let area = ScissorRect {
        x: if left { 0 } else { half },
        y: 0,
        width: half,
        height: u64::from(SIDE),
    };
    ok(encoder.set_vertex_buffer(Some(buffer), 0, 0));
    ok(encoder.set_fragment_texture(Some(attached), 0));
    encoder.set_scissor_rect(area);
    ok(encoder.set_render_pipeline_state(pipeline));
    ok(encoder.set_depth_stencil_state(Some(tests)));
    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
}
