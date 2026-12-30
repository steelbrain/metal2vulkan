//! The `[[stencil]]` output of a fragment function on a device without
//! `VK_EXT_shader_stencil_export`, where no fragment sets its own stencil reference
//! (`RuntimeFact::StencilValues`).
//!
//! The function writes its output into one more colour attachment of the pass's rendering, an
//! `R8Unorm` image of the runtime's own ([`Values`]), and the draw runs with its own tests, blends,
//! writes of memory and visibility counts: the device's order of fragments keeps in the image, at
//! each sample, the value of the last fragment that passed and whose face replaces, as Metal's
//! stencil keeps it. The draw's own `Replace` operations are recorded as `Zero`, every other as it
//! is; and the word the draw pushes (`PushField::StencilFaces`) has a face that zeroes the bits the
//! other replaces write 0 there, and one that does nothing to them write nothing.
//!
//! Behind it, [`Values::store`] sets in the stencil attachment each bit of the values, by a draw of
//! the runtime's own a bit (`metal2vulkan::pipeline::own_stencil_draw`), counted in
//! [`Metrics::stencil_bit_draws`](crate::Metrics::stencil_bit_draws): the draw left those bits 0.
//! Consecutive draws that replace the same bits share one rendering and one store; any other draw,
//! and whatever ends the rendering, stores first. The last store goes behind the pass's own end,
//! but where that resolves the stencil.
//!
//! One image holds one value a sample. A state that leaves a sample more than one, whose faces
//! replace other bits or that replaces as the stencil or the depth test fails, takes more runs of
//! the draw ([`Runs`]), each with a rendering and a store of its own: one for each other set of
//! bits and for the fragments that fail, under the tests that let those fragments through, which
//! changes nothing but the image. No function that writes a colour or memory takes one, whose draws
//! are then refused.
//!
//! What Metal does not do: the pass's rendering ends before such draws and where others follow, the
//! store's draws, those runs, and the image, a byte a sample of the stencil attachment, which its
//! texture keeps from the first such draw on.

use crate::command::Building;
use crate::counters::Metric;
use crate::depth_stencil::{Face, Tests};
use crate::device::Core;
use crate::error::Error;
use crate::pass::{layout_barrier, range, rendered_in, Pass, Target};
use crate::pipeline::PUSH_STAGES;
use crate::record::{memory_barrier, Reach};
use crate::texture::{resolved_in, stencil_values, Attachment, TextureObject};
use ash::vk;
use metal2vulkan::pipeline::StencilBlock;
use std::sync::Arc;

/// The most draws a store takes: one for each stencil bit.
const MOST: usize = 8;

/// The half of `PushField::StencilFaces` of a face whose fragments write the output's bits, and of
/// one whose fragments write 0. A face of neither writes nothing: 0.
const REPLACES: u32 = 0x1ff;
const ZEROES: u32 = 0x100;

/// One run of a draw whose fragment function writes a stencil output, and what of it the run keeps.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct StencilRun {
    /// The tests it is recorded with, under which no operation is `Replace`.
    pub(crate) tests: Tests,
    /// The bits of the stencil its store sets.
    pub(crate) bits: u8,
    /// What each face's fragments write of them (`PushField::StencilFaces`).
    pub(crate) faces: u32,
    /// Whether it is the draw's own run, which writes the depth and which a visibility result
    /// counts.
    pub(crate) own: bool,
    /// Whether its image may hold the values of the draws before it: it changes no other bits than
    /// it takes values for.
    pub(crate) joins: bool,
}

/// The most runs of one draw: one ahead of a draw that writes the depth, and, for each of the
/// three sets of bits two write masks part, that of the fragments that pass, that of those that
/// fail the depth test, and that of all.
const MOST_RUNS: usize = 10;

/// The fragments whose stencil a run stores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reached {
    /// Those that fail a stencil test of `Never`, or, where a face replaces both as the depth test
    /// passes and as it fails, all: every fragment, under no test.
    Every,
    /// Those that fail the depth test, under its compare inverted.
    Far,
    /// Those that pass every test.
    Near,
}

/// The runs of a draw, in order ([`Runs::of`]).
pub(crate) struct Runs {
    runs: [StencilRun; MOST_RUNS],
    len: usize,
}

impl Runs {
    fn push(&mut self, run: StencilRun) {
        self.runs[self.len] = run;
        self.len += 1;
    }

    /// The runs of a draw under `tests`, whose function may run again (`again`) or not.
    ///
    /// The draw's own run is recorded with `tests`, each `Replace` as `Zero`. Its image takes what
    /// the faces replace as a fragment passes, and a `Zero` of the same bits, which a later
    /// fragment may replace. Where that is all the state does to the stencil, and the faces replace
    /// the same bits, it is the one run and stores Metal's stencil. Else each other set of bits,
    /// and the fragments that fail, take a run each behind it, under the tests that let them
    /// through, whose store sets what the draw's own zeroed. Where those runs test against the
    /// depth, and the draw writes it under a compare, a first run changes the stencil and takes the
    /// values of the fragments that pass, against the depth from before the draw as those runs do,
    /// and the draw's own goes last, for the depth, and for the values of those that pass against
    /// the depths the draw writes.
    ///
    /// Where two runs' fragments meet at a sample, it keeps the bits of both
    /// (`PrecisionNote::StencilOutputOverlap`).
    ///
    /// `None` under a compare other than `Always` and `Never`, whose answer the output decides, and
    /// where the state asks more than the one run of a function that may not run again.
    pub(crate) fn of(tests: &Tests, again: bool) -> Option<Runs> {
        use vk::StencilOp as Op;
        let zeroing = |op| match op {
            Op::REPLACE => Op::ZERO,
            op => op,
        };
        let mut own = StencilRun {
            tests: Tests {
                faces: tests.faces.map(|f| Face {
                    fail: zeroing(f.fail),
                    pass: zeroing(f.pass),
                    depth_fail: zeroing(f.depth_fail),
                    ..f
                }),
                ..*tests
            },
            bits: 0,
            faces: 0,
            own: true,
            joins: true,
        };
        let mut runs = Runs {
            runs: [own; MOST_RUNS],
            len: 0,
        };
        let never = |f: &Face| f.compare == vk::CompareOp::NEVER;
        let always = |f: &Face| f.compare == vk::CompareOp::ALWAYS;
        if !tests.stencil {
            runs.push(own);
            return Some(runs);
        }
        if !tests.faces.iter().all(|f| never(f) || always(f)) {
            return None;
        }
        let bits = |f: &Face| (f.write_mask & 0xff) as u8;
        // Whether a fragment may fail the depth test, and pass it.
        let far = tests.depth_test && tests.depth_compare != vk::CompareOp::ALWAYS;
        let near = !(tests.depth_test && tests.depth_compare == vk::CompareOp::NEVER);
        // What a face does to the bits it writes as a fragment fails, and as it passes: the
        // operations its fragments reach.
        let fails = |f: &Face| match bits(f) {
            0 => Op::KEEP,
            _ if never(f) => f.fail,
            _ if far => f.depth_fail,
            _ => Op::KEEP,
        };
        let passes = |f: &Face| match bits(f) != 0 && near && !never(f) {
            true => f.pass,
            false => Op::KEEP,
        };
        let both = |f: &Face| [fails(f), passes(f)] == [Op::REPLACE; 2];
        // And as a run's fragments reach it.
        let does = |f: &Face, reached| match reached {
            Reached::Every if never(f) || both(f) => fails(f),
            Reached::Far if !(never(f) || both(f)) => fails(f),
            Reached::Near if !both(f) => passes(f),
            _ => Op::KEEP,
        };
        let faces = &tests.faces;
        let [front, back] = [&faces[0], &faces[1]].map(bits);
        // The values to store, a run each: the last of the fragments that pass from `first`.
        let mut first = 0;
        for reached in [Reached::Every, Reached::Far, Reached::Near] {
            first = runs.len;
            for bits in [front & !back, back & !front, front & back] {
                let half = |f: &Face| match (f.write_mask as u8 & bits, does(f, reached)) {
                    (0, _) => 0,
                    (_, Op::REPLACE) => REPLACES,
                    (_, Op::ZERO) => ZEROES,
                    _ => 0,
                };
                let halves = [half(&faces[0]), half(&faces[1])];
                if bits == 0 || !halves.contains(&REPLACES) {
                    continue;
                }
                let halves = halves[0] | halves[1] << 16;
                match runs.runs[first..runs.len]
                    .iter_mut()
                    .find(|run| run.faces == halves)
                {
                    Some(run) => run.bits |= bits,
                    None => runs.push(StencilRun {
                        tests: image_alone(&own.tests, reached),
                        bits,
                        faces: halves,
                        own: false,
                        joins: false,
                    }),
                }
            }
        }
        if runs.len == 0 {
            runs.push(own);
            return Some(runs);
        }
        // Whether the draw's own run gives Metal's stencil: it is the one, and nothing else changes
        // the stencil beside it.
        let beside = |f: &Face| {
            fails(f) != Op::KEEP || !matches!(passes(f), Op::REPLACE | Op::ZERO | Op::KEEP)
        };
        own.joins = runs.len == 1 && !faces.iter().any(beside);
        if !(own.joins || again) {
            return None;
        }
        // The last values of the fragments that pass are the draw's own to take.
        if runs.len > first {
            runs.len -= 1;
            (own.bits, own.faces) = (runs.runs[runs.len].bits, runs.runs[runs.len].faces);
        }
        let others = runs;
        let others = others.as_slice();
        let mut runs = Runs {
            runs: [own; MOST_RUNS],
            len: 0,
        };
        let depth = |run: &StencilRun| run.tests.depth_test;
        let last = tests.depth_write && far && near && others.iter().any(depth);
        if last {
            let faces = tests.faces.map(|f| Face {
                fail: Op::KEEP,
                pass: Op::KEEP,
                depth_fail: Op::KEEP,
                ..f
            });
            runs.push(StencilRun {
                tests: Tests {
                    depth_write: false,
                    ..own.tests
                },
                own: false,
                ..own
            });
            own.tests.faces = faces;
        } else {
            runs.push(own);
        }
        others.iter().for_each(|run| runs.push(*run));
        if last {
            runs.push(own);
        }
        Some(runs)
    }

    /// The runs, in order: at least one, of which one is the draw's own.
    pub(crate) fn as_slice(&self) -> &[StencilRun] {
        &self.runs[..self.len]
    }
}

/// The tests of a run that lets the fragments `reached` through as the depth stands before the draw
/// under `tests`, and changes neither the depth nor the stencil.
fn image_alone(tests: &Tests, reached: Reached) -> Tests {
    use vk::CompareOp as Op;
    let depth_compare = match (reached, tests.depth_compare) {
        (Reached::Far, Op::NEVER) => Op::ALWAYS,
        (Reached::Far, Op::LESS) => Op::GREATER_OR_EQUAL,
        (Reached::Far, Op::EQUAL) => Op::NOT_EQUAL,
        (Reached::Far, Op::LESS_OR_EQUAL) => Op::GREATER,
        (Reached::Far, Op::GREATER) => Op::LESS_OR_EQUAL,
        (Reached::Far, Op::NOT_EQUAL) => Op::EQUAL,
        (Reached::Far, Op::GREATER_OR_EQUAL) => Op::LESS,
        (Reached::Far, Op::ALWAYS) => Op::NEVER,
        (_, own) => own,
    };
    Tests {
        depth_test: tests.depth_test && reached != Reached::Every,
        depth_write: false,
        depth_compare,
        stencil: false,
        ..*tests
    }
}

/// The colour attachment the rendering of a pass takes its draws' stencil outputs in.
pub(crate) struct Values {
    /// Its colour location.
    pub(crate) color: u32,
    /// The bits of the stencil its draws replace.
    pub(crate) bits: u8,
    attachment: Attachment,
    layout: vk::ImageLayout,
    /// On a device without the attachment feedback loop, the render pass objects the pass begins
    /// with while its rendering takes the values.
    pub(crate) objects: Option<crate::render_pass::Begun>,
    /// The store's pipeline, and of each layer of the pass the stencil attachment's own view and
    /// the device address of the store's blocks, one after another; none where the draws replace
    /// nothing.
    pipeline: vk::Pipeline,
    layers: Vec<(Attachment, u64)>,
}

/// The bytes from one of a store's blocks to the next.
const STRIDE: usize = StencilBlock::BYTES.next_multiple_of(16) as usize;

impl Values {
    /// The attachment at `color` for the run `run` of a draw of `pass`, with everything its store
    /// needs, so that nothing of the store can fail. The image is of the texture that keeps
    /// it: the stencil attachment's, or, in a pass without one, whose draws replace nothing,
    /// another attachment's, or, of a pass that has none, the command buffer's own.
    ///
    /// `begun` where the pass's rendering has, which the next one then loads.
    ///
    /// `None` where the device has no place for the image among what shaders read.
    ///
    /// Err: [`Error::Vulkan`] where the image, a view, the pipeline, the blocks or a render pass
    /// object cannot be made; [`Error::Translation`] where the store's modules cannot be.
    pub(crate) fn of(
        pass: &Pass,
        building: &mut Building,
        core: &Arc<Core>,
        (color, run): (u32, StencilRun),
        begun: bool,
    ) -> Result<Option<Values>, Error> {
        let stencil = pass.stencil.as_ref();
        let keeps = |t: &&Target| t.ycbcr.is_none();
        let keeper =
            (stencil.or(pass.depth.as_ref())).or_else(|| pass.colors.iter().flatten().find(keeps));
        let device = building.device.clone();
        let layers = [pass.layers, pass.samples.as_raw()];
        let texture = match keeper {
            Some(t) => (t.texture).stencil_values(&device, t.attachment.extent, layers)?,
            None => device.new_texture_for_views(&stencil_values(pass.reach, layers))?,
        };
        let attachment = texture.attachment(0, 0, None, pass.layers)?;
        // As the pass's own colours below the bound (`Pass::check`): a subpass's own input is in
        // the general layout.
        let input = pass.objects.is_some() && color < core.capabilities.in_place_colors;
        let mut values = Values {
            color,
            bits: 0,
            layout: match input {
                true => vk::ImageLayout::GENERAL,
                false => rendered_in(attachment.home),
            },
            objects: None,
            pipeline: vk::Pipeline::null(),
            layers: Vec::new(),
            attachment,
        };
        if let (Some(stencil), true) = (stencil, run.bits != 0) {
            let Some((element, first)) =
                TextureObject::resolved_element(&texture, &values.attachment)?
            else {
                return Ok(None);
            };
            let key = (stencil.attachment.format, pass.samples);
            values.bits = run.bits;
            values.pipeline = core.own.stencil_draw(core, key)?;
            for layer in 0..pass.layers {
                let mut blocks = [0; MOST * STRIDE];
                for (at, bit) in values.draws().enumerate() {
                    for (word, value) in [
                        (StencilBlock::TEXTURE_AT, element),
                        (StencilBlock::LAYER_AT, first + layer),
                        (StencilBlock::BIT_AT, bit),
                    ] {
                        blocks[at * STRIDE + word as usize..][..4]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                }
                let a = &stencil.attachment;
                let own = match pass.layers {
                    1 => a.clone(),
                    _ => (stencil.texture).attachment(a.level, a.layer + layer, None, 1)?,
                };
                building.hold_attachment_view(&own);
                (values.layers).push((own, building.write_ring(&blocks)?));
            }
        }
        if let Some(objects) = &pass.objects {
            let defer = objects.deferred_inputs;
            let objects = crate::render_pass::begun(core, pass, defer, Some(&values))?;
            if begun {
                objects.resume(core)?;
            }
            building.keep_render_pass(objects.held());
            values.objects = Some(objects);
        }
        building.keep_texture(&texture);
        building.hold_attachment_view(&values.attachment);
        Ok(Some(values))
    }

    /// The bits its store sets, a draw each.
    fn draws(&self) -> impl Iterator<Item = u32> + use<> {
        let bits = u32::from(self.bits);
        (0..8).filter(move |bit| bits >> bit & 1 == 1)
    }

    /// The attachment and the layout the pass renders it in.
    pub(crate) fn rendered(&self) -> (&Attachment, vk::ImageLayout) {
        (&self.attachment, self.layout)
    }

    /// Its `VkRenderingAttachmentInfo`: cleared to 0, which no fragment writes.
    pub(crate) fn info(&self) -> vk::RenderingAttachmentInfo<'static> {
        vk::RenderingAttachmentInfo::default()
            .image_view(self.attachment.view)
            .image_layout(self.layout)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
    }

    /// Records, outside any rendering, the image's move to the layout the pass renders it in, its
    /// texels let go, after every earlier store of it; where `ordered`, every earlier command also
    /// goes before every later one.
    ///
    /// The image is the stencil texture's, so command buffers of any of the program's queues that
    /// draw into two slices or levels of it at once share it. The device's one `VkQueue` orders
    /// them: this barrier's first scope holds the renderings and the stores of every command buffer
    /// submitted before, and no other run of draws lies between a rendering and its own store.
    pub(crate) fn begin(
        &self,
        building: &mut Building,
        core: &Core,
        (command, ordered): (vk::CommandBuffer, bool),
    ) {
        let earlier = [memory_barrier(Reach::Commands)];
        let moves = [layout_barrier(
            self.attachment.image,
            range(&self.attachment),
            vk::ImageLayout::UNDEFINED,
            self.layout,
        )
        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | COLORS)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(COLORS)
        .dst_access_mask(
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        )];
        let info = vk::DependencyInfo::default().image_memory_barriers(&moves);
        let info = match ordered {
            true => info.memory_barriers(&earlier),
            false => info,
        };
        // SAFETY: the command buffer records outside any rendering and keeps the image, which
        // nothing else reads or writes: its earlier use is another run's, of this command buffer or
        // of one submitted before it, which the barrier's first scope holds.
        unsafe { core.device.cmd_pipeline_barrier2(command, &info) };
        building.count(Metric::OtherBarriers);
    }

    /// Records, outside any rendering and behind the one that rendered the values, their store into
    /// the stencil attachment of `pass`, in the layout the pass renders it in. The caller orders
    /// what comes after it. The command buffer's graphics state is then the store's.
    pub(crate) fn store(
        &self,
        pass: &Pass,
        building: &mut Building,
        core: &Core,
        command: vk::CommandBuffer,
    ) {
        let (Some(stencil), false) = (&pass.stencil, self.layers.is_empty()) else {
            return;
        };
        let device = &core.device;
        let written = [vk::MemoryBarrier2::default()
            .src_stage_mask(TESTS)
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_stage_mask(TESTS)
            .dst_access_mask(
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let moves = [layout_barrier(
            self.attachment.image,
            range(&self.attachment),
            self.layout,
            resolved_in(self.attachment.home),
        )
        .src_stage_mask(COLORS)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)];
        let info = vk::DependencyInfo::default()
            .memory_barriers(&written)
            .image_memory_barriers(&moves);
        // SAFETY: the command buffer records outside any rendering, behind the one that rendered
        // both images, and keeps them.
        unsafe { device.cmd_pipeline_barrier2(command, &info) };
        building.count(Metric::OtherBarriers);
        let [width, height] = pass.reach;
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
        for (layer, blocks) in &self.layers {
            let target = vk::RenderingAttachmentInfo::default()
                .image_view(layer.view)
                .image_layout(stencil.layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .stencil_attachment(&target);
            // Its pipeline holds its strides and the attachment feedback loop's enable static.
            let (bind, first) = building.bind_graphics(self.pipeline, (false, false));
            // SAFETY: the command buffer records outside any rendering and keeps the stencil
            // attachment's texture, whose one level and layer the view is, in the layout its pass
            // renders it in; the render area lies in it (`Pass::reach`); the pipeline is the
            // device's own draw for the view's format and samples, of the device's layout, whose
            // set 1 holds the image at the element the blocks name, in the layout the barrier
            // above moved it to; each block lies in the ring, which the command buffer keeps.
            unsafe {
                device.cmd_begin_rendering(command, &info);
                if first {
                    device.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        core.layout,
                        1,
                        &[core.arrays.set()],
                        &[],
                    );
                }
                if bind {
                    let point = vk::PipelineBindPoint::GRAPHICS;
                    device.cmd_bind_pipeline(command, point, self.pipeline);
                }
                building.dynamic().forget();
                device.cmd_set_viewport(command, 0, &[viewport]);
                device.cmd_set_scissor(command, 0, &[area]);
                device.cmd_set_stencil_reference(command, faces, 0xff);
                for (at, bit) in self.draws().enumerate() {
                    device.cmd_set_stencil_write_mask(command, faces, 1 << bit);
                    let push = (blocks + (at * STRIDE) as u64).to_le_bytes();
                    if building.push_needed(&push) {
                        device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
                    }
                    device.cmd_draw(command, 3, 1, 0, 0);
                    building.count(Metric::StencilBitDraws);
                }
                device.cmd_end_rendering(command);
            }
        }
        building.wrote_memory();
    }
}

/// The stages of a pass's colour attachments.
const COLORS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;

/// The stages of its depth and stencil attachments.
const TESTS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
);
