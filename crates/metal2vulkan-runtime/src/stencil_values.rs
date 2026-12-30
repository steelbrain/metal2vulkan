//! The `[[stencil]]` output of a fragment function that runs once a draw, on a device without
//! `VK_EXT_shader_stencil_export`, where no fragment sets its own stencil reference
//! (`RuntimeFact::StencilValues`): one that writes a colour or memory too, or whose returns cannot
//! kill a fragment. Any other function's draws are repeated for each stencil bit
//! (`crate::depth_stencil::BitDraws`), which such a function's cannot be.
//!
//! The function writes its output into one more colour attachment of the pass's rendering, an
//! `RG8Unorm` image of the runtime's own ([`Values`]), and the draw runs once, with its own tests,
//! blends, writes of memory and visibility counts: the device's order of fragments keeps in the
//! image, at each sample, the value of the last fragment that passed and whose face replaces, as
//! Metal's stencil keeps it. The draw's own `Replace` operations are recorded as `Keep`, every other
//! as it is; and the word the draw pushes (`PushField::StencilFaces`) has a face that zeroes the bits
//! the other replaces write 0 there, and one that does nothing to them write nothing.
//!
//! Behind it, [`Values::store`] stores the values into the stencil attachment by the runtime's own
//! draws (`metal2vulkan::pipeline::own_stencil_draw`), counted in
//! [`Metrics::stencil_bit_draws`](crate::Metrics::stencil_bit_draws): one that zeroes the bits
//! `Replace` writes at each sample a fragment wrote, then one for each such bit, which sets it
//! where the value holds it. Consecutive draws that replace the same bits share one rendering and
//! one store; any other draw, and whatever ends the rendering, stores first. The last store goes
//! behind the pass's own end, but where that resolves the stencil.
//!
//! One image holds one value a sample, so a state that leaves a sample more than one, whose faces
//! replace other bits or that replaces as the stencil or the depth test fails, is refused at the
//! draw ([`Once::of`]).
//!
//! What Metal does not do: the pass's rendering ends before such draws and where others follow, the
//! store's draws, and the image, two bytes a sample of the stencil attachment, which its texture
//! keeps from the first such draw on.

use crate::command::Building;
use crate::counters::Metric;
use crate::depth_stencil::{Face, Tests};
use crate::device::Core;
use crate::error::Error;
use crate::pass::{layout_barrier, range, rendered_in, Pass, Target};
use crate::pipeline::PUSH_STAGES;
use crate::record::{memory_barrier, Reach};
use crate::texture::{resolved_in, Attachment, TextureObject};
use ash::vk;
use metal2vulkan::pipeline::StencilBlock;
use std::sync::Arc;

/// The most draws a store takes: the one that zeroes, and one for each stencil bit.
const MOST: usize = 9;

/// The half of `PushField::StencilFaces` of a face whose fragments write the output's bits, and of
/// one whose fragments write 0. A face of neither writes nothing: 0.
const REPLACES: u32 = 0x1ff;
const ZEROES: u32 = 0x100;

/// What the one run of a draw whose fragment function writes a stencil output keeps of it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Once {
    /// The tests it is recorded with, under which no operation is `Replace`.
    pub(crate) tests: Tests,
    /// The bits of the stencil its store replaces.
    pub(crate) bits: u8,
    /// What each face's fragments write of them (`PushField::StencilFaces`).
    pub(crate) faces: u32,
}

impl Once {
    /// That of a draw under `tests`: they are recorded with each `Replace` as `Keep`, and its store
    /// takes what the faces replace as a fragment passes, and a `Zero` of the same bits, which a
    /// later fragment may replace.
    ///
    /// `None` where one value a sample does not give Metal's stencil: under a compare other than
    /// `Always` and `Never`, whose answer the output decides; where a face replaces as the stencil
    /// or the depth test fails; where the faces replace other bits, or one zeroes only some of
    /// those the other replaces; and where the stencil changes otherwise beside a `Replace`, as
    /// that change and the store's take their own order.
    pub(crate) fn of(tests: &Tests) -> Option<Once> {
        let kept = |op| match op {
            vk::StencilOp::REPLACE => vk::StencilOp::KEEP,
            op => op,
        };
        let mut once = Once {
            tests: Tests {
                faces: tests.faces.map(|f| Face {
                    fail: kept(f.fail),
                    pass: kept(f.pass),
                    depth_fail: kept(f.depth_fail),
                    ..f
                }),
                ..*tests
            },
            bits: 0,
            faces: 0,
        };
        if !tests.stencil {
            return Some(once);
        }
        let never = |f: &Face| f.compare == vk::CompareOp::NEVER;
        let fixed = |f: &Face| never(f) || f.compare == vk::CompareOp::ALWAYS;
        if !tests.faces.iter().all(fixed) {
            return None;
        }
        // Whether a fragment may fail the depth test, and pass it.
        let far = tests.depth_test && tests.depth_compare != vk::CompareOp::ALWAYS;
        let near = !(tests.depth_test && tests.depth_compare == vk::CompareOp::NEVER);
        let bits = |f: &Face| (f.write_mask & 0xff) as u8;
        // The operations a face's fragments reach as they fail, and as they pass.
        let fails = |f: &Face| match never(f) {
            true => Some(f.fail),
            false => far.then_some(f.depth_fail),
        };
        let passes = |f: &Face| (near && !never(f)).then_some(f.pass);
        let changes = |f: &Face, op: Option<vk::StencilOp>| match bits(f) {
            0 => vk::StencilOp::KEEP,
            _ => op.unwrap_or(vk::StencilOp::KEEP),
        };
        let replaces = |f: &Face| {
            [fails(f), passes(f)]
                .map(|op| changes(f, op))
                .contains(&vk::StencilOp::REPLACE)
        };
        if !tests.faces.iter().any(replaces) {
            return Some(once);
        }
        for f in &tests.faces {
            let [fail, pass] = [fails(f), passes(f)].map(|op| changes(f, op));
            let bits = bits(f);
            match pass {
                _ if fail != vk::StencilOp::KEEP => return None,
                vk::StencilOp::REPLACE if once.bits == 0 || once.bits == bits => once.bits = bits,
                vk::StencilOp::ZERO | vk::StencilOp::KEEP => {}
                _ => return None,
            }
        }
        for (f, at) in tests.faces.iter().zip([0, 16]) {
            let half = match changes(f, passes(f)) {
                vk::StencilOp::REPLACE => REPLACES,
                vk::StencilOp::ZERO => match bits(f) & once.bits {
                    0 => 0,
                    both if both == once.bits => ZEROES,
                    _ => return None,
                },
                _ => 0,
            };
            once.faces |= half << at;
        }
        Some(once)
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
    /// The attachment at `color` for draws of `pass` that keep `once`, with everything its store
    /// needs, so that nothing of the store can fail. The image is of the texture that keeps
    /// it: the stencil attachment's, or, in a pass without one, whose draws replace nothing,
    /// another attachment's.
    ///
    /// `begun` where the pass's rendering has, which the next one then loads.
    ///
    /// `None` where the device has no place for the image among what shaders read, or the pass has
    /// no attachment.
    ///
    /// Err: [`Error::Vulkan`] where the image, a view, the pipeline, the blocks or a render pass
    /// object cannot be made; [`Error::Translation`] where the store's modules cannot be.
    pub(crate) fn of(
        pass: &Pass,
        building: &mut Building,
        core: &Arc<Core>,
        (color, once): (u32, Once),
        begun: bool,
    ) -> Result<Option<Values>, Error> {
        let stencil = pass.stencil.as_ref();
        let keeps = |t: &&Target| t.ycbcr.is_none();
        let Some(keeper) =
            stencil
                .or(pass.depth.as_ref())
                .or(pass.colors.iter().flatten().find(keeps))
        else {
            return Ok(None);
        };
        let device = building.device.clone();
        let samples = pass.samples.as_raw();
        let extent = keeper.attachment.extent;
        let texture = (keeper.texture).stencil_values(&device, extent, [pass.layers, samples])?;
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
        if let (Some(stencil), true) = (stencil, once.bits != 0) {
            let Some((element, first)) =
                TextureObject::resolved_element(&texture, &values.attachment)?
            else {
                return Ok(None);
            };
            let key = (stencil.attachment.format, pass.samples);
            values.bits = once.bits;
            values.pipeline = core.own.stencil_draw(core, key)?;
            for layer in 0..pass.layers {
                let mut blocks = [0; MOST * STRIDE];
                for (at, (bit, ..)) in values.draws().enumerate() {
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

    /// The store's draws: the bit each keeps its samples for, its reference and its write mask.
    fn draws(&self) -> impl Iterator<Item = (u32, u32, u32)> + use<> {
        let bits = u32::from(self.bits);
        std::iter::once((StencilBlock::WRITTEN, 0, bits)).chain(
            (0..8)
                .filter(move |bit| bits >> bit & 1 == 1)
                .map(|bit| (bit, 0xff, 1 << bit)),
        )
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
                for (at, (_, reference, mask)) in self.draws().enumerate() {
                    device.cmd_set_stencil_reference(command, faces, reference);
                    device.cmd_set_stencil_write_mask(command, faces, mask);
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
