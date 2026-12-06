//! Render pass objects: how a device without the attachment feedback loop renders a pass.
//!
//! Such a device (`Core::feedback_loop` false) renders every pass through a core render pass
//! object of one subpass (`vkCmdBeginRenderPass2`), with a framebuffer of its views, in place of
//! dynamic rendering, and makes every render pipeline against a render pass object of its
//! attachments' formats and samples ([`RenderPasses::compat`]). Each colour attachment of an index
//! below the device's input bound ([`RenderPasses::inputs`]), but a second plane, is the subpass's
//! input attachment of the same index too: its own, where its view takes the input attachment
//! usage, in the general layout, the one Vulkan leaves a colour and input attachment of one subpass
//! (`VUID-VkSubpassDescription2-layout-02528`); else an inert input, an image of its format and
//! samples of the input attachment usage alone (`crate::texture::inert`), which nothing reads or
//! writes: each pass loads it and stores nothing. The subpass depends on itself, from colour
//! attachment writes to input attachment reads, by region, so a barrier may be recorded inside it.
//!
//! So the form of a render pass object a pipeline is made against is a function of the
//! attachments' formats and samples alone, which the pipeline state knows ([`Form`]): one
//! `VkPipeline` serves every pass of those formats, by Vulkan's render pass compatibility, which
//! compares the attachment references' formats and samples, and ignores the attachments' layouts,
//! their load and store operations and, of one subpass, its resolves. Its colour and depth or
//! stencil references are those the pass's render pass object has, and its input references
//! point at the colour attachments themselves, as an inert input's format and samples are its
//! colour attachment's.
//!
//! A pass's begin names its own render pass object, of its attachments' load and store operations,
//! layouts and resolves, and, where the encoder ends its rendering early and begins it again, that
//! object's twin that loads every attachment; a framebuffer of the pass's views, which the pass
//! makes; and the clear values. Each command buffer keeps what its passes began until it retires,
//! when their framebuffers are freed: a framebuffer names its views, which a texture frees as it
//! goes and Vulkan may then give another view's handle, so none is kept past its pass. An imageless
//! framebuffer, which names no view, is not taken: it states each attachment's format list, at
//! least the attachment's format (`VUID-VkFramebufferCreateInfo-flags-03205`), equal to the list
//! its image was made with (`VUID-VkRenderPassBeginInfo-framebuffer-03214`), and a drawable's
//! swapchain may make its images with none. The device keeps the last [`KEPT`] render pass objects
//! its passes began, and the inert input of each format and sample count one of them names. A
//! depth or stencil format's aspect the pass does not attach is loaded and not stored
//! (`VK_ATTACHMENT_STORE_OP_NONE`), so its texels stay as they were, as a dynamic rendering
//! without that attachment leaves them.

use crate::counters::Gauge;
use crate::device::{lock, Core};
use crate::error::Error;
use crate::pass::{Pass, Target};
use crate::reaper::{Free, Job};
use crate::texture::{Image, TextureObject};
use ash::vk;
use std::sync::{Arc, Mutex, Weak};

/// The most render pass objects the device keeps for its recent passes.
pub(crate) const KEPT: usize = 64;

/// The most colour attachments a subpass takes as input attachments: Metal's colour attachments,
/// within the device's input attachment limits of a stage and of a set, which the input
/// attachments' descriptors take where a fragment function reads them.
fn input_bound(limits: &vk::PhysicalDeviceLimits) -> usize {
    let bound = (limits.max_per_stage_descriptor_input_attachments)
        .min(limits.max_descriptor_set_input_attachments);
    (bound as usize).min(crate::pass::MAX_COLOR_ATTACHMENTS)
}

/// The attachments' formats and samples of a pass, which a render pipeline knows: what a render
/// pass object it is made against holds, and what Vulkan's render pass compatibility compares.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Form {
    /// Each colour attachment's format by index, `UNDEFINED` for none, and past them the second
    /// planes of the colours Metal holds in two planes.
    pub(crate) colors: Vec<vk::Format>,
    /// How many of `colors`' last entries are second planes, which are no input attachments.
    pub(crate) planes: usize,
    /// The depth and the stencil attachment's formats, `UNDEFINED` for none: one attachment of
    /// the format, where both are set.
    pub(crate) depth: vk::Format,
    pub(crate) stencil: vk::Format,
    pub(crate) samples: vk::SampleCountFlags,
}

/// An attachment of a render pass object: of `format` and `samples`, loaded and stored by its
/// operations, in `layout` from its pass's begin to its end, as every reference names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Described {
    format: vk::Format,
    samples: vk::SampleCountFlags,
    load: vk::AttachmentLoadOp,
    store: vk::AttachmentStoreOp,
    stencil_load: vk::AttachmentLoadOp,
    stencil_store: vk::AttachmentStoreOp,
    layout: vk::ImageLayout,
}

impl Described {
    /// A colour attachment's, or an inert input's.
    fn color(
        format: vk::Format,
        samples: vk::SampleCountFlags,
        (load, store): (vk::AttachmentLoadOp, vk::AttachmentStoreOp),
        layout: vk::ImageLayout,
    ) -> Described {
        Described {
            format,
            samples,
            load,
            store,
            stencil_load: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store: vk::AttachmentStoreOp::DONT_CARE,
            layout,
        }
    }
}

/// A render pass object of one subpass: its attachments, and the attachments its subpass
/// references, each by its place in `attachments`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    attachments: Vec<Described>,
    /// Each colour attachment's, by index, then each second plane's; `None` for an index the pass
    /// does not attach.
    colors: Vec<Option<u32>>,
    /// Each input attachment's, by its `InputAttachmentIndex`, its colour attachment's index.
    inputs: Vec<Option<u32>>,
    /// Each colour attachment's resolve, as `colors`; empty where none resolves.
    resolves: Vec<Option<u32>>,
    depth_stencil: Option<u32>,
    /// The depth and stencil attachment's resolve, with its depth and its stencil mode.
    depth_stencil_resolve: Option<(u32, vk::ResolveModeFlags, vk::ResolveModeFlags)>,
}

impl Shape {
    /// The form a pipeline of `form` is made against: its colours each their own input, below
    /// `bound`, loaded and stored, the colours in the general layout and the depth and stencil in
    /// the attachment layout.
    pub(crate) fn of(form: &Form, bound: usize) -> Shape {
        let mut attachments = Vec::new();
        let ops = (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE);
        let colors: Vec<Option<u32>> = (form.colors.iter())
            .map(|&format| {
                (format != vk::Format::UNDEFINED).then(|| {
                    attachments.push(Described::color(
                        format,
                        form.samples,
                        ops,
                        vk::ImageLayout::GENERAL,
                    ));
                    attachments.len() as u32 - 1
                })
            })
            .collect();
        let metal = form.colors.len() - form.planes;
        let inputs = colors[..metal.min(bound)].to_vec();
        let format = match form.depth {
            vk::Format::UNDEFINED => form.stencil,
            depth => depth,
        };
        let depth_stencil = (format != vk::Format::UNDEFINED).then(|| {
            attachments.push(Described {
                format,
                samples: form.samples,
                load: ops.0,
                store: ops.1,
                stencil_load: ops.0,
                stencil_store: ops.1,
                layout: vk::ImageLayout::ATTACHMENT_OPTIMAL,
            });
            attachments.len() as u32 - 1
        });
        Shape {
            attachments,
            colors,
            inputs,
            resolves: Vec::new(),
            depth_stencil,
            depth_stencil_resolve: None,
        }
    }

    /// The same object with every attachment but a resolve's loaded: a pass's begin again after
    /// its encoder ended its rendering early, which loads what it stored. A resolve's attachment,
    /// which each resolve writes whole, keeps its load.
    pub(crate) fn resumed(&self) -> Shape {
        let mut shape = self.clone();
        for a in &mut shape.attachments {
            a.load = vk::AttachmentLoadOp::LOAD;
            a.stencil_load = vk::AttachmentLoadOp::LOAD;
        }
        let resolves = (self.resolves.iter().flatten())
            .chain((self.depth_stencil_resolve.iter()).map(|(at, _, _)| at));
        for &at in resolves {
            shape.attachments[at as usize] = self.attachments[at as usize];
        }
        shape
    }

    /// Whether an input attachment of the subpass is an inert input of `format` and `samples`:
    /// an attachment of its own, not its colour attachment.
    fn names_inert(&self, format: vk::Format, samples: vk::SampleCountFlags) -> bool {
        (self.inputs.iter().enumerate()).any(|(index, &input)| match input {
            Some(at) if self.colors.get(index) != Some(&input) => {
                let a = &self.attachments[at as usize];
                a.format == format && a.samples == samples
            }
            _ => false,
        })
    }

    /// Makes the render pass object on `core`'s device.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    fn make(&self, core: &Arc<Core>) -> Result<Arc<Object>, Error> {
        let reference = |at: Option<u32>, layout, aspect| {
            vk::AttachmentReference2::default()
                .attachment(at.unwrap_or(vk::ATTACHMENT_UNUSED))
                .layout(match at {
                    Some(at) => self.attachments[at as usize].layout,
                    None => layout,
                })
                .aspect_mask(aspect)
        };
        let attachments: Vec<vk::AttachmentDescription2> = (self.attachments.iter())
            .map(|a| {
                vk::AttachmentDescription2::default()
                    .format(a.format)
                    .samples(a.samples)
                    .load_op(a.load)
                    .store_op(a.store)
                    .stencil_load_op(a.stencil_load)
                    .stencil_store_op(a.stencil_store)
                    .initial_layout(a.layout)
                    .final_layout(a.layout)
            })
            .collect();
        let none = vk::ImageAspectFlags::empty();
        let general = vk::ImageLayout::GENERAL;
        let colors: Vec<_> = (self.colors.iter())
            .map(|&at| reference(at, general, none))
            .collect();
        let inputs: Vec<_> = (self.inputs.iter())
            .map(|&at| reference(at, general, vk::ImageAspectFlags::COLOR))
            .collect();
        let resolves: Vec<_> = (self.resolves.iter())
            .map(|&at| reference(at, general, none))
            .collect();
        let depth_stencil = self
            .depth_stencil
            .map(|at| reference(Some(at), general, none));
        let depth_stencil_resolved =
            (self.depth_stencil_resolve).map(|(at, _, _)| reference(Some(at), general, none));
        let mut resolve = vk::SubpassDescriptionDepthStencilResolve::default();
        let mut subpass = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colors)
            .input_attachments(&inputs);
        if !resolves.is_empty() {
            subpass = subpass.resolve_attachments(&resolves);
        }
        if let Some(depth_stencil) = &depth_stencil {
            subpass = subpass.depth_stencil_attachment(depth_stencil);
        }
        if let (Some(resolved), Some((_, depth, stencil))) =
            (&depth_stencil_resolved, self.depth_stencil_resolve)
        {
            resolve = resolve
                .depth_resolve_mode(depth)
                .stencil_resolve_mode(stencil)
                .depth_stencil_resolve_attachment(resolved);
            subpass = subpass.push_next(&mut resolve);
        }
        // The one dependency, of the subpass on itself: a barrier recorded inside it orders its
        // colour attachment writes before its input attachment reads, by region
        // (`VUID-VkSubpassDependency2-srcSubpass-06810`).
        let dependency = vk::SubpassDependency2::default()
            .src_subpass(0)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ)
            .dependency_flags(vk::DependencyFlags::BY_REGION);
        let subpasses = [subpass];
        let dependencies = [dependency];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: the info is valid: each attachment's layout suits each reference to it, a colour
        // attachment that is an input attachment too in the general layout, and the dependency
        // is of the subpass on itself, in framebuffer-space stages, by region.
        let pass = unsafe { core.device.create_render_pass2(&info, None) }
            .map_err(Error::vulkan("vkCreateRenderPass2"))?;
        core.counters.rise(Gauge::RenderPasses);
        Ok(Arc::new(Object {
            core: Arc::clone(core),
            pass,
        }))
    }
}

/// A render pass object, freed through the reaper once no pipeline, framebuffer, command buffer
/// or the device's list holds it: after the pipelines made against it, whose frees its holder gave
/// the reaper first.
pub(crate) struct Object {
    core: Arc<Core>,
    pass: vk::RenderPass,
}

impl Object {
    pub(crate) fn handle(&self) -> vk::RenderPass {
        self.pass
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        (self.core.reaper).give(Job::Free(Free::RenderPass(self.pass)));
    }
}

/// A framebuffer of a pass's views, with the render pass object it was made with and the inert
/// inputs it names, freed through the reaper once the pass's command buffer retires.
struct Framebuffer {
    core: Arc<Core>,
    framebuffer: vk::Framebuffer,
    _pass: Arc<Object>,
    _inert: Vec<Arc<Image>>,
}

impl Drop for Framebuffer {
    fn drop(&mut self) {
        (self.core.reaper).give(Job::Free(Free::Framebuffer(self.framebuffer)));
    }
}

/// The last [`KEPT`] values made, by key, each with the number of its last use.
pub(crate) struct Kept<K, V> {
    entries: Vec<(K, V, u64)>,
    uses: u64,
}

impl<K: PartialEq, V: Clone> Kept<K, V> {
    pub(crate) const fn new() -> Kept<K, V> {
        Kept {
            entries: Vec::new(),
            uses: 0,
        }
    }

    pub(crate) fn find(&mut self, key: &K) -> Option<V> {
        self.uses += 1;
        let uses = self.uses;
        let (_, value, used) = self.entries.iter_mut().find(|(k, _, _)| k == key)?;
        *used = uses;
        Some(value.clone())
    }

    /// Keeps `value` under `key`, in place of the least recently used past [`KEPT`]; true where
    /// it put one out.
    pub(crate) fn keep(&mut self, key: K, value: V) -> bool {
        let mut out = false;
        if self.entries.len() >= KEPT {
            let least = (self.entries.iter().enumerate())
                .min_by_key(|(_, (_, _, used))| *used)
                .map(|(at, _)| at);
            if let Some(at) = least {
                self.entries.swap_remove(at);
                out = true;
            }
        }
        self.uses += 1;
        self.entries.push((key, value, self.uses));
        out
    }

    fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|(key, _, _)| key)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Why a colour attachment's input attachment is an inert input: what keeps the input attachment
/// usage from the attachment's own view ([`own_input`]). Each inert input counts in the gauge of
/// the cause of the attachment whose pass made it ([`InertCause::gauge`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum InertCause {
    /// A Direct3D 11 texture's plane, whose image takes its texture's bind-flag usage alone.
    Direct3D11Plane,
    /// A drawable whose swapchain the consumer made without the input attachment usage.
    Drawable,
    /// A linear image rendered in place: a texture over a buffer laid in its bytes, or a surface
    /// plane, whose linear usage takes no input attachment usage.
    LinearInPlace,
    /// A plane the pass renders through its stand-in.
    StandIn,
    /// A plane of a two-plane image, which takes no input attachment usage.
    TwoPlanes,
    /// Any other attachment: its format's image query refuses the input attachment usage beside
    /// the image's other usages, or its view's format has no colour attachment feature.
    FormatRefused,
}

impl InertCause {
    /// The cause of `t`, a colour attachment that is not its subpass's own input.
    fn of(t: &Target) -> InertCause {
        match t.stand_in {
            Some(_) => InertCause::StandIn,
            None => t.texture.inert_cause(),
        }
    }

    /// Its gauge ([`Gauges`](crate::Gauges)' `inert_inputs_*`).
    pub(crate) fn gauge(self) -> Gauge {
        match self {
            InertCause::Direct3D11Plane => Gauge::InertInputsDirect3D11Planes,
            InertCause::Drawable => Gauge::InertInputsDrawables,
            InertCause::LinearInPlace => Gauge::InertInputsLinear,
            InertCause::StandIn => Gauge::InertInputsStandIns,
            InertCause::TwoPlanes => Gauge::InertInputsTwoPlanes,
            InertCause::FormatRefused => Gauge::InertInputsFormatRefused,
        }
    }
}

/// An inert input the device holds: its format, samples, extent and layers.
struct Inert {
    format: vk::Format,
    samples: vk::SampleCountFlags,
    extent: [u32; 2],
    layers: u32,
    image: Arc<Image>,
}

/// The render pass objects a device without the feedback loop keeps for its recent passes, and
/// the inert inputs they name.
struct Keeps {
    passes: Kept<Shape, Arc<Object>>,
    /// At most one for each format and sample count, while a kept render pass object names an
    /// inert input of them ([`Shape::names_inert`]); framebuffers of passes in flight hold theirs.
    inert: Vec<Inert>,
}

impl Keeps {
    /// The render pass object of `shape`: the one the device keeps, else a new one, which it
    /// keeps; where that puts one out, the inert inputs no kept object names go too.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    fn pass(&mut self, core: &Arc<Core>, shape: &Shape) -> Result<Arc<Object>, Error> {
        if let Some(kept) = self.passes.find(shape) {
            return Ok(kept);
        }
        let made = shape.make(core)?;
        if self.passes.keep(shape.clone(), Arc::clone(&made)) {
            let passes = &self.passes;
            (self.inert).retain(|i| passes.keys().any(|s| s.names_inert(i.format, i.samples)));
        }
        Ok(made)
    }

    /// The inert input of `format` and `samples` that holds `extent` and `layers`: the one the
    /// device holds where it is that large, else a new one at the largest of both, made for
    /// `cause`, which takes its place. The old one stays while a pass in flight holds it.
    ///
    /// Err: as [`crate::texture::inert`].
    fn inert(
        &mut self,
        core: &Arc<Core>,
        (format, samples): (vk::Format, vk::SampleCountFlags),
        (extent, layers): ([u32; 2], u32),
        cause: InertCause,
    ) -> Result<Arc<Image>, Error> {
        let held = (self.inert.iter()).position(|i| i.format == format && i.samples == samples);
        let (mut extent, mut layers) = (extent, layers);
        if let Some(at) = held {
            let i = &self.inert[at];
            if i.extent[0] >= extent[0] && i.extent[1] >= extent[1] && i.layers >= layers {
                return Ok(Arc::clone(&i.image));
            }
            extent = [extent[0].max(i.extent[0]), extent[1].max(i.extent[1])];
            layers = layers.max(i.layers);
            self.inert.swap_remove(at);
        }
        let image = crate::texture::inert(core, (format, samples), extent, layers, cause)?;
        self.inert.push(Inert {
            format,
            samples,
            extent,
            layers,
            image: Arc::clone(&image),
        });
        Ok(image)
    }
}

/// The render pass objects and inert inputs a device without the feedback loop keeps, and the
/// most colour attachments a subpass takes as input attachments.
pub(crate) struct RenderPasses {
    inputs: usize,
    /// The render pass objects pipelines are made against, by form, held by the pipeline
    /// contents made against each.
    compat: Mutex<Vec<(Form, Weak<Object>)>>,
    kept: Mutex<Keeps>,
}

impl RenderPasses {
    pub(crate) fn new(limits: &vk::PhysicalDeviceLimits) -> RenderPasses {
        RenderPasses {
            inputs: input_bound(limits),
            compat: Mutex::new(Vec::new()),
            kept: Mutex::new(Keeps {
                passes: Kept::new(),
                inert: Vec::new(),
            }),
        }
    }

    /// The most colour attachments a subpass takes as input attachments, from index 0.
    pub(crate) fn inputs(&self) -> usize {
        self.inputs
    }

    /// The render pass object a render pipeline of `form` is made against: the one the device
    /// holds of the form while a pipeline content holds it, else a new one.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    pub(crate) fn compat(&self, core: &Arc<Core>, form: &Form) -> Result<Arc<Object>, Error> {
        let mut compat = lock(&self.compat);
        if let Some(held) = (compat.iter())
            .find(|(f, _)| f == form)
            .and_then(|(_, o)| o.upgrade())
        {
            return Ok(held);
        }
        compat.retain(|(_, object)| object.strong_count() > 0);
        let made = Shape::of(form, self.inputs).make(core)?;
        compat.push((form.clone(), Arc::downgrade(&made)));
        Ok(made)
    }

    /// Forgets every render pass object and inert input the device keeps: at its teardown, as
    /// each holds the core.
    pub(crate) fn clear(&self) {
        let mut kept = lock(&self.kept);
        kept.passes.clear();
        kept.inert.clear();
        drop(kept);
        lock(&self.compat).clear();
    }
}

/// What a render pass object's subpass references, each by its attachment's format and samples,
/// `None` for none: its colour attachments, its input attachments, its resolves and its depth and
/// stencil attachment. Two objects are compatible where these are equal but for the resolves of
/// one subpass (Vulkan's render pass compatibility).
#[cfg(test)]
pub(crate) type References = [Vec<Option<(vk::Format, vk::SampleCountFlags)>>; 4];

#[cfg(test)]
impl Shape {
    pub(crate) fn references(&self) -> References {
        let of = |at: &Option<u32>| {
            at.map(|at| {
                let a = &self.attachments[at as usize];
                (a.format, a.samples)
            })
        };
        [
            self.colors.iter().map(of).collect(),
            self.inputs.iter().map(of).collect(),
            self.resolves.iter().map(of).collect(),
            vec![of(&self.depth_stencil)],
        ]
    }

    /// Each attachment's load and its stencil load.
    pub(crate) fn loads(&self) -> Vec<(vk::AttachmentLoadOp, vk::AttachmentLoadOp)> {
        (self.attachments.iter())
            .map(|a| (a.load, a.stencil_load))
            .collect()
    }
}

/// Whether `t`, a colour attachment below the device's input bound, is its subpass's own input
/// attachment: its view takes the input attachment usage, and the pass renders it in place, not
/// through a stand-in.
pub(crate) fn own_input(t: &Target) -> bool {
    t.stand_in.is_none()
        && t.attachment.aspects == vk::ImageAspectFlags::COLOR
        && t.attachment.input()
}

/// What a pass's begins name: its render pass object, and the twin that loads every attachment;
/// its framebuffer; and its clear values, by attachment. A command buffer keeps what it holds
/// until it retires ([`Begun::held`]).
pub(crate) struct Begun {
    held: Arc<BegunHeld>,
    clears: Vec<vk::ClearValue>,
}

/// The objects of a pass's begins that its command buffer keeps.
pub(crate) struct BegunHeld {
    begin: Arc<Object>,
    resume: Arc<Object>,
    framebuffer: Arc<Framebuffer>,
}

impl Begun {
    /// The objects its command buffer keeps until it retires.
    pub(crate) fn held(&self) -> &Arc<BegunHeld> {
        &self.held
    }

    /// Records `vkCmdBeginRenderPass2` of `pass` into `command`; `resumed`, again after the
    /// encoder ended it early, through the twin that loads every attachment.
    ///
    /// # Safety
    ///
    /// As [`Pass::begin`]'s.
    pub(crate) unsafe fn begin(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pass: &Pass,
        resumed: bool,
    ) {
        let held = &self.held;
        let object = match resumed {
            true => &held.resume,
            false => &held.begin,
        };
        let [width, height] = pass.reach;
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(object.pass)
            .framebuffer(held.framebuffer.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&self.clears);
        let contents = vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
        // SAFETY: as the caller states; the framebuffer was made with a render pass object
        // compatible with both, of the pass's views; the render area is the framebuffer's.
        unsafe { device.cmd_begin_render_pass2(command, &info, &contents) };
    }
}

/// The depth a depth target clears to.
fn depth_clear(t: &Target) -> f32 {
    // SAFETY: a depth target's clear value is a depth and stencil one (`Pass::check`).
    unsafe { t.clear.depth_stencil.depth }
}

/// The stencil a stencil target clears to.
fn stencil_clear(t: &Target) -> u32 {
    // SAFETY: a stencil target's clear value is a depth and stencil one (`Pass::check`).
    unsafe { t.clear.depth_stencil.stencil }
}

/// One attachment of a pass as its render pass object takes it: its description, its view and
/// its clear value.
struct Laid {
    described: Described,
    view: vk::ImageView,
    clear: vk::ClearValue,
}

/// A colour attachment `t` of `pass`, in place or through its stand-in.
fn color(t: &Target) -> Laid {
    let a = &t.attachment;
    let ops = (t.load, t.store);
    match &t.stand_in {
        Some(s) => Laid {
            described: Described::color(
                a.format,
                a.samples,
                ops,
                vk::ImageLayout::ATTACHMENT_OPTIMAL,
            ),
            view: s.view,
            clear: t.clear,
        },
        None => Laid {
            described: Described::color(a.format, a.samples, ops, t.layout),
            view: a.view,
            clear: t.clear,
        },
    }
}

/// What a pass's begins name, on `core`'s device without the feedback loop.
///
/// Err: [`Gap::RenderPass`](crate::Gap::RenderPass) of
/// [`RenderPassKind::InertInput`](crate::RenderPassKind::InertInput) where an inert input the pass
/// needs is not made; [`Error::Vulkan`] where a render pass object, a framebuffer or an inert
/// input cannot be made.
pub(crate) fn begun(core: &Arc<Core>, pass: &Pass) -> Result<Begun, Error> {
    let passes = &core.render_passes;
    let mut laid: Vec<Laid> = Vec::new();
    let mut push = |l: Laid| {
        laid.push(l);
        laid.len() as u32 - 1
    };
    let metal = pass.colors.len();
    let mut colors: Vec<Option<u32>> = Vec::with_capacity(metal + pass.planes.len());
    for t in &pass.colors {
        colors.push(t.as_ref().map(|t| push(color(t))));
    }
    for t in &pass.planes {
        colors.push(Some(push(color(t))));
    }
    // One depth and stencil attachment: the depth target's view, which the stencil target's is
    // where both are set (`Pass::check`). An aspect of its format the pass does not attach is
    // loaded and not stored, so its texels stay.
    let kept_ops = (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::NONE);
    let unused = (
        vk::AttachmentLoadOp::DONT_CARE,
        vk::AttachmentStoreOp::DONT_CARE,
    );
    let depth_stencil = match (&pass.depth, &pass.stencil) {
        (None, None) => None,
        (depth, stencil) => {
            let t = depth.as_ref().or(stencil.as_ref()).expect("one is set");
            let a = &t.attachment;
            let aspect = |target: &Option<Target>, flag| match target {
                Some(t) => (t.load, t.store),
                None if a.aspects.contains(flag) => kept_ops,
                None => unused,
            };
            let (load, store) = aspect(depth, vk::ImageAspectFlags::DEPTH);
            let (stencil_load, stencil_store) = aspect(stencil, vk::ImageAspectFlags::STENCIL);
            let clear = vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.as_ref().map_or(0.0, depth_clear),
                    stencil: stencil.as_ref().map_or(0, stencil_clear),
                },
            };
            Some(push(Laid {
                described: Described {
                    format: a.format,
                    samples: a.samples,
                    load,
                    store,
                    stencil_load,
                    stencil_store,
                    layout: t.layout,
                },
                view: a.view,
                clear,
            }))
        }
    };
    // Each resolve, written whole by each resolve as the rendering ends.
    let resolve_ops = (
        vk::AttachmentLoadOp::DONT_CARE,
        vk::AttachmentStoreOp::STORE,
    );
    let mut resolve = |r: &crate::pass::Resolve| {
        let a = &r.attachment;
        let (view, layout) = match &r.stand_in {
            Some(s) => (s.view, vk::ImageLayout::ATTACHMENT_OPTIMAL),
            None => (a.view, r.layout),
        };
        let mut described = Described::color(a.format, a.samples, resolve_ops, layout);
        if a.aspects != vk::ImageAspectFlags::COLOR {
            (described.stencil_load, described.stencil_store) = resolve_ops;
        }
        push(Laid {
            described,
            view,
            clear: vk::ClearValue::default(),
        })
    };
    let resolves: Vec<Option<u32>> =
        match (pass.colors.iter().flatten()).any(|t| t.resolve.is_some()) {
            true => (pass.colors.iter())
                .map(|t| {
                    t.as_ref()
                        .and_then(|t| t.resolve.as_deref())
                        .map(&mut resolve)
                })
                .chain(pass.planes.iter().map(|_| None))
                .collect(),
            false => Vec::new(),
        };
    let depth_resolve = pass.depth.as_ref().and_then(|t| t.resolve.as_deref());
    let stencil_resolve = pass.stencil.as_ref().and_then(|t| t.resolve.as_deref());
    let depth_stencil_resolve = depth_resolve.or(stencil_resolve).map(|r| {
        (
            resolve(r),
            depth_resolve.map_or(vk::ResolveModeFlags::NONE, |r| r.mode),
            stencil_resolve.map_or(vk::ResolveModeFlags::NONE, |r| r.mode),
        )
    });
    // Each colour attachment below the bound but a second plane is an input attachment: its own,
    // or an inert one of its format and samples. The device's list is held from the inert inputs
    // to the render pass objects that name them.
    let mut kept = lock(&passes.kept);
    let mut inert = Vec::new();
    let mut inputs = Vec::new();
    for (index, t) in pass.colors.iter().enumerate().take(passes.inputs()) {
        let input = match t {
            None => None,
            Some(t) if own_input(t) => colors[index],
            Some(t) => {
                let a = &t.attachment;
                let image = kept.inert(
                    core,
                    (a.format, a.samples),
                    (pass.reach, pass.layers),
                    InertCause::of(t),
                )?;
                let (view, _, _) = image.inert_view().expect("an inert input has its view");
                inert.push(image);
                Some(push(Laid {
                    described: Described::color(
                        a.format,
                        a.samples,
                        kept_ops,
                        vk::ImageLayout::GENERAL,
                    ),
                    view,
                    clear: vk::ClearValue::default(),
                }))
            }
        };
        inputs.push(input);
    }
    let shape = Shape {
        attachments: laid.iter().map(|l| l.described).collect(),
        colors,
        inputs,
        resolves,
        depth_stencil,
        depth_stencil_resolve,
    };
    let resumed = shape.resumed();
    let begin = kept.pass(core, &shape)?;
    let resume = match resumed == shape {
        true => Arc::clone(&begin),
        false => kept.pass(core, &resumed)?,
    };
    drop(kept);
    let views: Vec<vk::ImageView> = laid.iter().map(|l| l.view).collect();
    let framebuffer = framebuffer(core, &resume, &views, pass, inert)?;
    Ok(Begun {
        held: Arc::new(BegunHeld {
            begin,
            resume,
            framebuffer,
        }),
        clears: laid.iter().map(|l| l.clear).collect(),
    })
}

/// A framebuffer of `views`, made with `pass`, at `p`'s render area and layers, holding `inert`.
///
/// Err: [`Error::Vulkan`] where it cannot be made.
fn framebuffer(
    core: &Arc<Core>,
    pass: &Arc<Object>,
    views: &[vk::ImageView],
    p: &Pass,
    inert: Vec<Arc<Image>>,
) -> Result<Arc<Framebuffer>, Error> {
    let [width, height] = p.reach;
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(pass.pass)
        .attachments(views)
        .width(width)
        .height(height)
        .layers(p.layers);
    // SAFETY: the info is valid: each view is of one level with the identity swizzle, of its
    // attachment's format and samples and of the usage its references need, its level at least
    // the render area, which lies inside the smallest attachment's level, and its layers at least
    // the pass's (`VUID-VkFramebufferCreateInfo-flags-04533` to `-04535`).
    let made = unsafe { core.device.create_framebuffer(&info, None) }
        .map_err(Error::vulkan("vkCreateFramebuffer"))?;
    core.counters.rise(Gauge::Framebuffers);
    Ok(Arc::new(Framebuffer {
        core: Arc::clone(core),
        framebuffer: made,
        _pass: Arc::clone(pass),
        _inert: inert,
    }))
}
