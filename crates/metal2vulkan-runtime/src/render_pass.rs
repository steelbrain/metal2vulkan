//! Render pass objects: how a device without the attachment feedback loop renders a pass.
//!
//! Such a device (`floor::Capabilities::feedback_loop` false) renders every pass through a core render pass
//! object (`vkCmdBeginRenderPass2`), with a framebuffer of its views, in place of
//! dynamic rendering, and makes every render pipeline against a render pass object of its
//! attachments' formats and samples ([`RenderPasses::compat`]), in one of two forms:
//!
//! - Own inputs: the subpass takes each colour attachment below
//!   `Capabilities::in_place_colors`, including any second plane, as the
//!   input attachment of the same index too, in the general layout, the one Vulkan leaves a colour
//!   and input attachment of one subpass (`VUID-VkSubpassDescription2-layout-02528`), and depends
//!   on itself, from colour attachment writes to input attachment reads, by region, so a barrier
//!   may be recorded inside it. A pass takes it where each colour it attaches below that bound is
//!   its own input ([`own_input`]): its view takes the input attachment usage, is of no 3D image,
//!   and the pass renders it in place. A draw of it reads such a colour at its own pixel in place
//!   (`crate::render_encoder`).
//! - No inputs: the subpass takes no input attachment and has no dependency. Every other pass
//!   takes it, and a draw of it reads an attachment through the copy form.
//!
//! Each render pipeline content can make its `VkPipeline`s against either form's object of its
//! formats (`crate::render`), and a draw takes the one of its current rendering's form. So
//! the object a pipeline is made against is a function of the attachments' formats and samples and
//! of the form alone, which the pipeline state knows ([`Form`]): one `VkPipeline` of each form
//! serves every pass of those formats, by Vulkan's render pass compatibility (Vulkan 1.4, section
//! 8.3), which compares the attachment references' formats and samples, and ignores the
//! attachments' layouts, their load and store operations and, of one subpass, its resolves. The
//! pass's object and the pipeline's lay the colours, the second planes and the depth and stencil
//! attachment first, in the same order, with the same input references and dependencies, so they
//! are otherwise identical, as that section asks; a pass's resolves come after them, which render
//! passes of one subpass may differ in. Each input reference names its colour attachment itself,
//! so the input attachments of both alias the same colour slots.
//!
//! Where a single subpass can miss colour writes (`DriverBug::InputAttachmentReads`), a pass
//! with single-sample inputs uses them again in a second subpass that records no draws and
//! preserves its other attachments.
//! The pipeline and the pass agree on this from their form, formats and samples alone.
//! Multisample passes keep one subpass, so their resolves may still differ. A pass that
//! can use its own inputs ([`Begun::inputs`]) may start without them ([`Begun::deferred_inputs`])
//! and switch to that form at the first draw that needs it.
//!
//! A pass has its own object, a framebuffer of its views made with that object, and clear values.
//! An early end makes a compatible object that loads what the first rendering stored
//! ([`Begun::resume`]). An uninterrupted resolve of transient colours can instead use a compatible
//! object that discards the samples ([`Begun::execute`]). In that case a secondary holds the
//! draws until the stores are known. Both objects can use the same framebuffer. Each command
//! buffer keeps what its passes began through until it retires. The device keeps the last [`KEPT`]
//! render pass objects its passes began, and the last [`KEPT`] framebuffers ([`Framed`]): a
//! framebuffer names its views and was made with an object, and a texture frees its views as it
//! goes, after which Vulkan may give another view a freed one's handle, and "once an object is
//! freed or destroyed it must not be accessed again, either directly or via access through another
//! object" (vkspec 1.4.366, 3.3.1, Object Lifetime). So a kept framebuffer is begun again only
//! where its object and every view are alive and the pass's own, which [`Framed::matches`] holds,
//! and one whose object or a view is gone matches no pass and goes at the next miss. It may
//! outlive them, as Vulkan destroys objects in any order but a parent after its children, and "when
//! destroying or freeing an object, implementations must not access any memory or other objects
//! that may otherwise be accessed when the object is accessed" (the same section). A command
//! buffer keeps each framebuffer it began a pass through until it retires, whether or not the
//! device's list still holds it, so none is freed while pending work names it.
//! An imageless framebuffer, which names no view, is not taken: it states each attachment's format
//! list, at least the attachment's format (`VUID-VkFramebufferCreateInfo-flags-03205`), equal to the
//! list its image was made with (`VUID-VkRenderPassBeginInfo-framebuffer-03214`), and a drawable's
//! swapchain may make its images with none. A depth or stencil format's aspect the pass does not
//! attach is loaded and not stored (`VK_ATTACHMENT_STORE_OP_NONE`), so its texels stay as they
//! were, as a dynamic rendering without that attachment leaves them. So is an aspect of a resolve's
//! format that the pass does not resolve.

use crate::counters::Gauge;
use crate::device::{lock, Core};
use crate::error::Error;
use crate::last_used::LastUsed;
use crate::pass::{Pass, RenderPassDescriptor, Resolve, StoreAction, Target};
use crate::reaper::{Free, Job};
use crate::stencil_values::Values;
use crate::texture::{Attachment, AttachmentView};
use ash::vk;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The most render pass objects, and the most framebuffers, the device keeps for its recent
/// passes.
pub(crate) const KEPT: usize = 256;

#[cfg(test)]
thread_local! {
    /// The framebuffers this thread's passes made (`vkCreateFramebuffer`), which a test reads.
    pub(crate) static FRAMEBUFFERS_MADE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Empty final subpasses this thread recorded.
    #[cfg(any(m2v_gpu, m2v_cpu_icd))]
    pub(crate) static STORE_SUBPASSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The objects this thread passed to `vkCmdBeginRenderPass2` since [`log_begins`], each with
    /// its subpass contents; `None`, and nothing logged, for a test that reads none.
    #[cfg(any(m2v_gpu, m2v_cpu_icd))]
    static BEGINS: std::cell::RefCell<Option<Vec<(vk::RenderPass, vk::SubpassContents)>>> =
        const { std::cell::RefCell::new(None) };
}

/// For the device tests: logs this thread's render pass begins from now, for
/// [`RenderPasses::begins`].
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn log_begins() {
    BEGINS.set(Some(Vec::new()));
}

/// The attachments' formats and samples of a pass, which a render pipeline knows: what a render
/// pass object it is made against holds, and what Vulkan's render pass compatibility compares.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Form {
    /// Each colour attachment's format by index, `UNDEFINED` for none, and past them the second
    /// planes of the colours Metal holds in two planes.
    pub(crate) colors: Vec<vk::Format>,
    /// The depth and the stencil attachment's formats, `UNDEFINED` for none: one attachment of
    /// the format, where both are set.
    pub(crate) depth: vk::Format,
    pub(crate) stencil: vk::Format,
    pub(crate) samples: vk::SampleCountFlags,
}

impl Form {
    /// `pass`'s: its colour formats (`Pass::formats`), its depth and stencil attachments' formats,
    /// `UNDEFINED` without one, and its attachments' samples.
    pub(crate) fn of(pass: &Pass) -> Form {
        let format = |t: Option<&Target>| t.map_or(vk::Format::UNDEFINED, |t| t.attachment.format);
        Form {
            colors: pass.formats.as_slice().to_vec(),
            depth: format(pass.depth.as_ref()),
            stencil: format(pass.stencil.as_ref()),
            samples: pass.samples,
        }
    }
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
    /// A colour attachment's. Its format has no stencil, whose load Vulkan ignores: it is a load,
    /// as a begin again's is ([`Shape::resumed`]), so a pass that loads its colours begins again
    /// through its own object.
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
            stencil_load: vk::AttachmentLoadOp::LOAD,
            stencil_store: vk::AttachmentStoreOp::DONT_CARE,
            layout,
        }
    }
}

/// A render pass object's attachments and the references of its drawing subpass, each by
/// its place in `attachments`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    attachments: Vec<Described>,
    /// Each colour attachment's, by index, then each second plane's; `None` for an index the pass
    /// does not attach.
    colors: Vec<Option<u32>>,
    /// Of the own inputs form, each input attachment's, by its `InputAttachmentIndex`: its colour
    /// attachment's. `None` for the no inputs form, whose subpass takes none and has no
    /// dependency.
    inputs: Option<Vec<Option<u32>>>,
    /// Each colour attachment's resolve, as `colors`; empty where none resolves.
    resolves: Vec<Option<u32>>,
    depth_stencil: Option<u32>,
    /// The depth and stencil attachment's resolve, with its depth and its stencil mode.
    depth_stencil_resolve: Option<(u32, vk::ResolveModeFlags, vk::ResolveModeFlags)>,
    /// The colour its draws' stencil outputs go to (`crate::stencil_values`), which every begin
    /// clears.
    values: Option<u32>,
}

impl Shape {
    /// The object a pipeline of `form` is made against, of the own inputs form with its first
    /// `inputs` colours for its inputs, or, where `inputs` is 0, of the no inputs form: its attachments loaded and stored, the colours of the own
    /// inputs form in the general layout, and the rest in the attachment layout.
    pub(crate) fn of(form: &Form, inputs: u32) -> Shape {
        let mut attachments = Vec::new();
        let ops = (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE);
        let layout = match inputs {
            0 => vk::ImageLayout::ATTACHMENT_OPTIMAL,
            _ => vk::ImageLayout::GENERAL,
        };
        let colors: Vec<Option<u32>> = (form.colors.iter())
            .map(|&format| {
                (format != vk::Format::UNDEFINED).then(|| {
                    attachments.push(Described::color(format, form.samples, ops, layout));
                    attachments.len() as u32 - 1
                })
            })
            .collect();
        let inputs = (inputs > 0).then(|| colors[..colors.len().min(inputs as usize)].to_vec());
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
            values: None,
        }
    }

    /// Discard the transient colours, depth and stencil. An aspect the pass did not attach
    /// keeps its NONE store. The resolves still store their results.
    fn discarding_sources(&self) -> Shape {
        let mut shape = self.clone();
        for &at in self.colors.iter().flatten() {
            shape.attachments[at as usize].store = vk::AttachmentStoreOp::DONT_CARE;
        }
        if let Some(at) = self.depth_stencil {
            let a = &mut shape.attachments[at as usize];
            for op in [&mut a.store, &mut a.stencil_store] {
                if *op == vk::AttachmentStoreOp::STORE {
                    *op = vk::AttachmentStoreOp::DONT_CARE;
                }
            }
        }
        shape
    }

    /// The same object with every attachment but a resolve's and the stencil values' loaded: a
    /// pass's begin again after its encoder ended its rendering early, which loads what it stored.
    /// A resolve's attachment, of which each resolve writes an aspect whole or not at all, keeps
    /// its loads.
    pub(crate) fn resumed(&self) -> Shape {
        let mut shape = self.clone();
        for a in &mut shape.attachments {
            a.load = vk::AttachmentLoadOp::LOAD;
            a.stencil_load = vk::AttachmentLoadOp::LOAD;
        }
        let others = (self.resolves.iter().flatten())
            .chain((self.depth_stencil_resolve.iter()).map(|(at, _, _)| at))
            .chain(&self.values);
        for &at in others {
            shape.attachments[at as usize] = self.attachments[at as usize];
        }
        shape
    }

    /// Whether a second subpass can keep the colour inputs in use until their stores.
    /// A pass with a resolve needs a single subpass for compatibility with the pipeline's
    /// object, which has no resolves.
    pub(crate) fn can_separate_stores(&self) -> bool {
        self.inputs.iter().flatten().any(Option::is_some)
            && self.resolves.is_empty()
            && self.depth_stencil_resolve.is_none()
            && self
                .attachments
                .iter()
                .all(|a| a.samples == vk::SampleCountFlags::TYPE_1)
    }

    /// The attachments the second subpass preserves: each one its inputs do not name, so the
    /// depth and stencil attachment and the colours past its inputs. The contents
    /// of an attachment an earlier subpass uses "become undefined at the start of a subpass" that
    /// depends on it, where "the attachment is not used or preserved in subpass S" (vkspec 1.4.366,
    /// `VkSubpassDescription`), and the pass stores them.
    pub(crate) fn preserved(&self) -> Vec<u32> {
        let input = |at| self.inputs.iter().flatten().any(|&input| input == Some(at));
        (0..self.attachments.len() as u32)
            .filter(|&at| !input(at))
            .collect()
    }

    /// Makes the render pass object on `core`'s device. For the device tests, the make first runs
    /// `Stands::render_pass_makes`, and fails out of device memory in place of the driver's call
    /// while `Stands::fail_render_passes` takes one.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    fn make(&self, core: &Arc<Core>) -> Result<Arc<Object>, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        crate::encoded::at(&core.stands.render_pass_makes);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if crate::record::fails(&core.stands.fail_render_passes) {
            return Err(Error::Vulkan {
                call: "vkCreateRenderPass2",
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            });
        }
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
        let inputs: Vec<_> = (self.inputs.iter().flatten())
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
        // Only the own inputs form can read colours through input attachments. Order those
        // reads after the colour writes of earlier primitives in the same draw.
        let ordered = self.inputs.is_some() && core.capabilities.raster_order;
        if ordered {
            subpass = subpass.flags(
                vk::SubpassDescriptionFlags::RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_EXT,
            );
        }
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
        // The own inputs form's two dependencies, of the subpass on itself, by region
        // (`VUID-VkSubpassDependency2-srcSubpass-06810`): a barrier recorded inside it orders its
        // colour attachment writes before its input attachment reads, or a fragment function's
        // reads before its colour attachment writes, an execution dependency alone. A barrier's
        // scopes lie in one of them (`VUID-vkCmdPipelineBarrier2-None-07889`).
        let itself = vk::SubpassDependency2::default()
            .src_subpass(0)
            .dst_subpass(0)
            .dependency_flags(vk::DependencyFlags::BY_REGION);
        let reads = itself
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ);
        let writes = itself
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT);
        // Input references count as uses even with no draws. The colour stores happen in
        // the last subpass that uses them (Vulkan, Render Pass Store Operations). The
        // drawing subpass and the pipelines made against it still have index zero.
        let separate = core.has_bug(crate::floor::DriverBug::InputAttachmentReads)
            && self.can_separate_stores();
        let preserved = match separate {
            true => self.preserved(),
            false => Vec::new(),
        };
        let stores = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .input_attachments(&inputs)
            .preserve_attachments(&preserved);
        let subpasses = [subpass, stores];
        let dependencies = [reads, writes, reads.dst_subpass(1)];
        let dependency_count = if separate {
            3
        } else if self.inputs.is_some() {
            2
        } else {
            0
        };
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses[..1 + usize::from(separate)])
            .dependencies(&dependencies[..dependency_count]);
        // SAFETY: the info is valid: each attachment's layout suits each reference to it, a colour
        // attachment that is an input attachment too in the general layout, and each dependency
        // is by region in framebuffer-space stages, on the same or an earlier subpass.
        let pass = unsafe { core.device.create_render_pass2(&info, None) }
            .map_err(Error::vulkan("vkCreateRenderPass2"))?;
        core.counters.rise(Gauge::RenderPasses);
        Ok(Arc::new(Object {
            core: Arc::clone(core),
            pass,
            separate,
            ordered,
        }))
    }
}

/// A render pass object, freed through the reaper once no pipeline, framebuffer, command buffer
/// or the device's list holds it: after the pipelines made against it, whose frees its holder gave
/// the reaper first.
pub(crate) struct Object {
    core: Arc<Core>,
    pass: vk::RenderPass,
    /// A second subpass holds the inputs for their stores.
    pub(crate) separate: bool,
    /// The subpass orders colour input attachment reads within a draw
    /// (`VK_SUBPASS_DESCRIPTION_RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_BIT_EXT`): a pipeline
    /// made against it that reads input attachments takes the blend flag that orders its reads
    /// (`RenderCompiled::create`), and one that reads none takes none.
    pub(crate) ordered: bool,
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

/// A framebuffer of a pass's views, freed through the reaper once neither the device's list nor
/// a command buffer not yet retired holds it. Each pass that begins through it holds the render
/// pass object it was made with ([`BegunHeld`]).
struct Framebuffer {
    core: Arc<Core>,
    framebuffer: vk::Framebuffer,
}

impl Drop for Framebuffer {
    fn drop(&mut self) {
        (self.core.reaper).give(Job::Free(Free::Framebuffer(self.framebuffer)));
    }
}

/// What a framebuffer the device keeps was made of: the render pass object it was made with, its
/// render area and layers, and each of its views as its texture holds it, by its place in the
/// object's attachments. Each is held weakly, so a kept framebuffer keeps no object or view
/// alive: a `Weak` keeps only its allocation, which no other object or view can then take.
struct Framed {
    pass: Weak<Object>,
    reach: [u32; 2],
    layers: u32,
    views: Vec<Weak<AttachmentView>>,
}

impl PartialEq for Framed {
    /// Of the same object and views, each by its allocation.
    fn eq(&self, other: &Framed) -> bool {
        self.pass.ptr_eq(&other.pass)
            && self.reach == other.reach
            && self.layers == other.layers
            && self.views.len() == other.views.len()
            && (self.views.iter().zip(&other.views)).all(|(a, b)| a.ptr_eq(b))
    }
}

impl Framed {
    /// Whether the framebuffer is the one a pass of `p` begins through `pass` and the views of
    /// `laid`: of the same object and the same views, by address, and of the same render area and
    /// layers. The pass holds `pass` and each view by an `Arc`, so each is alive, and a view is
    /// freed neither by its texture's list while a hold of it lives, nor, a stand-in's or a resolve
    /// image's, while its texture does, which the pass holds (`crate::texture::AttachmentView`), so
    /// its handle is valid. A `Weak` of the same address is of that same allocation, as a
    /// `Weak` keeps its allocation, and no other object or view takes it while the `Weak` lives:
    /// so a match is a framebuffer made with that live object and those live views, and one whose
    /// object or a view is gone, which Vulkan forbids beginning ("must not be accessed again ...
    /// via access through another object"), matches no pass. No `Weak` is upgraded: the pass's own
    /// holds prove them alive.
    fn matches(&self, pass: &Arc<Object>, p: &Pass, laid: &[Laid]) -> bool {
        let same = |w: &Weak<AttachmentView>, l: &Laid| Weak::as_ptr(w) == Arc::as_ptr(l.view);
        Weak::as_ptr(&self.pass) == Arc::as_ptr(pass)
            && self.reach == p.reach
            && self.layers == p.layers
            && self.views.len() == laid.len()
            && self.views.iter().zip(laid).all(|(w, l)| same(w, l))
    }

    /// Whether its object and each of its views are alive, so a pass may match it.
    fn lives(&self) -> bool {
        self.pass.strong_count() > 0 && self.views.iter().all(|v| v.strong_count() > 0)
    }
}

/// The render pass objects and framebuffers a device without the feedback loop keeps for its
/// recent passes: the last [`KEPT`] of each.
struct Keeps {
    passes: LastUsed<Shape, Arc<Object>>,
    framebuffers: LastUsed<Framed, Arc<Framebuffer>>,
}

/// A render pass object pipelines are made against: of `form`, of the own inputs form where
/// `inputs`, else of the no inputs form.
struct Compat {
    form: Form,
    inputs: bool,
    object: Weak<Object>,
}

/// The render pass objects a device without the feedback loop keeps.
pub(crate) struct RenderPasses {
    /// The render pass objects pipelines are made against, held by the pipeline contents made
    /// against each.
    compat: Mutex<Vec<Compat>>,
    /// Held to look and to keep alone: a pass whose objects are kept begins while the driver
    /// makes another's, and what the lists let go drops, a job for the reaper each, once it is let
    /// go.
    kept: Mutex<Keeps>,
}

impl RenderPasses {
    pub(crate) fn new() -> RenderPasses {
        RenderPasses {
            compat: Mutex::new(Vec::new()),
            kept: Mutex::new(Keeps {
                passes: LastUsed::new(KEPT),
                framebuffers: LastUsed::new(KEPT),
            }),
        }
    }

    /// For the device tests: this thread's begins since [`log_begins`], whose log ends here, while
    /// the device still keeps their objects. Each reads as its contents, `inline` or `secondary`,
    /// then each attachment's load and store, in the object's order: the colours by index with the
    /// holes skipped, then depth and stencil (the two stores in that order), then the resolves;
    /// after a depth and stencil resolve's, its stencil's where they are not its depth's.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn begins(&self) -> Vec<String> {
        let kept = lock(&self.kept);
        let begun = BEGINS.take().expect("the begins are logged");
        (begun.into_iter())
            .map(|(pass, contents)| {
                let (shape, _) = (kept.passes.each())
                    .find(|(_, object)| object.pass == pass)
                    .expect("the device keeps the render pass object");
                let mut text = String::from(match contents {
                    vk::SubpassContents::SECONDARY_COMMAND_BUFFERS => "secondary",
                    _ => "inline",
                });
                let store = |op| match op {
                    vk::AttachmentStoreOp::STORE => "/store",
                    vk::AttachmentStoreOp::DONT_CARE => "/discard",
                    _ => "/none",
                };
                let load = |op| match op {
                    vk::AttachmentLoadOp::LOAD => " load",
                    vk::AttachmentLoadOp::CLEAR => " clear",
                    _ => " any",
                };
                for (at, a) in shape.attachments.iter().enumerate() {
                    text.push_str(load(a.load));
                    text.push_str(store(a.store));
                    if shape.depth_stencil == Some(at as u32) {
                        text.push_str(store(a.stencil_store));
                    }
                    let into = shape.depth_stencil_resolve.map(|(at, _, _)| at);
                    let stencil = (a.stencil_load, a.stencil_store);
                    if into == Some(at as u32) && stencil != (a.load, a.store) {
                        text.push_str(" stencil");
                        text.push_str(load(a.stencil_load));
                        text.push_str(store(a.stencil_store));
                    }
                }
                text
            })
            .collect()
    }

    /// The render pass object of `shape`: the one the device keeps, else a new one, which it
    /// keeps.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    fn pass(&self, core: &Arc<Core>, shape: &Shape) -> Result<Arc<Object>, Error> {
        let kept = lock(&self.kept).passes.find(|s| s == shape);
        match kept {
            Some(kept) => Ok(kept),
            None => self.make_pass(core, shape),
        }
    }

    /// A new render pass object of `shape`, which the device keeps, or the one another thread
    /// kept meanwhile.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    fn make_pass(&self, core: &Arc<Core>, shape: &Shape) -> Result<Arc<Object>, Error> {
        let made = shape.make(core)?;
        let (kept, _gone) = lock(&self.kept).passes.keep(shape.clone(), made);
        Ok(kept)
    }

    /// The render pass object of `shape` and the framebuffer of `p`'s views, `laid`, made with
    /// it: the ones the device keeps ([`Framed::matches`]), else new ones, which it keeps, a
    /// framebuffer in place of every one whose object or a view is gone.
    ///
    /// Err: [`Error::Vulkan`] where one cannot be made.
    fn begin(
        &self,
        core: &Arc<Core>,
        shape: &Shape,
        p: &Pass,
        laid: &[Laid],
    ) -> Result<(Arc<Object>, Arc<Framebuffer>), Error> {
        let mut kept = lock(&self.kept);
        let object = kept.passes.find(|s| s == shape);
        let framebuffer = (object.as_ref())
            .and_then(|object| (kept.framebuffers).find(|f| f.matches(object, p, laid)));
        drop(kept);
        let object = match object {
            Some(object) => object,
            None => self.make_pass(core, shape)?,
        };
        if let Some(framebuffer) = framebuffer {
            return Ok((object, framebuffer));
        }
        let made = framebuffer_of(core, &object, laid, p)?;
        let framed = Framed {
            pass: Arc::downgrade(&object),
            reach: p.reach,
            layers: p.layers,
            views: laid.iter().map(|l| Arc::downgrade(l.view)).collect(),
        };
        let mut kept = lock(&self.kept);
        let dead = kept.framebuffers.retain(Framed::lives);
        let (framebuffer, gone) = kept.framebuffers.keep(framed, made);
        drop(kept);
        drop((dead, gone));
        Ok((object, framebuffer))
    }

    /// The render pass object a render pipeline of `form` is made against, of the own inputs
    /// form where `inputs`, else of the no inputs form: the one the device holds of them while a
    /// pipeline content holds it, else a new one.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    pub(crate) fn compat(
        &self,
        core: &Arc<Core>,
        form: &Form,
        inputs: bool,
    ) -> Result<Arc<Object>, Error> {
        let of = |compat: &[Compat]| {
            (compat.iter())
                .find(|c| c.form == *form && c.inputs == inputs)
                .and_then(|c| c.object.upgrade())
        };
        let held = of(&lock(&self.compat));
        if let Some(held) = held {
            return Ok(held);
        }
        // Made with no lock held, and dropped past it where another thread's is held by now.
        let count = u32::from(inputs) * core.capabilities.in_place_colors;
        let made = Shape::of(form, count).make(core)?;
        let mut compat = lock(&self.compat);
        if let Some(held) = of(&compat) {
            return Ok(held);
        }
        compat.retain(|c| c.object.strong_count() > 0);
        compat.push(Compat {
            form: form.clone(),
            inputs,
            object: Arc::downgrade(&made),
        });
        Ok(made)
    }

    /// Forgets every render pass object and framebuffer the device keeps: at its teardown, as
    /// each holds the core.
    pub(crate) fn clear(&self) {
        let mut kept = lock(&self.kept);
        let framebuffers = kept.framebuffers.retain(|_| false);
        let passes = kept.passes.retain(|_| false);
        drop(kept);
        drop((framebuffers, passes));
        lock(&self.compat).clear();
    }
}

/// What a render pass object's subpass references, each by its attachment's format and samples,
/// `None` for none: its colour attachments, its input attachments (`None` for the no inputs
/// form's), its resolves and its depth and stencil attachment. Two objects are compatible where
/// these are equal but for the resolves of one subpass (Vulkan's render pass compatibility).
#[cfg(test)]
pub(crate) type References = (
    [Vec<Option<(vk::Format, vk::SampleCountFlags)>>; 3],
    Option<Vec<Option<(vk::Format, vk::SampleCountFlags)>>>,
);

#[cfg(test)]
impl Shape {
    pub(crate) fn references(&self) -> References {
        let of = |at: &Option<u32>| {
            at.map(|at| {
                let a = &self.attachments[at as usize];
                (a.format, a.samples)
            })
        };
        (
            [
                self.colors.iter().map(of).collect(),
                self.resolves.iter().map(of).collect(),
                vec![of(&self.depth_stencil)],
            ],
            (self.inputs.as_ref()).map(|inputs| inputs.iter().map(of).collect()),
        )
    }

    /// Whether each input reference names its colour attachment of the same index.
    pub(crate) fn inputs_are_colors(&self) -> bool {
        (self.inputs.iter().flatten().enumerate()).all(|(at, input)| self.colors[at] == *input)
    }

    /// Each attachment's load and its stencil load.
    pub(crate) fn loads(&self) -> Vec<(vk::AttachmentLoadOp, vk::AttachmentLoadOp)> {
        (self.attachments.iter())
            .map(|a| (a.load, a.stencil_load))
            .collect()
    }
}

/// Whether `t`, a colour attachment below `Capabilities::in_place_colors`, is its subpass's own input
/// attachment in a pass of the own inputs form: its view takes the input attachment usage and is
/// of no 3D image, and the pass renders it in place, not through a stand-in.
pub(crate) fn own_input(t: &Target) -> bool {
    t.stand_in.is_none()
        && t.attachment.aspects == vk::ImageAspectFlags::COLOR
        && t.attachment.input()
}

/// Whether `pass` renders through the own inputs form: each colour attachment (including any
/// second plane) below `Capabilities::in_place_colors` is its own input ([`own_input`]), and the driver reads
/// an input at the layer the fragment renders (`DriverBug::LayeredInputReads`).
pub(crate) fn own_inputs(core: &Core, pass: &Pass) -> bool {
    let count = core.capabilities.in_place_colors;
    pass.input_colors(count).flatten().all(own_input)
        && (pass.layers == 1 || !core.has_bug(crate::floor::DriverBug::LayeredInputReads))
}

/// Transient multisample colours, each resolved into a persistent texture. A copy out of a
/// resolve image or a stand-in reads only that single-sample image, which [`resolved`] always
/// stores. Depth and stencil may accompany the colours where they too are transient and the
/// pass does not keep them. A rendering which might be resumed still has to keep every sample.
pub(crate) fn transient_resolve(pass: &Pass, descriptor: &RenderPassDescriptor) -> bool {
    let transient = |t: &Target| {
        t.writes_whole(pass.reach)
            && t.attachment
                .view_usage
                .contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
    };
    let scratch = |target: &Option<Target>, action| {
        target
            .as_ref()
            .is_none_or(|t| action == StoreAction::DontCare && t.resolve.is_none() && transient(t))
    };
    pass.resolving
        && pass.objects.is_some()
        && pass.layers == 1
        && scratch(&pass.depth, descriptor.depth_attachment.store_action)
        && scratch(&pass.stencil, descriptor.stencil_attachment.store_action)
        && pass.planes.is_empty()
        && descriptor.visibility_result_buffer.is_none()
        && pass
            .colors
            .iter()
            .zip(&descriptor.color_attachments)
            .all(|(target, a)| {
                let Some(t) = target else { return true };
                a.store_action == StoreAction::MultisampleResolve
                    && transient(t)
                    && t.stand_in.is_none()
                    && t.ycbcr.is_none()
                    && t.resolve.as_ref().is_some_and(|r| {
                        r.texture.descriptor().storage_mode != crate::StorageMode::Memoryless
                    })
            })
}

/// A pass's render pass object and its compatible twin, framebuffer, clear values by
/// attachment and form. A command buffer keeps the objects until it retires ([`Begun::held`]).
pub(crate) struct Begun {
    held: Arc<BegunHeld>,
    clears: Vec<vk::ClearValue>,
    inputs: bool,
    /// The pass can read in place but still renders without input attachments.
    pub(crate) deferred_inputs: bool,
}

/// The objects of a pass's begins that its command buffer keeps.
pub(crate) struct BegunHeld {
    begin: Arc<Object>,
    /// Both possible twins come from this shape. Keep it out of the render encoder, which
    /// holds the pass inline (`tests::command`'s bound on its size).
    shape: Shape,
    /// A compatible object, either for a resume after an interruption, or for the final
    /// resolve of an uninterrupted rendering. Only one of the two can be recorded.
    twin: OnceLock<Arc<Object>>,
    framebuffer: Arc<Framebuffer>,
}

impl Begun {
    /// The objects its command buffer keeps until it retires.
    pub(crate) fn held(&self) -> &Arc<BegunHeld> {
        &self.held
    }

    /// Whether the pass can read in place ([`own_inputs`]), including where the first
    /// such read will switch it to the own inputs form.
    pub(crate) fn inputs(&self) -> bool {
        self.inputs
    }

    /// The twin of the pass's object that loads every attachment, which a begin again after the
    /// encoder ended the rendering early names: the one the device keeps, else a new one, which
    /// it keeps; the pass's own object where it loads every attachment already. Made where it is
    /// not yet, before the rendering ends, so a failed make leaves the pass as it was.
    ///
    /// Err: [`Error::Vulkan`] where it cannot be made.
    pub(crate) fn resume(&self, core: &Arc<Core>) -> Result<(), Error> {
        let held = &self.held;
        if held.twin.get().is_some() {
            return Ok(());
        }
        let resumed = held.shape.resumed();
        let twin = match resumed == held.shape {
            true => Arc::clone(&held.begin),
            false => core.render_passes.pass(core, &resumed)?,
        };
        // Only the pass's encoder sets it, and it found it empty above.
        held.twin.get_or_init(|| twin);
        Ok(())
    }

    /// Records `vkCmdBeginRenderPass2` of `pass` into `command`; `resumed`, again after the
    /// encoder ended it early, through the twin that loads every attachment, which
    /// [`resume`](Self::resume) made.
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
            true => (held.twin.get())
                .expect("the twin is made before the rendering ends early (`Begun::resume`)"),
            false => &held.begin,
        };
        // SAFETY: the caller records inline, with this framebuffer and compatible object.
        unsafe { self.start(device, command, pass, object, vk::SubpassContents::INLINE) };
    }

    /// Ends this rendering, including an empty final subpass where the inputs need it.
    ///
    /// # Safety
    ///
    /// As for [`Pass::end`].
    pub(crate) unsafe fn end(&self, device: &ash::Device, command: vk::CommandBuffer) {
        let end = vk::SubpassEndInfo::default();
        if self.held.begin.separate {
            // SAFETY: the begin and its twin both have the second subpass. Drawing and
            // its queries have ended in the first.
            let begin = vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
            unsafe { device.cmd_next_subpass2(command, &begin, &end) };
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            STORE_SUBPASSES.set(STORE_SUBPASSES.get() + 1);
        }
        // SAFETY: the caller records in this rendering, now in its last subpass.
        unsafe { device.cmd_end_render_pass2(command, &end) };
    }

    /// The first rendering's drawing commands may run under either store operation.
    pub(crate) fn inheritance(&self) -> vk::CommandBufferInheritanceInfo<'static> {
        vk::CommandBufferInheritanceInfo::default()
            .render_pass(self.held.begin.pass)
            .framebuffer(self.held.framebuffer.framebuffer)
    }

    /// Begins the first rendering for a transient resolve. Only the uninterrupted final
    /// rendering can discard the transient samples. If its object cannot be made, store.
    ///
    /// # Safety
    ///
    /// As for `begin`. The secondary was recorded with this pass's inheritance and has ended.
    pub(crate) unsafe fn execute(
        &self,
        device: &ash::Device,
        primary: vk::CommandBuffer,
        pass: &Pass,
        secondary: vk::CommandBuffer,
        discard: bool,
    ) {
        let held = &self.held;
        let object = if discard {
            let core = &held.begin.core;
            held.twin.get_or_init(|| {
                let shape = held.shape.discarding_sources();
                (core.render_passes.pass(core, &shape)).unwrap_or_else(|_| Arc::clone(&held.begin))
            })
        } else {
            &held.begin
        };
        // SAFETY: the objects differ only in store operations. The framebuffer and the
        // secondary's inheritance are compatible with both. Only this primary executes it.
        unsafe {
            self.start(
                device,
                primary,
                pass,
                object,
                vk::SubpassContents::SECONDARY_COMMAND_BUFFERS,
            );
            device.cmd_execute_commands(primary, &[secondary]);
        }
    }

    unsafe fn start(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pass: &Pass,
        object: &Object,
        contents: vk::SubpassContents,
    ) {
        let held = &self.held;
        let [width, height] = pass.reach;
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(object.pass)
            .framebuffer(held.framebuffer.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&self.clears);
        let contents = vk::SubpassBeginInfo::default().contents(contents);
        // SAFETY: as the caller states; the framebuffer was made with the pass's own object, which
        // its twin is compatible with, of the pass's views; the render area is the framebuffer's.
        unsafe { device.cmd_begin_render_pass2(command, &info, &contents) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        BEGINS.with_borrow_mut(|begins| {
            if let Some(begins) = begins {
                begins.push((object.pass, contents.contents));
            }
        });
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

/// One attachment of a pass as its render pass object takes it: its description, its view and its
/// clear value.
struct Laid<'a> {
    described: Described,
    view: &'a Arc<AttachmentView>,
    clear: vk::ClearValue,
}

/// The view a pass renders `a` through.
fn view(a: &Attachment) -> &Arc<AttachmentView> {
    a.held
        .as_ref()
        .expect("an attachment a pass renders has a view")
}

/// A colour attachment `t` of `pass`, in place or through its stand-in.
fn color(t: &Target) -> Laid<'_> {
    let a = &t.attachment;
    let ops = (t.load, t.store);
    match &t.stand_in {
        Some(s) => Laid {
            described: Described::color(a.format, a.samples, ops, s.layout),
            view: &s.view,
            clear: t.clear,
        },
        None => Laid {
            described: Described::color(a.format, a.samples, ops, t.layout),
            view: view(a),
            clear: t.clear,
        },
    }
}

/// The attachment a pass's draws leave their stencil outputs in, cleared to 0 by each begin.
fn stencil_values(values: &Values) -> Laid<'_> {
    let (a, layout) = values.rendered();
    let ops = (vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE);
    Laid {
        described: Described::color(a.format, a.samples, ops, layout),
        view: view(a),
        clear: vk::ClearValue::default(),
    }
}

/// A resolve `r` of a pass, in place or through its stand-in: written whole by each resolve as the
/// rendering ends, a depth and stencil one in both aspects.
fn resolved(r: &Resolve) -> Laid<'_> {
    let ops = (
        vk::AttachmentLoadOp::DONT_CARE,
        vk::AttachmentStoreOp::STORE,
    );
    let a = &r.attachment;
    let (view, layout) = match &r.stand_in {
        Some(s) => (&s.view, s.layout),
        None => (view(a), r.layout),
    };
    let mut described = Described::color(a.format, a.samples, ops, layout);
    if a.aspects != vk::ImageAspectFlags::COLOR {
        (described.stencil_load, described.stencil_store) = ops;
    }
    Laid {
        described,
        view,
        clear: vk::ClearValue::default(),
    }
}

/// What a pass's begins name, on `core`'s device without the feedback loop, or, with `values`, its
/// begins while its rendering takes those. With `defer`, a pass that would need two subpasses may
/// begin without inputs until the first read.
///
/// Err: [`Error::Vulkan`] where a render pass object or a framebuffer cannot be made.
pub(crate) fn begun(
    core: &Arc<Core>,
    pass: &Pass,
    defer: bool,
    values: Option<&Values>,
) -> Result<Begun, Error> {
    let mut laid: Vec<Laid> = Vec::new();
    let mut push = |l| {
        laid.push(l);
        laid.len() as u32 - 1
    };
    let value = |at: usize| values.filter(|v| v.color as usize == at);
    let attached = pass.colors.len() + pass.planes.len();
    let count = values.map_or(attached, |v| attached.max(v.color as usize + 1));
    let mut targets = (pass.colors.iter().map(Option::as_ref)).chain(pass.planes.iter().map(Some));
    // In the order of their locations, as a pipeline's object lays them.
    let colors: Vec<Option<u32>> = (0..count)
        .map(|at| {
            let target = targets.next().flatten();
            let laid = value(at).map(stencil_values).or(target.map(color));
            laid.map(&mut push)
        })
        .collect();
    // One depth and stencil attachment: the depth target's view, which the stencil target's is
    // where both are set (`Pass::check`). An aspect of its format the pass does not attach is
    // loaded and not stored, so its texels stay. One its format lacks, whose operations Vulkan
    // ignores, is a load too (`Described::color`).
    let kept_ops = (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::NONE);
    let unused = (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::DONT_CARE);
    let depth_stencil = match (&pass.depth, &pass.stencil) {
        (None, None) => None,
        (depth, stencil) => {
            let t = depth.as_ref().or(stencil.as_ref()).expect("one is set");
            let a = &t.attachment;
            let aspect = |target: &Option<Target>, flag| match target {
                Some(t) => t.ops(false),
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
                    layout: t.stand_in.as_ref().map_or(t.layout, |s| s.layout),
                },
                view: t.stand_in.as_ref().map_or_else(|| view(a), |s| &s.view),
                clear,
            }))
        }
    };
    let mut resolve = |r| push(resolved(r));
    let resolves: Vec<Option<u32>> =
        match (pass.colors.iter().flatten()).any(|t| t.resolve_in_rendering().is_some()) {
            true => (pass.colors.iter().enumerate())
                .map(|(at, t)| {
                    t.as_ref()
                        // One the values take the place of is resolved behind them.
                        .filter(|_| value(at).is_none())
                        .and_then(|t| t.resolve_in_rendering())
                        .map(&mut resolve)
                })
                .chain(std::iter::repeat(None))
                .take(count)
                .collect(),
            false => Vec::new(),
        };
    let depth_resolve = pass.depth.as_ref().and_then(|t| t.resolve.as_deref());
    let stencil_resolve = pass.stencil.as_ref().and_then(|t| t.resolve.as_deref());
    // An aspect of the resolve's format that the pass does not resolve keeps its texels too.
    let depth_stencil_resolve = depth_resolve.or(stencil_resolve).map(|r| {
        let mut into = resolved(r);
        let ops = &mut into.described;
        let keeps = |mine: Option<_>, flag| mine.is_none() && r.attachment.aspects.contains(flag);
        if keeps(depth_resolve, vk::ImageAspectFlags::DEPTH) {
            (ops.load, ops.store) = kept_ops;
        }
        if keeps(stencil_resolve, vk::ImageAspectFlags::STENCIL) {
            (ops.stencil_load, ops.stencil_store) = kept_ops;
        }
        let mode = |r: Option<&Resolve>| r.map_or(vk::ResolveModeFlags::NONE, |r| r.mode);
        (push(into), mode(depth_resolve), mode(stencil_resolve))
    });
    // Of the own inputs form, each colour attachment (and second plane) below the bound is its own input.
    let inputs = own_inputs(core, pass);
    let bound = (colors.len()).min(core.capabilities.in_place_colors as usize);
    let input_refs = inputs.then(|| colors[..bound].to_vec());
    let mut shape = Shape {
        attachments: laid.iter().map(|l| l.described).collect(),
        values: values.and_then(|v| colors[v.color as usize]),
        colors,
        inputs: input_refs,
        resolves,
        depth_stencil,
        depth_stencil_resolve,
    };
    // On a driver that needs a second subpass for input reads, start an ordinary
    // pass without inputs. A first draw reading in place can still choose the other
    // form, or a later one resume in it. Keep transient attachments in one rendering.
    let deferred_inputs = defer
        && core.has_bug(crate::floor::DriverBug::InputAttachmentReads)
        && shape.can_separate_stores()
        && pass.planes.is_empty()
        && !pass.targets().any(|t| {
            t.attachment
                .view_usage
                .contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
        });
    if deferred_inputs {
        shape.inputs = None;
    }
    let (begin, framebuffer) = core.render_passes.begin(core, &shape, pass, &laid)?;
    Ok(Begun {
        held: Arc::new(BegunHeld {
            begin,
            shape,
            twin: OnceLock::new(),
            framebuffer,
        }),
        clears: laid.iter().map(|l| l.clear).collect(),
        inputs,
        deferred_inputs,
    })
}

/// A framebuffer of the views of `laid`, made with `pass`, at `p`'s render area and layers. For
/// the device tests, the make first runs `Stands::render_pass_makes`.
///
/// Err: [`Error::Vulkan`] where it cannot be made.
fn framebuffer_of(
    core: &Arc<Core>,
    pass: &Object,
    laid: &[Laid],
    p: &Pass,
) -> Result<Arc<Framebuffer>, Error> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    crate::encoded::at(&core.stands.render_pass_makes);
    let [width, height] = p.reach;
    let views: Vec<vk::ImageView> = laid.iter().map(|l| l.view.handle()).collect();
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(pass.pass)
        .attachments(&views)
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
    #[cfg(test)]
    FRAMEBUFFERS_MADE.with(|made| made.set(made.get() + 1));
    Ok(Arc::new(Framebuffer {
        core: Arc::clone(core),
        framebuffer: made,
    }))
}
