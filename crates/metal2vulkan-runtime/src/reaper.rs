//! The reaper thread: it takes up the device's pipeline cache first, then frees
//! what the runtime's other threads give up, one object at a time, looks at the release of a
//! texture whose image an upload held past it (`crate::submit::Work::release`), runs a teardown
//! that starts in a handler or a listener, writes the lowerings the pipeline states hand it to
//! the store, and looks at the pipeline cache once creation is quiet, writing its open
//! part and removing parts past its bound (`crate::cache`), and writes the open part once more as
//! it ends. No
//! driver free runs on the completion thread, so no completion waits behind one. Device memory it
//! does not free: a texture's allocation of its own, a surface plane's import and a copy's staging
//! buffer go to the block-maker thread, whose form of every free a submission waits out at most
//! one of (`crate::submit_calls`). A
//! texture's or a sampler state's index, views, image or sampler released while work was in flight
//! come from the block-maker thread once the command buffers committed before the release retired
//! (`crate::memory::Pool::release`).

use crate::arrays::Owner;
use crate::counters::{Counters, Gauge};
use crate::device::{lock, Core};
use crate::memory::Loose;
use crate::submit::Held;
use crate::texture::{Backing, Image};
use crate::times::host_time;
use ash::vk;
use metal2vulkan::vk::SamplerDesc;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::Instant;

/// The reaper's queue.
pub(crate) struct Reaper {
    state: Mutex<State>,
    changed: Condvar,
    /// For the device tests: the wakes [`Reaper::give`] made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) wakes: std::sync::atomic::AtomicU64,
    /// The device's counters: a free or a released image queued counts in
    /// [`Gauges::releases_waiting`](crate::Gauges::releases_waiting) until the reaper has done
    /// it.
    counters: Counters,
    /// The host times the last [`DESTROYED`] pipelines and pipeline libraries were destroyed, the
    /// oldest first, which a loss names ([`Reaper::pipelines_destroyed`]).
    destroyed: Mutex<VecDeque<u64>>,
}

/// The pipelines destroyed whose times the reaper keeps.
const DESTROYED: usize = 8;

struct State {
    jobs: VecDeque<Job>,
    /// The reaper ends once the queue is empty.
    stop: bool,
    /// The deadline the stop gives the reaper's last write of the pipeline cache's open part
    /// ([`Caches::last_write`](crate::cache::Caches::last_write)): a quiesce's; None for none.
    until: Option<Instant>,
    /// The reaper waits on [`Reaper::changed`] and no job given since has woken it. A job given
    /// while the reaper is awake needs no wake: it takes the whole queue before it waits again.
    /// Without this, every free woke the reaper with a futex call of its own, and the reaper,
    /// taking one job a wake, slept and was woken again for the next: in a frame that drops a few
    /// dozen textures and framebuffers, that was a few dozen wakes of a thread on each side.
    asleep: bool,
}

pub(crate) enum Job {
    Free(Free),
    /// A released texture's image, of its bytes, which an upload held past the texture: the
    /// release is looked at under the work lock, which the texture's drop may run under
    /// ([`Work::release`](crate::submit::Work::release)). Nothing where the image is gone.
    Released(Weak<Image>, u64),
    /// The device's teardown, after its last handle dropped on the completion thread or the
    /// submit thread, in a handler or a listener.
    Teardown(Teardown),
}

/// A teardown the reaper runs.
pub(crate) type Teardown = Box<dyn FnOnce(&Arc<Core>) + Send>;

/// An object whose last user is gone.
pub(crate) enum Free {
    /// A command pool past the idle ones the device keeps, or one whose reset failed.
    CommandPool(vk::CommandPool),
    /// A pipeline of a dropped pipeline state; the pipelines gauge falls with it.
    Pipeline(vk::Pipeline),
    /// A graphics pipeline library of a dropped render content, given after every pipeline linked
    /// from it, so the queue frees those first; the libraries gauge falls with it.
    Library(vk::Pipeline),
    /// The shader module of a dropped pipeline state.
    ShaderModule(vk::ShaderModule),
    /// A dropped texture's views, image and memory: its place is freed, or its allocation of its
    /// own with the blocks gauge; a drawable's views alone, its image being the consumer's
    /// swapchain's. The textures gauge falls with it.
    Texture {
        views: [Option<vk::ImageView>; 2],
        image: vk::Image,
        backing: Backing,
    },
    /// A dropped texture view's image views; the textures gauge falls with them.
    Views([Option<vk::ImageView>; 3]),
    /// A render pass object no pipeline or command buffer holds any longer
    /// (`crate::render_pass`); the render passes gauge falls with it.
    RenderPass(vk::RenderPass),
    /// A pass's framebuffer, once its command buffer retired (`crate::render_pass`); the
    /// framebuffers gauge falls with it.
    Framebuffer(vk::Framebuffer),
    /// A dropped image's shadow (`crate::shadow`), its image and memory of `bytes`, freed as a
    /// texture's are; the shadow gauges fall with it.
    Shadow {
        image: vk::Image,
        backing: Backing,
        bytes: u64,
    },
    /// A dropped texture's view beside its own: of its image's shadow, of the stencil beside its
    /// depth, or of its alpha plane over a surface (`crate::texture`'s `Planes`).
    SideView(vk::ImageView),
    /// A released texture's run of set 1's level elements, by its first element
    /// (`Arrays::vacate_levels`).
    LevelElements(u32),
    /// A dropped texture's single-level storage views, which its run of level elements held.
    LevelViews(Vec<vk::ImageView>),
    /// A dropped swizzled target's fetch-tail element and unswizzled attachment-fetch view.
    Fetched(u32, vk::ImageView),
    /// A dropped texture's element past set 2's textures and its view of its alpha plane there
    /// (`crate::texture`'s `PlaneFetch`).
    PlaneFetched(u32, vk::ImageView),
    /// A dropped texture's resolve image (`crate::texture`'s `Resolved`), its attachment views
    /// and its memory of `bytes`, freed as a texture's are; the resolve images gauges fall with
    /// it.
    Resolved {
        views: Vec<vk::ImageView>,
        image: vk::Image,
        backing: Backing,
        bytes: u64,
    },
    /// A dropped marked plane's stand-in (`crate::texture`'s `StandIn`), its attachment view and
    /// its memory, of `bytes`: the plane stand-ins gauges fall.
    StandIn {
        view: vk::ImageView,
        image: vk::Image,
        backing: Backing,
        bytes: u64,
    },
    /// A dropped texture's attachment views; the attachment views gauge falls with each.
    AttachmentViews(Vec<vk::ImageView>),
    /// A device sampler no sampler state holds; the device samplers gauge falls with it.
    Sampler(vk::Sampler),
    /// A released texture's index and owner word, its second element and its texel-buffer
    /// elements too where it says so (`Arrays::vacate_texture`).
    TextureIndex((u32, Owner), (bool, bool)),
    /// A released texture buffer's index and owner word (`Arrays::vacate_texels`).
    TexelIndex((u32, Owner)),
    /// A dropped texture buffer's buffer view; the textures gauge falls with it.
    TexelView(vk::BufferView),
    /// A dropped texture's view of its rows (`crate::texture::TexelRows`); the rows views gauge falls
    /// with it.
    RowsView(vk::BufferView),
    /// A released sampler state's index and owner word (`Arrays::vacate_samplers`), and the device
    /// samplers it holds: one hold of each given up with the index, and each sampler whose last
    /// it was destroyed (`crate::sampler::let_go`).
    SamplerIndex(u32, Owner, Box<[Option<SamplerDesc>; 3]>),
}

impl Reaper {
    pub(crate) fn new(counters: Counters) -> Reaper {
        Reaper {
            state: Mutex::new(State {
                jobs: VecDeque::new(),
                stop: false,
                until: None,
                asleep: false,
            }),
            changed: Condvar::new(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            wakes: std::sync::atomic::AtomicU64::new(0),
            counters,
            destroyed: Mutex::new(VecDeque::with_capacity(DESTROYED)),
        }
    }

    /// A pipeline or a pipeline library goes to `vkDestroyPipeline` now.
    fn destroys_pipeline(&self) {
        let mut destroyed = lock(&self.destroyed);
        if destroyed.len() == DESTROYED {
            destroyed.pop_front();
        }
        destroyed.push_back(host_time());
    }

    /// The host times of the last [`DESTROYED`] calls that destroyed a pipeline or a pipeline
    /// library, the oldest first ([`LossTiming::pipelines_destroyed`](crate::LossTiming)).
    pub(crate) fn pipelines_destroyed(&self) -> Vec<u64> {
        lock(&self.destroyed).iter().copied().collect()
    }

    /// Queues a job. A free or a released image counts as a release waiting until it is done
    /// ([`Reaper::done`]). Once the reaper has ended, a free waits for the core's drop.
    pub(crate) fn give(&self, job: Job) {
        if !matches!(job, Job::Teardown(_)) {
            self.counters.rise(Gauge::ReleasesWaiting);
        }
        let wake = {
            let mut state = lock(&self.state);
            state.jobs.push_back(job);
            std::mem::take(&mut state.asleep)
        };
        if wake {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.wakes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.changed.notify_one();
        }
    }

    /// A free or a released image [`Reaper::give`] queued is done: its objects' gauges fell
    /// first.
    fn done(&self) {
        self.counters.fall(Gauge::ReleasesWaiting);
    }

    /// Wakes the reaper: to see when to look at the pipeline cache, after the first creation since
    /// its last look, or to write a lowering handed to it (`cache::keep_translation`).
    pub(crate) fn poke(&self) {
        let _state = lock(&self.state);
        self.changed.notify_one();
    }

    /// For the device tests: whether the reaper was told to end.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stopping(&self) -> bool {
        lock(&self.state).stop
    }

    /// For the device tests: whether the reaper has done every job given so far and waits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn idle(&self) -> bool {
        let state = lock(&self.state);
        state.asleep && state.jobs.is_empty()
    }

    /// Tells the reaper to end once its queue is empty, its last write of the pipeline cache's
    /// open part waiting for a creation until `until` at the latest.
    pub(crate) fn stop(&self, until: Option<Instant>) {
        let mut state = lock(&self.state);
        state.stop = true;
        state.until = until;
        drop(state);
        self.changed.notify_one();
    }

    /// At the core's drop, the reaper having ended: frees what is left. No teardown is left: one
    /// holds blocks, and so the core.
    pub(crate) fn drain(&self, core: &Core) {
        let jobs = std::mem::take(&mut lock(&self.state).jobs);
        for job in jobs {
            match job {
                Job::Free(object) => {
                    free(core, object);
                    self.done();
                }
                Job::Released(..) => self.done(),
                Job::Teardown(_) => {}
            }
        }
    }
}

/// Gives up an image's memory: its place in a texture block, or its allocation of its own or its
/// import, which the block-maker thread frees ([`Loose`]).
///
/// # Safety
///
/// The image bound to it is destroyed.
pub(crate) unsafe fn free_backing(core: &Core, backing: Backing) {
    match backing {
        Backing::Own(memory, took) => {
            let loose = Loose::Texture { memory, took };
            // SAFETY: the caller's contract: no work uses the memory, and its image is destroyed.
            unsafe { core.pool.give_back_loose(loose) };
        }
        Backing::Import(memory, bytes) => {
            // SAFETY: as above.
            unsafe {
                core.pool
                    .give_back_loose(Loose::SurfaceImport { memory, bytes })
            };
        }
        Backing::OverImport(memory) => {
            // SAFETY: as above.
            unsafe { core.pool.give_back_loose(Loose::OverImport { memory }) };
        }
        Backing::Placed(place) => core.places.release(core, place),
        Backing::InBlock | Backing::Drawable => {}
    }
}

/// Frees one object.
pub(crate) fn free(core: &Core, object: Free) {
    let device = &core.device;
    match object {
        // SAFETY: no command buffer of the pool is pending: its work retired, or never ran.
        Free::CommandPool(pool) => unsafe { device.destroy_command_pool(pool, None) },
        Free::Pipeline(pipeline) => {
            core.reaper.destroys_pipeline();
            // SAFETY: every command buffer that used it retired: each kept its state until then.
            unsafe { device.destroy_pipeline(pipeline, None) };
            core.counters.fall(Gauge::Pipelines);
        }
        Free::Library(library) => {
            core.reaper.destroys_pipeline();
            // SAFETY: every pipeline linked from it is freed: its content gave them first, and
            // the reaper frees in order. No command buffer binds a library.
            unsafe { device.destroy_pipeline(library, None) };
            core.counters.fall(Gauge::Libraries);
        }
        // SAFETY: its pipelines are made, and no more will be.
        Free::ShaderModule(module) => unsafe { device.destroy_shader_module(module, None) },
        Free::Texture {
            views,
            image,
            backing,
        } => {
            // SAFETY: no pending work uses them: every command buffer and upload that used the
            // texture held it until it retired, and its elements of set 1 are null.
            unsafe {
                for view in views.into_iter().flatten() {
                    device.destroy_image_view(view, None);
                }
                // A drawable's image is the consumer's swapchain's, which destroys it.
                if !matches!(backing, Backing::Drawable) {
                    device.destroy_image(image, None);
                }
                // SAFETY: the image bound to it is destroyed.
                free_backing(core, backing);
            }
            core.counters.fall(Gauge::Textures);
        }
        Free::Views(views) => {
            // SAFETY: no pending work uses them: every command buffer that used the view held it
            // until it retired, and its elements of sets 1 and 2 are null.
            unsafe {
                for view in views.into_iter().flatten() {
                    device.destroy_image_view(view, None);
                }
            }
            core.counters.fall(Gauge::Textures);
        }
        Free::RenderPass(pass) => {
            // SAFETY: no pipeline made against it and no pending command buffer that began it is
            // left: each held it until it went, and a pipeline's free comes before it.
            unsafe { device.destroy_render_pass(pass, None) };
            core.counters.fall(Gauge::RenderPasses);
        }
        Free::Framebuffer(framebuffer) => {
            // SAFETY: no pending command buffer that began a pass through it is left: each held
            // it until it retired.
            unsafe { device.destroy_framebuffer(framebuffer, None) };
            core.counters.fall(Gauge::Framebuffers);
        }
        Free::Shadow {
            image,
            backing,
            bytes,
        } => {
            // SAFETY: no pending work uses it: every command buffer and upload that used it held
            // its image until it retired, and every view of it went before it (each texture's
            // goes before the image its texture holds).
            unsafe {
                device.destroy_image(image, None);
                free_backing(core, backing);
            }
            core.counters.fall(Gauge::Shadows);
            core.counters.fall_by(Gauge::ShadowBytes, bytes);
        }
        // SAFETY: no pending work uses it: every command buffer that read through it held its
        // texture until it retired, and its element of set 1 or 2 is null or another texture's.
        Free::SideView(view) => unsafe { device.destroy_image_view(view, None) },
        // SAFETY: no pending work reads the run: every command buffer that bound the texture held
        // it until it retired, and no resource ID reaches the run.
        Free::LevelElements(first) => unsafe {
            (core.arrays).vacate_levels(device, &core.counters, first)
        },
        Free::LevelViews(views) => {
            // SAFETY: as above; the run's elements are null.
            unsafe {
                for view in views {
                    device.destroy_image_view(view, None);
                }
            }
        }
        // SAFETY: retired work no longer reads `el`; vacate its slot before destroying `view`.
        Free::Fetched(el, view) => unsafe {
            core.arrays.vacate_fetched(device, el);
            device.destroy_image_view(view, None);
        },
        // SAFETY: as above, of set 2.
        Free::PlaneFetched(el, view) => unsafe {
            core.arrays.vacate_plane_fetch(device, el);
            device.destroy_image_view(view, None);
        },
        Free::Resolved {
            views,
            image,
            backing,
            bytes,
        } => {
            // SAFETY: no pending work uses them: every command buffer whose pass resolved into
            // the image held its texture until it retired.
            unsafe {
                for view in views {
                    device.destroy_image_view(view, None);
                }
                device.destroy_image(image, None);
                free_backing(core, backing);
            }
            core.counters.fall(Gauge::ResolveImages);
            core.counters.fall_by(Gauge::ResolveImageBytes, bytes);
        }
        Free::StandIn {
            view,
            image,
            backing,
            bytes,
        } => {
            // SAFETY: no pending work uses them: every command buffer whose pass rendered or
            // resolved into the stand-in held its plane's texture until it retired.
            unsafe {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                free_backing(core, backing);
            }
            core.counters.fall(Gauge::PlaneStandIns);
            core.counters.fall_by(Gauge::PlaneStandInBytes, bytes);
        }
        Free::AttachmentViews(views) => {
            // SAFETY: no pending work uses them: every command buffer whose pass rendered into
            // the texture held it until it retired.
            unsafe {
                for &view in &views {
                    device.destroy_image_view(view, None);
                }
            }
            core.counters
                .fall_by(Gauge::AttachmentViews, views.len() as u64);
        }
        Free::Sampler(sampler) => {
            // SAFETY: no element of set 1 holds it, and every command buffer that used a state
            // of it held the state until it retired.
            unsafe { device.destroy_sampler(sampler, None) };
            core.counters.fall(Gauge::DeviceSamplers);
        }
        // SAFETY: no pending work reads the elements: the work committed before the release
        // retired (`crate::reaching`), and each command buffer that used the object held it.
        Free::TextureIndex(at, elements) => unsafe {
            (core.arrays).vacate_texture(device, &core.counters, at, elements)
        },
        // SAFETY: as above.
        Free::TexelIndex(at) => unsafe { (core.arrays).vacate_texels(device, &core.counters, at) },
        Free::TexelView(view) => {
            // SAFETY: no pending work uses it: every command buffer that used the texture buffer
            // held it until it retired, and its elements of set 1 are null or another texture's.
            unsafe { device.destroy_buffer_view(view, None) };
            core.counters.fall(Gauge::Textures);
        }
        Free::RowsView(view) => {
            // SAFETY: no pending work uses it: every command buffer that used the texture held it
            // until it retired, and its texel-buffer elements are null or another object's.
            unsafe { device.destroy_buffer_view(view, None) };
            core.counters.fall(Gauge::RowsViews);
        }
        Free::SamplerIndex(index, owner, uses) => {
            // SAFETY: as above.
            unsafe { (core.arrays).vacate_samplers(device, &core.counters, index, owner) };
            // At once, for the last free of a teardown is one of these. Every holder of a sampler
            // gave its hold up once the work that could read an element of its own had retired,
            // so none can read one whose last hold this was.
            for sampler in crate::sampler::let_go(core, &*uses) {
                free(core, Free::Sampler(sampler));
            }
        }
    }
}

/// What the reaper does next.
enum Next {
    /// Every job queued, in the order given.
    Jobs(VecDeque<Job>),
    /// Look at the pipeline cache, creation being quiet.
    Look,
    /// Change the cache directory.
    Change(crate::cache::Change),
    /// End: the reaper was told to, and its queue is empty; the pipeline cache's open part is written
    /// last, by the stop's deadline.
    End(Option<Instant>),
}

/// Does one job the reaper was given.
fn do_job(core: &Arc<Core>, job: Job) {
    let reaper = &core.reaper;
    match job {
        Job::Free(object) => {
            free(core, object);
            reaper.done();
        }
        Job::Released(image, bytes) => {
            if let Some(image) = image.upgrade() {
                // Where this is the image's last holder, it goes here, after the work lock.
                let held = Held::Texture(image);
                core.work.release(core, &held, bytes);
            }
            // The textures released before it, which uploads submitted since hold.
            core.done.give_back_reached(core);
            reaper.done();
        }
        Job::Teardown(teardown) => teardown(core),
    }
}

/// The reaper thread, until it is stopped and its queue is empty: the pipeline cache first.
pub(crate) fn run(core: Arc<Core>) {
    // SAFETY: the caches are the core's device's.
    unsafe { core.caches.seed(&core.device, &core.counters) };
    let reaper = &core.reaper;
    loop {
        let next = {
            let mut state = lock(&reaper.state);
            loop {
                if !state.jobs.is_empty() {
                    break Next::Jobs(std::mem::take(&mut state.jobs));
                }
                // Before the end, so a teardown writes every lowering handed over.
                if let Some(change) = core.caches.next_change() {
                    break Next::Change(change);
                }
                if state.stop {
                    break Next::End(state.until);
                }
                // A creation that ends after this read sets its mark and then pokes under the
                // lock, which this thread holds until it waits. A job given meanwhile sees the
                // reaper asleep, under the same lock, and wakes it.
                let due = core.caches.look_in(host_time());
                if due.is_some_and(|due| due.is_zero()) {
                    break Next::Look;
                }
                state.asleep = true;
                state = match due {
                    Some(due) => match reaper.changed.wait_timeout(state, due) {
                        Ok((state, _)) => state,
                        Err(poisoned) => poisoned.into_inner().0,
                    },
                    None => (reaper.changed.wait(state)).unwrap_or_else(PoisonError::into_inner),
                };
                state.asleep = false;
            }
        };
        match next {
            Next::Jobs(jobs) => {
                for job in jobs {
                    do_job(&core, job);
                }
            }
            // SAFETY: the caches are the core's device's.
            Next::Look => unsafe { core.caches.look(&core.device, &core.counters) },
            Next::Change(change) => core.caches.change(change, &core.counters),
            Next::End(until) => {
                // SAFETY: the caches are the core's device's.
                unsafe { core.caches.last_write(&core.device, &core.counters, until) };
                return;
            }
        }
    }
}
