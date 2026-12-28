//! A device's first compile of a shader is a kernel of the runtime's own, made alone.
//!
//! Vulkan lets threads create pipelines at once. NVIDIA's Linux driver (615.71.09 and 620.85.02) has
//! faulted inside `vkCreateGraphicsPipelines` where the first creations of a process ran at once, and
//! where only creations that a cache answered, the driver's own disk cache among them, had ended
//! before. What the driver sets up lasts no longer than the driver stays loaded, and the loader
//! unloads it with the last `VkInstance`: a device of a later instance faulted as its first two
//! pipelines were made at once, 23 seconds and two instances into its process. So before a device's
//! first pipeline is created, the runtime creates a small compute pipeline ([`compile`]) that no
//! cache holds: its shader's constant is new each time, and its create names no `VkPipelineCache`,
//! so the device's holds nothing of it either. The device's creations begun meanwhile wait for it,
//! and no two devices make theirs at once. From then on a creation takes one load here, and every
//! creation is one call, beside any other. Measured with a C program on an RTX 5080 (615.71.09), 8
//! threads making a fragment library each at a process's start: 7 of 1,050 processes ended with
//! SIGSEGV, and 0 of 1,050 that made this kernel first.
//!
//! No creation of the device's pipeline cache asks the driver to fail where it would compile
//! (`VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`), which would tell a cache's answer
//! from a compile: Intel's Windows driver (101.2140) for the UHD Graphics 630 reads address 0 in a
//! create with that flag where the device has a living pipeline of the same shader words that the
//! cache the create names does not hold. A kernel past the stage bound alone is created so, through a
//! cache made of the pipeline's own data (`crate::stage`), where that driver makes a second one beside
//! the first.

use crate::counters::Counters;
use crate::device::{lock, Core};
use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Mutex;

/// The gate a device's creations take: whether its first compile has ended.
#[derive(Default)]
pub(crate) struct First(AtomicBool);

/// Held by a first compile while it runs, whichever device's: what the driver sets up is the
/// process's while the driver is loaded.
static RUNNING: Mutex<()> = Mutex::new(());

impl First {
    /// Before a creation: runs `compile` where none of the device's has ended, or waits for the one
    /// that runs. The time either takes is the creation's wait
    /// (`Metrics::pipeline_cache_lock_wait_nanos`). The gate is open once a `compile` answers that
    /// it made its pipeline: after one that failed, the next creation makes the first compile.
    pub(crate) fn before(&self, counters: &Counters, compile: impl FnOnce() -> bool) {
        if self.0.load(SeqCst) {
            return;
        }
        crate::cache::waited(counters, || {
            let _running = lock(&RUNNING);
            if !self.0.load(SeqCst) {
                self.0.store(compile(), SeqCst);
            }
        });
    }
}

/// Before a creation on `core`'s device: the device's first compile, made here or waited for
/// ([`First::before`]).
pub(crate) fn before(core: &Core) {
    (core.first_compile).before(&core.counters, || compile(&core.device, unique()));
}

/// Makes the next creation of each of `cores`' devices its first again, and holds every first
/// compile, as one that runs, until the guard is dropped, for a test: each then makes a new one.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn hold(cores: &[&Core]) -> std::sync::MutexGuard<'static, ()> {
    let running = lock(&RUNNING);
    (cores.iter()).for_each(|core| core.first_compile.0.store(false, SeqCst));
    running
}

/// A constant for [`WORDS`] no other compile has: the time and the process's number, mixed.
fn unique() -> u32 {
    let now = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
    let mixed = (now.as_nanos() as u64 ^ u64::from(std::process::id()) << 40)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> 32) as u32
}

/// Creates the pipeline of [`WORDS`] with `unique` on `device`, through no cache, and destroys what
/// it made: whether it made the pipeline. A failure is no error of the program's, whose own create
/// says what the device can make.
pub(crate) fn compile(device: &ash::Device, unique: u32) -> bool {
    let words = WORDS.map(|word| if word == UNIQUE { unique } else { word });
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(PUSHED)];
    let mut sets = [vk::DescriptorSetLayout::null()];
    let mut layout = vk::PipelineLayout::null();
    let mut module = vk::ShaderModule::null();
    let mut create = || -> Result<Vec<vk::Pipeline>, vk::Result> {
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
        // SAFETY: one storage buffer of a compute stage, which every device takes.
        sets = [unsafe { device.create_descriptor_set_layout(&info, None) }?];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&push);
        // SAFETY: the set layout is the device's, and its push range is under the 128 bytes every
        // device takes.
        layout = unsafe { device.create_pipeline_layout(&info, None) }?;
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the words are valid SPIR-V 1.6 that asks the `Shader` capability alone.
        module = unsafe { device.create_shader_module(&info, None) }?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: the module and the layout are the device's, and the layout holds what the module
        // reads.
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
            .map_err(|(_, error)| error)
    };
    let pipelines = create().unwrap_or_default();
    let made = !pipelines.is_empty();
    // SAFETY: each is the device's or null, and nothing uses it: no work ran the pipeline.
    unsafe {
        for pipeline in pipelines {
            device.destroy_pipeline(pipeline, None);
        }
        device.destroy_shader_module(module, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(sets[0], None);
    }
    made
}

/// The bytes [`WORDS`] reads of its push constants.
const PUSHED: u32 = 80;

/// The word of [`WORDS`] that [`compile`] replaces, its constant.
pub(crate) const UNIQUE: u32 = 0x5eed_5eed;

/// The SPIR-V of this kernel, by glslang for Vulkan 1.3, its names removed:
///
/// ```glsl
/// #version 450
/// layout(local_size_x = 8) in;
/// layout(push_constant) uniform P { mat4 m; vec4 k; } p;
/// layout(set = 0, binding = 0) buffer B { vec4 b[]; };
/// const uint UNIQUE = 0x5eed5eedu;
/// void main() {
///     uint h = gl_GlobalInvocationID.x * 7u + UNIQUE;
///     vec4 a = p.m * p.k;
///     for (int i = 0; i < 4; i++) a.xy += 1e-6 * sin(a.yx * float(h >> uint(i)));
///     b[gl_GlobalInvocationID.x] = a;
/// }
/// ```
pub(crate) const WORDS: [u32; 449] = [
    0x07230203, 0x00010600, 0x0008000b, 0x00000053, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000001b, 0x0000004b,
    0x00060010, 0x00000004, 0x00000011, 0x00000008, 0x00000001, 0x00000001, 0x00040047, 0x0000000b,
    0x0000000b, 0x0000001c, 0x00030047, 0x00000019, 0x00000002, 0x00040048, 0x00000019, 0x00000000,
    0x00000005, 0x00050048, 0x00000019, 0x00000000, 0x00000007, 0x00000010, 0x00050048, 0x00000019,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000019, 0x00000001, 0x00000023, 0x00000040,
    0x00040047, 0x00000048, 0x00000006, 0x00000010, 0x00030047, 0x00000049, 0x00000002, 0x00050048,
    0x00000049, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000004b, 0x00000021, 0x00000000,
    0x00040047, 0x0000004b, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007,
    0x00000006, 0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001,
    0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c,
    0x00000000, 0x00040020, 0x0000000d, 0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x00000010,
    0x00000007, 0x0004002b, 0x00000006, 0x00000012, 0x5eed5eed, 0x00030016, 0x00000014, 0x00000020,
    0x00040017, 0x00000015, 0x00000014, 0x00000004, 0x00040020, 0x00000016, 0x00000007, 0x00000015,
    0x00040018, 0x00000018, 0x00000015, 0x00000004, 0x0004001e, 0x00000019, 0x00000018, 0x00000015,
    0x00040020, 0x0000001a, 0x00000009, 0x00000019, 0x0004003b, 0x0000001a, 0x0000001b, 0x00000009,
    0x00040015, 0x0000001c, 0x00000020, 0x00000001, 0x0004002b, 0x0000001c, 0x0000001d, 0x00000000,
    0x00040020, 0x0000001e, 0x00000009, 0x00000018, 0x0004002b, 0x0000001c, 0x00000021, 0x00000001,
    0x00040020, 0x00000022, 0x00000009, 0x00000015, 0x00040020, 0x00000026, 0x00000007, 0x0000001c,
    0x0004002b, 0x0000001c, 0x0000002e, 0x00000004, 0x00020014, 0x0000002f, 0x0004002b, 0x00000014,
    0x00000031, 0x358637bd, 0x00040017, 0x00000032, 0x00000014, 0x00000002, 0x00040020, 0x00000040,
    0x00000007, 0x00000014, 0x0004002b, 0x00000006, 0x00000043, 0x00000001, 0x0003001d, 0x00000048,
    0x00000015, 0x0003001e, 0x00000049, 0x00000048, 0x00040020, 0x0000004a, 0x0000000c, 0x00000049,
    0x0004003b, 0x0000004a, 0x0000004b, 0x0000000c, 0x00040020, 0x0000004f, 0x0000000c, 0x00000015,
    0x0004002b, 0x00000006, 0x00000051, 0x00000008, 0x0006002c, 0x00000009, 0x00000052, 0x00000051,
    0x00000043, 0x00000043, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000016, 0x00000017,
    0x00000007, 0x0004003b, 0x00000026, 0x00000027, 0x00000007, 0x00050041, 0x0000000d, 0x0000000e,
    0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x00050084, 0x00000006,
    0x00000011, 0x0000000f, 0x00000010, 0x00050080, 0x00000006, 0x00000013, 0x00000011, 0x00000012,
    0x0003003e, 0x00000008, 0x00000013, 0x00050041, 0x0000001e, 0x0000001f, 0x0000001b, 0x0000001d,
    0x0004003d, 0x00000018, 0x00000020, 0x0000001f, 0x00050041, 0x00000022, 0x00000023, 0x0000001b,
    0x00000021, 0x0004003d, 0x00000015, 0x00000024, 0x00000023, 0x00050091, 0x00000015, 0x00000025,
    0x00000020, 0x00000024, 0x0003003e, 0x00000017, 0x00000025, 0x0003003e, 0x00000027, 0x0000001d,
    0x000200f9, 0x00000028, 0x000200f8, 0x00000028, 0x000400f6, 0x0000002a, 0x0000002b, 0x00000000,
    0x000200f9, 0x0000002c, 0x000200f8, 0x0000002c, 0x0004003d, 0x0000001c, 0x0000002d, 0x00000027,
    0x000500b1, 0x0000002f, 0x00000030, 0x0000002d, 0x0000002e, 0x000400fa, 0x00000030, 0x00000029,
    0x0000002a, 0x000200f8, 0x00000029, 0x0004003d, 0x00000015, 0x00000033, 0x00000017, 0x0007004f,
    0x00000032, 0x00000034, 0x00000033, 0x00000033, 0x00000001, 0x00000000, 0x0004003d, 0x00000006,
    0x00000035, 0x00000008, 0x0004003d, 0x0000001c, 0x00000036, 0x00000027, 0x0004007c, 0x00000006,
    0x00000037, 0x00000036, 0x000500c2, 0x00000006, 0x00000038, 0x00000035, 0x00000037, 0x00040070,
    0x00000014, 0x00000039, 0x00000038, 0x0005008e, 0x00000032, 0x0000003a, 0x00000034, 0x00000039,
    0x0006000c, 0x00000032, 0x0000003b, 0x00000001, 0x0000000d, 0x0000003a, 0x0005008e, 0x00000032,
    0x0000003c, 0x0000003b, 0x00000031, 0x0004003d, 0x00000015, 0x0000003d, 0x00000017, 0x0007004f,
    0x00000032, 0x0000003e, 0x0000003d, 0x0000003d, 0x00000000, 0x00000001, 0x00050081, 0x00000032,
    0x0000003f, 0x0000003e, 0x0000003c, 0x00050041, 0x00000040, 0x00000041, 0x00000017, 0x0000000c,
    0x00050051, 0x00000014, 0x00000042, 0x0000003f, 0x00000000, 0x0003003e, 0x00000041, 0x00000042,
    0x00050041, 0x00000040, 0x00000044, 0x00000017, 0x00000043, 0x00050051, 0x00000014, 0x00000045,
    0x0000003f, 0x00000001, 0x0003003e, 0x00000044, 0x00000045, 0x000200f9, 0x0000002b, 0x000200f8,
    0x0000002b, 0x0004003d, 0x0000001c, 0x00000046, 0x00000027, 0x00050080, 0x0000001c, 0x00000047,
    0x00000046, 0x00000021, 0x0003003e, 0x00000027, 0x00000047, 0x000200f9, 0x00000028, 0x000200f8,
    0x0000002a, 0x00050041, 0x0000000d, 0x0000004c, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
    0x0000004d, 0x0000004c, 0x0004003d, 0x00000015, 0x0000004e, 0x00000017, 0x00060041, 0x0000004f,
    0x00000050, 0x0000004b, 0x0000001d, 0x0000004d, 0x0003003e, 0x00000050, 0x0000004e, 0x000100fd,
    0x00010038,
];
