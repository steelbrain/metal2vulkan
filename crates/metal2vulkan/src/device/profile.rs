//! `DeviceProfile` and its translation-relevant fields.
//!
//! `Device::from_queries(desc)` is the only producer of a [`DeviceProfile`]. The profile is the
//! normalized projection of a device description; lowering selects representations from it and
//! nothing else. Derivation lives in `device::derive`, the fingerprint in
//! [`DeviceProfile::fingerprint`].

use std::collections::{BTreeMap, BTreeSet};

use crate::air::container::Hash256;
use crate::device::requirements::{
    ApiVersion, FormatUsage, VkExtension, VkFeature, VkLimit, VkProperty,
};
use crate::device::subgroup::{SimdClass, SubgroupModel, Tier};
use crate::error::{Capability, Unsupported};
use crate::pipeline::sym::Stage;
use crate::vk;

/// What `spirv-val` validates a module compiled for a device under
/// ([`DeviceProfile::spirv_validation`]): run `spirv-val --target-env <env>` with the relaxations
/// for each environment.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpirvValidation {
    /// The `--target-env` values: `vulkan1.2`, every module's floor, then the device's own API
    /// environment where it is newer (`vulkan1.4` for any device from 1.4, the newest environment
    /// `spirv-val` knows).
    pub target_envs: Vec<&'static str>,
    /// The `spirv-val` arguments that relax a rule a feature the device enables lifts:
    /// `--scalar-block-layout` (`scalarBlockLayout`), `--uniform-buffer-standard-layout`
    /// (`uniformBufferStandardLayout`), `--allow-localsizeid` (`maintenance4`) and
    /// `--allow-offset-texture-operand` (`maintenance8`), in that order.
    pub relaxations: Vec<&'static str>,
}

/// The `spirv-val` relaxations, each after the feature whose enablement lifts its rule
/// ([`SpirvValidation::relaxations`]).
const SPIRV_VAL_RELAXATIONS: [(VkFeature, &str); 4] = [
    (VkFeature::ScalarBlockLayout, "--scalar-block-layout"),
    (
        VkFeature::UniformBufferStandardLayout,
        "--uniform-buffer-standard-layout",
    ),
    (VkFeature::Maintenance4, "--allow-localsizeid"),
    (VkFeature::Maintenance8, "--allow-offset-texture-operand"),
];

/// The faults of its driver a device's description states, which no Vulkan query does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Faults {
    /// [`DeviceDescription::quantize_to_f16_unusable`](crate::device::DeviceDescription::quantize_to_f16_unusable).
    quantize_to_f16: bool,
    /// [`DeviceDescription::counter_sums_unusable`](crate::device::DeviceDescription::counter_sums_unusable).
    counter_sums: bool,
    /// [`DeviceDescription::integer_bounds_misread`](crate::device::DeviceDescription::integer_bounds_misread).
    integer_bounds: bool,
    /// [`DeviceDescription::loop_bools_misread`](crate::device::DeviceDescription::loop_bools_misread).
    loop_bools: bool,
}

impl Faults {
    /// Those `description` states.
    pub(crate) fn of(description: &crate::device::DeviceDescription) -> Faults {
        Faults {
            quantize_to_f16: description.quantize_to_f16_unusable,
            counter_sums: description.counter_sums_unusable,
            integer_bounds: description.integer_bounds_misread,
            loop_bools: description.loop_bools_misread,
        }
    }
}

/// The normalized, translation-relevant device projection. Opaque; built only by
/// `Device::from_queries`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceProfile {
    fields: ProfileFields,
    /// The driver's faults. Beside the fields and not among them: the fingerprint of a profile
    /// without one is that of its fields alone, which stored observations name.
    faults: Faults,
    /// [`DeviceDescription::vertex_buffers_across_bus`](crate::device::DeviceDescription::vertex_buffers_across_bus),
    /// beside the fields as the faults are.
    vertex_buffers_across_bus: bool,
    /// [`DeviceProfile::fingerprint`], derived once here, where the fields are fixed.
    ///
    /// Deriving it renders every field of the profile -- a format table alone is tens of
    /// kilobytes -- and SHA-256s the rendering, and a stage's compile takes it twice: once for the
    /// compiled function's key and once to stamp the artifact with the profile it was compiled
    /// for. Those two are inside the lowering, which holds the profile and not the device, so
    /// neither could reach `Device::profile_fingerprint`'s memo. The profile is immutable once
    /// built, so the derivation belongs here; a clone carries the same fields and so the same
    /// fingerprint.
    fingerprint: Hash256,
}

impl DeviceProfile {
    /// The profile of `fields`, whose device's driver has `faults` and whose vertex buffers may lie
    /// `across_bus`, with its fingerprint derived (the only way to build one): the
    /// fingerprint is a function of the fields, so holding them together is what keeps it true of
    /// them. A test's edit goes through `edit`, which only the crate's tests build.
    pub(crate) fn of(fields: ProfileFields, faults: Faults, across_bus: bool) -> DeviceProfile {
        let fingerprint = fingerprint_of(&fields, faults, across_bus);
        DeviceProfile {
            fields,
            faults,
            vertex_buffers_across_bus: across_bus,
            fingerprint,
        }
    }

    /// Apply `change` to this profile's fields and derive its fingerprint again: the only way to
    /// move a field, so no profile can carry a fingerprint of fields it no longer holds. The
    /// crate's own tests build the profiles a venue does not ship.
    #[cfg(test)]
    pub(crate) fn edit<T>(&mut self, change: impl FnOnce(&mut ProfileFields) -> T) -> T {
        let answer = change(&mut self.fields);
        let across_bus = self.vertex_buffers_across_bus;
        self.fingerprint = fingerprint_of(&self.fields, self.faults, across_bus);
        answer
    }

    /// The profile's fields: internal; the profile is opaque to consumers, who compare
    /// [`DeviceProfile::fingerprint`] and read its facts through the accessors.
    pub(crate) fn fields(&self) -> &ProfileFields {
        &self.fields
    }

    /// Whether the device's `OpQuantizeToF16` is unusable, as its description says
    /// ([`DeviceDescription::quantize_to_f16_unusable`](crate::device::DeviceDescription::quantize_to_f16_unusable)):
    /// no module compiled for the profile holds one.
    pub(crate) fn quantize_to_f16_unusable(&self) -> bool {
        self.faults.quantize_to_f16
    }

    /// Whether the device's 64-bit sum of a counter is unusable, as its description says
    /// ([`DeviceDescription::counter_sums_unusable`](crate::device::DeviceDescription::counter_sums_unusable)):
    /// a module compiled for the profile adds its halves apart.
    pub(crate) fn counter_sums_unusable(&self) -> bool {
        self.faults.counter_sums
    }

    /// Whether the device's compiler takes the largest number an integer can be too low, as its
    /// description says
    /// ([`DeviceDescription::integer_bounds_misread`](crate::device::DeviceDescription::integer_bounds_misread)):
    /// a module compiled for the profile computes such products in another form.
    pub(crate) fn integer_bounds_misread(&self) -> bool {
        self.faults.integer_bounds
    }

    /// Whether the device's compiler reads a `bool` that a loop carries wrong, as its description
    /// says
    /// ([`DeviceDescription::loop_bools_misread`](crate::device::DeviceDescription::loop_bools_misread)):
    /// a module keeps each such `bool` as a number (`spirv::carried_bools`).
    pub(crate) fn loop_bools_misread(&self) -> bool {
        self.faults.loop_bools
    }

    /// Whether every vertex function fetches all its attributes from its buffers itself, which its
    /// description decides by where they may lie
    /// ([`DeviceDescription::vertex_buffers_across_bus`](crate::device::DeviceDescription::vertex_buffers_across_bus)).
    pub(crate) fn pulls_vertex_attributes(&self) -> bool {
        self.vertex_buffers_across_bus
    }

    /// What the consumer enabled on the device, as the capability vocabulary
    /// [`Requirements`](crate::device::Requirements) uses: the features, extensions and
    /// properties a module compiled for the profile may rely on.
    pub fn enabled(&self) -> &EnabledCaps {
        &self.fields.enabled
    }

    /// The device limits the profile was built with (`VkPhysicalDeviceLimits` and the extension
    /// properties it reads).
    pub fn limits(&self) -> &Limits {
        &self.fields.limits
    }

    /// The bytes of every stage's push window on the device: its `maxPushConstantsSize`, up to
    /// 256, and at least 128, Vulkan's least, below which `Device::from_queries` refuses the
    /// description. A function pushes its fields in its window and puts those past it in a
    /// parameter block whose address the window holds (`docs/API.md` section 5); a consumer's
    /// pipeline layout holds one push range of this many bytes. The profile's fingerprint holds
    /// the limit, so devices of two windows share no artifact.
    pub fn push_window(&self) -> u32 {
        (self.fields.limits.max_push_constants_size).min(crate::lower::push::MOST_BYTES)
    }

    /// Whether a kernel compiled for the profile reaches its buffer arguments through set 0's
    /// storage buffers, each bound over its buffer (`docs/API.md` section 5), its pipeline made
    /// with robust buffer access 2 for storage buffers (`RuntimeFact::RobustStorageBuffers`), in
    /// place of their device addresses with each access at a run-time offset checked in the
    /// shader. It is the device's answer to one query, under the identity domains alone: the
    /// features, `pipelineRobustness` enabled, `robustBufferAccess2` supported (it is not
    /// enabled: [`Limits::robust_buffer_access2`]) and `robustBufferAccessUpdateAfterBind`; then
    /// the limits set 0's [`KERNEL_BUFFER_BINDINGS`] storage buffers reach, each of
    /// `maxPerStageDescriptorStorageBuffers`, `maxPerStageDescriptorUpdateAfterBindStorageBuffers`,
    /// `maxDescriptorSetStorageBuffers`, `maxDescriptorSetUpdateAfterBindStorageBuffers` and
    /// `maxPerStageResources` holding them, and a `maxStorageBufferRange` that holds a buffer of
    /// [`IDENTITY_BUFFER_BYTES`] with the bytes a descriptor starts before it,
    /// [`buffer_base_alignment`](Self::buffer_base_alignment) less 1. The last limit the layout
    /// reaches, `maxPerStageUpdateAfterBindResources`, counts set 1's arrays beside them, which the
    /// consumer sizes: it enables `pipelineRobustness` only where that limit holds its set 1's
    /// descriptors of the compute stage and the storage buffers. Every other stage, and a kernel
    /// on a device that answers otherwise, reaches each argument at its device address.
    pub fn binds_kernel_buffers(&self) -> bool {
        let f = &self.fields;
        let l = &f.limits;
        let ahead = self.buffer_base_alignment() - 1;
        let buffers = [
            l.max_per_stage_descriptor_storage_buffers,
            l.max_per_stage_descriptor_update_after_bind_storage_buffers,
            l.max_descriptor_set_storage_buffers,
            l.max_descriptor_set_update_after_bind_storage_buffers,
            l.max_per_stage_resources,
        ];
        f.enabled.features.contains(&VkFeature::PipelineRobustness)
            && l.robust_buffer_access2
            && l.robust_buffer_access_update_after_bind
            && buffers.iter().all(|&limit| limit >= KERNEL_BUFFER_BINDINGS)
            && u64::from(l.max_storage_buffer_range) >= IDENTITY_BUFFER_BYTES.saturating_add(ahead)
    }

    /// Whether the device holds the second-plane array (set 2, docs/API.md section 5): element `i`
    /// the second plane of the texture at index `i` whose format Metal holds in two planes, which
    /// a function lowered for such textures reads beside the texture's own. It is the device's
    /// update-after-bind limits holding the array beside set 1's arrays in one layout: per stage
    /// and per set, 262,400 sampled images (the sampled-image array's textures and second
    /// elements, the uniform texel buffers, and the second planes, 65,536 each, and 256 elements a
    /// consumer's array may hold past those, whose index it pushes); per stage, the
    /// resources those, 196,608 storage images (the storage-image array's textures and level
    /// elements and the storage texel buffers) and the device's `maxColorAttachments`; and in all
    /// pools those with 32,000 sampler descriptors. A device that answers otherwise holds no such
    /// array: the format mapping refuses it a texture of a format held in two planes, naming the
    /// first limit it misses, and a layout whose stages read a second plane is refused the same
    /// way. The runtime's floor holds 196,608 sampled images, so a device can meet the floor and
    /// not hold the array.
    pub fn second_planes(&self) -> bool {
        self.second_plane_limit().is_none()
    }

    /// The first limit of [`second_planes`](Self::second_planes) the device misses, as a
    /// refusal names it: the limit, the count the array needs and the device's.
    pub(crate) fn second_plane_limit(&self) -> Option<Capability> {
        use crate::pipeline::link::{
            IDENTITY_SAMPLER_DESCRIPTORS as SAMPLERS, IDENTITY_STORAGE_IMAGES as STORAGE,
            SECOND_PLANE_SAMPLED_IMAGES as SAMPLED,
        };
        let colors = self.fields.limits.max_color_attachments;
        let resources = (SAMPLED + STORAGE).saturating_add(colors);
        [
            (
                VkLimit::MaxPerStageDescriptorUpdateAfterBindSampledImages,
                SAMPLED,
            ),
            (
                VkLimit::MaxDescriptorSetUpdateAfterBindSampledImages,
                SAMPLED,
            ),
            (VkLimit::MaxPerStageUpdateAfterBindResources, resources),
            (
                VkLimit::MaxUpdateAfterBindDescriptorsInAllPools,
                SAMPLED + STORAGE + SAMPLERS,
            ),
        ]
        .into_iter()
        .find_map(|(limit, required)| self.over(limit, u64::from(required)))
    }

    /// Whether the device enables `shaderImageInt64Atomics`: atomics of 64-bit image texels, which
    /// Vulkan then requires of an optimally tiled `R64_UINT` image, and through which a texture
    /// atomic updates a `ulong` texel.
    pub fn image_int64_atomics(&self) -> bool {
        self.fields().leaf.image_int64_atomics
    }

    /// Whether a kernel compiled for the profile reaches each constant-space buffer argument that
    /// it would reach through a storage buffer of set 0 ([`binds_kernel_buffers`](Self::binds_kernel_buffers))
    /// through a uniform buffer of set 0 instead, at binding [`KERNEL_BUFFER_BINDINGS`] past the
    /// storage one, its pipeline made with robust buffer access 2 for uniform buffers too. The
    /// device's answer to one query: the bound form, the limits set 0's [`KERNEL_BUFFER_BINDINGS`]
    /// uniform buffers reach beside its storage buffers (`maxPerStageDescriptorUniformBuffers`,
    /// `maxPerStageDescriptorUpdateAfterBindUniformBuffers`, `maxDescriptorSetUniformBuffers`,
    /// `maxDescriptorSetUpdateAfterBindUniformBuffers`, and `maxPerStageResources` holding both
    /// kinds), and `minUniformBufferOffsetAlignment` and `robustUniformBufferAccessSizeAlignment`
    /// each at most [`CONSTANT_COPY_ALIGNMENT`], where a runtime places each `setBytes` copy with
    /// its tail zeroed to the latter.
    pub fn binds_constant_buffers(&self) -> bool {
        let l = &self.fields.limits;
        let uniforms = [
            l.max_per_stage_descriptor_uniform_buffers,
            l.max_per_stage_descriptor_update_after_bind_uniform_buffers,
            l.max_descriptor_set_uniform_buffers,
            l.max_descriptor_set_update_after_bind_uniform_buffers,
        ];
        let granule = l.robust_uniform_buffer_access_size_alignment;
        self.binds_kernel_buffers()
            && uniforms
                .iter()
                .all(|&limit| limit >= KERNEL_BUFFER_BINDINGS)
            && l.max_per_stage_resources >= 2 * KERNEL_BUFFER_BINDINGS
            && (1..=CONSTANT_COPY_ALIGNMENT).contains(&granule)
            && l.min_uniform_buffer_offset_alignment <= CONSTANT_COPY_ALIGNMENT
    }

    /// The alignment of a constant-space argument's uniform descriptor range
    /// ([`binds_constant_buffers`](Self::binds_constant_buffers)), which starts at the argument's
    /// address: `max(minUniformBufferOffsetAlignment, robustUniformBufferAccessSizeAlignment, 16)`.
    /// A consumer reaches an argument bound at an address off it through its storage buffer
    /// (`LoweringInputs::storage_constant_buffers`).
    pub fn uniform_base_alignment(&self) -> u64 {
        let l = &self.fields.limits;
        crate::memory::views::base_alignment(
            (l.min_uniform_buffer_offset_alignment)
                .max(l.robust_uniform_buffer_access_size_alignment),
        )
    }

    /// The words a constant-space argument's uniform view declares: the device's
    /// `maxUniformBufferRange` in words, at most a range of [`IDENTITY_BUFFER_BYTES`].
    pub fn uniform_view_words(&self) -> u32 {
        let range =
            u64::from(self.fields.limits.max_uniform_buffer_range).min(IDENTITY_BUFFER_BYTES);
        u32::try_from(range / 4).unwrap_or(u32::MAX)
    }

    /// The alignment at which a consumer starts a buffer argument's descriptor range in the
    /// `VkBuffer` it binds: `max(minStorageBufferOffsetAlignment, 16)`. With that buffer's first
    /// byte at a multiple of 16 in the Metal address space, a descriptor byte is congruent to its
    /// Metal address modulo 16, which a view's `uvec4` and `uvec2` units take (`docs/API.md`
    /// section 5).
    pub fn buffer_base_alignment(&self) -> u64 {
        crate::memory::views::base_alignment(self.fields.limits.min_storage_buffer_offset_alignment)
    }

    /// The fragment-stage and fixed-function capabilities the profile enables.
    pub fn fragment(&self) -> &FragmentCaps {
        &self.fields.fragment
    }

    /// The image and sampler capabilities the profile enables.
    pub fn images(&self) -> &ImageCaps {
        &self.fields.images
    }

    /// Whether the profile reads and writes a storage image or storage texel buffer through a
    /// declaration without a format by its format's own `STORAGE_READ_WITHOUT_FORMAT` /
    /// `STORAGE_WRITE_WITHOUT_FORMAT` bit, whatever `shaderStorageImage{Read,Write}WithoutFormat`
    /// say: at Vulkan 1.3, or with `VK_KHR_format_feature_flags2` enabled, each an enablement of
    /// the SPIR-V capabilities `StorageImageReadWithoutFormat` and `StorageImageWriteWithoutFormat`
    /// beside the features. The format tables then hold the bits
    /// (`DeviceDescription::has_format_feature_flags2`), which govern each format's access.
    pub(crate) fn without_format_by_format_bits(&self) -> bool {
        self.fields.api_version >= ApiVersion::V1_3
            || self
                .fields
                .enabled
                .extensions
                .contains(&VkExtension::KhrFormatFeatureFlags2)
    }

    /// Whether the profile reads storage through a declaration without a format by the formats'
    /// own bits alone: it lacks `shaderStorageImageReadWithoutFormat`, and Vulkan 1.3 or
    /// `VK_KHR_format_feature_flags2` enables the SPIR-V capability `StorageImageReadWithoutFormat`
    /// ([`DeviceProfile::without_format_by_format_bits`]), so a read of a view without a format is
    /// valid exactly where the view's format has `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`
    /// (`VUID-vkCmdDispatch-OpTypeImage-07028`). ANV before Gfx12.5 is such a device.
    pub(crate) fn storage_reads_by_format_bits(&self) -> bool {
        !self.fields.images.storage_read_without_format && self.without_format_by_format_bits()
    }

    /// Whether the profile can read (`read`) and write (`write`) storage through a declaration
    /// without a format at all: by the device's `shaderStorageImage{Read,Write}WithoutFormat`, or
    /// by the formats' own bits ([`DeviceProfile::without_format_by_format_bits`]). Which formats
    /// it may then view is the format tables' (`metal::format::without_format_gaps`).
    pub(crate) fn accesses_without_format(&self, read: bool, write: bool) -> bool {
        let images = &self.fields.images;
        let bits = self.without_format_by_format_bits();
        (!read || images.storage_read_without_format || bits)
            && (!write || images.storage_write_without_format || bits)
    }

    /// The descriptor and addressing capabilities the profile enables: whether it reaches buffers
    /// by device address, binds descriptors after binding, and so on.
    pub fn descriptors(&self) -> &DescriptorCaps {
        &self.fields.descriptors
    }

    /// The Function storage a thread holds correctly, in bytes: how much private memory a stage may
    /// keep a thread (its `thread` variables and arrays, its call stacks, and the constants it
    /// holds per thread), which a driver backs with scratch memory and past which it can answer
    /// wrongly or hang with no error. It is the 16 KiB floor on every device: no Vulkan property
    /// states it, and Metal states none either. A vertex, fragment, object or mesh function may
    /// keep more, up to the 192 KiB a thread Metal was measured to hold, and records
    /// `PrecisionNote::FunctionStorageAssumed`; a kernel's more lies in the runtime's memory, but
    /// for a call stack and a tile function's, which are refused.
    pub fn function_storage(&self) -> u64 {
        self.fields.function_storage
    }

    /// The profile's subgroup model: each Metal stage's subgroup sizes, operations, and whether it
    /// can pin a size or require full subgroups. What a simdgroup runs as follows from it
    /// ([`DeviceProfile::simd_tier`]); a compiled function states what it requires
    /// (`CompiledFunction::required_subgroup_size`, `requires_full_subgroups`).
    pub fn subgroups(&self) -> &SubgroupModel {
        &self.fields.subgroup
    }

    /// How simdgroups of usage class `class` run in `stage` on this profile: its [`Tier`], or the
    /// feature it lacks. It depends on the class, the stage and the profile, never on a threadgroup
    /// size.
    pub fn simd_tier(&self, class: &SimdClass, stage: Stage) -> Result<Tier, Unsupported> {
        crate::device::subgroup::tier(class, stage, &self.fields.subgroup)
    }

    /// Whether this profile leaves an out-of-bounds read of an image to the device, whose
    /// `robustImageAccess2` answers Metal's out-of-bounds texel; elsewhere, and for every texel
    /// buffer (`texel_buffer`), the shader checks the read.
    pub fn device_reads_texels(&self, texel_buffer: bool) -> bool {
        crate::memory::contain::device_reads_texels(self, texel_buffer)
    }

    /// Whether this profile leaves an out-of-bounds write of an image to the device, whose
    /// `robustImageAccess` discards it as Metal does; elsewhere, and for every texel buffer
    /// (`texel_buffer`), the shader guards the write.
    pub fn device_drops_texel_writes(&self, texel_buffer: bool) -> bool {
        crate::memory::contain::device_drops_texel_writes(self, texel_buffer)
    }

    /// What this profile lacks of `GLSL.std.450`'s interpolation functions (the
    /// `InterpolationFunction` capability: `InterpolateAtCentroid`, `InterpolateAtSample`,
    /// `InterpolateAtOffset`): `sampleRateShading`, and on a portability-subset device
    /// `shaderSampleRateInterpolationFunctions`, whichever are missing, in that order. Empty
    /// exactly when a fragment function may read an `interpolant` at its centroid, a sample or an
    /// offset (Metal's pull-model interpolation, `supportsPullModelInterpolation`).
    pub fn interpolation_function_needs(&self) -> Vec<Capability> {
        let f = &self.fields;
        let mut needs = Vec::new();
        if !f.fragment.sample_rate_shading {
            needs.push(Capability::Feature(VkFeature::SampleRateShading));
        }
        let member = VkFeature::ShaderSampleRateInterpolationFunctions;
        if f.enabled.portability_withholds(member) {
            needs.push(Capability::Feature(member));
        }
        needs
    }

    /// What `spirv-val` validates a module compiled for this profile under (the L3): each of the
    /// target environments with the relaxations. Every module the crate returns for the profile has
    /// requirements within it ([`DeviceProfile::check`]) and is valid under each; the crate's own
    /// tests, this workspace's validation and the command-line tool run exactly this. A consumer
    /// that wants Khronos's own check of what it was handed runs it (the library runs no external
    /// tool).
    pub fn spirv_validation(&self) -> SpirvValidation {
        let api = self.fields.api_version;
        let own = if api >= (ApiVersion { major: 1, minor: 4 }) {
            "vulkan1.4"
        } else if api >= ApiVersion::V1_3 {
            "vulkan1.3"
        } else {
            "vulkan1.2"
        };
        let mut target_envs = vec!["vulkan1.2"];
        if own != "vulkan1.2" {
            target_envs.push(own);
        }
        let enabled = &self.fields.enabled.features;
        SpirvValidation {
            target_envs,
            relaxations: SPIRV_VAL_RELAXATIONS
                .iter()
                .filter(|(feature, _)| enabled.contains(feature))
                .map(|&(_, argument)| argument)
                .collect(),
        }
    }

    /// A SHA-256 over **every** field.
    ///
    /// The encoding is the derived `Debug` rendering of the profile's fields under a versioned
    /// domain tag, and past it a tag for each fault of the driver the description states, and for
    /// vertex buffers across its bus: it
    /// is total by construction (a new field is hashed without further code) and unambiguous for
    /// these types (no free-form strings). Formatting changes across toolchains can only change
    /// fingerprints, which costs cache misses, never a false hit.
    ///
    /// Read here, not derived: the profile derived it when it was built, because rendering a
    /// profile with a format table is tens of kilobytes of `Debug` and every stage's compile
    /// takes the fingerprint twice.
    pub fn fingerprint(&self) -> Hash256 {
        self.fingerprint
    }
}

/// Count one derivation ([`FINGERPRINTS_DERIVED`]).
#[cfg(test)]
fn note_fingerprint_derived() {
    FINGERPRINTS_DERIVED.with(|count| count.set(count.get() + 1));
}

/// Count one derivation; nothing outside the crate's own tests.
#[cfg(not(test))]
fn note_fingerprint_derived() {}

#[cfg(test)]
thread_local! {
    /// The profile fingerprints derived on this thread, which `tests::profile_fingerprint_derived`'s
    /// count reads: a device's compiles must add none to what its own making derived. Per thread,
    /// because a test harness that runs tests as threads of one process runs others beside it,
    /// and their devices derive fingerprints of their own; the device's making and its compiles
    /// run on the test's thread.
    static FINGERPRINTS_DERIVED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`FINGERPRINTS_DERIVED`].
#[cfg(test)]
pub(crate) fn fingerprints_derived() -> u64 {
    FINGERPRINTS_DERIVED.with(std::cell::Cell::get)
}

/// The fingerprint of `fields`, and of each of `faults` and `across_bus` that is true
/// ([`DeviceProfile::fingerprint`]): the rendering streams into the
/// hash, because a materialized rendering of a profile with a format table is tens of kilobytes
/// that no input-scaled ledger charge accounts for.
fn fingerprint_of(fields: &ProfileFields, faults: Faults, across_bus: bool) -> Hash256 {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;
    struct Hashing(Sha256);
    impl std::fmt::Write for Hashing {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0.update(s.as_bytes());
            Ok(())
        }
    }
    note_fingerprint_derived();
    let mut h = Hashing(Sha256::new());
    h.0.update(b"metal2vulkan/device-profile/v1\0");
    // `Hashing` never fails, and `Debug` of these plain-data types only fails when the
    // writer does.
    let _ = write!(h, "{:?}", fields);
    if faults.quantize_to_f16 {
        h.0.update(b"\0quantize-to-f16-unusable");
    }
    if faults.counter_sums {
        h.0.update(b"\0counter-sums-unusable");
    }
    if faults.integer_bounds {
        h.0.update(b"\0integer-bounds-misread");
    }
    if faults.loop_bools {
        h.0.update(b"\0loop-bools-misread");
    }
    if across_bus {
        h.0.update(b"\0vertex-buffers-across-bus");
    }
    h.0.finalize().into()
}

/// The buffer arguments a kernel has, Metal's `[[buffer(0)]]` to `[[buffer(30)]]`: set 0's
/// storage buffers where a device binds them ([`DeviceProfile::binds_kernel_buffers`]), the
/// bindings a consumer's set-0 layout holds for every kernel, and the
/// `maxPerStageDescriptorStorageBuffers` that form asks.
pub const KERNEL_BUFFER_BINDINGS: u32 = 31;

/// The alignment of a `setBytes` copy's place where a device binds constant-space arguments as
/// uniform buffers ([`DeviceProfile::binds_constant_buffers`]): its tail, zeroed to the device's
/// `robustUniformBufferAccessSizeAlignment`, ends before the next copy's place.
pub const CONSTANT_COPY_ALIGNMENT: u64 = 64;

/// The longest buffer the identity domains reach: 2^31 bytes, the runtime's `MAX_BUFFER_LENGTH`,
/// whose accesses add 32-bit offsets read as signed to its address (`docs/FORMS.md`).
pub const IDENTITY_BUFFER_BYTES: u64 = 1 << 31;

/// Every field of a profile. The fingerprint hashes all of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileFields {
    pub leaf: LeafCaps,
    pub subgroup: SubgroupModel,
    pub images: ImageCaps,
    pub descriptors: DescriptorCaps,
    pub fragment: FragmentCaps,
    pub float_controls: FloatControls,
    pub vulkan_memory_model: bool,
    pub draw_parameters: bool,
    pub limits: Limits,
    /// Formats usable as vertex attributes (`VertexBuffer`).
    pub vertex_formats: FormatTable,
    /// Formats usable as storage images or storage texel buffers (plain or atomic).
    pub storage_formats: FormatTable,
    /// Every other queried usage: sampled images (and their filtering), uniform texel buffers, and
    /// attachments.
    pub image_formats: FormatTable,
    /// The device's Vulkan version (the floor is 1.2; every profile emits SPIR-V 1.5).
    pub api_version: ApiVersion,
    /// Vertex-buffer strides, with the other extended dynamic states, are dynamic state: the
    /// description lists `extendedDynamicState` (Vulkan 1.3, or `VK_EXT_extended_dynamic_state`
    /// with its feature enabled). A render pipeline that makes them dynamic requires the feature.
    pub dynamic_vertex_stride: bool,
    /// The enabled capability sets `Requirements` are checked against.
    pub enabled: EnabledCaps,
    /// Whether a two-plane YCbCr texture's planes may be read in place: true on every device
    /// (`device::derive`). No lowering reads it; it is part of the profile's fingerprint, the
    /// `Debug` text of these fields, which stored observations name.
    pub ycbcr_in_place: bool,
    /// The Function storage a thread holds correctly, in bytes (`device::function_storage`): a
    /// stage's private memory, its call stacks included, may take this much a thread
    /// (`VkLimit::FunctionStorageBytesPerThread`), and a function's of a render pipeline more.
    pub function_storage: u64,
}

/// What the consumer enabled, as the capability vocabulary `Requirements` uses
/// ([`DeviceProfile::enabled`]). Selection reads the typed caps above; the finalize check
/// (`requirements ⊆ profile`) reads these.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnabledCaps {
    /// The enabled features.
    pub features: BTreeSet<VkFeature>,
    /// The enabled extensions.
    pub extensions: BTreeSet<VkExtension>,
    /// The properties the device reports that a module may rely on.
    pub properties: BTreeSet<VkProperty>,
}

impl EnabledCaps {
    /// Whether `VK_KHR_portability_subset` withholds what its feature `feature` permits: the
    /// extension is enabled (as it is wherever the device lists it) and the feature is not. A
    /// device without the extension has none of the subset's restrictions.
    pub fn portability_withholds(&self, feature: VkFeature) -> bool {
        self.extensions.contains(&VkExtension::KhrPortabilitySubset)
            && !self.features.contains(&feature)
    }
}

/// Leaf arithmetic, storage, and atomic capabilities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LeafCaps {
    pub int8: bool,
    pub int16: bool,
    pub float16: bool,
    pub float64: bool,
    pub storage_buffer_8bit: bool,
    pub storage_buffer_16bit: bool,
    pub buffer_int64_atomics: bool,
    pub shared_int64_atomics: bool,
    pub image_int64_atomics: bool,
    pub vertex_stores_and_atomics: bool,
    pub fragment_stores_and_atomics: bool,
}

/// Image and sampler capabilities ([`DeviceProfile::images`]). Each field without its own note is
/// the Vulkan feature of that name (`imageCubeArray` for `cube_array`, ...), enabled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ImageCaps {
    pub storage_read_without_format: bool,
    pub storage_write_without_format: bool,
    pub storage_extended_formats: bool,
    pub cube_array: bool,
    pub gather_extended: bool,
    /// The `Offset` image operand on `OpImageSample*` (`maintenance8`).
    pub dynamic_sample_offset: bool,
    pub min_lod: bool,
    /// `robustImageAccess` or `robustImageAccess2`: an image access outside the view is
    /// discarded (a write) or reads zero (a read; under the first level alone, a format's missing
    /// alpha reads 0 or 1, and a fetch at a level past the view's is undefined).
    pub robust_image_access: bool,
    /// `robustImageAccess2`: an image read outside the view (coordinate, layer, sample, or level)
    /// returns zero with `(0, 0, 1)` substituted for the format's missing G, B, and A, which is
    /// Metal's out-of-bounds texel.
    pub robust_image_access2: bool,
    pub sampler_anisotropy: bool,
    pub sampler_mirror_clamp_to_edge: bool,
}

impl ImageCaps {
    /// Whether `access`, the feature a storage read or write without a format takes
    /// (`StorageUse::without_format`), is enabled.
    pub(crate) fn without_format(&self, access: VkFeature) -> bool {
        match access {
            VkFeature::ShaderStorageImageReadWithoutFormat => self.storage_read_without_format,
            _ => self.storage_write_without_format,
        }
    }
}

/// Descriptor and addressing capabilities ([`DeviceProfile::descriptors`]). Each field is the
/// Vulkan feature of that name (`bufferDeviceAddress` for `buffer_device_address`,
/// `nullDescriptor` for `null_descriptor`, ...), enabled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DescriptorCaps {
    pub buffer_device_address: bool,
    pub scalar_block_layout: bool,
    pub uniform_buffer_standard_layout: bool,
    pub runtime_descriptor_array: bool,
    pub partially_bound: bool,
    pub update_after_bind_sampled_image: bool,
    pub update_after_bind_storage_image: bool,
    pub update_after_bind_uniform_texel_buffer: bool,
    pub update_after_bind_storage_texel_buffer: bool,
    pub update_unused_while_pending: bool,
    pub non_uniform_sampled_image: bool,
    pub non_uniform_storage_image: bool,
    pub non_uniform_uniform_texel_buffer: bool,
    pub non_uniform_storage_texel_buffer: bool,
    pub null_descriptor: bool,
}

/// Fragment-stage and fixed-function capabilities ([`DeviceProfile::fragment`]). Each field is the
/// Vulkan feature or extension of that name (`shaderStencilExport` for `stencil_export`,
/// `shaderClipDistance` for `clip_distance`, ...), enabled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FragmentCaps {
    pub demote_to_helper: bool,
    pub terminate_invocation: bool,
    pub pixel_interlock: bool,
    pub barycentric: bool,
    pub stencil_export: bool,
    pub post_depth_coverage: bool,
    pub sample_rate_shading: bool,
    pub dual_src_blend: bool,
    pub independent_blend: bool,
    pub tessellation_shader: bool,
    pub output_layer: bool,
    pub output_viewport_index: bool,
    pub clip_distance: bool,
    pub vertex_attribute_divisor: bool,
}

/// Float-controls support of one width.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FloatWidthControls {
    pub denorm_preserve: bool,
    pub denorm_flush_to_zero: bool,
    pub rounding_rte: bool,
    pub rounding_rtz: bool,
    pub signed_zero_inf_nan_preserve: bool,
}

/// `VkShaderFloatControlsIndependence`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Independence {
    Only32Bit,
    All,
    #[default]
    None,
}

impl Independence {
    /// The contracts from most constrained to fully independent: `None` (every width uses the
    /// same mode, omission included) < `Only32Bit` (32-bit may differ; 16 and 64 agree) < `All`.
    const fn rank(self) -> u8 {
        match self {
            Independence::None => 0,
            Independence::Only32Bit => 1,
            Independence::All => 2,
        }
    }

    /// Whether a device with this independence admits a module that needs `required`
    /// (RuntimeSpirv VUIDs 06289-06292).
    pub const fn admits(self, required: Independence) -> bool {
        self.rank() >= required.rank()
    }
}

/// Float-controls properties.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FloatControls {
    pub f16: FloatWidthControls,
    pub f32: FloatWidthControls,
    pub f64: FloatWidthControls,
    pub denorm_independence: Independence,
    pub rounding_independence: Independence,
}

/// The device limits the translator consumes (named after `VkPhysicalDeviceLimits` and extension
/// properties; see `device::requirements::VkLimit`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Limits {
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_push_constants_size: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_update_after_bind_sampled_images: u32,
    pub max_per_stage_descriptor_update_after_bind_sampled_images: u32,
    pub max_per_stage_update_after_bind_resources: u32,
    /// `maxUpdateAfterBindDescriptorsInAllPools`: the descriptors of every update-after-bind pool,
    /// which sets 1 and 2 count against ([`DeviceProfile::second_planes`]).
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub max_storage_buffer_range: u32,
    pub max_uniform_buffer_range: u32,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    /// `maxSamplerLodBias`, as the IEEE-754 bits of the `f32` limit (keeps the struct `Eq + Hash`).
    pub max_sampler_lod_bias_bits: u32,
    /// `maxSamplerAnisotropy`, as the IEEE-754 bits of the `f32` limit.
    pub max_sampler_anisotropy_bits: u32,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    /// `minInterpolationOffset`, as the IEEE-754 bits of the `f32` limit.
    pub min_interpolation_offset_bits: u32,
    /// `maxInterpolationOffset`, as the IEEE-754 bits of the `f32` limit.
    pub max_interpolation_offset_bits: u32,
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    /// `maxTessellationGenerationLevel`: the largest tessellation factor (0 without
    /// `tessellationShader`).
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_color_attachments: u32,
    pub max_clip_distances: u32,
    pub max_cull_distances: u32,
    pub max_combined_clip_and_cull_distances: u32,
    pub max_vertex_attrib_divisor: u32,
    /// `maxPerStageDescriptorAccelerationStructures` (`VK_KHR_acceleration_structure`; 0 where
    /// the extension is not exposed).
    pub max_per_stage_descriptor_acceleration_structures: u32,
    /// `maxDescriptorSetAccelerationStructures` (0 where `VK_KHR_acceleration_structure` is not
    /// exposed).
    pub max_descriptor_set_acceleration_structures: u32,
    /// Whether a draw with a nonzero `firstInstance` may use a vertex binding divisor other
    /// than 1: `supportsNonZeroFirstInstance` where `VK_KHR_vertex_attribute_divisor` or
    /// Vulkan 1.4 exposes it (VUID-vkCmdDraw-pNext-09461 otherwise requires `firstInstance == 0`),
    /// and `false` otherwise, including a device exposing only `VK_EXT_vertex_attribute_divisor`
    /// (which cannot report the property; its drivers do carry the restriction).
    pub supports_non_zero_first_instance: bool,
    /// `VkPhysicalDevicePortabilitySubsetPropertiesKHR::minVertexInputBindingStrideAlignment` on a
    /// device exposing `VK_KHR_portability_subset` (which must then be enabled): every vertex
    /// binding stride must be a multiple of it and at least as large
    /// (`VUID-VkVertexInputBindingDescription-stride-04456`). `None` on other devices, which
    /// have no such rule; `Some(u32::MAX)` when a portability device does not report it (absence
    /// is "not supported").
    pub min_vertex_input_binding_stride_alignment: Option<u32>,
    pub framebuffer_color_sample_counts: vk::SampleCountFlags,
    pub framebuffer_depth_sample_counts: vk::SampleCountFlags,
    /// `maxMultiviewViewCount` (Vulkan 1.1; at least 6 where `multiview` is supported): the
    /// largest view count of a multiview render pass instance, and so of a vertex amplification.
    pub max_multiview_view_count: u32,
    /// `framebufferIntegerColorSampleCounts` (Vulkan 1.2): the sample counts every integer color
    /// attachment supports (`framebufferColorSampleCounts` covers the float and fixed-point ones).
    pub framebuffer_integer_color_sample_counts: vk::SampleCountFlags,
    /// `framebufferStencilSampleCounts`: the sample counts every attachment with stencil supports.
    pub framebuffer_stencil_sample_counts: vk::SampleCountFlags,
    /// `framebufferNoAttachmentsSampleCounts`: the rasterization sample counts a subpass without
    /// attachments supports.
    pub framebuffer_no_attachments_sample_counts: vk::SampleCountFlags,
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT`: every limit 0 where `VK_EXT_mesh_shader` is not
    /// exposed.
    pub mesh: MeshLimits,
    /// The upper bound of `pointSizeRange`, in whole pixels, rounded down: the device clamps a
    /// point's size to at most the bound, so a size past it draws smaller than written. Whole
    /// pixels, because a description's JSON states the bound to two decimals (2047.94 for
    /// NVIDIA's 2047.9375, 8191.88 for RADV's 8191.875), where the device's query gives the
    /// `f32` itself: both round down to the same number, and Metal's largest point (511 pixels)
    /// is whole. 1 where a description omits the range: Vulkan's bound without `largePoints`,
    /// `pointSizeRange` (1.0, 1.0).
    pub max_point_size: u32,
    /// `lineWidthRange`, as the IEEE-754 bits of its two `f32` bounds: the widths a line drawn
    /// with `wideLines` takes, others clamped into it. `(1.0, 1.0)` where a description omits it,
    /// Vulkan's bound without `wideLines`.
    pub line_width_range_bits: [u32; 2],
    /// `lineWidthGranularity`, as the IEEE-754 bits of the `f32` limit: the step between the
    /// widths the device draws, a width between two drawn as "the nearest supported width" (the
    /// Vulkan specification's line segments).
    pub line_width_granularity_bits: u32,
    /// `strictLines`: the device draws a wide line as the rectangle its width spans across it,
    /// where a non-strict device may draw it otherwise (below).
    pub strict_lines: bool,
    /// `nonStrictWideLinesUseParallelogram` (`VkPhysicalDeviceMaintenance5Properties`): a
    /// non-strict wide line is the parallelogram whose minor-axis edges pass through its
    /// endpoints, Metal's (`setLineWidth:`); `false` where `VK_KHR_maintenance5` is not exposed.
    pub non_strict_wide_lines_use_parallelogram: bool,
    /// `earlyFragmentMultisampleCoverageAfterSampleCounting`
    /// (`VkPhysicalDeviceMaintenance5Properties`): under a fragment shader's `EarlyFragmentTests`,
    /// its fragment shading and multisample coverage operations (its `SampleMask` output among
    /// them) come after sample counting, so an occlusion query counts every sample the early tests
    /// pass, as Metal counts under its private masks. Where `false`, Vulkan lets them come before
    /// (the specification's fragment operations); `false` too where `VK_KHR_maintenance5` is not
    /// exposed.
    pub early_fragment_multisample_coverage_after_sample_counting: bool,
    /// `subPixelPrecisionBits`: the bits of a framebuffer coordinate's fraction the rasterizer
    /// keeps (4 at least).
    pub sub_pixel_precision_bits: u32,
    /// `robustBufferAccess2` (`VK_EXT_robustness2`) as the device reports it, whether or not the
    /// consumer enables it: a pipeline may name robust buffer access 2 in its
    /// `VkPipelineRobustnessCreateInfo` where it is supported
    /// (VUID-VkPipelineRobustnessCreateInfo-robustBufferAccess2-06931), the feature itself left
    /// off. `false` where the extension is not exposed.
    pub robust_buffer_access2: bool,
    /// `robustBufferAccessUpdateAfterBind` (Vulkan 1.2): a pipeline may name robust buffer access
    /// on a device that enables an update-after-bind buffer descriptor feature
    /// (VUID-VkPipelineRobustnessCreateInfo-storageBuffers-10636).
    pub robust_buffer_access_update_after_bind: bool,
    /// `robustStorageBufferAccessSizeAlignment` (`VkPhysicalDeviceRobustness2PropertiesEXT`, 1 or
    /// 4): under robust buffer access 2 a storage buffer's range is checked rounded up to it, so
    /// up to that many bytes less 1 past a range read as inside it. 0 where `VK_EXT_robustness2`
    /// is not exposed.
    pub robust_storage_buffer_access_size_alignment: u64,
    /// `maxPerStageDescriptorUpdateAfterBindStorageBuffers` (Vulkan 1.2): the storage buffers one
    /// stage's layout holds, counting those of sets made with and without update-after-bind.
    pub max_per_stage_descriptor_update_after_bind_storage_buffers: u32,
    /// `maxDescriptorSetUpdateAfterBindStorageBuffers` (Vulkan 1.2): the storage buffers a
    /// pipeline layout's sets hold, counting those made with and without update-after-bind.
    pub max_descriptor_set_update_after_bind_storage_buffers: u32,
    /// `robustUniformBufferAccessSizeAlignment` (`VkPhysicalDeviceRobustness2PropertiesEXT`, 1 to
    /// 256): under robust buffer access 2 a uniform buffer's range is checked rounded up to it.
    /// 0 where `VK_EXT_robustness2` is not exposed.
    pub robust_uniform_buffer_access_size_alignment: u64,
    /// `maxPerStageDescriptorUpdateAfterBindUniformBuffers` (Vulkan 1.2).
    pub max_per_stage_descriptor_update_after_bind_uniform_buffers: u32,
    /// `maxDescriptorSetUpdateAfterBindUniformBuffers` (Vulkan 1.2).
    pub max_descriptor_set_update_after_bind_uniform_buffers: u32,
}

/// The limits of `VK_EXT_mesh_shader` (`VkPhysicalDeviceMeshShaderPropertiesEXT`) the task and mesh
/// stages are held to; the preference hints are not read. Each field is the structure's member of
/// the same name (`max_mesh_output_vertices` is `maxMeshOutputVertices`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeshLimits {
    pub max_task_work_group_total_count: u32,
    pub max_task_work_group_count: [u32; 3],
    pub max_task_work_group_invocations: u32,
    pub max_task_work_group_size: [u32; 3],
    pub max_task_payload_size: u32,
    pub max_task_shared_memory_size: u32,
    pub max_task_payload_and_shared_memory_size: u32,
    pub max_mesh_work_group_total_count: u32,
    pub max_mesh_work_group_count: [u32; 3],
    pub max_mesh_work_group_invocations: u32,
    pub max_mesh_work_group_size: [u32; 3],
    pub max_mesh_shared_memory_size: u32,
    pub max_mesh_payload_and_shared_memory_size: u32,
    pub max_mesh_output_memory_size: u32,
    pub max_mesh_payload_and_output_memory_size: u32,
    pub max_mesh_output_components: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_output_layers: u32,
    pub mesh_output_per_vertex_granularity: u32,
    pub mesh_output_per_primitive_granularity: u32,
}

impl Limits {
    /// Whether a vertex binding may have `stride` under this device's portability subset: at
    /// least `min_vertex_input_binding_stride_alignment` and a multiple of it
    /// (`VUID-VkVertexInputBindingDescription-stride-04456`); always true on a device without
    /// the rule.
    pub fn portable_vertex_stride(&self, stride: u32) -> bool {
        portable_vertex_stride(self.min_vertex_input_binding_stride_alignment, stride)
    }
}

/// `Limits::max_point_size` of a `pointSizeRange` whose upper bound is `high`: the bound rounded
/// down to whole pixels, 0 for a bound that is not a number or not above zero, and saturating.
pub(crate) fn whole_point_size(high: f32) -> u32 {
    // `as` rounds toward zero, maps NaN to 0 and saturates.
    high.max(0.0) as u32
}

/// Whether a vertex binding may have `stride` under the portability subset's
/// `minVertexInputBindingStrideAlignment` `alignment`: a multiple of it and at least as large
/// (`VUID-VkVertexInputBindingDescription-stride-04456`); always on a device without the rule
/// (`None`).
pub fn portable_vertex_stride(alignment: Option<u32>, stride: u32) -> bool {
    alignment.is_none_or(|a| stride >= a && stride.is_multiple_of(a))
}

/// Per-format usage support for the formats the translator queries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FormatTable {
    pub formats: BTreeMap<vk::Format, BTreeSet<FormatUsage>>,
}

#[cfg(test)]
mod tests {}
