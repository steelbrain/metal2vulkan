//! `MetalDeviceProperties`: what the consumer reports to the guest, from the same profile that
//! drives translation.

use crate::device::description::AllocationLimits;
use crate::device::profile::DeviceProfile;
use crate::device::requirements::{FormatUsage, VkFeature};
use crate::device::subgroup::{tier, OpBits, SimdClass};
use crate::error::{Capability, Feature, Unsupported};
use crate::metal::format::storage_image_choice;
use crate::metal::{ArgumentBuffersTier, PixelFormat, ReadWriteTextureTier};
use crate::pipeline::sym::Stage;
use crate::vk;

/// Metal device properties reported to the guest.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceProperties {
    /// Always 32: the consumer answers 32 on both reply paths (info-encoder `0x1c2` and
    /// `CmdGetComputeInfo` key 3).
    pub thread_execution_width: u32,
    /// `maxComputeWorkGroupInvocations` capped by an Apple GPU's 1024, on every axis: a threadgroup
    /// deeper than `maxComputeWorkGroupSize` allows on an axis runs as one row
    /// (`SpecKey::DeepThreadgroup`).
    pub max_threads_per_threadgroup: [u32; 3],
    /// `maxComputeWorkGroupInvocations` (pipelines report a flattened-tier cap of their own),
    /// capped by an Apple GPU's 1024.
    pub max_total_threads_per_threadgroup: u32,
    /// `maxComputeSharedMemorySize` less the 4-byte vote word a kernel's partial-threadgroups
    /// variant may take beside its threadgroup memory, rounded down to 16, and at most an Apple
    /// GPU's 32 KiB: 32,752 on a device of 32,768 bytes, where a Mac answers 32,768. Threadgroup
    /// arenas are exactly the Metal allocations. A kernel whose simdgroups are emulated takes
    /// scratch beside them, which its pipeline's `max_total_threads_per_threadgroup` accounts for.
    pub max_threadgroup_memory_length: u32,
    /// `Tier2` when texture and sampler handles (descriptor indexing) are available; `Tier1`
    /// (inline constants and statically rooted buffers) otherwise.
    pub argument_buffers_tier: ArgumentBuffersTier,
    /// `Tier1` when every Metal read-write tier-1 format (`R32Float`, `R32Uint`, `R32Sint`) has a
    /// storage-image choice, `Tier2` when every tier-2 format has one as well (on Vulkan 1.2 the
    /// 8- and 16-bit single-channel ones need `shaderStorageImageExtendedFormats`, or a device
    /// that reports their storage images anyway; formatless access alone is not enough), else
    /// `None`.
    pub read_write_texture_tier: ReadWriteTextureTier,
    /// The largest buffer a shader can address: the device's allocation limit
    /// (`maxBufferSize` where it states one, within `maxMemoryAllocationSize`).
    pub max_buffer_length: u64,
    /// Sample counts usable for color, depth and stencil attachments alike, of the 1, 2, 4 and 8
    /// a Mac's Metal renders (8 on a Mac's AMD GPU and on Apple10, not on Apple9).
    pub raster_sample_counts: vk::SampleCountFlags,
    /// Per-stage simd feasibility. A kernel's simdgroups that no subgroup tier runs are emulated,
    /// for operations in workgroup-uniform control flow.
    pub simd: SimdSupport,
    /// `R32_SFLOAT`, `R32G32_SFLOAT` and `R32G32B32A32_SFLOAT` each support linear filtering:
    /// Metal's `supports32BitFloatFiltering` answers for `R32Float`, `RG32Float` and
    /// `RGBA32Float` together (`MTLDevice.h`).
    pub supports_32bit_float_filtering: bool,
    /// `D24_UNORM_S8_UINT` is a depth/stencil attachment format.
    pub supports_depth24_stencil8: bool,
    /// `maxImageDimension2D`, capped by an Apple GPU's 16384.
    pub max_texture_dimension_2d: u32,
    /// Families every pipeline using them will refuse on this device, known up front. A summary
    /// for the guest-visible feature set, not an exhaustive list of refusals.
    pub unsupported_features: Vec<Unsupported>,
}

/// The answers of the Apple GPU every device presents to its guest, where a Vulkan device's own
/// limit can be larger: an Apple M3 Max under macOS 26.7 and an M4 under 27.0.1, the GPUs whose
/// Metal the runtime answers as, both of the Apple9 family. Each is that family's cell of Apple's
/// Metal feature set tables, which those GPUs answer. A device reports the lower of each and its
/// own limit, so no vendor's driver offers a guest more than an Apple GPU does.
pub(crate) mod apple_gpu {
    /// `maxThreadsPerThreadgroup` on each axis and `maxTotalThreadsPerThreadgroup`: "Maximum
    /// threads per threadgroup", 1024 from Apple4.
    pub(crate) const MAX_THREADS_PER_THREADGROUP: u32 = 1024;
    /// `maxThreadgroupMemoryLength`: "Maximum total threadgroup memory allocation", 32 KiB from
    /// Apple4.
    pub(crate) const MAX_THREADGROUP_MEMORY_LENGTH: u32 = 32 * 1024;
    /// "Maximum 2D texture width and height": 16384 from Apple3 (32768 from Apple10).
    pub(crate) const MAX_TEXTURE_DIMENSION_2D: u32 = 16_384;
}

/// The formats of `supports32BitFloatFiltering`: `R32Float`, `RG32Float` and `RGBA32Float`
/// (`MTLDevice.h`), each of which it answers for.
const FLOAT32_FILTERED: [vk::Format; 3] = [
    vk::Format::R32_SFLOAT,
    vk::Format::R32G32_SFLOAT,
    vk::Format::R32G32B32A32_SFLOAT,
];

/// The sample counts `supportsTextureSampleCount:` may answer yes for, where the device renders
/// them into a color, a depth and a stencil attachment: 1, 2, 4 and 8. A Mac's AMD GPU answers yes
/// for each (an AMD Radeon Pro 5300M under macOS 26.7.1: yes for 1, 2, 4 and 8, no for 16; job
/// 82204), as Apple10 does ("Maximum sample count in render passes with MSAA" is 8 from Apple10),
/// where the Apple9 GPUs the runtime otherwise answers as take 1, 2 and 4 alone (an Apple M3 Max
/// under macOS 27.0.1: yes for 1, 2 and 4, no for 3, 5, 8, 16 and 32; job 82550). Neither Mac
/// answers yes for 16.
pub(crate) const TEXTURE_SAMPLE_COUNTS: vk::SampleCountFlags = vk::SampleCountFlags::COUNT_1
    .union(vk::SampleCountFlags::COUNT_2)
    .union(vk::SampleCountFlags::COUNT_4)
    .union(vk::SampleCountFlags::COUNT_8);

/// Metal's read-write tier-1 formats.
pub const READ_WRITE_TIER1_FORMATS: &[PixelFormat] = &[
    PixelFormat::R32Float,
    PixelFormat::R32Uint,
    PixelFormat::R32Sint,
];

/// The formats Metal's read-write tier 2 adds to tier 1.
pub const READ_WRITE_TIER2_FORMATS: &[PixelFormat] = &[
    PixelFormat::RGBA32Float,
    PixelFormat::RGBA32Uint,
    PixelFormat::RGBA32Sint,
    PixelFormat::RGBA16Float,
    PixelFormat::RGBA16Uint,
    PixelFormat::RGBA16Sint,
    PixelFormat::RGBA8Unorm,
    PixelFormat::RGBA8Uint,
    PixelFormat::RGBA8Sint,
    PixelFormat::R16Float,
    PixelFormat::R16Uint,
    PixelFormat::R16Sint,
    PixelFormat::R8Unorm,
    PixelFormat::R8Uint,
    PixelFormat::R8Sint,
];

/// Metal's read-write texture tier on `profile`: a tier holds when each of its formats can be a
/// storage image on the profile, by the same choice lowering and the binder make.
pub(crate) fn read_write_texture_tier(profile: &DeviceProfile) -> ReadWriteTextureTier {
    let read_write = |formats: &[PixelFormat]| {
        formats
            .iter()
            .all(|&pf| storage_image_choice(pf, profile).is_ok())
    };
    if !read_write(READ_WRITE_TIER1_FORMATS) {
        ReadWriteTextureTier::None
    } else if !read_write(READ_WRITE_TIER2_FORMATS) {
        ReadWriteTextureTier::Tier1
    } else {
        ReadWriteTextureTier::Tier2
    }
}

/// The formats whose `read_write` texture reads Metal defines on `profile`: those of its
/// read-write texture tier ([`read_write_texture_tier`]) and the tiers below it.
pub(crate) fn read_write_tier_formats(
    profile: &DeviceProfile,
) -> &'static [&'static [PixelFormat]] {
    match read_write_texture_tier(profile) {
        ReadWriteTextureTier::Tier2 => &[READ_WRITE_TIER1_FORMATS, READ_WRITE_TIER2_FORMATS],
        ReadWriteTextureTier::Tier1 => &[READ_WRITE_TIER1_FORMATS],
        _ => &[],
    }
}

/// Which simd usage classes each stage can tier.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SimdSupport {
    pub vertex: StageSimd,
    pub fragment: StageSimd,
    pub kernel: StageSimd,
}

/// Simd feasibility in one stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageSimd {
    /// The operation classes whose cross-lane use tiers in this stage (each class alone).
    pub cross_lane: OpBits,
    /// Quad operations tier in this stage.
    pub quad: bool,
    /// Simdgroup matrices tier in this stage.
    pub matrix: bool,
}

impl MetalDeviceProperties {
    /// Derives the reported properties from a profile and the device's allocation sizes (which
    /// are no profile field).
    pub(crate) fn derive(
        profile: &DeviceProfile,
        allocation: &AllocationLimits,
    ) -> MetalDeviceProperties {
        let f = profile.fields();
        let l = &f.limits;
        let threads = l
            .max_compute_work_group_invocations
            .min(apple_gpu::MAX_THREADS_PER_THREADGROUP);
        let per_axis = [threads; 3];
        let d = &f.descriptors;
        let argument_buffers_tier = if d.runtime_descriptor_array
            && d.partially_bound
            && d.update_after_bind_sampled_image
            && d.update_after_bind_storage_image
        {
            ArgumentBuffersTier::Tier2
        } else {
            ArgumentBuffersTier::Tier1
        };
        let read_write_texture_tier = read_write_texture_tier(profile);
        let max_buffer_length = match allocation.max_buffer_size {
            0 => allocation.max_memory_allocation_size,
            cap => cap.min(allocation.max_memory_allocation_size),
        };
        let stage = |s: Stage| {
            let mut cross_lane = OpBits::NONE;
            for op in crate::device::derive::SUBGROUP_OPS {
                let bit = OpBits::of(op);
                if tier(&SimdClass::CrossLane(bit), s, &f.subgroup).is_ok() {
                    cross_lane = cross_lane.union(bit);
                }
            }
            StageSimd {
                cross_lane,
                quad: tier(&SimdClass::Quad, s, &f.subgroup).is_ok(),
                matrix: tier(&SimdClass::Matrix, s, &f.subgroup).is_ok(),
            }
        };
        MetalDeviceProperties {
            thread_execution_width: 32,
            max_threads_per_threadgroup: per_axis,
            max_total_threads_per_threadgroup: threads,
            max_threadgroup_memory_length: (l.max_compute_shared_memory_size.saturating_sub(4)
                / 16
                * 16)
                .min(apple_gpu::MAX_THREADGROUP_MEMORY_LENGTH),
            argument_buffers_tier,
            read_write_texture_tier,
            max_buffer_length,
            raster_sample_counts: l.framebuffer_color_sample_counts
                & l.framebuffer_depth_sample_counts
                & l.framebuffer_stencil_sample_counts
                & TEXTURE_SAMPLE_COUNTS,
            simd: SimdSupport {
                vertex: stage(Stage::Vertex),
                fragment: stage(Stage::Fragment),
                kernel: stage(Stage::Kernel),
            },
            supports_32bit_float_filtering: FLOAT32_FILTERED.iter().all(|&format| {
                profile.supports_format(format, FormatUsage::SampledImageFilterLinear)
            }),
            supports_depth24_stencil8: profile.supports_format(
                vk::Format::D24_UNORM_S8_UINT,
                FormatUsage::DepthStencilAttachment,
            ),
            max_texture_dimension_2d: l
                .max_image_dimension_2d
                .min(apple_gpu::MAX_TEXTURE_DIMENSION_2D),
            unsupported_features: unsupported_features(profile),
        }
    }
}

/// The feature families that refuse on every pipeline of this profile.
fn unsupported_features(profile: &DeviceProfile) -> Vec<Unsupported> {
    let f = profile.fields();
    let feature = Capability::Feature;
    let mut out = Vec::new();
    if !f.leaf.float64 {
        out.push(Unsupported::needs(
            Feature::Float64Arithmetic,
            feature(VkFeature::ShaderFloat64),
        ));
    }
    if !f.fragment.pixel_interlock {
        out.push(Unsupported::needs_any_of(
            Feature::RasterOrderGroups,
            vec![vec![feature(VkFeature::FragmentShaderPixelInterlock)]],
        ));
    }
    // Framebuffer fetch refuses on no device: input attachments ordered between draws
    // (`PrecisionNote::UnorderedFetchWithinDraw`).
    // `[[barycentric_coord]]`: the device's builtins.
    if !f.fragment.barycentric {
        out.push(Unsupported::needs(
            Feature::Barycentrics,
            feature(VkFeature::FragmentShaderBarycentric),
        ));
    }
    for stage in [Stage::Vertex, Stage::Fragment, Stage::Kernel] {
        let cross_lane = SimdClass::CrossLane(OpBits::BASIC);
        if let Err(refusal) = tier(&cross_lane, stage, &f.subgroup) {
            if !out.contains(&refusal) {
                out.push(refusal);
            }
        }
    }
    out
}
