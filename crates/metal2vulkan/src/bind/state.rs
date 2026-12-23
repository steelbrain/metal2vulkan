//! What is bound, as Metal states it: a sampler's descriptor ([`SamplerDescriptor`]) and its
//! [`SamplerShape`], and a compute encoder's stage-in region ([`StageInRegion`]).

use crate::metal;

/// A compute encoder's stage-in region (`setStageInRegion:`, `MTLRegion`), in threads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageInRegion {
    /// The region's origin (`MTLRegion.origin`): `[[grid_origin]]`.
    pub origin: [u32; 3],
    /// The region's size (`MTLRegion.size`): `[[grid_size]]`.
    pub size: [u32; 3],
}

impl StageInRegion {
    /// The region of `size` threads from `origin`.
    pub fn new(origin: [u32; 3], size: [u32; 3]) -> StageInRegion {
        StageInRegion { origin, size }
    }
}

impl SamplerDescriptor {
    /// The facts of this descriptor that decide whether a sampler use takes it: the reduction
    /// mode and comparison, whether each value the Vulkan sampler cannot take as is is present,
    /// whether its border is opaque black, and whether it filters linearly
    /// (`metal::sampler::check_sampler` reads them).
    pub fn shape(&self) -> SamplerShape {
        use metal::{SamplerAddressMode as A, SamplerBorderColor as B};
        let modes = [
            self.s_address_mode,
            self.t_address_mode,
            self.r_address_mode,
        ];
        // `ClampToZero` reads the border color as `ClampToBorderColor` does.
        let bordered = modes
            .iter()
            .any(|m| matches!(m, A::ClampToZero | A::ClampToBorderColor));
        let (lo, hi) = (self.lod_min_clamp, self.lod_max_clamp);
        SamplerShape {
            reduction: self.reduction_mode,
            compare: self.compare_function != metal::CompareFunction::Never,
            anisotropic: self.max_anisotropy > 1,
            mirror_clamp_to_edge: modes.contains(&A::MirrorClampToEdge),
            valid_lod_clamps: !(lo.is_nan() || hi.is_nan() || lo > hi),
            opaque_black_border: bordered && self.border_color == B::OpaqueBlack,
            linear: self.min_filter == metal::SamplerMinMagFilter::Linear
                || self.mag_filter == metal::SamplerMinMagFilter::Linear
                || self.mip_filter == metal::SamplerMipFilter::Linear,
        }
    }
}

/// The facts of an `MTLSamplerDescriptor`; `metal::sampler::vk_sampler` maps one to a
/// `vk::SamplerDesc`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplerDescriptor {
    pub min_filter: metal::SamplerMinMagFilter,
    pub mag_filter: metal::SamplerMinMagFilter,
    pub mip_filter: metal::SamplerMipFilter,
    pub s_address_mode: metal::SamplerAddressMode,
    pub t_address_mode: metal::SamplerAddressMode,
    pub r_address_mode: metal::SamplerAddressMode,
    pub border_color: metal::SamplerBorderColor,
    pub normalized_coordinates: bool,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub lod_average: bool,
    pub max_anisotropy: u32,
    /// `Never` (the Metal default) on a sampler used without comparison.
    pub compare_function: metal::CompareFunction,
    pub reduction_mode: metal::SamplerReductionMode,
    /// `lodBias`: any value, NaN and the infinities included, as Metal takes it, its validation
    /// layer too. What it changes is the GPU's (`metal::sampler::SamplerUse::lod_bias`). An Apple
    /// GPU of the families the runtime claims, which lists the bias under Apple10 alone, samples
    /// every level as with a bias of 0 (an Apple M3 Max on macOS 27.0.1, Apple9: implicit,
    /// biased, explicit-level, gradient and clamped samples in fragment functions and kernels,
    /// float and integer textures, every mip filter, biases from -1000 to 1000): there the Vulkan
    /// sampler's `mipLodBias` is 0 whatever it holds. A Mac with an Intel or AMD GPU adds it to
    /// every sample's level and clamps the sum into the texture's levels (an AMD Radeon Pro 5300M
    /// and an Intel UHD 630: explicit-level, gradient and implicit samples): there it is the
    /// device's `mipLodBias`, within the device's limit
    /// ([`device_lod_bias`](crate::metal::sampler::device_lod_bias)). Metal makes another sampler
    /// state for another bias.
    #[cfg_attr(feature = "serde", serde(default))]
    pub lod_bias: f32,
}

impl SamplerDescriptor {
    /// `MTLSamplerDescriptor`'s defaults: nearest filtering without mipmaps, clamp to edge,
    /// transparent black borders, normalized coordinates, LOD clamps `[0, FLT_MAX]`, no
    /// anisotropy, no comparison, weighted-average reduction, and no LOD bias. The fields are
    /// public; set the ones that differ.
    pub fn new() -> SamplerDescriptor {
        SamplerDescriptor {
            min_filter: metal::SamplerMinMagFilter::Nearest,
            mag_filter: metal::SamplerMinMagFilter::Nearest,
            mip_filter: metal::SamplerMipFilter::NotMipmapped,
            s_address_mode: metal::SamplerAddressMode::ClampToEdge,
            t_address_mode: metal::SamplerAddressMode::ClampToEdge,
            r_address_mode: metal::SamplerAddressMode::ClampToEdge,
            border_color: metal::SamplerBorderColor::TransparentBlack,
            normalized_coordinates: true,
            lod_min_clamp: 0.0,
            lod_max_clamp: f32::MAX,
            lod_average: false,
            max_anisotropy: 1,
            compare_function: metal::CompareFunction::Never,
            reduction_mode: metal::SamplerReductionMode::WeightedAverage,
            lod_bias: 0.0,
        }
    }
}

impl Default for SamplerDescriptor {
    fn default() -> SamplerDescriptor {
        SamplerDescriptor::new()
    }
}

/// The shape of a sampler: the modes that are runtime facts, and the descriptor values that decide
/// whether Vulkan can express it (checked by `metal::sampler::check_sampler` when
/// `metal::sampler::vk_sampler` makes it).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplerShape {
    pub reduction: metal::SamplerReductionMode,
    pub compare: bool,
    /// `max_anisotropy > 1` (`samplerAnisotropy`).
    pub anisotropic: bool,
    /// Some axis uses `MirrorClampToEdge` (`samplerMirrorClampToEdge`).
    pub mirror_clamp_to_edge: bool,
    /// The LOD clamps are numbers and `lod_min_clamp <= lod_max_clamp`.
    pub valid_lod_clamps: bool,
    /// The border the sampler replaces texels with is opaque black: whether it reads exactly
    /// through a texture's view depends on the view (`metal::sampler::check_border_view`).
    pub opaque_black_border: bool,
    /// Some filter (minification, magnification, or mip) is linear: whether the sampler needs
    /// the view format's filter features depends on its use and the view
    /// (`metal::sampler::vk_filtering`), which the binder checks where the sampler meets textures
    /// through separate descriptors.
    pub linear: bool,
}
