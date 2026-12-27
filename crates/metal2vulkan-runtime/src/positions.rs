//! Programmable sample positions: where a multisample pass's samples lie in each pixel
//! (`MTLRenderPassDescriptor`'s `setSamplePositions:count:`).
//!
//! A device offers them through `VK_EXT_sample_locations` (one of the floor's
//! [`OPTIONAL_EXTENSIONS`](crate::floor::OPTIONAL_EXTENSIONS)), and answers
//! `programmableSamplePositionsSupported` yes only where its properties hold what a pass needs and
//! its images stay in one layout, as a depth attachment's must ([`Locations::offered`]); a device
//! that does not answers no, and a pass that sets other positions there is refused, as Metal
//! refuses positions a device does not support.
//!
//! A pass's positions ([`locations`]) are taken as Metal takes them: each coordinate to the nearest
//! sixteenth of a pixel, a tie up, at most 15/16 ([`on_grid`], the rule the conformance suite's
//! `sample_positions` rows measured on an Apple M4), and a sample past the positions given at the
//! pixel's corner, (0, 0), where plain Metal put them on the M4. Every coordinate the pass hands
//! Vulkan is then a sixteenth in `[0, 15/16]`, which every device with the extension represents
//! exactly: Vulkan requires `sampleLocationSubPixelBits` of 4 and a `sampleLocationCoordinateRange`
//! of `[0, 0.9375]` at least. A set that comes to Vulkan's standard locations for the pass's
//! samples (the floor's `standardSampleLocations`, Metal's defaults at 1, 2, 4 and 8 samples) is the
//! device's own: the pass rasterizes as one that sets none.
//!
//! A pass of other positions draws with `VkPipeline`s made with `sampleLocationsEnable` and the
//! locations as dynamic state ([`Raster::positions`](crate::render::Raster)), and its encoder
//! records `vkCmdSetSampleLocationsEXT` before its first draw ([`PassPositions::record`]), so one
//! `VkPipeline` serves every set. Vulkan lets the locations differ between the pipelines of a
//! command buffer only on a device with `variableSampleLocations`
//! (`VUID-vkCmdSetSampleLocationsEXT-variableSampleLocations-01530` asks the rest for a render
//! pass's begin info, which a dynamic rendering has no place for), so the answer needs it.

use crate::error::{Error, Gap, Refusal, RenderPassKind, SamplePositionsKind};
use ash::vk;

/// `MTLSamplePosition`: where a sample lies in its pixel, from the pixel's top-left corner, each
/// coordinate in `[0, 1)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplePosition {
    /// `x`, rightward.
    pub x: f32,
    /// `y`, downward.
    pub y: f32,
}

impl SamplePosition {
    /// `MTLSamplePositionMake(x, y)`.
    pub fn new(x: f32, y: f32) -> SamplePosition {
        SamplePosition { x, y }
    }
}

/// Metal's grid: a coordinate lies on a sixteenth of a pixel.
const GRID: f32 = 16.0;

/// The most sixteenths a coordinate takes: 15/16, the right or bottom edge's last.
const LAST: f32 = 15.0;

/// `coordinate` as Metal takes it: to the nearest sixteenth of a pixel, a tie up, and at most
/// 15/16. An Apple M4 covered against an edge at 0.52 with positions at 0.51 and 0.53 and not
/// with 0.53125, 0.55, 0.5624 or 0.5625, and against one at 0.95 with 0.97 and 0.99 (the
/// conformance suite's `sample_positions` rows).
pub(crate) fn on_grid(coordinate: f32) -> f32 {
    ((coordinate * GRID + 0.5).floor().min(LAST)) / GRID
}

/// Vulkan's standard sample locations of `samples` samples (the Vulkan specification's
/// "Standard Sample Locations" table), sample `i` at `i`, which the floor's
/// `standardSampleLocations` makes the device's own: Metal's default positions at 1, 2, 4 and 8
/// samples. None for a count the table does not hold.
pub(crate) fn standard(samples: u32) -> Option<&'static [[f32; 2]]> {
    Some(match samples {
        1 => &[[0.5, 0.5]],
        2 => &[[0.75, 0.75], [0.25, 0.25]],
        4 => &[
            [0.375, 0.125],
            [0.875, 0.375],
            [0.125, 0.625],
            [0.625, 0.875],
        ],
        8 => &[
            [0.5625, 0.3125],
            [0.4375, 0.6875],
            [0.8125, 0.5625],
            [0.3125, 0.1875],
            [0.1875, 0.8125],
            [0.0625, 0.4375],
            [0.6875, 0.9375],
            [0.9375, 0.0625],
        ],
        16 => &[
            [0.5625, 0.5625],
            [0.4375, 0.3125],
            [0.3125, 0.625],
            [0.75, 0.4375],
            [0.1875, 0.375],
            [0.625, 0.8125],
            [0.8125, 0.6875],
            [0.6875, 0.1875],
            [0.375, 0.875],
            [0.5, 0.0625],
            [0.25, 0.125],
            [0.125, 0.75],
            [0.0, 0.5],
            [0.9375, 0.25],
            [0.875, 0.9375],
            [0.0625, 0.0],
        ],
        _ => return None,
    })
}

/// What `get_sample_position()` answers in a pass of `samples` samples whose descriptor sets
/// `positions` (empty for the defaults), as `PushField::SamplePositions` holds it: 16 bits a
/// sample, two samples a word, each `x` in the low byte and `y` in the high one, in sixteenths of
/// a pixel. A set coordinate is Metal's nearest sixteenth, a tie up, and 1.0 where that is the
/// pixel's far edge, though the sample itself lies at 15/16 there ([`on_grid`]): an Apple M3 Max
/// answers 1.0 for 0.97 and 0.99, 0.5625 for 0.53125 and 0.5 for 0.53. A sample past the positions
/// lies at the pixel's corner.
pub(crate) fn words(positions: &[SamplePosition], samples: vk::SampleCountFlags) -> [u32; 4] {
    let sixteenths = |[x, y]: [f32; 2]| {
        let units = |c: f32| (c * GRID + 0.5).floor() as u32;
        units(x) | units(y) << 8
    };
    let own = match positions {
        [] => standard(samples.as_raw()).unwrap_or(&[]),
        _ => &[],
    };
    let mut words = [0; 4];
    let set = positions.iter().map(|p| [p.x, p.y]);
    for (sample, at) in set.chain(own.iter().copied()).take(8).enumerate() {
        words[sample / 2] |= sixteenths(at) << (sample % 2 * 16);
    }
    words
}

/// The device's custom sample locations, where it answers `programmableSamplePositionsSupported`
/// yes ([`Locations::offered`]).
#[derive(Clone)]
pub(crate) struct Locations {
    /// `VK_EXT_sample_locations`' commands.
    pub(crate) loader: ash::ext::sample_locations::Device,
    /// `sampleLocationSampleCounts`: the counts a pass may set positions at.
    pub(crate) counts: vk::SampleCountFlags,
}

impl Locations {
    /// Whether a device whose `VK_EXT_sample_locations` properties are `properties` answers
    /// `programmableSamplePositionsSupported` yes, where it renders `raster` (the sample counts
    /// it answers `supportsTextureSampleCount:` for): positions at each of those counts above 1
    /// (`sampleLocationSampleCounts`), one set for every pixel (`maxSampleLocationGridSize` of at
    /// least 1 x 1), every sixteenth from 0 to 15/16 (`sampleLocationCoordinateRange` and
    /// `sampleLocationSubPixelBits` of 4 or more), and locations that differ between the
    /// pipelines of one command buffer (`variableSampleLocations`). Vulkan requires all but the
    /// counts past 4 and the last of every device that lists the extension.
    ///
    /// And only where every image stays in the general layout (`unified_layouts`,
    /// `Capabilities::unified_layouts`): a move of a depth image to another layout leaves its depth
    /// undefined unless it names the locations the depth was last rendered at (vkspec, "Image
    /// Layout Transitions", of `VkSampleLocationsInfoEXT`), and a move encoded in another command
    /// buffer cannot know them. A device that took positions without a depth attachment alone would
    /// answer yes for passes it refuses.
    pub(crate) fn offered(
        properties: &vk::PhysicalDeviceSampleLocationsPropertiesEXT,
        raster: vk::SampleCountFlags,
        unified_layouts: bool,
    ) -> bool {
        let multisample = vk::SampleCountFlags::from_raw(raster.as_raw() & !1);
        let grid = properties.max_sample_location_grid_size;
        let [low, high] = properties.sample_location_coordinate_range;
        unified_layouts
            && (properties.sample_location_sample_counts).contains(multisample)
            && grid.width >= 1
            && grid.height >= 1
            && low <= 0.0
            && high >= LAST / GRID
            && properties.sample_location_sub_pixel_bits >= 4
            && properties.variable_sample_locations == vk::TRUE
    }
}

/// A pass's custom sample locations, checked ([`check`], placed by [`locations`]): Vulkan's,
/// sample `i`'s at `i`, for every pixel.
#[derive(Clone)]
pub(crate) struct PassPositions {
    loader: ash::ext::sample_locations::Device,
    samples: vk::SampleCountFlags,
    locations: Vec<vk::SampleLocationEXT>,
}

impl PassPositions {
    /// Records `vkCmdSetSampleLocationsEXT` of the pass's locations into `command`.
    ///
    /// # Safety
    ///
    /// `command` is recording, on the device whose extension `loader` is.
    pub(crate) unsafe fn record(&self, command: vk::CommandBuffer) {
        let info = vk::SampleLocationsInfoEXT::default()
            .sample_locations_per_pixel(self.samples)
            .sample_location_grid_size(vk::Extent2D {
                width: 1,
                height: 1,
            })
            .sample_locations(&self.locations);
        // SAFETY: as the caller states; the count is one of `sampleLocationSampleCounts` and the
        // grid of 1 x 1 divides every count's (`locations`).
        unsafe { self.loader.cmd_set_sample_locations(command, &info) };
    }
}

/// The custom locations a pass of `samples` samples rasterizes at for `positions`
/// (`setSamplePositions:count:`), on a device whose locations are `device` (none where it answers
/// no), `depth` where the pass has a depth attachment that does not take them, as [`locations`]
/// places them, with the device's command that sets them.
///
/// Err: as [`locations`].
pub(crate) fn check(
    device: Option<&Locations>,
    positions: &[SamplePosition],
    samples: vk::SampleCountFlags,
    depth: bool,
) -> Result<Option<PassPositions>, Error> {
    let counts = device.map(|device| device.counts);
    let placed = locations(counts, positions, samples, depth)?;
    // A set placed is a device's: one that answers no refuses it above.
    Ok(
        (placed.zip(device)).map(|(locations, device)| PassPositions {
            loader: device.loader.clone(),
            samples,
            locations,
        }),
    )
}

/// Vulkan's locations, sample `i`'s at `i`, a pass of `samples` samples rasterizes at for
/// `positions`, on a device whose `sampleLocationSampleCounts` are `counts` (none where it answers
/// `programmableSamplePositionsSupported` no), `depth` where the pass has a depth attachment that
/// does not take them.
/// `None` where it rasterizes at the device's own: `positions` is empty, or comes to Vulkan's
/// standard locations once each coordinate is on Metal's grid ([`on_grid`]) and each sample past
/// it at the pixel's corner.
///
/// Err: [`Refusal::SamplePositions`], as Metal's validation stops the descriptor: more positions
/// than the pass's samples, a coordinate outside `[0, 1)`, other positions in a pass of one
/// sample, or on a device that answers no; [`Gap::RenderPass`] of
/// [`RenderPassKind::SamplePositions`]: other positions at a count `counts` lacks, or beside
/// such a depth attachment.
pub(crate) fn locations(
    counts: Option<vk::SampleCountFlags>,
    positions: &[SamplePosition],
    samples: vk::SampleCountFlags,
    depth: bool,
) -> Result<Option<Vec<vk::SampleLocationEXT>>, Error> {
    if positions.is_empty() {
        return Ok(None);
    }
    let count = samples.as_raw();
    let refused = |kind| {
        Err(Error::Refused(Refusal::SamplePositions {
            kind,
            count: positions.len() as u32,
            samples: count,
        }))
    };
    if positions.len() > count as usize {
        return refused(SamplePositionsKind::Count);
    }
    let inside = |c: f32| (0.0..1.0).contains(&c);
    if !positions.iter().all(|p| inside(p.x) && inside(p.y)) {
        return refused(SamplePositionsKind::Coordinate);
    }
    let corner = vk::SampleLocationEXT { x: 0.0, y: 0.0 };
    let mut locations: Vec<vk::SampleLocationEXT> = (positions.iter())
        .map(|p| vk::SampleLocationEXT {
            x: on_grid(p.x),
            y: on_grid(p.y),
        })
        .collect();
    locations.resize(count as usize, corner);
    let own = standard(count).is_some_and(|table| {
        (table.iter().zip(&locations)).all(|(&[x, y], at)| (at.x, at.y) == (x, y))
    });
    if own {
        return Ok(None);
    }
    if count == 1 {
        return refused(SamplePositionsKind::OneSample);
    }
    let Some(counts) = counts else {
        return refused(SamplePositionsKind::Unsupported);
    };
    if !counts.contains(samples) || depth {
        return Err(Error::Unsupported(Gap::RenderPass {
            kind: RenderPassKind::SamplePositions,
        }));
    }
    Ok(Some(locations))
}
