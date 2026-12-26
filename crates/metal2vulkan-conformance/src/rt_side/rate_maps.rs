//! The rt side's rasterization rate map, as a consumer implements Metal's with the translator's
//! ([`RasterizationRateMap`]): compiled, asked and copied by the CPU.

use super::{keep, RtSide};
use crate::case::{
    Answer, CoordinateProbe, Failure, Handle, MappedCoordinates, RateMapFacts, RateMapForm,
    RateMapRequest,
};
use metal2vulkan::bind::{RasterizationRateMap, RateMapDescriptor, RateMapLayerDescriptor};

impl RtSide<'_> {
    pub(super) fn held_rate_map(&self, map: Handle) -> Answer<&RasterizationRateMap> {
        (self.rate_maps.get(map.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("rate map {}", map.0)))
    }

    /// [`crate::case::Side::rate_map`]. The translator's descriptor is a plain struct, so every
    /// form is the same one but [`RateMapForm::Holed`], a descriptor of no layers.
    pub(super) fn compiled_rate_map(&mut self, request: &RateMapRequest<'_>) -> Answer<Handle> {
        let mut descriptor = RateMapDescriptor::new(request.screen);
        if request.form != RateMapForm::Holed {
            descriptor.layers = (request.layers.iter())
                .map(|of| RateMapLayerDescriptor::new(of.horizontal.clone(), of.vertical.clone()))
                .collect();
        }
        let map = RasterizationRateMap::new(&descriptor)
            .map_err(|error| Failure::named("RateMapError", error.to_string()))?;
        Ok(keep(&mut self.rate_maps, map))
    }

    /// [`crate::case::Side::rate_map_facts`]. The label is the consumer's own, and so is the depth
    /// of 1 Metal's sizes have.
    pub(super) fn facts_of_a_rate_map(&self, map: Handle, layers: &[u64]) -> Answer<RateMapFacts> {
        let map = self.held_rate_map(map)?;
        let size = |[width, height]: [u32; 2]| [width.into(), height.into(), 1];
        let physical = |layer: &u64| {
            (u32::try_from(*layer).ok())
                .and_then(|layer| map.physical_size(layer))
                .map(size)
                .ok_or_else(|| Failure::named("NoSuchLayer", format!("layer {layer} of the map")))
        };
        Ok(RateMapFacts {
            label: Err(Failure::unavailable("label")),
            screen_size: size(map.screen_size()),
            physical_granularity: size(map.physical_granularity()),
            layer_count: map.layer_count().into(),
            physical_sizes: layers.iter().map(physical).collect(),
            parameter_size: map.parameter_data_size(),
            parameter_align: map.parameter_data_align(),
        })
    }

    /// [`crate::case::Side::rate_map_coordinates`].
    pub(super) fn mapped_coordinates(
        &self,
        map: Handle,
        probes: &[CoordinateProbe],
    ) -> Answer<Vec<MappedCoordinates>> {
        let map = self.held_rate_map(map)?;
        let mapped = |probe: &CoordinateProbe| {
            let layer = u32::try_from(probe.layer)
                .map_err(|_| Failure::named("NoSuchLayer", format!("layer {}", probe.layer)))?;
            let bits = |at: [f32; 2]| at.map(f32::to_bits);
            Ok(MappedCoordinates {
                screen_to_physical: bits(map.screen_to_physical(probe.screen, layer)),
                physical_to_screen: bits(map.physical_to_screen(probe.physical, layer)),
            })
        };
        probes.iter().map(mapped).collect()
    }
}
