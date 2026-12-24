//! What a kernel's `rasterization_rate_map_decoder` answers for whole pixels: the `uint2` overloads
//! of `map_screen_to_physical_coordinates` and `map_physical_to_screen_coordinates`.
//!
//! The map is 256 by 128 screen pixels of two layers whose qualities fall along both axes. Its
//! parameter data is copied into a shared buffer (`copyParameterDataToBuffer:offset:`), and the
//! owned fixture `rate_map_integer` decodes it: thread `i` maps the coordinate `i` of buffer 1 at
//! the layer buffer 3 holds, and writes both answers as four words. Each layer is one dispatch,
//! over [`COORDINATES`] coordinates that walk both axes across the borders of the map's 32-pixel
//! granules.
//!
//! Metal's screen-to-physical answer is a pixel; its physical-to-screen answer is the bits of a
//! `float`, one product (the fixture's source says of what). The parameter data itself is what
//! [`crate::cases::rate_map_sweeps`] compares.
//!
//! Nothing here can fault a GPU: two dispatches of one threadgroup, loop-free, every coordinate
//! inside the map's screen and every layer one the map has.

use crate::case::{
    call, made, Abort, Bindings, Case, Input, MetalSource, RateMapLayer, RateMapRequest, Side,
};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};

/// The kernel and its fixture.
const FIXTURE: Fixture = Fixture {
    name: "rate_map_integer",
    entry: "rate_map_integer",
};

/// The map's screen size.
const SCREEN: [u32; 2] = [256, 128];

/// The coordinates a layer maps.
const COORDINATES: u32 = 64;

/// Bytes a layer's answers take: a `uint4` a coordinate.
const ANSWERS: usize = 16 * COORDINATES as usize;

/// The map's layers: quality falling along x faster than along y, then the reverse.
fn layers() -> Vec<RateMapLayer> {
    vec![
        RateMapLayer {
            horizontal: vec![1.0, 0.5, 0.25],
            vertical: vec![1.0, 0.75],
        },
        RateMapLayer {
            horizontal: vec![0.5, 1.0],
            vertical: vec![0.25, 0.5, 1.0],
        },
    ]
}

/// The coordinates: `x` in steps that visit each residue of a granule, `y` likewise.
fn coordinates() -> Vec<u8> {
    (0..COORDINATES)
        .flat_map(|i| [i * 37 % SCREEN[0], i * 21 % SCREEN[1]])
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The case.
pub struct RateMapDecoder;

impl Case for RateMapDecoder {
    fn name(&self) -> &'static str {
        "rate-map-integer-decoder"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[FIXTURE.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        let mut map: Vec<u8> = SCREEN.iter().flat_map(|n| n.to_le_bytes()).collect();
        for layer in layers() {
            for axis in [layer.horizontal, layer.vertical] {
                map.extend((axis.len() as u32).to_le_bytes());
                map.extend(axis.iter().flat_map(|quality| quality.to_le_bytes()));
            }
        }
        inputs.extend([
            Input::bytes("map", &map),
            Input::bytes("coordinates", &coordinates()),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let layers = layers();
        let map = made(
            sites,
            "map",
            side.rate_map(&RateMapRequest::new(SCREEN, &layers)),
        )?;
        let facts = call(
            sites,
            "parameter-size",
            side.rate_map_facts(map, &[0]),
            |facts| Value::Uint(facts.parameter_size),
        )?;
        let parameters = made(
            sites,
            "parameter-buffer",
            side.zeroed_buffer(usize::try_from(facts.parameter_size).unwrap_or(usize::MAX)),
        )?;
        made(
            sites,
            "copy-parameter-data",
            side.copy_rate_map_parameters(map, parameters, 0),
        )?;
        let library = FIXTURE.library(side, sites, "library")?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, FIXTURE.entry),
        )?;
        let coordinates = made(sites, "coordinates", side.buffer(&coordinates()))?;
        for layer in 0..layers.len() as u32 {
            let at = |site: &str| format!("layer-{layer}/{site}");
            let answers = made(sites, &at("answers"), side.zeroed_buffer(ANSWERS))?;
            let index = made(sites, &at("index"), side.buffer(&layer.to_le_bytes()))?;
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&[], &[parameters, coordinates, answers, index]),
                    &[],
                    [COORDINATES, 1, 1],
                    [COORDINATES, 1, 1],
                ),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let bytes = call(
                sites,
                &at("read-back"),
                side.read_buffer(answers, 0, ANSWERS),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                format!("layer-{layer}"),
                Observed::bytes(
                    bytes,
                    ByteLayout::rows(COORDINATES, Element::U32, 4, 16, Gaps::Compared),
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The coordinates reach every granule of both axes and lie inside the screen.
    #[test]
    fn the_coordinates_visit_every_granule() {
        let mut granules = [BTreeSet::new(), BTreeSet::new()];
        for (at, word) in coordinates().chunks(4).enumerate() {
            let c = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            assert!(c < SCREEN[at % 2]);
            granules[at % 2].insert(c / 32);
        }
        for (axis, seen) in granules.iter().enumerate() {
            assert_eq!(seen.len() as u32, SCREEN[axis] / 32, "axis {axis}");
        }
    }
}
