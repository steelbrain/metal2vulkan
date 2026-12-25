//! Compute pipeline states over kernels that name an acceleration structure.
//!
//! Two cases, one an entry point: a kernel that reads an instance structure's
//! `get_instance_count()` and traces nothing, and one that intersects rays with an instance
//! structure through an intersection function table. A state is made from the function alone, so no
//! case needs a structure: none is bound, and nothing is dispatched. The answer is that the state is
//! made, on a device that says it `supportsRaytracing`.

use crate::case::{made, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::Sites;

/// A case: the state of one kernel.
pub struct RayFunctions {
    name: &'static str,
    fixture: Fixture,
}

/// The two cases of the family.
pub fn all() -> [RayFunctions; 2] {
    [
        RayFunctions {
            name: "ray-functions-instance-count",
            fixture: Fixture::new("rt_instance_count"),
        },
        RayFunctions {
            name: "ray-functions-through-a-table",
            fixture: Fixture::new("intersection_table_entries"),
        },
    ]
}

impl Case for RayFunctions {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture.shaders(&[self.fixture.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        self.fixture.inputs()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture.library(side, sites, "library")?;
        made(
            sites,
            "pipeline",
            side.compute_pipeline(library, self.fixture.entry),
        )?;
        Ok(())
    }
}
