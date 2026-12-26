//! Compute pipeline states over kernels that name an acceleration structure.
//!
//! Two entry points: a kernel that reads an instance structure's `get_instance_count()` and traces
//! nothing, and one that intersects rays with an instance structure through an intersection function
//! table. The second is a case more for each of macOS 11, 12 and 13: a library built for one of them
//! declares the intersector's call with fewer operands and fields. A state is made from the function
//! alone, so no case needs a structure: none is bound, and nothing is dispatched. The answer is that
//! the state is made, on a device that says it `supportsRaytracing`.

use crate::case::{made, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::Sites;

/// A case: the state of one kernel.
pub struct RayFunctions {
    name: &'static str,
    fixture: Fixture,
}

/// The case `name`: the table's kernel of the library `fixture`.
const fn through_a_table(name: &'static str, fixture: &'static str) -> RayFunctions {
    RayFunctions {
        name,
        fixture: Fixture {
            name: fixture,
            entry: "intersection_table_entries",
        },
    }
}

/// The cases of the family.
pub fn all() -> [RayFunctions; 5] {
    [
        RayFunctions {
            name: "ray-functions-instance-count",
            fixture: Fixture::new("rt_instance_count"),
        },
        through_a_table(
            "ray-functions-through-a-table",
            "intersection_table_entries",
        ),
        through_a_table(
            "ray-functions-of-a-library-for-macos-11",
            "old_targets/intersection_table_entries_11",
        ),
        through_a_table(
            "ray-functions-of-a-library-for-macos-12",
            "old_targets/intersection_table_entries_12",
        ),
        through_a_table(
            "ray-functions-of-a-library-for-macos-13",
            "old_targets/intersection_table_entries_13",
        ),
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
