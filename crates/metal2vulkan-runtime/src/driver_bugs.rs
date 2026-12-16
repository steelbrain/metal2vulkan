//! The driver-bug table (AGENTS.md, "Driver-bug rows"): the one place the runtime keys on a
//! driver's identity. Each row works around a driver bug, a wrong result, a crash, a hang or a lost
//! device and never slowness, on the drivers that have it: it names the bug
//! ([`DriverBug`]), the driver's ID, the range of driver versions with the bug, and the bug's
//! minimal repro, and where the repro was filed upstream, its report. `tests::one_path` holds each
//! row's form and allows the identity nowhere else; a row whose range is closed names the test
//! that holds it dies at the fixed version.

use ash::vk;

use crate::floor::DriverBug;

/// One row of [`ROWS`]: `bug` on the drivers of `driver` from version `first` (Vulkan's
/// `driverVersion`, in the driver's own encoding) up to and not at `fixed`, or every later version
/// where no fixed driver exists.
struct Row {
    bug: DriverBug,
    driver: vk::DriverId,
    first: u32,
    fixed: Option<u32>,
}

/// The rows, each written `DriverBug { ... }` with one field a line: `bug`; `driver`; `versions`,
/// `first..fixed` or, while no fixed driver exists, `first..`; `repro`, the minimal repro's path in
/// this repository or its https reference; `report`, where the repro was filed, its https
/// reference; and `dies`, where the range is closed, the test of this crate that holds the row
/// applies inside its range and not at the fixed version. The macro keeps `repro`, `report` and
/// `dies` in the source, for the reader and `tests::one_path`, and builds a [`Row`] of the rest.
macro_rules! rows {
    (@fixed) => {
        None
    };
    (@fixed $fixed:literal) => {
        Some($fixed)
    };
    ($(DriverBug {
        bug: $bug:expr,
        driver: $driver:expr,
        versions: $first:literal..$($fixed:literal)?,
        repro: $repro:literal,
        $(report: $report:literal,)?
        $(dies: $dies:literal,)?
    },)*) => {
        &[$(Row {
            bug: $bug,
            driver: $driver,
            first: $first,
            fixed: rows!(@fixed $($fixed)?),
        },)*]
    };
}

/// The table.
const ROWS: &[Row] = rows! {
    // AMD's open-source driver (AMDVLK): a `VkPipeline` linked from graphics pipeline libraries
    // writes the colour of the fragments its fragment shader demoted where the shader needs the
    // quad (a derivative, an interpolation at an offset) and a neighbour in the quad lives, and a
    // library's creation ends the process (`abort`) for some contents. The repro's linked pipelines
    // write all 32 demoted pixels where the whole ones write none, on a Radeon 780M at 2025.Q2.1,
    // and RADV on the same card none in either form. By the driver's source, read and not
    // confirmed by a disassembly: an unlinked fragment library ends in a call to a colour-export
    // glue shader, run in whole-quad mode with no live mask. The abort was met only in this crate's
    // own tests, and the repro's library makes return. AMD has ended the driver's releases, its
    // last 2025.Q2.1, so no fixed version will exist and the range stays open. There every render
    // pipeline is made whole (`floor::Capabilities::pipeline_libraries` false).
    DriverBug {
        bug: DriverBug::PipelineLibraries,
        driver: vk::DriverId::AMD_OPEN_SOURCE,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/pipeline_library_repro/main.rs",
    },
    // RADV: an explicit `DRM_FORMAT_MOD_LINEAR` image whose plane's row pitch is 8 texels past a
    // multiple of 16, of 8- or 16-byte texels, is taken, laid where asked and read at the next
    // multiple of 16 texels. The repro's 8- and 16-byte texels at such pitches read wrong in its
    // copy, its fetch and its sample, on a Radeon RX 550 at Mesa 26.3.2, and every 1-, 2- and
    // 4-byte texel and every multiple of 16 texels right. By Mesa's source: on the GPUs it lays
    // out as GFX6 to GFX8 the driver takes a linear pitch of `MAX2(8, 64 / bpe)` texels
    // (`ac_surface_get_pitch_align`, src/amd/common/ac_surface.c:4691, checked at 4780 and
    // written to the surface at 4818) and writes it to the texture descriptor as it is
    // (src/amd/common/ac_descriptors.c:793). It takes no such pitch on GFX9 to GFX11 (256 bytes,
    // ac_surface.c:4690); on GFX12 it takes 128 bytes (4688), so 8 texels of 16-byte texels, not
    // measured here. No fixed driver exists, so the range is open. There a texture over a dma-buf
    // at such a pitch is the counted copy (`PlaneLayoutCause::Misread`).
    DriverBug {
        bug: DriverBug::LinearPlanePitch,
        driver: vk::DriverId::MESA_RADV,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/linear_pitch_repro/main.rs",
    },
};

/// The bugs of the rows that apply to a driver of ID `driver` at version `version`, in the table's
/// order.
pub(crate) fn applying_to(driver: vk::DriverId, version: u32) -> Vec<DriverBug> {
    (ROWS.iter())
        .filter(|row| row.driver == driver && row.first <= version)
        .filter(|row| row.fixed.is_none_or(|fixed| version < fixed))
        .map(|row| row.bug)
        .collect()
}

/// The bugs of the rows that apply to the driver whose properties are `properties` and
/// `vulkan12`, in the table's order.
pub(crate) fn applying(
    properties: &vk::PhysicalDeviceProperties,
    vulkan12: &vk::PhysicalDeviceVulkan12Properties<'_>,
) -> Vec<DriverBug> {
    applying_to(vulkan12.driver_id, properties.driver_version)
}
