//! The driver-bug table (`driver_bugs`): a row applies to its driver's ID inside its range of
//! versions and to no other driver. Under a device cfg, every device of the cfg's kind holds the
//! rows of its own driver, read here from Vulkan's driver ID apart from the table, and its
//! capabilities line names them.

use ash::vk;

use crate::driver_bugs::applying_to;
use crate::floor::DriverBug;
use crate::texture::{misread_pitch, PITCH_TEXELS};

/// AMDVLK 2025.Q2.1's `driverVersion`, its last release: the driver's major version, 2, above 22
/// bits of its build, 349 (xgl's `icd/res/ver.h` at the release, `VULKAN_ICD_MAJOR_VERSION` and
/// `VULKAN_ICD_BUILD_VERSION`).
const AMDVLK_2025_Q2_1: u32 = (2 << 22) | 349;

/// Mesa 26.3.2's `driverVersion`, the version the linear plane pitch row's repro ran at:
/// `VK_MAKE_VERSION(26, 3, 2)`.
const MESA_26_3_2: u32 = vk::make_api_version(0, 26, 3, 2);

/// The rows a driver of ID `driver` holds at every version: the pipeline-library row on AMD's
/// open-source driver, the linear plane pitch row on RADV, none elsewhere.
fn rows_of(driver: vk::DriverId) -> &'static [DriverBug] {
    match driver {
        vk::DriverId::AMD_OPEN_SOURCE => &[DriverBug::PipelineLibraries],
        vk::DriverId::MESA_RADV => &[DriverBug::LinearPlanePitch],
        _ => &[],
    }
}

/// The pipeline-library row applies to AMD's open-source driver (AMDVLK) at its last release and
/// at every version past it, its range being open, and to no other driver ID: not RADV's, which
/// drives the same cards, not AMD's proprietary driver's, and none of the IDs Vulkan has named.
/// The linear plane pitch row applies to RADV at Mesa 26.3.2, where its repro ran, and at every
/// version below and past it, its range being open, and to no other driver ID: not AMDVLK's or
/// AMD's proprietary driver's, which drive the same cards.
#[test]
fn each_row_applies_to_its_own_driver_alone() {
    let versions = [
        0,
        AMDVLK_2025_Q2_1 - 1,
        AMDVLK_2025_Q2_1,
        AMDVLK_2025_Q2_1 + 1,
        (2 << 22) | 400,
        (3 << 22) | 1,
        MESA_26_3_2 - 1,
        MESA_26_3_2,
        MESA_26_3_2 + 1,
        vk::make_api_version(0, 27, 0, 0),
        u32::MAX,
    ];
    let named = [
        vk::DriverId::AMD_OPEN_SOURCE,
        vk::DriverId::MESA_RADV,
        vk::DriverId::AMD_PROPRIETARY,
    ];
    for version in versions {
        for driver in named
            .into_iter()
            .chain((0..=64).map(vk::DriverId::from_raw))
        {
            let bugs = applying_to(driver, version);
            let id = driver.as_raw();
            assert_eq!(bugs, rows_of(driver), "driver ID {id} at {version:#x}");
        }
    }
}

/// The linear plane pitch row's condition: a pitch in texels that is no multiple of
/// [`PITCH_TEXELS`] (16) is misread, as the repro read 8- and 16-byte texels at pitches 8 texels
/// past a multiple of 16 on the Radeon RX 550; a multiple of 16 texels is not, nor is any pitch
/// of a format with no copy unit (0 bytes). The 1-, 2- and 4-byte texel pitches the repro read
/// right on that card (multiples of 64 bytes) are multiples of 16 texels.
#[test]
fn the_linear_plane_pitch_row_misreads_a_pitch_off_16_texels() {
    assert_eq!(PITCH_TEXELS, 16);
    let misread = [
        (14656, 8),
        (14912, 8),
        (29312, 16),
        (29568, 16),
        (320, 8),
        (128, 16),
    ];
    for (pitch, texel) in misread {
        assert!(
            misread_pitch(pitch, texel),
            "{pitch} bytes of {texel}-byte texels"
        );
    }
    let right = [
        (14720, 8),
        (14848, 8),
        (29440, 16),
        (29696, 16),
        (14656, 4),
        (7360, 4),
        (15104, 4),
        (3712, 2),
        (3904, 2),
        (1856, 1),
        (2112, 1),
        (320, 0),
    ];
    for (pitch, texel) in right {
        assert!(
            !misread_pitch(pitch, texel),
            "{pitch} bytes of {texel}-byte texels"
        );
    }
}

/// Every device of the cfg's kind holds the rows of its driver: the pipeline-library row and no
/// graphics pipeline libraries where Vulkan names AMD's open-source driver, the linear plane pitch
/// row where it names RADV, and no row elsewhere. Its capabilities line is printed, for the leg's
/// log.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_of_the_cfgs_kind_holds_its_drivers_rows() {
    let instance = crate::tests::validation::instance(&[]);
    let (_, vk_instance) = instance.raw();
    let devices = crate::tests::devices_of_the_cfgs_kind(&instance);
    assert!(
        !devices.is_empty(),
        "the loader lists no device of this cfg's kind"
    );
    for (name, physical) in &devices {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: `physical` is one of `instance`'s, a device of Vulkan 1.3 or later, which defines
        // the driver's properties; `driver` lives through the call.
        unsafe { vk_instance.get_physical_device_properties2(physical.raw(), &mut properties) };
        let version = properties.properties.driver_version;
        let capabilities = physical
            .check()
            .unwrap_or_else(|below| panic!("{name}: {below}"));
        println!("capabilities: {name}: {capabilities:?}");
        let amdvlk = driver.driver_id == vk::DriverId::AMD_OPEN_SOURCE;
        assert_eq!(
            capabilities.driver_bugs,
            rows_of(driver.driver_id),
            "{name}: driver ID {} at {version:#x}",
            driver.driver_id.as_raw()
        );
        assert!(
            !(amdvlk && capabilities.pipeline_libraries),
            "{name}: AMDVLK makes no pipeline libraries"
        );
    }
}
