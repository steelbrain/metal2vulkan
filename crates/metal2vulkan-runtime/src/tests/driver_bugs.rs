//! The driver-bug table (`driver_bugs`): a row applies to its driver's ID inside its range of
//! versions and to no other driver. Under a device cfg, every device of the cfg's kind holds the
//! rows of its own driver, read here from Vulkan's driver ID apart from the table, and its
//! capabilities line names them.

use ash::vk;

use crate::driver_bugs::applying_to;
use crate::floor::DriverBug;

/// AMDVLK 2025.Q2.1's `driverVersion`, its last release: the driver's major version, 2, above 22
/// bits of its build, 349 (xgl's `icd/res/ver.h` at the release, `VULKAN_ICD_MAJOR_VERSION` and
/// `VULKAN_ICD_BUILD_VERSION`).
const AMDVLK_2025_Q2_1: u32 = (2 << 22) | 349;

/// The pipeline-library row applies to AMD's open-source driver (AMDVLK) at its last release and
/// at every version past it, its range being open, and to no other driver ID: not RADV's, which
/// drives the same cards, not AMD's proprietary driver's, and none of the IDs Vulkan has named.
#[test]
fn the_pipeline_library_row_applies_to_amdvlk_alone() {
    let amdvlk = vk::DriverId::AMD_OPEN_SOURCE;
    let versions = [
        0,
        AMDVLK_2025_Q2_1 - 1,
        AMDVLK_2025_Q2_1,
        AMDVLK_2025_Q2_1 + 1,
        (2 << 22) | 400,
        (3 << 22) | 1,
        u32::MAX,
    ];
    for version in versions {
        assert_eq!(
            applying_to(amdvlk, version),
            [DriverBug::PipelineLibraries],
            "AMDVLK at {version:#x}"
        );
        for driver in [vk::DriverId::MESA_RADV, vk::DriverId::AMD_PROPRIETARY] {
            let bugs = applying_to(driver, version);
            let id = driver.as_raw();
            assert!(bugs.is_empty(), "driver ID {id} at {version:#x}: {bugs:?}");
        }
        for driver in (0..=64).map(vk::DriverId::from_raw) {
            let bugs = applying_to(driver, version);
            let id = driver.as_raw();
            assert!(
                driver == amdvlk || bugs.is_empty(),
                "driver ID {id} at {version:#x}: {bugs:?}"
            );
        }
    }
}

/// Every device of the cfg's kind holds the rows of its driver: the pipeline-library row and no
/// graphics pipeline libraries where Vulkan names AMD's open-source driver, and no row elsewhere.
/// Its capabilities line is printed, for the leg's log.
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
        let want: &[DriverBug] = if amdvlk {
            &[DriverBug::PipelineLibraries]
        } else {
            &[]
        };
        assert_eq!(
            capabilities.driver_bugs,
            want,
            "{name}: driver ID {} at {version:#x}",
            driver.driver_id.as_raw()
        );
        assert!(
            !(amdvlk && capabilities.pipeline_libraries),
            "{name}: AMDVLK makes no pipeline libraries"
        );
    }
}
