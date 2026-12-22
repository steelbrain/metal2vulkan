//! The driver-bug table (`driver_bugs`): a row applies to its driver's ID inside its range of
//! versions and to no other driver. Under a device cfg, every device of the cfg's kind holds the
//! rows of its own driver, read here from Vulkan's driver ID apart from the table, and its
//! capabilities line names them.

use ash::vk;

use crate::driver_bugs::{applying, applying_to, MEASURED_CLEAN};
use crate::floor::DriverBug;
use crate::texture::{misread_pitch, SLICE_BYTES, SLICE_TEXELS};

/// AMDVLK 2025.Q2.1's `driverVersion`, its last release: the driver's major version, 2, above 22
/// bits of its build, 349 (xgl's `icd/res/ver.h` at the release, `VULKAN_ICD_MAJOR_VERSION` and
/// `VULKAN_ICD_BUILD_VERSION`).
const AMDVLK_2025_Q2_1: u32 = (2 << 22) | 349;

/// Mesa 26.3.2's `driverVersion`, the version the linear plane pitch row's repro ran at:
/// `VK_MAKE_VERSION(26, 3, 2)`.
const MESA_26_3_2: u32 = vk::make_api_version(0, 26, 3, 2);

/// NVIDIA's `driverVersion` of `major.minor.patch`: 10 bits, 8, 8, and 6 more.
const fn nvidia(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 14) | (patch << 6)
}

/// The rows a driver of ID `driver` holds at `version`: the pipeline-library row on AMD's
/// open-source (AMDVLK) and proprietary drivers, the linear plane pitch row on RADV and the
/// capture-replay rows on NVIDIA's proprietary driver and Intel's for Windows, each at every
/// version, none elsewhere.
fn rows_of(driver: vk::DriverId) -> &'static [DriverBug] {
    match driver {
        vk::DriverId::NVIDIA_PROPRIETARY | vk::DriverId::INTEL_PROPRIETARY_WINDOWS => {
            &[DriverBug::CaptureReplay]
        }
        vk::DriverId::AMD_OPEN_SOURCE | vk::DriverId::AMD_PROPRIETARY => {
            &[DriverBug::PipelineLibraries]
        }
        vk::DriverId::MESA_RADV => &[DriverBug::LinearPlanePitch],
        _ => &[],
    }
}

/// The pipeline-library rows apply to AMD's open-source driver (AMDVLK) and AMD's proprietary
/// driver at every version, their ranges being open, and to no other driver ID: not RADV's, which
/// drives the same cards, and none of the other IDs Vulkan has named.
/// The linear plane pitch row applies to RADV at Mesa 26.3.2, where its repro ran, and at every
/// version below and past it, its range being open, and to no other driver ID: not AMDVLK's or
/// AMD's proprietary driver's, which drive the same cards.
/// The capture-replay row applies to NVIDIA's proprietary driver at 620.70.06 and 620.85.02, where
/// its repro read wrong, and at every version below and past them, its range being open at both
/// ends, and not to NVK's ID, which drives the same cards; and to Intel's driver for Windows, where
/// its other repro made no buffer on a second device, at every version, and not to ANV's ID, which
/// drives the same cards under Linux.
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
        nvidia(615, 71, 9),
        nvidia(620, 70, 6),
        nvidia(620, 85, 2),
        nvidia(620, 85, 2) + 1,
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

/// Each measured-clean exception names a row that applies to its driver at its version, and
/// spares exactly its card and version: the same card at another version, another card of the
/// same driver at that version, and the same device ID under another driver keep the row.
#[test]
fn each_measured_clean_exception_spares_exactly_its_card_and_version() {
    for clean in MEASURED_CLEAN {
        assert!(
            applying_to(clean.driver, clean.version).contains(&clean.bug),
            "{:?}: no row applies to its driver at {:#x}",
            clean.bug,
            clean.version
        );
        let driver = vk::PhysicalDeviceVulkan12Properties::default().driver_id(clean.driver);
        let card = |device_id: u32, version: u32| {
            vk::PhysicalDeviceProperties::default()
                .device_id(device_id)
                .driver_version(version)
        };
        assert!(
            !applying(&card(clean.device, clean.version), &driver).contains(&clean.bug),
            "{:?} at {:#x} on {:#x}",
            clean.bug,
            clean.version,
            clean.device
        );
        assert!(
            applying(&card(clean.device, clean.version + 1), &driver).contains(&clean.bug),
            "another version keeps the row"
        );
        assert!(
            applying(&card(clean.device ^ 1, clean.version), &driver).contains(&clean.bug),
            "another card keeps the row"
        );
        let intel = vk::PhysicalDeviceVulkan12Properties::default()
            .driver_id(vk::DriverId::INTEL_PROPRIETARY_WINDOWS);
        assert!(
            applying(&card(clean.device, clean.version), &intel).contains(&clean.bug),
            "another driver keeps its row"
        );
    }
}

/// The linear plane pitch row's condition: a plane whose pitch in texels times its rows is no
/// multiple of the larger of [`SLICE_TEXELS`] (64) and the texels of [`SLICE_BYTES`] (256) is
/// misread, as the Radeon RX 550 read these, each bytes of pitch, rows and texel bytes: the
/// repro's 8- and 16-byte texels at pitches 8 texels past a multiple of 16, 4 rows (1,831 texels
/// wide); `BGRA8Unorm` 3662x7 and 1831x7 and `RGBA16Unorm` 1831x7 and 40x7 at pitches of 16
/// texels; and an `RGBA16Unorm` 1831x7 at 15,104 bytes, a multiple of 256. The planes it read
/// right are not: the same pitches at 4 and 8 rows, the 7-row ones at multiples of 64 texels, an
/// `RGBA16Uint` 40x8 at 48 texels, a `BGRA8Unorm` 64x16 at 80, and the repro's 1-, 2- and 4-byte
/// texels at 4 rows; nor is any plane of a format with no copy unit (0 bytes).
#[test]
fn the_linear_plane_pitch_row_misreads_a_slice_off_its_alignment() {
    assert_eq!((SLICE_TEXELS, SLICE_BYTES), (64, 256));
    let misread = [
        (14656, 4, 8),
        (14912, 4, 8),
        (29312, 4, 16),
        (29568, 4, 16),
        (14656, 7, 4),
        (14720, 7, 4),
        (7360, 7, 4),
        (14720, 7, 8),
        (384, 7, 8),
        (15104, 7, 8),
    ];
    for (pitch, rows, texel) in misread {
        assert!(
            misread_pitch(pitch, rows, texel),
            "{pitch} bytes, {rows} rows of {texel}-byte texels"
        );
    }
    let right = [
        (14656, 4, 4),
        (14720, 4, 4),
        (7360, 4, 4),
        (14720, 4, 8),
        (384, 4, 8),
        (14656, 8, 4),
        (14720, 8, 4),
        (7360, 8, 4),
        (14720, 8, 8),
        (384, 8, 8),
        (14848, 7, 4),
        (15104, 7, 4),
        (7424, 7, 4),
        (7680, 7, 4),
        (14848, 7, 8),
        (320, 16, 4),
        (3712, 4, 2),
        (3904, 4, 2),
        (1856, 4, 1),
        (2112, 4, 1),
        (320, 7, 0),
    ];
    for (pitch, rows, texel) in right {
        assert!(
            !misread_pitch(pitch, rows, texel),
            "{pitch} bytes, {rows} rows of {texel}-byte texels"
        );
    }
    assert!(misread_pitch(u64::MAX, 2, 4), "a pitch times rows past u64");
}

/// Every device of the cfg's kind holds the rows of its driver: the pipeline-library row and no
/// graphics pipeline libraries where Vulkan names AMD's open-source or proprietary driver, the
/// linear plane pitch row where it names RADV, the capture-replay row and no capture and replay
/// where it names NVIDIA's proprietary driver or Intel's for Windows, and no row elsewhere. Its
/// capabilities line is printed, for the leg's log.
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
        // Read off the borrow of `driver` before it is read again as a value.
        let version = properties.properties.driver_version;
        let device_id = properties.properties.device_id;
        let capabilities = physical
            .check()
            .unwrap_or_else(|below| panic!("{name}: {below}"));
        println!("capabilities: {name}: {capabilities:?}");
        let driver_id = driver.driver_id;
        let amd_xgl = matches!(
            driver_id,
            vk::DriverId::AMD_OPEN_SOURCE | vk::DriverId::AMD_PROPRIETARY
        );
        // A row a card and version were measured clean of is left out (MEASURED_CLEAN).
        let expected: Vec<DriverBug> = rows_of(driver_id)
            .iter()
            .copied()
            .filter(|bug| {
                !MEASURED_CLEAN.iter().any(|clean| {
                    clean.bug == *bug
                        && clean.driver == driver_id
                        && clean.device == device_id
                        && clean.version == version
                })
            })
            .collect();
        assert_eq!(
            capabilities.driver_bugs,
            expected,
            "{name}: driver ID {} at {version:#x}",
            driver_id.as_raw()
        );
        assert!(
            !(amd_xgl && capabilities.pipeline_libraries),
            "{name}: AMD XGL/LLPC drivers make no pipeline libraries"
        );
        assert!(
            !(capabilities.driver_bugs.contains(&DriverBug::CaptureReplay)
                && capabilities.buffer_device_address_capture_replay),
            "{name}: memory made for capture and replay on a driver of its row"
        );
    }
}
