//! The driver-bug table (`driver_bugs`): a row applies to its driver's ID inside its range of
//! versions and to no other driver. Under a device cfg, every device of the cfg's kind holds the
//! rows of its own driver, read here from Vulkan's driver ID apart from the table, and its
//! capabilities line names them.

use ash::vk;

use crate::driver_bugs::applying_to;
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

/// The `driverVersion` of Intel's driver for Windows 101.2140, where the multisample stencil and
/// format copy rows and the plane resolve row start and the wrong pages row was measured: the
/// build's first number above 14 bits of its second.
const INTEL_101_2140: u32 = (101 << 14) | 2140;

/// The first version of the branch of Intel's driver for Windows the 6th to 10th generation chips
/// have, and the first number no version of it has: the wrong pages row's range.
const INTEL_LEGACY: std::ops::Range<u32> = (101 << 14) | 2111..(101 << 14) | 3000;

/// The first reported version of the input attachment reads row, 0x80320040.
const QUALCOMM_512_800_64: u32 = (512 << 22) | (800 << 12) | 64;

/// Qualcomm's driver 512.842.3, where the raster-order writes and drawless resolve rows
/// were measured, 0x8034a003 (`VK_MAKE_VERSION(512, 842, 3)`).
const QUALCOMM_512_842_3: u32 = (512 << 22) | (842 << 12) | 3;

/// Mesa's KosmicKrisp, `VK_DRIVER_ID_MESA_KOSMICKRISP`, which `ash` does not name.
const MESA_KOSMICKRISP: vk::DriverId = vk::DriverId::from_raw(28);

/// NVIDIA's `driverVersion` at 580.178.04, where the opaque surface compression row starts (reported
/// there, measured at 580.196.07), and at 615.71.09, the first version measured right, where it ends.
const NVIDIA_COMPRESSED: std::ops::Range<u32> = nvidia(580, 178, 4)..nvidia(615, 71, 9);

/// NVIDIA's `driverVersion` at 581.29, the first version the quantize row's fault was not met at,
/// where the row ends.
const NVIDIA_581_29: u32 = nvidia(581, 29, 0);

/// ARM Mali's proprietary driver v1.r49p1 (`0x0c401000`), where the shader tile-image colour read
/// corruption was measured on a Mali-G720 MC7.
const ARM_MALI_R49P1: u32 = 0x0c40_1000;

/// NVIDIA's driver 580.0, the branch the alias compression row starts with.
const NVIDIA_580: u32 = nvidia(580, 0, 0);

/// Mesa 26.2.0, the first release whose Intel and Radeon drivers call the pass of the integer bounds
/// row, up to 26.2.7, which mended the fault on that branch.
const MESA_BOUNDS_26_2: std::ops::Range<u32> =
    vk::make_api_version(0, 26, 2, 0)..vk::make_api_version(0, 26, 2, 7);

/// Mesa 26.3.0, the one release of its branch with the fault of the integer bounds row.
const MESA_26_3_0: u32 = vk::make_api_version(0, 26, 3, 0);

/// Mesa 19.1.0, the first release whose Intel compiler holds the `not` path of the loop bools row, by
/// its source.
const MESA_19_1: u32 = vk::make_api_version(0, 19, 1, 0);

/// The rows a driver of ID `driver` holds at `version`: the pipeline-library row on AMD's
/// open-source (AMDVLK) and proprietary drivers, the linear plane pitch, words beside texels and
/// second output beside colours rows on RADV and the
/// capture-replay rows on NVIDIA's and AMD's proprietary drivers and Intel's for Windows, each at
/// every version; the opaque surface compression row on NVIDIA's in [`NVIDIA_COMPRESSED`] and the
/// alias compression row from [`NVIDIA_580`] on, the quantize row below [`NVIDIA_581_29`], and the
/// counter sums row at every version; the
/// multisample stencil and format copy rows and the plane resolve row on Intel's for Windows from
/// [`INTEL_101_2140`] on, and the wrong pages row in [`INTEL_LEGACY`] alone; the raster-order
/// writes row on Qualcomm's and the indirect patch instances row on KosmicKrisp, each at every
/// version, and the input attachment reads row on Qualcomm's from [`QUALCOMM_512_800_64`] and the
/// drawless resolve row from [`QUALCOMM_512_842_3`]; the layered input reads row on lavapipe at
/// every version; the shader tile-image colour read row on ARM's proprietary driver at every
/// version; the integer bounds row on ANV and RADV in [`MESA_BOUNDS_26_2`] and at
/// [`MESA_26_3_0`]; the word atomic levels row on ANV at every version; and the loop bools row on
/// ANV from [`MESA_19_1`] on.
fn rows_of(driver: vk::DriverId, version: u32) -> &'static [DriverBug] {
    let bounds = MESA_BOUNDS_26_2.contains(&version) || version == MESA_26_3_0;
    match driver {
        vk::DriverId::NVIDIA_PROPRIETARY
            if NVIDIA_COMPRESSED.contains(&version) && version < NVIDIA_581_29 =>
        {
            &[
                DriverBug::CaptureReplay,
                DriverBug::OpaqueSurfaceCompression,
                DriverBug::AliasCompression,
                DriverBug::QuantizeToF16,
                DriverBug::CounterSums,
            ]
        }
        vk::DriverId::NVIDIA_PROPRIETARY if NVIDIA_COMPRESSED.contains(&version) => &[
            DriverBug::CaptureReplay,
            DriverBug::OpaqueSurfaceCompression,
            DriverBug::AliasCompression,
            DriverBug::CounterSums,
        ],
        vk::DriverId::NVIDIA_PROPRIETARY if version >= NVIDIA_581_29 => &[
            DriverBug::CaptureReplay,
            DriverBug::AliasCompression,
            DriverBug::CounterSums,
        ],
        vk::DriverId::NVIDIA_PROPRIETARY if version >= NVIDIA_580 => &[
            DriverBug::CaptureReplay,
            DriverBug::AliasCompression,
            DriverBug::QuantizeToF16,
            DriverBug::CounterSums,
        ],
        vk::DriverId::NVIDIA_PROPRIETARY => &[
            DriverBug::CaptureReplay,
            DriverBug::QuantizeToF16,
            DriverBug::CounterSums,
        ],
        vk::DriverId::INTEL_PROPRIETARY_WINDOWS => {
            match (version >= INTEL_101_2140, INTEL_LEGACY.contains(&version)) {
                (false, false) => &[DriverBug::CaptureReplay],
                (false, true) => &[DriverBug::CaptureReplay, DriverBug::WrongPages],
                (true, true) => &[
                    DriverBug::CaptureReplay,
                    DriverBug::MultisampleStencilCopy,
                    DriverBug::MultisampleFormatCopy,
                    DriverBug::PlaneResolve,
                    DriverBug::WrongPages,
                ],
                (true, false) => &[
                    DriverBug::CaptureReplay,
                    DriverBug::MultisampleStencilCopy,
                    DriverBug::MultisampleFormatCopy,
                    DriverBug::PlaneResolve,
                ],
            }
        }
        vk::DriverId::AMD_OPEN_SOURCE => &[DriverBug::PipelineLibraries],
        vk::DriverId::AMD_PROPRIETARY => &[DriverBug::PipelineLibraries, DriverBug::CaptureReplay],
        vk::DriverId::MESA_RADV if bounds => &[
            DriverBug::LinearPlanePitch,
            DriverBug::IntegerBounds,
            DriverBug::WordsBesideTexels,
            DriverBug::SecondOutputBesideColors,
            DriverBug::UnblendedBetweenBlends,
        ],
        vk::DriverId::MESA_RADV => &[
            DriverBug::LinearPlanePitch,
            DriverBug::WordsBesideTexels,
            DriverBug::SecondOutputBesideColors,
            DriverBug::UnblendedBetweenBlends,
        ],
        vk::DriverId::INTEL_OPEN_SOURCE_MESA if bounds => &[
            DriverBug::IntegerBounds,
            DriverBug::WordAtomicLevels,
            DriverBug::LoopBools,
        ],
        vk::DriverId::INTEL_OPEN_SOURCE_MESA if version >= MESA_19_1 => {
            &[DriverBug::WordAtomicLevels, DriverBug::LoopBools]
        }
        vk::DriverId::INTEL_OPEN_SOURCE_MESA => &[DriverBug::WordAtomicLevels],
        vk::DriverId::QUALCOMM_PROPRIETARY if version >= QUALCOMM_512_842_3 => &[
            DriverBug::RasterOrderWrites,
            DriverBug::InputAttachmentReads,
            DriverBug::DrawlessResolve,
        ],
        vk::DriverId::QUALCOMM_PROPRIETARY if version >= QUALCOMM_512_800_64 => &[
            DriverBug::RasterOrderWrites,
            DriverBug::InputAttachmentReads,
        ],
        vk::DriverId::QUALCOMM_PROPRIETARY => &[DriverBug::RasterOrderWrites],
        MESA_KOSMICKRISP => &[DriverBug::IndirectPatchInstances],
        vk::DriverId::MESA_LLVMPIPE => &[DriverBug::LayeredInputReads],
        vk::DriverId::ARM_PROPRIETARY => &[DriverBug::ShaderTileImageColorRead],
        _ => &[],
    }
}

/// The pipeline-library rows apply to AMD's open-source driver (AMDVLK) and AMD's proprietary
/// driver at every version, their ranges being open, and to no other driver ID: not RADV's, which
/// drives the same cards, and none of the other IDs Vulkan has named.
/// The linear plane pitch row applies to RADV at Mesa 26.3.2, where its repro ran, and at every
/// version below and past it, its range being open, and to no other driver ID: not AMDVLK's or
/// AMD's proprietary driver's, which drive the same cards. The second output beside colours row
/// applies to the same driver at 26.3.2, where its repro drew wrong texels on a Radeon 780M, and at
/// every version below and past it, its range being open as no fixed version is known, and to no
/// other driver ID.
/// The capture-replay row applies to NVIDIA's proprietary driver at 620.70.06 and 620.85.02, where
/// its repro read wrong, and at every version below and past them, its range being open at both
/// ends, and not to NVK's ID, which drives the same cards; and to Intel's driver for Windows, where
/// its other repro made no buffer on a second device, at every version, and not to ANV's ID, which
/// drives the same cards under Linux; and to AMD's proprietary driver at every version, and not to
/// AMDVLK's or RADV's ID, which drive the same cards. The multisample stencil copy row, the
/// multisample format copy row and the plane resolve row each apply to Intel's driver for Windows at
/// 101.2140, where part of a stencil was copied, a copy between two formats lost the device and a
/// resolve into any plane wrote plane 0, and at every version past it, its range being open at the end, at none below it, which are not measured, and to no
/// other driver ID. The wrong pages row applies to that driver at 101.2140, where a shader read
/// another page's bytes, from 101.2111 on and not at 101.3000 or past it, 101.3222, 101.6987 and
/// 101.7076 of the newer chips among them. The raster-order writes row applies to Qualcomm's driver
/// at 512.842.3, where a read missed a draw's writes, and at every version below and past it, and
/// not to Turnip's ID, which drives the same GPUs. The drawless resolve row starts at 512.842.3 and
/// stays open. The indirect patch instances row applies to KosmicKrisp at Mesa 26.3.1, where a
/// later instance's patches ran on an earlier one's control points, and at every version below and
/// past it, and not to MoltenVK's ID, which drives the same GPUs. The layered input reads row
/// applies to lavapipe at every version and to no other driver ID.
/// The opaque surface compression row applies to NVIDIA's proprietary driver at 580.178.04, where
/// it was reported, and at 580.196.07, where it was measured, and not at 615.71.09, 620.70.06 or
/// 620.85.02 or past them, the first and the last of which read right, nor below 580.178.04; and
/// to no other driver ID. The alias compression row applies to it from 580.0 on, at 620.85.02,
/// where its fault was reported, among them, at no version before, and to no other driver ID.
/// The quantize row applies to it at 528.24 and 536.25, where the fault was reported, and at every
/// version below 581.29, and not at 581.29, where a card without `shaderFloat16` ran the same guest
/// system, or past it; and to no other driver ID.
/// The counter sums row applies to it at 615.71.09, where the repro's process ended, at 620.85.02,
/// where a card of another generation made both its pipelines, and at every version below and past
/// them, its range being open at both ends, and not to NVK's ID, which drives the same cards.
/// The shader tile-image colour read row applies to ARM's proprietary driver at v1.r49p1
/// (`0x0c401000`), where cross-format tile reads corrupted output, and at every version below and
/// past it, and not to PanVK's ID, which drives the same GPUs.
/// The integer bounds row applies to ANV and RADV at Mesa 26.2.6, where a kernel's hash table read
/// wrong on an Iris Xe, from 26.2.0 on and at 26.3.0, and at neither 26.1.8, 26.2.7, 26.2.8, 26.3.1
/// nor 26.3.2;
/// and to no other driver ID: not Intel's driver for Windows or AMD's own, which drive the same GPUs,
/// nor NVK, lavapipe or KosmicKrisp, which share Mesa's version and do not call the pass, nor Turnip
/// and V3DV, which do from 26.0 on and are not measured.
/// The word atomic levels row applies to ANV at 26.2.6, where an update of level 1 reached level 0 on
/// an Iris Xe, and at every version below and past it, and not to Intel's driver for Windows, which
/// drives the same GPUs, nor to another driver of Mesa's.
/// The loop bools row applies to ANV at Mesa 26.2.6, where its repro read wrong, and at every version
/// from 19.1.0 on, not at one before, and to no other driver ID: not Intel's driver for Windows,
/// which drives the same GPUs, and not RADV or lavapipe, which share Mesa's version.
/// The unblended between blends row applies to RADV at Mesa 26.3.2, where its repro lost a clear on
/// a Radeon 780M, and at every version below and past it, its range being open, and to no other
/// driver ID.
#[test]
fn each_row_applies_to_its_own_driver_alone() {
    let versions = [
        0,
        AMDVLK_2025_Q2_1 - 1,
        AMDVLK_2025_Q2_1,
        AMDVLK_2025_Q2_1 + 1,
        (2 << 22) | 400,
        (3 << 22) | 1,
        MESA_19_1 - 1,
        MESA_19_1,
        vk::make_api_version(0, 26, 1, 8),
        MESA_BOUNDS_26_2.start - 1,
        MESA_BOUNDS_26_2.start,
        vk::make_api_version(0, 26, 2, 6),
        vk::make_api_version(0, 26, 2, 8),
        MESA_BOUNDS_26_2.end,
        MESA_26_3_0 - 1,
        MESA_26_3_0,
        // Mesa 26.3.1, where the indirect patch instances row's repro ran.
        MESA_26_3_2 - 1,
        MESA_26_3_2,
        MESA_26_3_2 + 1,
        vk::make_api_version(0, 27, 0, 0),
        nvidia(528, 24, 0),
        nvidia(536, 25, 0),
        nvidia(579, 255, 0),
        NVIDIA_580 - 1,
        NVIDIA_580,
        NVIDIA_COMPRESSED.start - 1,
        NVIDIA_COMPRESSED.start,
        nvidia(580, 196, 7) - 1,
        nvidia(580, 196, 7),
        nvidia(580, 196, 7) + 1,
        nvidia(581, 0, 0),
        NVIDIA_581_29 - 1,
        NVIDIA_581_29,
        NVIDIA_COMPRESSED.end - 1,
        NVIDIA_COMPRESSED.end,
        nvidia(620, 70, 6),
        nvidia(620, 85, 2),
        nvidia(620, 85, 2) + 1,
        INTEL_101_2140 - 1,
        INTEL_101_2140,
        INTEL_101_2140 + 1,
        INTEL_LEGACY.start - 1,
        INTEL_LEGACY.start,
        INTEL_LEGACY.end - 1,
        INTEL_LEGACY.end,
        (101 << 14) | 3222,
        (101 << 14) | 6987,
        (101 << 14) | 7076,
        QUALCOMM_512_800_64 - 1,
        QUALCOMM_512_800_64,
        QUALCOMM_512_800_64 + 1,
        QUALCOMM_512_842_3 - 1,
        QUALCOMM_512_842_3,
        QUALCOMM_512_842_3 + 1,
        ARM_MALI_R49P1 - 1,
        ARM_MALI_R49P1,
        ARM_MALI_R49P1 + 1,
        u32::MAX,
    ];
    let named = [
        vk::DriverId::AMD_OPEN_SOURCE,
        vk::DriverId::MESA_RADV,
        vk::DriverId::AMD_PROPRIETARY,
        vk::DriverId::NVIDIA_PROPRIETARY,
        vk::DriverId::ARM_PROPRIETARY,
    ];
    for version in versions {
        for driver in named
            .into_iter()
            .chain((0..=64).map(vk::DriverId::from_raw))
        {
            let bugs = applying_to(driver, version);
            let id = driver.as_raw();
            assert_eq!(
                bugs,
                rows_of(driver, version),
                "driver ID {id} at {version:#x}"
            );
        }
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
/// where it names NVIDIA's or AMD's proprietary driver or Intel's for Windows, the opaque surface
/// compression row on NVIDIA's from 580.178.04 to below 615.71.09, the counter sums row on NVIDIA's, the raster-order writes row where it names Qualcomm's, the input attachment reads row there from 512.800.64,
/// the drawless resolve row there from 512.842.3, the indirect
/// patch instances row where it names KosmicKrisp, the layered input reads row where it names
/// lavapipe, the shader tile-image colour read row and no tile-image colour reads where it names
/// ARM's proprietary driver, the integer bounds row on ANV and RADV from Mesa 26.2.0 to 26.2.6 and at
/// 26.3.0, the word atomic levels row and the loop bools row where it names ANV, and no row
/// elsewhere. Its capabilities line is printed, for the leg's log.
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
        let amd_xgl = matches!(
            driver.driver_id,
            vk::DriverId::AMD_OPEN_SOURCE | vk::DriverId::AMD_PROPRIETARY
        );
        assert_eq!(
            capabilities.driver_bugs,
            rows_of(driver.driver_id, version),
            "{name}: driver ID {} at {version:#x}",
            driver.driver_id.as_raw()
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
        assert!(
            !(capabilities
                .driver_bugs
                .contains(&DriverBug::ShaderTileImageColorRead)
                && capabilities.tile_image_color_read),
            "{name}: tile-image colour reads enabled on a driver of its row"
        );
    }
}
