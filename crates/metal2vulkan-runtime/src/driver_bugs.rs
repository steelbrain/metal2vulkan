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
/// `driverVersion`, in the driver's own encoding) up to and not at `fixed`, the fixed version or the
/// first of another driver branch, or every later version where neither exists.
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
    // AMD's proprietary driver (Windows Vulkan / AMDGPU-PRO, sharing the XGL/LLPC backend with
    // AMDVLK): on a Radeon RX 6750 XT (1002:73df) at AMD proprietary driver 26.11.2
    // (`feedback_loop: false`, render-pass-object colour attachment reads), fast-linked graphics
    // pipeline libraries hang the GPU queue on multi-pass UI blur/fetch command buffers (filling
    // the 64-CB in-flight queue with 0 completions). Making every render pipeline whole
    // (`floor::Capabilities::pipeline_libraries` false) avoids the hang completely. The repro named
    // is the row above's, of its demoted pixels and its makes, and passes on 26.11.2: no minimal
    // repro shows this hang yet, so its cause is not known beyond linked pipelines under several
    // render pass objects. No fixed driver version is known, so the range stays open.
    DriverBug {
        bug: DriverBug::PipelineLibraries,
        driver: vk::DriverId::AMD_PROPRIETARY,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/pipeline_library_repro/main.rs",
    },
    // RADV: an explicit `DRM_FORMAT_MOD_LINEAR` image whose plane's pitch in texels times its
    // rows is no multiple of the larger of 64 texels and 256 bytes' texels is taken, laid where
    // asked and read at a larger pitch. On a Radeon RX 550 at Mesa 26.3.2 the repro's 8- and
    // 16-byte texels at pitches 8 texels past a multiple of 16, 4 rows, read wrong in its copy,
    // its fetch and its sample, rows 16 texels apart rounded up, and every 1-, 2- and 4-byte texel
    // right. At 7 rows, in the runtime's `dma_buf_modifier` pitches test, a `BGRA8Unorm` 3662
    // wide at 3,664 texels and an `RGBA16Unorm` 1831 wide at 1,840 and 1,888 read at 3,712, 1,856
    // and 1,920, rounded up to 64 texels, where the repro read the same pitches right at 4 rows.
    // By Mesa's source: on the GPUs it lays out as GFX6 to GFX8 Mesa lays a linear surface so
    // that its pitch times its rows is a multiple of that slice
    // (`SiLib::HwlGetSizeAdjustmentLinear`, src/amd/addrlib/src/r800/siaddrlib.cpp:1688-1696),
    // but checks an asked pitch only against `MAX2(8, 64 / bpe)` texels
    // (`ac_surface_get_pitch_align`, src/amd/common/ac_surface.c:4691, checked at 4780 and
    // written to the surface at 4818), writes it to the texture descriptor as it is
    // (src/amd/common/ac_descriptors.c:793) and reports it back (ac_surface.c:4892). GFX9 to
    // GFX11 take pitches of 256 bytes (4690), so the row copies there a plane of 8- or 16-byte
    // texels alone; GFX12 128 bytes (4688); neither is measured here. No fixed driver exists, so
    // the range is open. There a texture over a dma-buf so laid is the counted copy
    // (`PlaneLayoutCause::Misread`).
    DriverBug {
        bug: DriverBug::LinearPlanePitch,
        driver: vk::DriverId::MESA_RADV,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/linear_pitch_repro/main.rs",
    },
    // NVIDIA's driver: where memory is allocated with
    // `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` and a buffer and a linear image are
    // bound over the same range of it, a copy out of the image after a fill through the buffer
    // reads, in some iterations, bytes other than the fill, where the buffer's own copy reads the
    // fill in every one. Measured bad: 620.70.06 (an RTX 2080 in 64 of 28,800 iterations, an RTX
    // 3090 in 2 of 19,200) and 620.85.02 (the RTX 3090 in 5 of 44,000, and in 2,663 of 38,400 with
    // four processes of the repro at once; the RTX 2080 in none of 20,800). Measured clean:
    // 615.71.09, on an RTX 5080 Laptop GPU alone (none of 48,800). Without the flag none of 51,200
    // on the three cards. Not measured: every other version, and an RTX 20 or RTX 30 card on any
    // version older than 620.70.06, so whether the 5080 is clean by its card or by its version is
    // not known. The range is the whole of the driver until such a card is measured on an older
    // one, and open at the end, as no fixed driver is known. There no memory is made with the flag
    // (`floor::Capabilities::buffer_device_address_capture_replay` false).
    DriverBug {
        bug: DriverBug::CaptureReplay,
        driver: vk::DriverId::NVIDIA_PROPRIETARY,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/capture_replay_repro/main.rs",
    },
    // Intel's driver for Windows: while one device of the process lives, no other device of it, of
    // the same instance or another, makes a buffer with
    // `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT`: `vkCreateBuffer` answers
    // `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, which names an asked address the device cannot
    // give, where none was asked for. On a UHD Graphics 630 at 101.2140 the repro's second device
    // made none of 64, from the first on, with no `VkBufferOpaqueCaptureAddressCreateInfo` and
    // with one of address 0 alike, and every one of 64 without the flag; one device alone, and one
    // made after another was destroyed, made all 64, and 16 of them again at their addresses. So a
    // process with two devices would have no memory on the second. Not measured: every other
    // version and card. No fixed driver is known, so the range is the whole of the driver.
    DriverBug {
        bug: DriverBug::CaptureReplay,
        driver: vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/capture_replay_repro/makes.rs",
    },
    // AMD's proprietary driver (Windows): a device is lost at an invalid read of an address whose
    // bits 40 to 47 are those of the range of memory made with
    // `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` and whose lower 40 bits look like an
    // address of ordinary memory. Three reporters had five such faults, on Radeon RX 6000 cards and
    // on a Radeon 780M at 26.11.2, all with the pool's memory made with the flag: in two of them the
    // report lists the memory there, in one it is inferred. By AMD's open source (PAL at
    // c5e800072a32, XGL at e9782eb33ce5), which the Windows driver shares but is another build of:
    // the flag chooses a range of its own (icd/api/vk_memory.cpp:246), the last 16 GiB of the
    // address space (src/core/device.cpp:1107-1113, 1148-1163 and 1176-1191), and colour and depth
    // targets hold an address in two registers, bits 8 to 39 and 40 to 47
    // (gfx9ColorTargetView.cpp:186-187, gfx9DepthStencilView.cpp:368-371). That one address's half
    // is paired with another's is inferred: no line shows it. No machine here has the driver, and no
    // minimal repro shows the fault: the one named, NVIDIA's row's, is the nearest and has not been
    // run there. No fixed version is known, so the range is the whole of the driver.
    DriverBug {
        bug: DriverBug::CaptureReplay,
        driver: vk::DriverId::AMD_PROPRIETARY,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/capture_replay_repro/main.rs",
    },
    // Intel's driver for Windows: `vkCmdCopyImage` between two multisample images copies part of a
    // stencil, as if its region were not scaled to the samples. On a UHD Graphics 630 at 101.2140
    // the repro's whole copy of a 64x64 stencil wrote its top left 32x64 texels at 2 samples, 32x32
    // at 4, 16x32 at 8 and 16x16 at 16, of `D24_UNORM_S8_UINT` and `D32_SFLOAT_S8_UINT` alike,
    // under full barriers and with no validation message, where the copy of a depth or a colour is
    // whole; an RTX 5080 Laptop GPU copies every texel. In the runtime the same came of a copy of
    // one aspect and of both, of the region in one part and in four, in the transfer layouts and in
    // the general one, and of a slice past the first nothing arrived right. The range starts
    // at that version, the one measured, 0x19485c: older versions are not measured, and the row
    // does not claim them. No fixed driver is known, so it is open at the end. There the contents
    // of a multisample stencil, which pass through such a copy, are refused, and so is a blit's
    // copy between two such textures.
    DriverBug {
        bug: DriverBug::MultisampleStencilCopy,
        driver: vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        versions: 0x0019_485c..,
        repro: "crates/metal2vulkan-devtools/examples/multisample_stencil_copy_repro.rs",
    },
    // Intel's driver for Windows: `vkCmdCopyImage` between two multisample images of different
    // formats of one size-compatible class loses the device where a texel is 4 bytes. On a UHD
    // Graphics 630 at 101.2140 five device tests of the runtime lost it, each at its
    // first command buffer with such a copy, of `R32_UINT` into `R8G8B8A8_UNORM` or
    // `B8G8R8A8_UNORM`, at 2 samples and at 4. That the copy is the cause is found by elimination,
    // not by a run of the copy alone: in the same run the same draw through an `R32_UINT` view and
    // the copy after it between two `R8G8B8A8_UNORM` images of 2, 4, 8 and 16 samples passed
    // (`tests::texture_contents`, `tests::multisample_copies`), and so did the copies of `R8_UINT`
    // into `R8_UNORM` and `R8_SNORM` and of `R16_UINT` into `R8G8_UNORM`. Longer texels were not
    // reached. The repro has not run on that driver, as it is expected to lose the device there; it
    // copies every texel on lavapipe. The range starts at the version met, and is open at the end,
    // as no fixed driver is known. There a blit's copy between two multisample textures is refused
    // where their images are of two formats of 4 bytes a texel or more, the longer ones unmeasured,
    // and made at 1 and 2 bytes. The runtime's own copies are of one format on every device
    // (`Plan::passing`).
    DriverBug {
        bug: DriverBug::MultisampleFormatCopy,
        driver: vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        versions: 0x0019_485c..,
        repro: "crates/metal2vulkan-devtools/examples/multisample_format_copy_repro.rs",
    },
    // Intel's driver for Windows: `vkCmdResolveImage` into a 3D image writes plane 0 whatever its
    // region's `dstOffset.z`. On a UHD Graphics 630 at 101.2140, four resolves into planes 0 to 3
    // left the last one's texels in plane 0 and the other planes as they were: in the
    // transfer layout and the general one, by `vkCmdResolveImage2`, of one region a command and of
    // four, and of one submission a plane. A rendering that resolves into a 2D view of each plane
    // was right there, as was a resolve into a 2D image and a copy of it. The range starts at the
    // version measured and is open at the end, as no fixed driver is known. There such a resolve is
    // the rendering's own; everywhere else it is the command's, as NVIDIA's driver 615.71.09 drops
    // the rendering's.
    DriverBug {
        bug: DriverBug::PlaneResolve,
        driver: vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        versions: 0x0019_485c..,
        repro: "crates/metal2vulkan-devtools/examples/plane_resolve_repro.rs",
    },
    // Intel's driver for Windows on the 6th to 10th generation chips: now and then a submission, from
    // some point to its end, reads another 4 KiB page's bytes for a page, and the next one is right.
    // Measured on one UHD Graphics 630 at 101.2140, by a program of the repro's reads, eight threads
    // on one queue with four dispatches a submission: 52 turns read a wrong page in 4,805 million
    // pages of 4.69 million submissions. With each submission waiting on a timeline semaphore for the
    // one before it, none did in 3,623 million pages of 3.54 million submissions, so there its rate is
    // at most a tenth, a page and a submission (95 %). That is what the runtime does where the row
    // applies (`crate::turns`). It is no proof of a cure, and the cause is not known: it may be the
    // chip, the driver's page tables or Windows' remapping of the device's memory. The chained runs
    // were also a lighter load, a quarter of the pages a second, and one submission at a time by
    // fences met a wrong page once in 785 million, so what the order itself does is not known. The
    // device was lost there too, seven times, once in a program whose shaders only read; that the
    // wrong pages are its cause is not shown.
    // The range is the driver branch those chips have, not a fixed version: Intel's download pages
    // give them 31.0.101.2145, the 11th to 14th generation 32.0.101.7076 to 7095, and offer Arc
    // nothing older than 32.0.101.6987. The lower bound comes from news pages, not from Intel: on the
    // split of July 2022 they name 101.2111 as the first of the branch and 101.3222 beside it for the
    // newer chips. Vulkan's `driverVersion` holds the last two numbers alone. So the row starts at
    // 101.2111 (0x19483f) and ends below 101.3000 (0x194bb8), as no version named for a newer chip
    // is lower. Of the branch 101.2140 alone is measured, not 101.2146, the newest, and no fixed
    // version is known.
    DriverBug {
        bug: DriverBug::WrongPages,
        driver: vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        versions: 0x0019_483f..0x0019_4bb8,
        repro: "crates/metal2vulkan-devtools/examples/wrong_pages_repro/main.rs",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    // Qualcomm's driver: an input attachment read by a pipeline with
    // `VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT` misses
    // the colour an earlier draw of the subpass wrote through a pipeline without the flag. Vulkan
    // asks the flag of the reader alone: its dependency's first scope is the colour writes "by all
    // previous fragments (as defined by primitive order)" (vkspec 1.4.366,
    // `VkPipelineColorBlendStateCreateFlagBits`), and the condition for it is "the pipeline
    // performing the read" (8.10.5, Synchronization Options). On an Adreno 840 at 512.842.3
    // (0x8034a003), reported in pull request 134, the runtime's reads after a draw without the flag
    // gave the colour from before it, at every texel of a 48x48 pass of two colours
    // (`tests::in_place_reads`), and the right one with a by-region barrier before each. The
    // repro's blended draws missed all 46,080 texels there, none with the barrier or with both
    // flags. Every other version is unmeasured. The range is the whole of the driver, as a
    // missed one draws a wrong picture and one too many costs a barrier. No fixed driver is
    // known. Mesa's Turnip, which drives the same GPUs, has an ID of its own and no row.
    // On an affected driver such a read records that barrier.
    DriverBug {
        bug: DriverBug::RasterOrderWrites,
        driver: vk::DriverId::QUALCOMM_PROPRIETARY,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/raster_order_repro.rs",
    },
    // KosmicKrisp, Mesa's driver over Metal: `vkCmdDrawIndirect` of a tessellated draw of several
    // instances runs some patches of a later instance on an earlier one's control points, where
    // `vkCmdDraw` of the same draw is right. On an Apple M3 Max at Mesa 26.3.1 (0x6803001) the repro
    // counted 8 of 8 indirect draws of 8 instances wrong, and none of 8 direct ones, nor of 8 draws
    // of 1 instance in either form. By the driver's source, read and not instrumented: the vertex
    // and control shaders of such a draw run in compute, and an indirect draw's thread counts are
    // dispatched as threadgroup counts
    // (`libkk_tess_setup_indirect`, src/kosmickrisp/libkk/kk_tessellation.cl:80-87), so the
    // invocations past an instance's vertices write over the next instance's. Not measured: every
    // other version, so the range is the whole of the driver, as a missed one draws a wrong
    // picture. No fixed driver is known. There an indirect command buffer's patch draws, which
    // the runtime runs as such indirect draws, are refused. The ID is
    // `VK_DRIVER_ID_MESA_KOSMICKRISP`, which `ash` does not name.
    DriverBug {
        bug: DriverBug::IndirectPatchInstances,
        driver: vk::DriverId::from_raw(28),
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/indirect_patch_instances_repro.rs",
    },
    // Qualcomm's driver: even with the by-region barrier before every read, a read through
    // an input attachment can miss the preceding colour write. On an Adreno 840 (0x8034a003)
    // each_pixel_reads_the_colour_drawn_inside_its_scissor missed blue at all 1,024 pixels.
    // A second subpass referencing the inputs read them all right. The first report is of a
    // loaded attachment on an Adreno 830 (0x80320040). Other versions are unmeasured and no
    // fixed one is known. A single-sample pass that reads in place keeps the inputs in use
    // through an empty final subpass.
    DriverBug {
        bug: DriverBug::InputAttachmentReads,
        driver: vk::DriverId::QUALCOMM_PROPRIETARY,
        versions: 0x8032_0040..,
        repro: "crates/metal2vulkan-devtools/examples/raster_order_repro.rs",
    },
    // Qualcomm's driver: a rendering that loads the samples and ends
    // without a draw leaves the resolve target unchanged. On an Adreno 840
    // at 0x8034a003 all 4,096 texels kept the old magenta. A separate image
    // resolve wrote green to every texel. Earlier versions are unmeasured
    // and no fixed version is known, so the range stays open.
    DriverBug {
        bug: DriverBug::DrawlessResolve,
        driver: vk::DriverId::QUALCOMM_PROPRIETARY,
        versions: 0x8034_a003..,
        repro: "crates/metal2vulkan-devtools/examples/drawless_resolve_repro.rs",
    },
    // lavapipe: `subpassLoad` of an input attachment reads layer 0 for the fragments of every
    // layer where the subpass has no view mask, where Vulkan reads it at the fragment's layer
    // (vkspec 1.4.366, `VkSubpassDescription`). At Mesa 26.2.4 all 256 texels of the repro's second
    // layer read the first one's, `gl_Layer` right in both; an RTX 5080 Laptop GPU reads both
    // right. By the driver's source, read and not built with a change: the read's layer is the
    // view index, 0 without multiview (`try_lower_input_load`,
    // src/gallium/frontends/lavapipe/lvp_nir_lower_input_attachments.c), and the same line stands
    // in 26.3. Not measured: every other version, so the range is the whole of the driver, as a
    // missed one draws a wrong picture and one too many costs a copy. No fixed driver is known, so
    // the range stays open. There a pass of more than one layer has no input attachments
    // (`render_pass::own_inputs`).
    DriverBug {
        bug: DriverBug::LayeredInputReads,
        driver: vk::DriverId::MESA_LLVMPIPE,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/input_attachment_layer_repro.rs",
    },
    // NVIDIA's driver: a linear image over device-local memory exported through an opaque handle
    // reads other bytes than CUDA copied into it from device memory. Measured by the row's author
    // on Linux, on an RTX 4060 Laptop GPU at 580.196.07: a 3840x2160 `R16_UNORM` linear image in an
    // opaque fd's allocation, written by `cuMemcpy2D` from device memory with a pattern that
    // compresses, read none of 8,294,400 texels right through `vkCmdCopyImageToBuffer`, where CUDA
    // read every one back, and a copy of the same bytes from host memory read right. That the
    // memory holds them compressed is inferred from those reads. Decoded pictures with green blocks
    // were reported on an RTX 5060 Laptop GPU at 580.178.04
    // (https://github.com/steelbrain/reims-vgpu/issues/184), where the row starts; their cause was
    // not measured there. The repro, a program that writes such memory through CUDA and reads it
    // through the image, a buffer over the same bytes and CUDA, read right in all 420 cases on an
    // RTX 5080 Laptop GPU at 615.71.09 and in all 340 it ran on an RTX 2080 at 620.85.02. It has
    // not run on an affected driver, so whether a buffer reads right there is not measured, nor is
    // any version below 580.178.04 or between 580.196.07 and 615.71.09. The row ends at 615.71.09,
    // the first version measured right, not a version known to hold a fix.
    // There an opaque handle's surface takes the copy form, and an opaque handle's block is in the
    // Shared memory type, the host's memory on a card with its own (`memory::export`).
    // NVIDIA's open kernel module compresses no such memory: at 580.196.07
    // `memmgrComprSupported_IMPL` (src/nvidia/src/kernel/gpu/mem_mgr/mem_mgr.c:1568) allows it for
    // system memory only on chips that share one memory with the host. That this reads right on an
    // affected driver is not measured.
    DriverBug {
        bug: DriverBug::OpaqueSurfaceCompression,
        driver: vk::DriverId::NVIDIA_PROPRIETARY,
        versions: 0x912c_8100..0x99d1_c240,
        repro: "https://github.com/steelbrain/metal2vulkan/pull/127#issuecomment-7959594511",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    // ARM's own driver for its Mali GPUs: a read of a tile image (`OpColorAttachmentReadEXT`) gives
    // wrong colours once one fragment function has drawn into targets of several formats (the
    // runtime's README, under the tile images of its floor, holds what was measured and where). The
    // range is the whole of the driver, as no fixed one is known: a missed version draws wrong
    // colours, where the row costs a barrier for each such read.
    DriverBug {
        bug: DriverBug::ShaderTileImageColorRead,
        driver: vk::DriverId::ARM_PROPRIETARY,
        versions: 0..,
        repro: "https://github.com/steelbrain/metal2vulkan/issues/105",
    },
    // NVIDIA's driver: over a large device-local allocation, what is written through a buffer reads
    // scrambled through a linear image bound over the same bytes, and the other way round. Reported
    // by a user, not reproduced by us: on an RTX 4070 Ti at 620.85.02, on Linux, over 48 MiB of
    // ordinary Private memory, a gradient in both directions, one colour from the texture to the
    // buffer alone, noise never, nor any picture from the buffer to itself, from the texture to
    // itself, in memory of the host, or of 2048x2048 texels and fewer. On an RTX 2080 at 620.85.02
    // and an RTX 5080 Laptop GPU at 615.71.09 the repro reads the same pictures right in ordinary
    // memory. On the RTX 2080 a program of the repro's copies and of shaders reads them wrong, 12.6
    // million texels in two reads of 12.2 million, in memory made with
    // `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` (the row `CaptureReplay`): there the
    // driver's calls to the kernel, read as it makes them, map the memory compressed for the buffer
    // and not for the image, and every pattern a card's compression takes reads wrong while noise,
    // which it does not, reads right. That the RTX 4070 Ti's ordinary memory is so mapped is
    // inferred from its table. Memory of a device-local, host-visible type is never compressed: the
    // driver allocates it uncompressed, and the open kernel module (580.196.07, 615.71.09 and
    // 620.85.02, src/nvidia/src/kernel/mem_mgr/virtual_mem.c) maps memory allocated so uncompressed
    // whatever the mapping asks. On the RTX 2080 the same memory with the capture-replay flag reads
    // every picture right in it. Allocated as exportable too, with nothing exported or imported,
    // the memory with that flag reads a gradient and one colour of 4032x3024 texels right there,
    // where without it pictures of that size and down to 256x256 read wrong; but fills of 46 MiB of
    // that card's ordinary memory take 0.53 ms as exportable against 0.49, so it is no form for
    // every card. No property of Vulkan's tells an affected card, so the row covers every card of
    // the driver from 580, the oldest branch a report of such compression names (the row above),
    // and is open at the end. There the blocks taken for buffers alone are of that type where it is
    // on the Private type's heap (`floor::uncompressed`): on the RTX 5080 Laptop GPU its fills,
    // copies, kernels and vertex reads took the same time within 2.1 % over 128 MiB.
    DriverBug {
        bug: DriverBug::AliasCompression,
        driver: vk::DriverId::NVIDIA_PROPRIETARY,
        versions: 0x9100_0000..,
        repro: "crates/metal2vulkan-devtools/examples/alias_compression_repro.rs",
    },
    // NVIDIA's driver: making a render pipeline whose fragment shader holds `OpQuantizeToF16` ends
    // the process with a corrupted heap (0xc0000374) in the driver's library. Reported by a user,
    // not reproduced by us: on a Tesla P4 at 528.24 and 536.25, on Windows. With the instruction
    // alone replaced, by an integer rounding in three runs of three or by its operand, the
    // pipeline is made; with one of seven other kinds replaced it is not. The modules pass
    // `spirv-val`, and the instruction needs no capability and breaks no rule of Vulkan's. Without
    // `shaderFloat16`, as on that card, the translator rounds a `half` by it. The row ends at
    // 581.29, the first version shown right, not a version known to hold a fix: a GTX 1070 Max-Q
    // ran the same guest system's desktop there, on Windows, by another user's reports
    // (https://github.com/steelbrain/reims-vgpu/issues/260), with modules that held the
    // instruction; that the same pipeline was among them is inferred. No version between 536.25 and
    // 581.29 was seen, nor one below 528.24, which the row holds too: a version missed ends the
    // process, and one too many costs a few integer instructions for each rounding.
    DriverBug {
        bug: DriverBug::QuantizeToF16,
        driver: vk::DriverId::NVIDIA_PROPRIETARY,
        versions: 0..0x9147_4000,
        repro: "https://github.com/steelbrain/metal2vulkan/issues/154",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    // NVIDIA's driver: making a pipeline whose shader holds a loop that only adds up 64-bit numbers
    // which count up themselves (`for (uint64_t i = 0; i < n; ++i) s += i;`) ends the process with
    // an illegal instruction in the driver's compiler library. Read by the repro, which makes two
    // pipelines and runs nothing: on an RTX 5080 Laptop GPU at 615.71.09 the process ends, where the
    // sum's bits from 32 on are kept; the same sum cut to 32 bits is made. An RTX 2080 at 620.85.02
    // makes both. Whether the version or the card's generation decides was not read, so the range is
    // open at both ends: it closes when a card of the first kind makes the repro's pipelines on a
    // newer driver. What the compiler does was not seen; that it puts the sum's closed form there,
    // whose product takes more than 64 bits, is inferred from the loops it takes: a sum of 32-bit
    // numbers, one of numbers read from memory, and one whose loop holds anything else that it must
    // keep. There the translator adds the halves of such a sum apart
    // (`DeviceDescription::counter_sums_unusable`), and the first card makes every loop found to end
    // the process.
    DriverBug {
        bug: DriverBug::CounterSums,
        driver: vk::DriverId::NVIDIA_PROPRIETARY,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/counter_sum_repro.rs",
    },
    // Mesa's Intel (ANV) and Radeon (RADV) drivers: their common compiler takes the largest number an
    // integer can be too low (`nir_unsigned_upper_bound`) and drops the masks, comparisons, minima
    // and maxima that decides (`nir_opt_uub`). The bound of a product by a constant is the largest
    // multiple of the constant below 2^32, though the product wraps. Measured on an Iris Xe of RPL-P
    // at 26.2.6, where a hash table of a kernel's own is read and written past its end. RADV at 26.2.6
    // drops the same masks and comparisons in the code it makes, read and not run; a Radeon 780M at
    // 26.3.2 is right. By the source both drivers call the pass from 26.2.0 on, and the fault is
    // reported and mended upstream, in 26.2.7 and 26.3.1: nothing is left to file. Where the low bound
    // decides something wrongly the translator computes such a product in a form the compiler finds no
    // bound of (`DeviceDescription::integer_bounds_misread`). The bound of a 16 or 8-bit number shifted
    // right with its sign, mended one release later on the first branch, is no part of the row: the
    // translator's modules compute those numbers in 32 bits.
    DriverBug {
        bug: DriverBug::IntegerBounds,
        driver: vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        versions: 0x0680_2000..0x0680_2007,
        repro: "crates/metal2vulkan-devtools/examples/integer_bounds_repro/main.rs",
        report: "https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16740",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    DriverBug {
        bug: DriverBug::IntegerBounds,
        driver: vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        versions: 0x0680_3000..0x0680_3001,
        repro: "crates/metal2vulkan-devtools/examples/integer_bounds_repro/main.rs",
        report: "https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16740",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    DriverBug {
        bug: DriverBug::IntegerBounds,
        driver: vk::DriverId::MESA_RADV,
        versions: 0x0680_2000..0x0680_2007,
        repro: "crates/metal2vulkan-devtools/examples/integer_bounds_repro/main.rs",
        report: "https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16740",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    DriverBug {
        bug: DriverBug::IntegerBounds,
        driver: vk::DriverId::MESA_RADV,
        versions: 0x0680_3000..0x0680_3001,
        repro: "crates/metal2vulkan-devtools/examples/integer_bounds_repro/main.rs",
        report: "https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16740",
        dies: "each_row_applies_to_its_own_driver_alone",
    },
    // RADV: a storage buffer and a linear image over one memory, both only read. Where one draw
    // reads words of the buffer and another fetches texels of the image from the same cache line,
    // with no barrier from shader reads to shader reads between them, 8-byte parts of the line come
    // out exchanged, in the words or in the texels. Vulkan asks for no dependency between two reads,
    // and a buffer and a linear image in the general layout "interpret the contents of the memory in
    // consistent ways" (vkspec 1.4.366, Memory Aliasing). Of the repro's 2,560 pairs each at Mesa
    // 26.3.2, a Radeon RX 550 got 2,409 to 2,523 wrong where fragments read both, texels first, and
    // up to 320 where vertices read the texels; a Radeon 780M 106 to 147 of those of vertices, in
    // either order, and as many with the rendering ended between the draws; an RX 7900 XTX up to 36
    // of those. None was wrong with the barrier, nor on lavapipe. That a cache holds the line in the
    // order of the one that fetched it is inferred; no line of the driver's source was found that
    // says so, and no other card was run. No fixed driver is known, so the range is open. There a
    // draw that reads such bytes the other way first takes the barrier (`crate::beside`).
    DriverBug {
        bug: DriverBug::WordsBesideTexels,
        driver: vk::DriverId::MESA_RADV,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/words_beside_texels_repro/main.rs",
    },
    // Mesa's Intel driver (ANV): a chip before Xe2 has no 64-bit atomic of a typed surface, so the
    // driver turns each into one of plain memory at an address the shader computes
    // (`brw_nir_lower_texel_address`): from the image's address, its pitches, the texel's place and
    // the view's first layer. The view's level is not among them, so an update through a view of a
    // later level reaches the first level's texel at the same place, and the later level keeps what it
    // held. Measured on an Iris Xe of RPL-P at 26.2.6 by the repro: a view of level 0 of a later layer
    // is right, each view of level 1 wrong; reads and writes that are no atomic keep the level. By the
    // source 26.3.3 does the same. No other form of the update reaches the texel: an image atomic names
    // no level of its own, and Vulkan gives no address of an optimal image's texel. So the texture is
    // refused where a function would update it so.
    DriverBug {
        bug: DriverBug::WordAtomicLevels,
        driver: vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/word_atomic_level_repro.rs",
    },
    // Mesa's Intel driver (ANV): its compiler reads a `bool` that a loop carries wrong in two ways,
    // each on every run. In `brw_opt_cse_defs` a comparison that writes only the flag register is
    // dropped as a repeat of the last one, and whether the register it compares was written between
    // is not looked at: a flag used as a condition, worked out anew and used again goes by its old
    // value the second time (found by others,
    // https://gitlab.freedesktop.org/mesa/mesa/-/issues/17463). In `brw_from_nir.cpp` the `not` of
    // an `and`, `or` or `xor` (`nir_op_inot`) reads the inner instruction's sources again at the
    // place of the `not`: of `c = !a && b; b = a && b; a = !c` the second reads the new `b`.
    // Measured on an Iris Xe of RPL-P at 26.2.6, each of the repro's two shaders: 4 of 32 words.
    // The range by reading the source alone: the second stands in 19.1.0, 20.0, 22.0, 23.0, 24.0.9,
    // 24.2.8, 25.0.7, 26.2.6, 26.3.2 and `main` of 2026-12-28 and not in 19.0.0; the first from
    // 24.2 on. No fixed driver exists. There every `bool` a loop carries is a 32-bit number
    // (`DeviceDescription::loop_bools_misread`), which no comparison repeats and no `not` reads
    // again. By that compiler it takes 0.2 % more instructions, where a Radeon's throughput falls
    // by 4 to 5 % by RADV's own estimate, so the form is this row's alone.
    DriverBug {
        bug: DriverBug::LoopBools,
        driver: vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        versions: 0x04c0_1000..,
        repro: "crates/metal2vulkan-devtools/examples/loop_bools_repro/main.rs",
        report: "https://gitlab.freedesktop.org/mesa/mesa/-/issues/17463",
    },
    // RADV: a blend of colour attachment 0 by the fragment shader's second output (index 1 of
    // location 0) loses that output at some texels where the rendering has a colour attachment 1
    // the shader does not write and whose write mask is empty. Vulkan allows it: the shader's
    // outputs lie at location 0 alone, below `maxFragmentDualSrcAttachments`. Measured at Mesa
    // 26.3.2. On a Radeon 780M and an RX 7900 XTX alike the repro's draw is wrong at 128 of 256
    // texels, two of each 2x2, of an 8-bit, a 10-bit and a 16-bit UNORM attachment, with an
    // attachment 1 of either format, and where dynamic rendering local read gives attachment 1 no
    // location. It is right alone, with a hole at 1 and an attachment at 2, and with a full write
    // mask at 1 whose writes `VK_EXT_color_write_enable` turns off in the pipeline. A Radeon RX 550
    // draws an 8-bit one right in each of the forms. By the driver's source, read and not built
    // with a change: on chips with RB+ an attachment of an empty mask has its shader export turned
    // off (`radv_emit_rbplus_state`, `ac_set_sx_downconvert_state_for_mrt`), by the mask alone, and
    // the second output leaves by attachment 1's. No other version is measured, and no fixed one is
    // known, so the range is the whole of the driver, the cards without RB+ too, which its ID does
    // not tell apart: a missed one draws a wrong picture, and one too many turns off writes that a
    // mask turned off. There such a pipeline takes that form (`crate::render`'s `Fixed`).
    DriverBug {
        bug: DriverBug::SecondOutputBesideColors,
        driver: vk::DriverId::MESA_RADV,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/dual_source_repro.rs",
    },
    // RADV: of a blended draw, an unblended draw and a blended draw over the same pixels, with no
    // barrier between them, the last blends at a few texels over what the target held before the
    // unblended one, where the first still runs. The first may be of an earlier rendering, into
    // another target. The driver's clear of a small target of one sample is an unblended draw of
    // its own, so of two renderings, each a clear and a blended draw, the second loses its clear.
    // On a Radeon 780M at Mesa 26.3.2 the repro, with 4 ms between its steps, loses it in 200 of
    // 200 steps at 8 and at 16 texels a side and in 197 at 42x30; with a first draw that does not
    // blend in none, and with an execution barrier from colour attachment output to colour
    // attachment output between the renderings in none of 200 and in 2 of 32,000. An RX 7900 XTX
    // loses it in 2 to 6 of 200, and in none of 200 behind the barrier. In one rendering the same
    // three draws lose the second on the 780M in 200 of 200 at each size, in none where it blends
    // by ONE and ZERO, which stores the same, and behind that barrier before the third in 1 of
    // 16,000. The second is lost where its fragment shader takes nothing that varies between
    // fragments: a constant or a texel at a fixed place, and not an interpolated colour or the
    // texel under it. The driver shades such a draw 2x2 pixels at a time, its own clear too
    // (`allow_flat_shading`, `radv_shader_info.c`); with that turned off in the driver
    // (`RADV_DEBUG=novrsflatshading`) none is lost in either form, nor is the draw where its shader
    // declares the coverage mask as an input and does not read it, for which the driver leaves the
    // rate alone (`force_disable_vrs`). A Radeon RX 550 loses none in any form, nor does lavapipe;
    // no other Radeon was run. No fixed driver is known, so the range is the whole of the driver,
    // the cards without the fault too, which its ID does not tell apart. There every fragment
    // module declares the mask (`crate::each_pixel`), and a pass that clears a small target draws
    // the clear itself by such a module (`crate::drawn_clears`), of which none was lost in 32,000
    // steps, or begins behind that barrier (`crate::render_encoder`).
    DriverBug {
        bug: DriverBug::UnblendedBetweenBlends,
        driver: vk::DriverId::MESA_RADV,
        versions: 0..,
        repro: "crates/metal2vulkan-devtools/examples/lost_clear_repro/main.rs",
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
