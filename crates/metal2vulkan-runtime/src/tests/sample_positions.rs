//! Programmable sample positions (`setSamplePositions:count:`).
//!
//! - Under a device cfg, on every device of the cfg's kind: the device's answer
//!   (`programmableSamplePositionsSupported`) is yes exactly where it lists
//!   `VK_EXT_sample_locations` with locations at every sample count above 1 it renders, a grid of
//!   at least 1 x 1, every sixteenth of a pixel from 0 to 15/16 and variable locations; each
//!   device prints its answer and the extension's properties.
//! - On each device that answers yes: a white triangle covering what lies left of a vertical edge
//!   through column 4 of an 8 x 8, 4-sample `RGBA8Unorm` target, resolved, covers that column's
//!   samples where the pass's positions put them, as the conformance suite's `sample_positions`
//!   rows measured Metal on an Apple M4: Metal's default positions cover 2 of 4 against an edge at
//!   the column's middle, set or not, four positions at x 0.25 cover 4, at x 0.75 none, and one at
//!   0.25 with three at 0.75 cover 1; a coordinate is taken to the nearest sixteenth of a pixel, a
//!   tie up (0.53125 to 0.5625), and to at most 15/16 (0.97); two positions in the pass of four put
//!   samples 2 and 3 at the pixel's corner. The columns left of it are white and those right of it
//!   black.
//! - On every device: a pass is refused as Metal's validation stops it, with more positions than
//!   samples, a coordinate outside `[0, 1)` (1, below 0, NaN), or a position other than the
//!   centre in a pass of one sample; the default positions set, at 1 and at 4 samples, are taken
//!   as none. A device that answers no refuses four other positions; one that answers yes takes
//!   them, refuses them beside a depth attachment as a pass it does not build, and refuses a draw
//!   among them whose fragment function interpolates at a sample (`pm_sample_id`), which it draws
//!   in a pass at the default positions.
//! - On every device: `getDefaultSamplePositions:count:` answers Metal's positions at each count
//!   the device renders and refuses every other count, where plain Metal ends the process; a pass
//!   that sets the answered positions resolves to the same bytes as one that sets none.
//!
//! - On every device: `get_sample_position()` answers where each of the pass's samples lies, by an
//!   index only the draw knows and by a constant: the default positions at each count the device
//!   renders, and a pass's own where the device answers yes, one state drawing in four passes
//!   whose positions differ, each cut in two (`RenderCommandEncoder::continue_in`), the second
//!   piece recorded before the next pass in one command buffer. The answers are plain Metal's on an
//!   Apple M3 Max, 1.0 for a coordinate nearest the pixel's far edge among them.
//!
//! With no device, on every build:
//! - The answer's gates (`Locations::offered`): a device answers yes only where its
//!   `sampleLocationSampleCounts` hold every count above 1 it renders, each alone, its grid is 1 x
//!   1 or more, its coordinate range holds `[0, 15/16]`, its sub-pixel bits are 4 or more and its
//!   locations vary; each property one short of that answers no.
//! - Placement (`positions::locations`): every coordinate in `[0, 1)` lands on a sixteenth from 0
//!   to 15/16, the nearest, a tie up (the rounding the conformance suite's rows measured on an
//!   Apple M4), so no device that answers yes sees a location outside its range or finer than its
//!   bits; a coordinate outside `[0, 1)` (1, below 0, NaN, infinite) is refused, as are more
//!   positions than samples and positions other than the centre in a pass of one sample; samples
//!   past the positions given lie at the pixel's corner; a set that comes to the standard
//!   locations is none, on a device that answers no too, where any other set is refused; a count
//!   the device's `sampleLocationSampleCounts` lacks, and a pass with a depth attachment, are the
//!   runtime's gap.
//! - The standard locations the runtime answers `getDefaultSamplePositions:count:` with are plain
//!   Metal's answers on an Apple M3 Max at 1, 2 and 4 samples, and on an AMD Radeon Pro 5300M at
//!   8, bit for bit.

/// The placement and the answer's gates, with no device.
mod placed {
    use crate::error::{Error, Gap, Refusal, RenderPassKind, SamplePositionsKind};
    use crate::positions::{locations, on_grid, Locations, SamplePosition};
    use ash::vk;

    const TWO: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_2;
    const FOUR: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

    /// A device's properties at the floor's minimum Vulkan requires of the extension, with
    /// locations at `counts`.
    fn at_minimum(
        counts: vk::SampleCountFlags,
    ) -> vk::PhysicalDeviceSampleLocationsPropertiesEXT<'static> {
        vk::PhysicalDeviceSampleLocationsPropertiesEXT::default()
            .sample_location_sample_counts(counts)
            .max_sample_location_grid_size(vk::Extent2D {
                width: 1,
                height: 1,
            })
            .sample_location_coordinate_range([0.0, 0.9375])
            .sample_location_sub_pixel_bits(4)
            .variable_sample_locations(true)
    }

    #[test]
    fn the_answer_needs_every_count_it_renders_and_metal_s_grid() {
        let renders = vk::SampleCountFlags::TYPE_1 | TWO | FOUR;
        assert!(Locations::offered(&at_minimum(TWO | FOUR), renders));
        assert!(Locations::offered(
            &at_minimum(FOUR),
            vk::SampleCountFlags::TYPE_1 | FOUR
        ));
        // Each count above 1 is gated alone.
        assert!(!Locations::offered(&at_minimum(FOUR), renders));
        assert!(!Locations::offered(&at_minimum(TWO), renders));
        let short: [fn(&mut vk::PhysicalDeviceSampleLocationsPropertiesEXT); 5] = [
            |p| p.max_sample_location_grid_size.width = 0,
            |p| p.max_sample_location_grid_size.height = 0,
            |p| p.sample_location_coordinate_range = [0.0, 0.875],
            |p| p.sample_location_sub_pixel_bits = 3,
            |p| p.variable_sample_locations = vk::FALSE,
        ];
        for (at, cut) in short.iter().enumerate() {
            let mut properties = at_minimum(TWO | FOUR);
            cut(&mut properties);
            assert!(!Locations::offered(&properties, renders), "property {at}");
        }
    }

    #[test]
    fn every_coordinate_lands_on_a_sixteenth_metal_takes() {
        for (c, want) in [
            (0.0, 0.0),
            (0.03, 0.0),
            (0.03125, 0.0625),
            (0.51, 0.5),
            (0.53, 0.5),
            (0.53125, 0.5625),
            (0.55, 0.5625),
            (0.5624, 0.5625),
            (0.5625, 0.5625),
            (0.9375, 0.9375),
            (0.97, 0.9375),
            (0.99, 0.9375),
            (0.999_999_94, 0.9375),
        ] {
            assert_eq!(on_grid(c), want, "{c}");
        }
        // Every coordinate in [0, 1) lands on k/16, k from 0 to 15: inside every device's range
        // and on its grid of 4 bits or more.
        for step in 0..100_000u32 {
            let c = step as f32 / 100_000.0;
            let sixteenths = on_grid(c) * 16.0;
            assert!(
                sixteenths.fract() == 0.0 && (0.0..=15.0).contains(&sixteenths),
                "{c}: {sixteenths}"
            );
        }
    }

    fn at(x: f32, y: f32) -> SamplePosition {
        SamplePosition::new(x, y)
    }

    fn refused(kind: SamplePositionsKind, count: u32, samples: u32) -> String {
        format!(
            "{:?}",
            Err::<(), _>(Error::Refused(Refusal::SamplePositions {
                kind,
                count,
                samples
            }))
        )
    }

    /// `positions` placed for a pass of `samples`, as the debug text of the answer (the error has
    /// no `PartialEq`), the locations as `(x, y)` pairs.
    fn placed(
        counts: Option<vk::SampleCountFlags>,
        positions: &[SamplePosition],
        samples: vk::SampleCountFlags,
        depth: bool,
    ) -> String {
        let pairs =
            |l: Vec<vk::SampleLocationEXT>| l.iter().map(|l| (l.x, l.y)).collect::<Vec<_>>();
        match locations(counts, positions, samples, depth) {
            Ok(placed) => format!("{:?}", Ok::<_, ()>(placed.map(pairs))),
            Err(error) => format!("{:?}", Err::<(), _>(error)),
        }
    }

    fn taken(pairs: Option<Vec<(f32, f32)>>) -> String {
        format!("{:?}", Ok::<_, ()>(pairs))
    }

    /// A case: its name, the device's counts, the positions, the pass's samples, whether it has a
    /// depth attachment, and the answer's debug text.
    type Case = (
        &'static str,
        Option<vk::SampleCountFlags>,
        Vec<SamplePosition>,
        vk::SampleCountFlags,
        bool,
        String,
    );

    #[test]
    fn a_pass_s_positions_are_placed_as_metal_places_them_or_refused() {
        let yes = Some(TWO | FOUR);
        let standard = [
            at(0.375, 0.125),
            at(0.875, 0.375),
            at(0.125, 0.625),
            at(0.625, 0.875),
        ];
        let four = [at(0.25, 0.5); 4];
        let gap = format!(
            "{:?}",
            Err::<(), _>(Error::Unsupported(Gap::RenderPass {
                kind: RenderPassKind::SamplePositions,
            }))
        );
        let one = vk::SampleCountFlags::TYPE_1;
        let cases: Vec<Case> = vec![
            ("none", None, Vec::new(), FOUR, false, taken(None)),
            (
                "the standard four, on a device that answers no",
                None,
                standard.to_vec(),
                FOUR,
                false,
                taken(None),
            ),
            (
                "the standard four off the grid",
                None,
                vec![
                    at(0.38, 0.13),
                    at(0.87, 0.37),
                    at(0.12, 0.63),
                    at(0.63, 0.87),
                ],
                FOUR,
                false,
                taken(None),
            ),
            (
                "the standard two",
                None,
                vec![at(0.75, 0.75), at(0.25, 0.25)],
                TWO,
                false,
                taken(None),
            ),
            (
                "the centre of one",
                None,
                vec![at(0.53, 0.47)],
                one,
                false,
                taken(None),
            ),
            (
                "four at 0.25",
                yes,
                four.to_vec(),
                FOUR,
                false,
                taken(Some(vec![(0.25, 0.5); 4])),
            ),
            (
                "two of four, the rest at the corner",
                yes,
                vec![at(0.75, 0.5), at(0.97, 0.53125)],
                FOUR,
                false,
                taken(Some(vec![
                    (0.75, 0.5),
                    (0.9375, 0.5625),
                    (0.0, 0.0),
                    (0.0, 0.0),
                ])),
            ),
            (
                "four on a device that answers no",
                None,
                four.to_vec(),
                FOUR,
                false,
                refused(SamplePositionsKind::Unsupported, 4, 4),
            ),
            (
                "five in four",
                yes,
                vec![at(0.25, 0.5); 5],
                FOUR,
                false,
                refused(SamplePositionsKind::Count, 5, 4),
            ),
            (
                "five in four, on a device that answers no",
                None,
                vec![at(0.25, 0.5); 5],
                FOUR,
                false,
                refused(SamplePositionsKind::Count, 5, 4),
            ),
            (
                "x at 1",
                yes,
                vec![at(1.0, 0.5)],
                FOUR,
                false,
                refused(SamplePositionsKind::Coordinate, 1, 4),
            ),
            (
                "y below 0",
                yes,
                vec![at(0.5, -0.0001)],
                FOUR,
                false,
                refused(SamplePositionsKind::Coordinate, 1, 4),
            ),
            (
                "x NaN",
                yes,
                vec![at(f32::NAN, 0.5)],
                FOUR,
                false,
                refused(SamplePositionsKind::Coordinate, 1, 4),
            ),
            (
                "y infinite",
                yes,
                vec![at(0.5, f32::INFINITY)],
                FOUR,
                false,
                refused(SamplePositionsKind::Coordinate, 1, 4),
            ),
            (
                "off the centre of one",
                yes,
                vec![at(0.25, 0.25)],
                one,
                false,
                refused(SamplePositionsKind::OneSample, 1, 1),
            ),
            (
                "two at a count the device lacks",
                Some(FOUR),
                vec![at(0.25, 0.5); 2],
                TWO,
                false,
                gap.clone(),
            ),
            (
                "four beside a depth attachment",
                yes,
                four.to_vec(),
                FOUR,
                true,
                gap.clone(),
            ),
            (
                "the standard four beside a depth attachment",
                yes,
                standard.to_vec(),
                FOUR,
                true,
                taken(None),
            ),
        ];
        for (case, counts, positions, samples, depth, want) in cases {
            assert_eq!(placed(counts, &positions, samples, depth), want, "{case}");
        }
    }

    /// Plain Metal's answers to `getDefaultSamplePositions:count:` at each count an Apple M3 Max
    /// renders, macOS 27.0.1 (the conformance crate's `probes/default_sample_positions.m`), and at
    /// 8 an AMD Radeon Pro 5300M's, sample `i` at `i`.
    pub(crate) const METAL_DEFAULTS: [(u32, &[[f32; 2]]); 4] = [
        (1, &[[0.5, 0.5]]),
        (2, &[[0.75, 0.75], [0.25, 0.25]]),
        (
            4,
            &[
                [0.375, 0.125],
                [0.875, 0.375],
                [0.125, 0.625],
                [0.625, 0.875],
            ],
        ),
        // An AMD Radeon Pro 5300M's, macOS 26.7.1: the oracle, an Apple M3 Max, renders no 8
        // samples.
        (
            8,
            &[
                [0.5625, 0.3125],
                [0.4375, 0.6875],
                [0.8125, 0.5625],
                [0.3125, 0.1875],
                [0.1875, 0.8125],
                [0.0625, 0.4375],
                [0.6875, 0.9375],
                [0.9375, 0.0625],
            ],
        ),
    ];

    /// The standard locations the runtime answers Metal's default positions with are Metal's own,
    /// bit for bit, at each count Metal renders.
    #[test]
    fn the_default_positions_are_metal_s_at_each_count_it_renders() {
        for (count, metal) in METAL_DEFAULTS {
            let ours = crate::positions::standard(count).expect("a standard table");
            let bits = |table: &[[f32; 2]]| -> Vec<[u32; 2]> {
                table
                    .iter()
                    .map(|&[x, y]| [x.to_bits(), y.to_bits()])
                    .collect()
            };
            assert_eq!(bits(ours), bits(metal), "{count} samples");
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, state, Buffers, SIDE,
    };
    use crate::tests::skips::skipped;
    use crate::{
        ColorAttachmentDescriptor, CompareFunction, CullMode, DepthStencilDescriptor, Device,
        DrawKind, Error, FunctionDescriptor, Gap, LoadAction, PassCut, PixelFormat, PrimitiveType,
        Refusal, Region, RenderCommandEncoder, RenderPassKind, RenderPipelineDescriptor,
        SamplePosition, SamplePositionsKind, ScissorRect, StageSource, StorageMode, StoreAction,
        Texture, TextureDescriptor, TextureType, TextureUsage, Viewport,
    };
    use ash::vk;
    use metal2vulkan_devtools::engine_dir;

    /// The device's `VK_EXT_sample_locations` properties, where it lists the extension, printed:
    /// its sample counts, grid, coordinate range, sub-pixel bits and variable locations.
    fn properties(
        name: &str,
        device: &Device,
    ) -> Option<vk::PhysicalDeviceSampleLocationsPropertiesEXT<'static>> {
        let raw = device.raw();
        // SAFETY: the physical device is the instance's.
        let listed =
            unsafe { (raw.instance).enumerate_device_extension_properties(raw.physical_device) }
                .expect("the device's extensions");
        let lists = listed
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::sample_locations::NAME));
        if !lists {
            println!("{name}: VK_EXT_sample_locations not listed");
            return None;
        }
        let mut locations = vk::PhysicalDeviceSampleLocationsPropertiesEXT::default();
        {
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut locations);
            // SAFETY: as above; the device lists the extension, which defines the structure.
            unsafe {
                (raw.instance).get_physical_device_properties2(raw.physical_device, &mut properties)
            };
        }
        let l = &locations;
        println!(
            "{name}: VK_EXT_sample_locations sampleLocationSampleCounts {:#x}, \
             maxSampleLocationGridSize {}x{}, sampleLocationCoordinateRange [{}, {}], \
             sampleLocationSubPixelBits {}, variableSampleLocations {}",
            l.sample_location_sample_counts.as_raw(),
            l.max_sample_location_grid_size.width,
            l.max_sample_location_grid_size.height,
            l.sample_location_coordinate_range[0],
            l.sample_location_coordinate_range[1],
            l.sample_location_sub_pixel_bits,
            l.variable_sample_locations,
        );
        Some(locations)
    }

    /// The device's answer, printed, held to its properties: yes exactly where it lists the
    /// extension with locations at each count above 1 it renders (`supportsTextureSampleCount:`),
    /// a grid of at least 1 x 1, every sixteenth from 0 to 15/16, and variable locations.
    fn answer(name: &str, device: &Device) -> bool {
        let answer = device.programmable_sample_positions_supported();
        println!("{name}: programmableSamplePositionsSupported {answer}");
        let held = properties(name, device).is_some_and(|l| {
            let [low, high] = l.sample_location_coordinate_range;
            let grid = l.max_sample_location_grid_size;
            let counts = l.sample_location_sample_counts.as_raw();
            (2..=64)
                .filter(|&count| device.supports_texture_sample_count(count))
                .all(|count| counts & count != 0)
                && grid.width >= 1
                && grid.height >= 1
                && low <= 0.0
                && high >= 0.9375
                && l.sample_location_sub_pixel_bits >= 4
                && l.variable_sample_locations == vk::TRUE
        });
        assert_eq!(answer, held, "{name}: the answer and the properties");
        answer
    }

    /// Four positions at `(x, 0.5)`.
    fn four(x: f32) -> Vec<SamplePosition> {
        vec![SamplePosition::new(x, 0.5); 4]
    }

    /// Metal's default positions of 4 samples, Vulkan's standard locations.
    fn defaults() -> Vec<SamplePosition> {
        [
            [0.375, 0.125],
            [0.875, 0.375],
            [0.125, 0.625],
            [0.625, 0.875],
        ]
        .map(|[x, y]| SamplePosition::new(x, y))
        .to_vec()
    }

    /// The pass's cases: a name, the edge's x in the target's pixels (column 4 spans 4 to 5), the
    /// positions, and the samples of column 4 they cover.
    fn cases() -> Vec<(&'static str, f32, Vec<SamplePosition>, u32)> {
        let middle = 4.5;
        vec![
            ("Metal's defaults", middle, Vec::new(), 2),
            ("Metal's defaults, set", middle, defaults(), 2),
            ("four at 0.25", middle, four(0.25), 4),
            ("four at 0.75", middle, four(0.75), 0),
            (
                "one at 0.25, three at 0.75",
                middle,
                [
                    vec![SamplePosition::new(0.25, 0.5)],
                    four(0.75)[..3].to_vec(),
                ]
                .concat(),
                1,
            ),
            // A tie rounds up to 9/16, right of an edge at 17/32.
            ("four at 0.53125", 4.0 + 17.0 / 32.0, four(0.53125), 0),
            // 0.97 is taken to 15/16, left of an edge at 31/32.
            ("four at 0.97", 4.0 + 31.0 / 32.0, four(0.97), 4),
            // Samples 2 and 3 at the pixel's corner, left of an edge a sixteenth in.
            ("two at 0.75", 4.0 + 1.0 / 16.0, four(0.75)[..2].to_vec(), 2),
        ]
    }

    /// A 2D texture of `format`, `SIDE` a side, of `samples` samples, for rendering alone.
    fn target(device: &Device, format: PixelFormat, samples: u32) -> Texture {
        let kind = match samples {
            1 => TextureType::Type2D,
            _ => TextureType::Type2DMultisample,
        };
        let mut d = TextureDescriptor::new(kind, format, SIDE, SIDE);
        d.sample_count = samples;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = match samples {
            1 => StorageMode::Shared,
            _ => StorageMode::Private,
        };
        (device.new_texture_for_views(&d)).expect("a target")
    }

    /// A 2D `RGBA8Unorm` texture `SIDE` a side of `samples` samples, for rendering alone.
    fn color(device: &Device, samples: u32) -> Texture {
        target(device, PixelFormat::RGBA8Unorm, samples)
    }

    /// The red channel of row 0 of `texture`, `SIDE` texels.
    fn reds(texture: &Texture) -> Vec<u8> {
        let row = SIDE as usize * 4;
        texels(texture)[..row]
            .chunks(4)
            .map(|texel| texel[0])
            .collect()
    }

    /// Every RGBA8 byte of `texture`, `SIDE` texels a side.
    fn texels(texture: &Texture) -> Vec<u8> {
        let row = SIDE as usize * 4;
        let mut bytes = vec![0xee; row * SIDE as usize];
        let region = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        let len = bytes.len() as u64;
        (texture.get_bytes(&mut bytes, row as u64, len, region, 0, 0)).expect("get_bytes");
        bytes
    }

    /// The counts asked for: those Metal renders, and others it ends the process for.
    const COUNTS: [u32; 11] = [0, 1, 2, 3, 4, 5, 8, 16, 17, 32, 33];

    /// On every device, `getDefaultSamplePositions:count:` at each count: Metal's positions where
    /// the device renders the count, and `Refusal::DefaultSamplePositions` where it does not, where
    /// plain Metal ends the process; and a pass of that count that sets them, under a white
    /// triangle whose slanted edge crosses the target's pixels, resolves to the same bytes as one
    /// that sets none.
    #[test]
    fn every_device_answers_metal_s_default_positions_and_a_pass_set_to_them_is_one_set_to_none() {
        let library = examples();
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let colors = buffers.of(&device, &floats(&[1.0; 12]));
            // A slanted edge from x 2.3 at the top to x 5.6 at the bottom, in pixels.
            let at = |pixels: f32| pixels / SIDE as f32 * 2.0 - 1.0;
            let corners = buffers.of(&device, &floats(&[at(2.3), -1.0, at(5.6), 1.0, -3.0, 0.0]));
            let queue = device.new_command_queue(1).expect("a queue");
            for count in COUNTS {
                let what = format!("{name}: {count} samples");
                let answered = device.default_sample_positions(count);
                if !device.supports_texture_sample_count(count) {
                    match answered {
                        Err(Error::Refused(Refusal::DefaultSamplePositions { count: c }))
                            if c == count => {}
                        other => panic!("{what}: refused, as Metal ends the process: {other:?}"),
                    }
                    continue;
                }
                let positions = answered.unwrap_or_else(|error| panic!("{what}: {error}"));
                println!("{what}: default positions {positions:?}");
                let metal = super::placed::METAL_DEFAULTS
                    .iter()
                    .find(|(n, _)| *n == count)
                    .map(|(_, table)| table.iter().map(|&[x, y]| SamplePosition::new(x, y)))
                    .unwrap_or_else(|| panic!("{what}: a count Metal renders"));
                assert_eq!(
                    positions,
                    metal.collect::<Vec<_>>(),
                    "{what}: Metal's positions"
                );
                let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
                d.raster_sample_count = count;
                let pipeline = state(&what, &device, &d);
                let render = |set: Vec<SamplePosition>| {
                    let samples = color(&device, count);
                    let resolved = color(&device, 1);
                    let mut p = pass(&samples, None);
                    if count > 1 {
                        let c = &mut p.color_attachments[0];
                        c.store_action = StoreAction::MultisampleResolve;
                        c.resolve_texture = Some(resolved.clone());
                    }
                    p.sample_positions = set;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    draw(encoder.set_render_pipeline_state(&pipeline));
                    encoder.set_cull_mode(CullMode::None);
                    draw(encoder.set_vertex_buffer(Some(&corners), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(&what, &command_buffer);
                    texels(if count > 1 { &resolved } else { &samples })
                };
                let none = render(Vec::new());
                let set = render(positions);
                let edge: Vec<u8> = none.chunks(4).map(|texel| texel[0]).collect();
                println!("{what}: reds with none set {edge:?}");
                assert!(
                    edge.iter().any(|&r| r != 0 && r != 255) || count == 1,
                    "{what}: the edge crosses a pixel's samples"
                );
                assert_eq!(set, none, "{what}: set to the defaults, as set to none");
            }
        });
    }

    /// A pass of 4 samples that keeps and resolves its colour, its rendering ended twice between
    /// its three draws by memory barriers after draws that wrote memory, resolves to the bytes of
    /// the same draws in a rendering left whole: at positions of the pass's own, on a device that
    /// answers yes, and with a depth attachment the pass does not keep, whose depths of the draws
    /// before each interruption hide the draws after it. The draw behind an interruption finds
    /// every state set before it. Two memory barriers in a row end one rendering.
    #[test]
    fn every_device_resolves_a_pass_interrupted_twice_as_one_left_whole() {
        use crate::tests::transient_resolve::{storing, STORED};
        let library = examples();
        let format = PixelFormat::RGBA8Unorm;
        let storing = storing(format);
        let mut plain = descriptor(&library, "colored_fragment", format);
        plain.raster_sample_count = 4;
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            // Three triangles that overlap, no edge of them along a row or a column.
            let corners = buffers.of(
                &device,
                &floats(&[
                    -1.0, -0.9, 0.55, -0.8, -0.7, 0.95, -0.3, -0.95, 0.97, 0.1, -0.6, 0.9, 0.9,
                    0.93, -0.93, 0.2, 0.3, -0.97,
                ]),
            );
            let primaries = [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ];
            let colors = buffers.of(
                &device,
                &floats(&primaries.map(|c| [c; 3].concat()).concat()),
            );
            let out = buffers.of(&device, &STORED);
            let queue = device.new_command_queue(1).expect("a queue");
            let positions = [[0.1, 0.2], [0.9, 0.35], [0.4, 0.6], [0.7, 0.9]]
                .map(|[x, y]| SamplePosition::new(x, y));
            for depth in [false, true] {
                let what = match depth {
                    false => format!("{name}: positions of its own"),
                    true => format!("{name}: a depth attachment not kept"),
                };
                if !depth && !answer(name, &device) {
                    skipped(&what, "no custom positions");
                    continue;
                }
                let float = PixelFormat::Depth32Float;
                let [plain, storing] = [&plain, &storing].map(|d| {
                    let mut d = d.clone();
                    d.depth_format = depth.then_some(float);
                    state(&what, &device, &d)
                });
                let mut test = DepthStencilDescriptor::default();
                test.depth_compare_function = CompareFunction::Less;
                test.depth_write_enabled = true;
                let test = device.new_depth_stencil_state(&test);
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                let render = |interrupted: bool| {
                    let resolved = color(&device, 1);
                    let mut p = pass(&color(&device, 4), None);
                    let c = &mut p.color_attachments[0];
                    c.store_action = StoreAction::StoreAndMultisampleResolve;
                    c.resolve_texture = Some(resolved.clone());
                    if depth {
                        let z = &mut p.depth_attachment;
                        z.texture = Some(target(&device, float, 4));
                        z.load_action = LoadAction::Clear;
                        z.clear_depth = 1.0;
                        z.store_action = StoreAction::DontCare;
                    } else {
                        p.sample_positions = positions.to_vec();
                    }
                    let before = device.counters().metrics().rendering_interrupts;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut e = (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    e.set_cull_mode(CullMode::None);
                    if depth {
                        ok(e.set_depth_stencil_state(Some(&test)));
                    }
                    let store = |e: &mut RenderCommandEncoder| {
                        if interrupted {
                            ok(e.set_render_pipeline_state(&storing));
                            ok(e.set_vertex_buffer(Some(&out), 0, 0));
                            ok(e.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0));
                        }
                        ok(e.set_render_pipeline_state(&plain));
                        ok(e.set_vertex_buffer(Some(&corners), 0, 0));
                        ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                    };
                    let barrier = |e: &mut RenderCommandEncoder| {
                        if interrupted {
                            ok(e.memory_barrier());
                        }
                    };
                    let draw = |e: &mut RenderCommandEncoder, first| {
                        ok(e.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
                    };
                    let near = |e: &mut RenderCommandEncoder, z| {
                        let side = f64::from(SIDE);
                        ok(e.set_viewport(Viewport {
                            origin_x: 0.0,
                            origin_y: 0.0,
                            width: side,
                            height: side,
                            znear: z,
                            zfar: z,
                        }));
                    };
                    store(&mut e);
                    near(&mut e, 0.25);
                    draw(&mut e, 0);
                    // The next draw is behind both, at the first one's state but the depth.
                    near(&mut e, 0.75);
                    barrier(&mut e);
                    barrier(&mut e);
                    draw(&mut e, 3);
                    store(&mut e);
                    near(&mut e, 0.5);
                    barrier(&mut e);
                    draw(&mut e, 6);
                    e.end_encoding();
                    let interrupts = command_buffer.metrics_for_test().rendering_interrupts;
                    let interrupted = interrupts - before;
                    ran(&what, &command_buffer);
                    (texels(&resolved), interrupted)
                };
                let (whole, none) = render(false);
                let (cut, twice) = render(true);
                assert_eq!([none, twice], [0, 2], "{what}: the interruptions");
                assert!(
                    whole.iter().any(|&channel| channel != 0 && channel != 255),
                    "{what}: an edge crosses a pixel's samples"
                );
                assert_eq!(cut, whole, "{what}: interrupted twice, and left whole");
                println!("{what}: interrupted twice, resolved as left whole");
            }
        });
    }

    /// The module's coverage at each case's positions, on each device that answers yes.
    #[test]
    fn every_device_rasterizes_a_pass_at_its_sample_positions() {
        let library = examples();
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            if !answer(name, &device) {
                skipped(name, "no custom positions");
                return;
            }
            let four_state = state(name, &device, &d);
            let samples = color(&device, 4);
            let resolved = color(&device, 1);
            let mut buffers = Buffers::new(&device);
            let colors = buffers.of(&device, &floats(&[1.0; 12]));
            let queue = device.new_command_queue(1).expect("a queue");
            for (case, edge, positions, covered) in cases() {
                let what = format!("{name}: {case}");
                let mut p = pass(&samples, None);
                let c = &mut p.color_attachments[0];
                c.store_action = StoreAction::MultisampleResolve;
                c.resolve_texture = Some(resolved.clone());
                p.sample_positions = positions;
                // What lies left of `edge` pixels, in clip space.
                let x = edge / SIDE as f32 * 2.0 - 1.0;
                let corners = buffers.of(&device, &floats(&[x, -3.0, x, 3.0, -3.0, 0.0]));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let draw =
                    |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                draw(encoder.set_render_pipeline_state(&four_state));
                encoder.set_cull_mode(CullMode::None);
                draw(encoder.set_vertex_buffer(Some(&corners), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let got = reds(&resolved);
                println!("{what}: row 0 reds {got:?}");
                let want = (covered * 255) as f32 / 4.0;
                assert!(
                    (f32::from(got[4]) - want).abs() <= 1.0,
                    "{what}: column 4 covers {covered} of 4 samples, {want} within a code, got {}",
                    got[4]
                );
                assert!(
                    got[..4].iter().all(|&r| r == 255),
                    "{what}: left of it {got:?}"
                );
                assert!(
                    got[5..].iter().all(|&r| r == 0),
                    "{what}: right of it {got:?}"
                );
            }
        });
    }

    /// `get_sample_position()` in a pass of each count, at the default positions and at a pass's
    /// own, against Metal's answers (the module's docs).
    #[test]
    fn every_device_answers_a_fragment_where_its_pass_s_samples_lie() {
        let library = library(&engine_dir().join("sample_position_reads.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("sample_position_vertex"));
        d.fragment = Some(function("sample_position_reads"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        // What the M3 Max answers for positions off Metal's grid, set in a pass of 2 and of 4.
        type Pairs = &'static [[f32; 2]];
        let two: [(Pairs, Pairs); 2] = [
            (&[[0.53, 0.97], [0.55, 0.99]], &[[0.5, 1.0], [0.5625, 1.0]]),
            (
                &[[0.99, 0.97], [0.01, 0.53125]],
                &[[1.0, 1.0], [0.0, 0.5625]],
            ),
        ];
        let four: [(Pairs, Pairs); 2] = [
            (
                &[[0.53, 0.97], [0.55, 0.99], [0.53125, 0.01], [0.97, 0.03125]],
                &[[0.5, 1.0], [0.5625, 1.0], [0.5625, 0.0], [1.0, 0.0625]],
            ),
            (
                &[[0.99, 0.97], [0.01, 0.53125], [0.03125, 0.55], [0.3, 0.53]],
                &[[1.0, 1.0], [0.0, 0.5625], [0.0625, 0.5625], [0.3125, 0.5]],
            ),
        ];
        each_device(|name, _, device| {
            // A pass's two command buffers are open at once.
            let queue = device.new_command_queue(2).expect("a queue");
            let mut buffers = Buffers::new(&device);
            for (count, defaults) in super::placed::METAL_DEFAULTS {
                if !device.supports_texture_sample_count(count) {
                    println!("{name}: {count} samples not rendered");
                    continue;
                }
                let own = match count {
                    2 => &two[..],
                    4 => &four[..],
                    _ => &[],
                };
                let own = match device.programmable_sample_positions_supported() {
                    true => own,
                    false => &[],
                };
                let mut d = d.clone();
                d.raster_sample_count = count;
                let state = state(name, &device, &d);
                let samples = color(&device, count);
                let asked = buffers.of(&device, &count.to_le_bytes());
                let mut passes: Vec<(Pairs, Pairs)> = vec![(&[], defaults)];
                passes.extend(own);
                passes.push((&[], defaults));
                let mut command_buffer = queue.command_buffer().expect("a command buffer");
                let written: Vec<_> = (passes.iter())
                    .map(|&(positions, _)| {
                        let answers = [0; 2].map(|_| buffers.of(&device, &[0xee; 72]));
                        let mut p = pass(&samples, None);
                        p.sample_positions = (positions.iter())
                            .map(|&[x, y]| SamplePosition::new(x, y))
                            .collect();
                        let mut encoder = (command_buffer.render_command_encoder(&p))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
                        ok(encoder.set_render_pipeline_state(&state));
                        encoder.set_cull_mode(CullMode::None);
                        // One pixel of the target, so one fragment writes.
                        encoder.set_scissor_rect(ScissorRect {
                            x: 0,
                            y: 0,
                            width: 1,
                            height: 1,
                        });
                        ok(encoder.set_fragment_buffer(Some(&answers[0]), 0, 0));
                        ok(encoder.set_fragment_buffer(Some(&asked), 0, 1));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        // The rest of the pass in another command buffer, at the same positions.
                        let next = queue.command_buffer().expect("a command buffer");
                        let cut = encoder.continue_in(&next);
                        assert_eq!(cut.map_err(|e| e.to_string()), Ok(PassCut::Cut), "{name}");
                        ok(command_buffer.commit());
                        command_buffer = next;
                        ok(encoder.set_fragment_buffer(Some(&answers[1]), 0, 0));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        encoder.end_encoding();
                        answers
                    })
                    .collect();
                ran(name, &command_buffer);
                let pieces = (passes.into_iter().zip(&written))
                    .flat_map(|(pass, answers)| answers.iter().enumerate().map(move |a| (pass, a)));
                for ((positions, want), (piece, answers)) in pieces {
                    let what = format!("{name}: {count} samples at {positions:?}, piece {piece}");
                    let contents = answers.contents().expect("a Shared buffer");
                    let mut got = [[0.0f32; 2]; 9];
                    // SAFETY: the buffer holds 72 bytes and the GPU work on it is complete.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            contents.as_ptr(),
                            got.as_mut_ptr().cast::<u8>(),
                            72,
                        );
                    }
                    assert_eq!(&got[..want.len()], want, "{what}");
                    if count > 1 {
                        assert_eq!(got[8], want[1], "{what}: sample 1 by a constant");
                    }
                }
            }
        });
    }

    /// What a call answered: taken, refused, or not built.
    #[derive(Debug, PartialEq)]
    enum Outcome {
        Taken,
        Refused(Refusal),
        Gap(Gap),
    }

    /// `result` as an [`Outcome`]; any other error fails `what`.
    fn outcome(what: &str, result: Result<(), Error>) -> Outcome {
        match result {
            Ok(()) => Outcome::Taken,
            Err(Error::Refused(refusal)) => Outcome::Refused(refusal),
            Err(Error::Unsupported(gap)) => Outcome::Gap(gap),
            Err(other) => panic!("{what}: {other}"),
        }
    }

    /// The refusal of `count` positions in a pass of `samples` samples, of `kind`.
    fn refused(kind: SamplePositionsKind, count: u32, samples: u32) -> Outcome {
        Outcome::Refused(Refusal::SamplePositions {
            kind,
            count,
            samples,
        })
    }

    /// The pass of `positions` over `texture`, with `depth` as its depth attachment, begun and
    /// ended on `queue`, and its command buffer run where it began.
    fn begin(
        what: &str,
        queue: &crate::CommandQueue,
        (texture, depth): (&Texture, Option<&Texture>),
        positions: Vec<SamplePosition>,
    ) -> Outcome {
        let mut p = pass(texture, None);
        p.depth_attachment.texture = depth.cloned();
        p.sample_positions = positions;
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let begun = command_buffer.render_command_encoder(&p).map(|encoder| {
            encoder.end_encoding();
            ran(what, &command_buffer);
        });
        outcome(what, begun)
    }

    /// What each device refuses of a pass's positions, and what it takes.
    #[test]
    fn every_device_refuses_the_positions_metal_refuses() {
        each_device(|name, _, device| {
            let answer = answer(name, &device);
            let one = color(&device, 1);
            let four_samples = color(&device, 4);
            let queue = device.new_command_queue(1).expect("a queue");
            let nan = SamplePosition::new(f32::NAN, 0.5);
            let checks: Vec<(&str, &Texture, Vec<SamplePosition>, Outcome)> = vec![
                (
                    "five in a pass of four",
                    &four_samples,
                    vec![SamplePosition::new(0.25, 0.5); 5],
                    refused(SamplePositionsKind::Count, 5, 4),
                ),
                (
                    "x at 1",
                    &four_samples,
                    vec![SamplePosition::new(1.0, 0.5)],
                    refused(SamplePositionsKind::Coordinate, 1, 4),
                ),
                (
                    "y below 0",
                    &four_samples,
                    vec![SamplePosition::new(0.5, -0.0625)],
                    refused(SamplePositionsKind::Coordinate, 1, 4),
                ),
                (
                    "x NaN",
                    &four_samples,
                    vec![nan],
                    refused(SamplePositionsKind::Coordinate, 1, 4),
                ),
                (
                    "one off the centre in a pass of one",
                    &one,
                    vec![SamplePosition::new(0.25, 0.25)],
                    refused(SamplePositionsKind::OneSample, 1, 1),
                ),
                (
                    "the centre in a pass of one",
                    &one,
                    vec![SamplePosition::new(0.5, 0.5)],
                    Outcome::Taken,
                ),
                (
                    "Metal's defaults of four",
                    &four_samples,
                    defaults(),
                    Outcome::Taken,
                ),
                (
                    "four at 0.25",
                    &four_samples,
                    four(0.25),
                    match answer {
                        true => Outcome::Taken,
                        false => refused(SamplePositionsKind::Unsupported, 4, 4),
                    },
                ),
            ];
            for (case, texture, positions, want) in checks {
                let what = format!("{name}: {case}");
                let got = begin(&what, &queue, (texture, None), positions);
                println!("{what}: {got:?}");
                assert_eq!(got, want, "{what}");
            }
            if !answer {
                skipped(name, "no custom positions");
                return;
            }
            let depth = target(&device, PixelFormat::Depth32Float, 4);
            let what = format!("{name}: four at 0.25 beside a depth attachment");
            let got = begin(&what, &queue, (&four_samples, Some(&depth)), four(0.25));
            println!("{what}: {got:?}");
            let gap = Outcome::Gap(Gap::RenderPass {
                kind: RenderPassKind::SamplePositions,
            });
            assert_eq!(got, gap, "{what}");
            let what = format!("{name}: the defaults beside a depth attachment");
            let got = begin(&what, &queue, (&four_samples, Some(&depth)), defaults());
            println!("{what}: {got:?}");
            assert_eq!(got, Outcome::Taken, "{what}");
        });
    }

    /// A draw whose fragment function interpolates at a sample (`pm_sample_id`) in a pass at
    /// custom positions, on each device that answers yes: refused as a draw the runtime does not
    /// build, where the same draw in a pass at the default positions draws.
    #[test]
    fn a_draw_that_interpolates_at_a_sample_is_refused_at_custom_positions() {
        let library = library(&engine_dir().join("pull_model_interpolants.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("pm_place"));
        d.fragment = Some(function("pm_sample_id"));
        for slot in d.color_attachments.iter_mut().take(2) {
            *slot = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        }
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            if !answer(name, &device) {
                skipped(name, "no custom positions");
                return;
            }
            let needs = (device.core().translator.profile()).interpolation_function_needs();
            if !needs.is_empty() {
                skipped(
                    name,
                    format_args!("lacks {needs:?}, which pm_sample_id needs"),
                );
                return;
            }
            let state = (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: pm_sample_id: {error}"));
            let targets = [0, 1].map(|_| target(&device, PixelFormat::RGBA32Float, 4));
            let queue = device.new_command_queue(1).expect("a queue");
            let gap = Outcome::Gap(Gap::Draw {
                kind: DrawKind::SamplePositions,
            });
            for (case, positions, want) in [
                ("at the defaults", Vec::new(), Outcome::Taken),
                ("four at 0.25", four(0.25), gap),
            ] {
                let what = format!("{name}: pm_sample_id {case}");
                let mut p = pass(&targets[0], None);
                p.color_attachments[1].texture = Some(targets[1].clone());
                p.sample_positions = positions;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                (encoder.set_render_pipeline_state(&state))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let drawn = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let got = outcome(&what, drawn);
                println!("{what}: {got:?}");
                assert_eq!(got, want, "{what}");
            }
        });
    }
}
