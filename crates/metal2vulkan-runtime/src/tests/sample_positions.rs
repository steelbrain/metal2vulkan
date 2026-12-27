//! Programmable sample positions (`setSamplePositions:count:`).
//!
//! - Under a device cfg, on every device of the cfg's kind: the device's answer
//!   (`programmableSamplePositionsSupported`) is yes exactly where it lists
//!   `VK_EXT_sample_locations` with locations at every sample count above 1 it renders, a grid of
//!   at least 1 x 1, every sixteenth of a pixel from 0 to 15/16 and variable locations, and has
//!   unified image layouts; each device prints its answer and the extension's properties.
//! - On every device, the answer is one a program can plan by: where it is yes, a pass at positions
//!   of its own with a depth and a stencil attachment runs, and a second pass at the same positions
//!   finds each sample's depth and stencil as the first left them; where it is no, that pass, and
//!   the same without the two attachments, is refused for the answer.
//! - On every device: a pass is refused as Metal's validation stops it, with more positions than
//!   samples, a coordinate outside `[0, 1)` (1, below 0, NaN), or a position other than the
//!   centre in a pass of one sample; the default positions set, at 1 and at 4 samples, are taken
//!   as none. A device that answers no refuses four other positions; one that answers yes takes
//!   them, beside a depth attachment too, but beside one the pass resolves, which it does not
//!   build.
//! - On every device: a fragment function that interpolates at a sample reads its input at the
//!   sample's position in the pass, the default ones and the pass's own: a sample it names
//!   (`pm_sample`), and each covered sample of a function that loops over them
//!   (`cov_loop_varying`).
//! - On every device: `getDefaultSamplePositions:count:` answers Metal's positions at each count
//!   the device renders and refuses every other count, where plain Metal ends the process; a pass
//!   that sets the answered positions resolves to the same bytes as one that sets none.
//!
//! - On every device: `get_sample_position()` answers the pass's own positions in both halves of a
//!   pass cut in two (`RenderCommandEncoder::continue_in`).
//!
//! With no device, on every build:
//! - The answer's gates (`Locations::offered`): a device answers yes only where its
//!   `sampleLocationSampleCounts` hold every count above 1 it renders, each alone, its grid is 1 x
//!   1 or more, its coordinate range holds `[0, 15/16]`, its sub-pixel bits are 4 or more, its
//!   locations vary and it has unified image layouts; each one short of that answers no.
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
        let offered = |properties: &_, renders| Locations::offered(properties, renders, true);
        assert!(offered(&at_minimum(TWO | FOUR), renders));
        assert!(offered(
            &at_minimum(FOUR),
            vk::SampleCountFlags::TYPE_1 | FOUR
        ));
        // Each count above 1 is gated alone.
        assert!(!offered(&at_minimum(FOUR), renders));
        assert!(!offered(&at_minimum(TWO), renders));
        // Without unified image layouts no pass keeps its depth, whatever the properties.
        assert!(!Locations::offered(&at_minimum(TWO | FOUR), renders, false));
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
            assert!(!offered(&properties, renders), "property {at}");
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
                "four beside a depth attachment that does not take them",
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
        descriptor, examples, first_words, floats, library, pass, stage, state, texels_of, Buffers,
        SIDE,
    };
    use crate::tests::skips::skipped;
    use crate::{
        ColorAttachmentDescriptor, CompareFunction, CullMode, DepthStencilDescriptor, Device,
        Error, FunctionDescriptor, Gap, LoadAction, PassCut, PixelFormat, PrimitiveType, Refusal,
        Region, RenderCommandEncoder, RenderPassKind, RenderPipelineDescriptor, SamplePosition,
        SamplePositionsKind, ScissorRect, StageSource, StencilOperation, StorageMode, StoreAction,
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

    /// The device's answer, printed, held to its properties: yes exactly where it has unified image
    /// layouts and lists the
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
        let unified = device.core().capabilities.unified_layouts;
        println!("{name}: unified image layouts {unified}");
        assert_eq!(
            answer,
            held && unified,
            "{name}: the answer and the queries"
        );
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

    /// A 2D texture of `format`, `SIDE` a side, of `samples` samples, for rendering alone.
    fn target(device: &Device, format: PixelFormat, samples: u32) -> Texture {
        sized(device, format, samples, SIDE)
    }

    /// [`target`], `side` texels a side.
    fn sized(device: &Device, format: PixelFormat, samples: u32, side: u32) -> Texture {
        let kind = match samples {
            1 => TextureType::Type2D,
            _ => TextureType::Type2DMultisample,
        };
        let mut d = TextureDescriptor::new(kind, format, side, side);
        d.sample_count = samples;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = match samples {
            1 => StorageMode::Shared,
            _ => StorageMode::Private,
        };
        (device.new_texture_for_views(&d)).expect("a target")
    }

    /// A target of one pixel, of `format`, of `samples` samples.
    fn one_pixel(device: &Device, format: PixelFormat, samples: u32) -> Texture {
        sized(device, format, samples, 1)
    }

    /// A 2D `RGBA8Unorm` texture `SIDE` a side of `samples` samples, for rendering alone.
    fn color(device: &Device, samples: u32) -> Texture {
        target(device, PixelFormat::RGBA8Unorm, samples)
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

    /// Both halves of a pass of four samples cut in two answer `get_sample_position()` at the
    /// pass's own positions, on a device that takes none at the default ones. The conformance
    /// suite's `sample-position-reads-*` cases hold the answers of whole passes to Metal's.
    #[test]
    fn every_device_answers_both_halves_of_a_cut_pass_where_its_samples_lie() {
        let library = library(&engine_dir().join("sample_position_reads.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("sample_position_vertex"));
        d.fragment = Some(function("sample_position_reads"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The pass's two command buffers are open at once.
            let queue = device.new_command_queue(2).expect("a queue");
            let mut buffers = Buffers::new(&device);
            let state = state(name, &device, &d);
            let mut p = pass(&color(&device, 4), None);
            // Off Metal's grid, and what the M3 Max answers for them.
            let want = match device.programmable_sample_positions_supported() {
                true => {
                    p.sample_positions =
                        [[0.99, 0.97], [0.01, 0.53125], [0.03125, 0.55], [0.3, 0.53]]
                            .map(|[x, y]| SamplePosition::new(x, y))
                            .to_vec();
                    vec![[1.0, 1.0], [0.0, 0.5625], [0.0625, 0.5625], [0.3125, 0.5]]
                }
                false => defaults().iter().map(|p| [p.x, p.y]).collect(),
            };
            let answers = [0; 2].map(|_| buffers.of(&device, &[0xee; 72]));
            let count = buffers.of(&device, &4u32.to_le_bytes());
            let first = queue.command_buffer().expect("a command buffer");
            let mut encoder = (first.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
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
            ok(encoder.set_fragment_buffer(Some(&count), 0, 1));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            // The rest of the pass in another command buffer, at the same positions.
            let second = queue.command_buffer().expect("a command buffer");
            let cut = encoder.continue_in(&second);
            assert_eq!(cut.map_err(|e| e.to_string()), Ok(PassCut::Cut), "{name}");
            ok(first.commit());
            ok(encoder.set_fragment_buffer(Some(&answers[1]), 0, 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &second);
            for (piece, answers) in answers.iter().enumerate() {
                let got: Vec<f32> = (first_words(answers, 8).into_iter())
                    .map(f32::from_bits)
                    .collect();
                assert_eq!(got, want.concat(), "{name}: piece {piece}");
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
            let gap = || {
                Outcome::Gap(Gap::RenderPass {
                    kind: RenderPassKind::SamplePositions,
                })
            };
            assert_eq!(got, Outcome::Taken, "{what}");
            // No command names the positions a resolve of the depth reads.
            let resolved = target(&device, PixelFormat::Depth32Float, 1);
            let what = format!("{name}: four at 0.25 and a depth resolved");
            let mut p = pass(&four_samples, None);
            p.depth_attachment.texture = Some(depth.clone());
            p.depth_attachment.resolve_texture = Some(resolved);
            p.depth_attachment.store_action = StoreAction::MultisampleResolve;
            p.sample_positions = four(0.25);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let got = outcome(
                &what,
                (command_buffer.render_command_encoder(&p)).map(|e| e.end_encoding()),
            );
            ran(&what, &command_buffer);
            assert_eq!(got, gap(), "{what}");
            let what = format!("{name}: the defaults beside a depth attachment");
            let got = begin(&what, &queue, (&four_samples, Some(&depth)), defaults());
            println!("{what}: {got:?}");
            assert_eq!(got, Outcome::Taken, "{what}");
        });
    }

    /// The answer is one a program can plan by. A device that says yes runs a pass of four samples
    /// at positions of its own with a depth and a stencil attachment, and a second pass at the same
    /// positions finds each sample's depth, and each sample's stencil, as the first left them: red
    /// is drawn left of a slanted edge, then green over the whole target where the depth (or the
    /// stencil) says nothing was drawn, and the two passes resolve to the bytes of one pass that
    /// draws both, every texel's red and green one whole. A device that says no refuses that pass,
    /// and the same without the two attachments, and names the question.
    #[test]
    fn every_device_that_says_yes_keeps_the_depth_and_stencil_of_a_pass_at_its_own_positions() {
        let library = examples();
        let both = PixelFormat::Depth32FloatStencil8;
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        d.depth_format = Some(both);
        d.stencil_format = Some(both);
        each_device(|name, _, device| {
            let queue = device.new_command_queue(1).expect("a queue");
            let planned = |samples: &Texture, held: Option<&Texture>, load: LoadAction| {
                let mut p = pass(samples, None);
                p.color_attachments[0].load_action = load;
                p.color_attachments[0].store_action = StoreAction::Store;
                p.depth_attachment.texture = held.cloned();
                p.depth_attachment.load_action = load;
                p.depth_attachment.clear_depth = 1.0;
                p.depth_attachment.store_action = StoreAction::Store;
                p.stencil_attachment.texture = held.cloned();
                p.stencil_attachment.load_action = load;
                p.stencil_attachment.store_action = StoreAction::Store;
                p.sample_positions = own();
                p
            };
            let samples = color(&device, 4);
            let held = target(&device, both, 4);
            if !answer(name, &device) {
                for held in [None, Some(&held)] {
                    let p = planned(&samples, held, LoadAction::Clear);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let refusal = (command_buffer.render_command_encoder(&p))
                        .map(|encoder| encoder.end_encoding())
                        .expect_err("a pass at positions of its own");
                    let what = format!("{name}: beside a depth and a stencil {}", held.is_some());
                    println!("{what}: {refusal}");
                    assert!(
                        (refusal.to_string()).contains("programmableSamplePositionsSupported"),
                        "{what}: {refusal}"
                    );
                    let got = outcome(&what, Err(refusal));
                    let want = refused(SamplePositionsKind::Unsupported, 4, 4);
                    assert_eq!(got, want, "{what}");
                }
                return;
            }
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            // A slanted edge from x 2.3 at the top to x 5.6 at the bottom, in pixels; and a
            // triangle over the whole target.
            let at = |pixels: f32| pixels / SIDE as f32 * 2.0 - 1.0;
            let left = buffers.of(&device, &floats(&[at(2.3), -1.0, at(5.6), 1.0, -9.0, 0.0]));
            let whole = buffers.of(&device, &floats(&[-1.0, -3.0, -1.0, 3.0, 9.0, 0.0]));
            let red = buffers.of(&device, &floats(&[[1.0, 0.0, 0.0, 1.0]; 3].concat()));
            let green = buffers.of(&device, &floats(&[[0.0, 1.0, 0.0, 1.0]; 3].concat()));
            let mut kept = Vec::new();
            for by_stencil in [false, true] {
                // Drawn first, at reference 1; and drawn where nothing was, at reference 0.
                let tests = [true, false].map(|first| {
                    let mut test = DepthStencilDescriptor::default();
                    test.depth_write_enabled = first;
                    test.depth_compare_function = match first || by_stencil {
                        true => CompareFunction::Always,
                        false => CompareFunction::Less,
                    };
                    for face in [&mut test.front_face_stencil, &mut test.back_face_stencil] {
                        face.stencil_compare_function = match first || !by_stencil {
                            true => CompareFunction::Always,
                            false => CompareFunction::Equal,
                        };
                        if first {
                            face.depth_stencil_pass_operation = StencilOperation::Replace;
                        }
                    }
                    device.new_depth_stencil_state(&test)
                });
                for passes in [1, 2] {
                    let what = format!("{name}: by stencil {by_stencil}, in {passes} passes");
                    let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    let samples = color(&device, 4);
                    let held = target(&device, both, 4);
                    let resolved = color(&device, 1);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let draw = |encoder: &mut RenderCommandEncoder, first: bool| {
                        ok(encoder.set_render_pipeline_state(&state));
                        encoder.set_cull_mode(CullMode::None);
                        ok(encoder.set_depth_stencil_state(Some(&tests[usize::from(!first)])));
                        encoder.set_stencil_reference_value(u32::from(first));
                        let (corners, colors) = match first {
                            true => (&left, &red),
                            false => (&whole, &green),
                        };
                        ok(encoder.set_vertex_buffer(Some(corners), 0, 0));
                        ok(encoder.set_vertex_buffer(Some(colors), 0, 1));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    };
                    for at in 0..passes {
                        let load = match at {
                            0 => LoadAction::Clear,
                            _ => LoadAction::Load,
                        };
                        let mut p = planned(&samples, Some(&held), load);
                        if at + 1 == passes {
                            let c = &mut p.color_attachments[0];
                            c.store_action = StoreAction::MultisampleResolve;
                            c.resolve_texture = Some(resolved.clone());
                        }
                        let mut encoder = (command_buffer.render_command_encoder(&p))
                            .unwrap_or_else(|error| panic!("{what}: {error}"));
                        if at == 0 {
                            draw(&mut encoder, true);
                        }
                        if at + 1 == passes {
                            draw(&mut encoder, false);
                        }
                        encoder.end_encoding();
                    }
                    ran(&what, &command_buffer);
                    let texels = texels(&resolved);
                    let reds: Vec<u8> = texels.chunks(4).map(|texel| texel[0]).collect();
                    println!("{what}: reds {reds:?}");
                    assert!(
                        reds.iter().any(|&red| red != 0 && red != 255),
                        "{what}: the edge crosses a pixel's samples"
                    );
                    for (at, texel) in texels.chunks(4).enumerate() {
                        let sum = u32::from(texel[0]) + u32::from(texel[1]);
                        assert!((254..=256).contains(&sum), "{what}: texel {at}: {texel:?}");
                    }
                    kept.push((what, texels));
                }
            }
            for (what, texels) in &kept {
                assert_eq!(*texels, kept[0].1, "{what}, against {}", kept[0].0);
            }
        });
    }

    /// Four samples of one pixel at positions of a pass's own, no two alike, each on Metal's grid.
    fn own() -> Vec<SamplePosition> {
        [[0.25, 0.5], [0.75, 0.25], [0.0, 0.9375], [0.5, 0.0]]
            .map(|[x, y]| SamplePosition::new(x, y))
            .to_vec()
    }

    /// `positions` in sixteenths of a pixel, `y` downward.
    fn sixteenths(positions: &[SamplePosition]) -> Vec<[f32; 2]> {
        positions.iter().map(|p| [p.x * 16.0, p.y * 16.0]).collect()
    }

    /// Whether a fragment function may interpolate at a sample on the device `name`, which draws
    /// none else.
    fn interpolates(name: &str, device: &Device) -> bool {
        let needs = (device.core().translator.profile()).interpolation_function_needs();
        if !needs.is_empty() {
            skipped(name, format_args!("lacks {needs:?}, for interpolation"));
        }
        needs.is_empty()
    }

    /// The positions a pass is drawn at: none set, Metal's own, and, on a device that takes them,
    /// four of the pass's.
    fn drawn_at(name: &str, device: &Device) -> Vec<(&'static str, Vec<SamplePosition>)> {
        let mut sets = vec![("the defaults", Vec::new())];
        match answer(name, device) {
            true => sets.push(("the pass's own", own())),
            false => skipped(name, "no custom positions"),
        }
        sets
    }

    /// A sample a fragment function names (`pm_sample`): with a perspective input and one without,
    /// each the pixel's place in sixteenths across a target of one pixel, sample `i` of four reads
    /// the place the pass puts sample `i` at, an index past the four that of `i mod 4`. Every
    /// sample of the pixel is covered and writes the same value, so the pass resolves to it. The
    /// draw interpolates linearly, so each is within a 256th of a pixel.
    #[test]
    fn every_device_interpolates_at_a_sample_where_the_pass_puts_it() {
        let library = library(&engine_dir().join("pull_model_interpolants.ll"));
        let mut d = RenderPipelineDescriptor::new(stage(&library, "pm_place"));
        d.fragment = Some(stage(&library, "pm_sample"));
        for slot in d.color_attachments.iter_mut().take(2) {
            *slot = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        }
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            if !interpolates(name, &device) {
                return;
            }
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            // A triangle over the pixel, whose value is the place in the pixel in sixteenths.
            let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
            let at = corners.map(|[x, y]| [x, y, 0.5, 1.0]).concat();
            let values = corners.map(|[x, y]| [(x + 1.0) * 8.0, (1.0 - y) * 8.0, 0.0, 1.0]);
            let at = buffers.of(&device, &floats(&at));
            let values = buffers.of(&device, &floats(&values.concat()));
            let queue = device.new_command_queue(1).expect("a queue");
            let format = PixelFormat::RGBA32Float;
            for (set, positions) in drawn_at(name, &device) {
                let places = match positions.is_empty() {
                    true => sixteenths(&defaults()),
                    false => sixteenths(&positions),
                };
                for index in [0u32, 1, 2, 3, 6] {
                    let what = format!("{name}: sample {index} at {set}");
                    let sample = buffers.of(&device, &index.to_le_bytes());
                    let sides = [0, 1]
                        .map(|_| [one_pixel(&device, format, 4), one_pixel(&device, format, 1)]);
                    let mut p = pass(&sides[0][0], None);
                    for (c, [samples, resolved]) in p.color_attachments.iter_mut().zip(&sides) {
                        c.texture = Some(samples.clone());
                        c.load_action = LoadAction::Clear;
                        c.store_action = StoreAction::MultisampleResolve;
                        c.resolve_texture = Some(resolved.clone());
                    }
                    p.sample_positions = positions.clone();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&p))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                    ok(encoder.set_render_pipeline_state(&state));
                    ok(encoder.set_vertex_buffer(Some(&at), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&values), 0, 1));
                    ok(encoder.set_fragment_buffer(Some(&sample), 0, 0));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(&what, &command_buffer);
                    for (form, [_, resolved]) in ["perspective", "linear"].iter().zip(&sides) {
                        let bytes = texels_of(resolved, 0, 0, 16);
                        let read = |at: usize| {
                            f32::from_le_bytes([
                                bytes[at],
                                bytes[at + 1],
                                bytes[at + 2],
                                bytes[at + 3],
                            ])
                        };
                        let (got, want) = ([read(0), read(4)], places[index as usize % 4]);
                        println!("{what}, {form}: {got:?}");
                        assert!(
                            got.iter()
                                .zip(want)
                                .all(|(g, w)| (g - w).abs() <= 1.0 / 16.0),
                            "{what}, {form}: read at {got:?}, the sample at {want:?} sixteenths"
                        );
                    }
                }
            }
        });
    }

    /// Each covered sample of a function that loops over them (`cov_loop_varying`, which reads the
    /// coverage beside a sample-qualified input): over one pixel of four samples, the input is the
    /// pixel's place, and the word of sample `i` holds the place the pass puts it at, in
    /// sixteenths, beside a coverage that holds the sample: a rasterizer may split the coverage of
    /// a triangle it clips (`PrecisionNote::ClippedCoverageSplit`).
    #[test]
    fn every_device_loops_over_the_samples_where_the_pass_puts_them() {
        let library = library(&engine_dir().join("coverage_loop.ll"));
        let mut d = RenderPipelineDescriptor::new(stage(&library, "cov_cover_uv"));
        d.fragment = Some(stage(&library, "cov_loop_varying"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.raster_sample_count = 4;
        each_device(|name, _, device| {
            if !interpolates(name, &device) {
                return;
            }
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let queue = device.new_command_queue(1).expect("a queue");
            for (set, positions) in drawn_at(name, &device) {
                let what = format!("{name}: the samples at {set}");
                let words = buffers.of(&device, &[0; 16]);
                let samples = one_pixel(&device, PixelFormat::RGBA8Unorm, 4);
                let mut p = pass(&samples, None);
                p.sample_positions = positions.clone();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_fragment_buffer(Some(&words), 0, 0));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let places = match positions.is_empty() {
                    true => sixteenths(&defaults()),
                    false => sixteenths(&positions),
                };
                // The function's `y` rises from the pixel's bottom.
                let want: Vec<u32> = (places.iter())
                    .map(|[x, y]| *x as u32 | (16 - *y as u32) << 8 | 1 << 24)
                    .collect();
                let got = first_words(&words, 4);
                println!("{what}: {got:x?}");
                for (sample, (got, want)) in got.iter().zip(want).enumerate() {
                    assert_eq!(got & !(0xf << 16), want, "{what}: sample {sample}: {got:x}");
                    assert_ne!(
                        (got >> 16) & (1 << sample),
                        0,
                        "{what}: sample {sample}: {got:x}"
                    );
                }
            }
        });
    }
}
