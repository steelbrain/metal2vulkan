//! Programmable sample positions (`setSamplePositions:count:`).
//!
//! - Under a device cfg, on every device of the cfg's kind that offers them through
//!   `VK_EXT_sample_locations` (its `sampleLocationSampleCounts` holding 4, `variableSampleLocations`
//!   true): a white triangle covering what lies left of a vertical edge through column 4 of an 8 x
//!   8, 4-sample `RGBA8Unorm` target, resolved, covers that column's samples where the pass's
//!   positions put them, as the conformance suite's `sample_positions` rows measured Metal on an
//!   Apple M4: Metal's default positions cover 2 of 4 against an edge at the column's middle, four
//!   positions at x 0.25 cover 4, at x 0.75 none, and one at 0.25 with three at 0.75 cover 1; a
//!   coordinate is taken to the nearest sixteenth of a pixel, a tie up (0.53125 to 0.5625), and
//!   to at most 15/16 (0.97); two positions in the pass of four put samples 2 and 3 at the pixel's
//!   corner. The columns left of it are white and those right of it black. Each device prints
//!   its extension's properties.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, run, state, Buffers, SIDE,
    };
    use crate::{
        CullMode, Device, PixelFormat, PrimitiveType, Region, SamplePosition, StorageMode,
        StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use ash::vk;

    /// The device's `VK_EXT_sample_locations` properties, where it lists the extension, printed:
    /// its sample counts, grid, coordinate range, sub-pixel bits and variable locations.
    fn properties(name: &str, device: &Device) -> Option<(vk::SampleCountFlags, bool)> {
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
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut locations);
        // SAFETY: as above; the device lists the extension, which defines the structure.
        unsafe {
            (raw.instance).get_physical_device_properties2(raw.physical_device, &mut properties)
        };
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
        Some((
            l.sample_location_sample_counts,
            l.variable_sample_locations == vk::TRUE,
        ))
    }

    /// Whether the device offers custom positions for a pass of 4 samples: it lists the
    /// extension, its counts hold 4 and its locations may vary within a command buffer.
    fn offers_four(name: &str, device: &Device) -> bool {
        properties(name, device).is_some_and(|(counts, variable)| {
            counts.contains(vk::SampleCountFlags::TYPE_4) && variable
        })
    }

    /// Four positions at `(x, 0.5)`.
    fn four(x: f32) -> Vec<SamplePosition> {
        vec![SamplePosition::new(x, 0.5); 4]
    }

    /// The pass's cases: a name, the edge's x in the target's pixels (column 4 spans 4 to 5), the
    /// positions, and the samples of column 4 they cover.
    fn cases() -> Vec<(&'static str, f32, Vec<SamplePosition>, u32)> {
        let middle = 4.5;
        vec![
            ("Metal's defaults", middle, Vec::new(), 2),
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

    /// A 2D `RGBA8Unorm` texture `SIDE` a side of `samples` samples, for rendering alone.
    fn color(device: &Device, samples: u32) -> Texture {
        let kind = match samples {
            1 => TextureType::Type2D,
            _ => TextureType::Type2DMultisample,
        };
        let mut d = TextureDescriptor::new(kind, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.sample_count = samples;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = match samples {
            1 => StorageMode::Shared,
            _ => StorageMode::Private,
        };
        (device.new_texture_for_views(&d)).expect("a target")
    }

    /// The red channel of row 0 of `texture`, `SIDE` texels.
    fn reds(texture: &Texture) -> Vec<u8> {
        let row = SIDE as usize * 4;
        let mut bytes = vec![0xee; row * SIDE as usize];
        let region = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        let len = bytes.len() as u64;
        (texture.get_bytes(&mut bytes, row as u64, len, region, 0, 0)).expect("get_bytes");
        bytes[..row].chunks(4).map(|texel| texel[0]).collect()
    }

    /// The module's coverage at each case's positions, on each device that offers them.
    #[test]
    fn every_device_rasterizes_a_pass_at_its_sample_positions() {
        let Some(library) = examples() else {
            return;
        };
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.raster_sample_count = 4;
        each_device("sample_positions", |name, _, device| {
            if !offers_four(name, &device) {
                println!("{name}: no custom positions at 4 samples; coverage not checked");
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
                run(&what, &command_buffer);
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
}
