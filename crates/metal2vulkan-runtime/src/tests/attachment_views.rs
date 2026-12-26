//! A texture's attachment views: one for each level, first layer and layer count a pass renders
//! into, made at the first such pass and kept within a bound of the texture's own, past which a
//! new view first evicts the least recently rendered one no command buffer holds.
//!
//! - Under a device cfg, on every device of the cfg's kind: a cube's six faces rendered one by
//!   one, then all six layered, keep seven views, the cube's bound, and the same seven passes
//!   again make none; the views go with the cube.
//! - A 2D array of four slices, rendered at each of its ten first slices and layer counts, keeps
//!   five views, its bound, the most recently rendered. The first view, held by a command buffer
//!   in flight (its pass ran, and it waits at an event), stays through every eviction past the
//!   bound, and once that command buffer retires the next new view takes its place.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{
        each_device, finished, ran, shared_event, within, PATIENCE,
    };
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, CommandBuffer, CommandQueue, Device, IndexClass, LoadAction, PixelFormat,
        RenderPassDescriptor, StorageMode, StoreAction, Texture, TextureDescriptor, TextureType,
        TextureUsage,
    };

    /// A 4x4 `R8Unorm` render target of one level, of `texture_type` and `array_length`, at
    /// texture index 4096, which a colour render target takes (`Refusal::TextureIndex`).
    fn target(device: &Device, texture_type: TextureType, array_length: u32) -> Texture {
        device
            .grant_indices(IndexClass::Texture, 4096, 1)
            .expect("a grant");
        let mut d = TextureDescriptor::new(texture_type, PixelFormat::R8Unorm, 4, 4);
        d.array_length = array_length;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Private;
        device.new_texture(&d, Some(4096)).expect("a render target")
    }

    /// One pass in `command_buffer` that clears `layers` layers of `texture` from `slice`.
    fn clear(command_buffer: &CommandBuffer, texture: &Texture, slice: u32, layers: u32) {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(texture.clone());
        c.slice = slice;
        c.load_action = LoadAction::Clear;
        c.store_action = StoreAction::Store;
        c.clear_color = ClearColor::new(0.5, 0.0, 0.0, 1.0);
        d.render_target_array_length = layers;
        (command_buffer.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("a pass of {layers} layers from {slice}: {error}"))
            .end_encoding();
    }

    /// [`clear`] in a command buffer of its own on `queue`, committed and complete with no error.
    fn run(name: &str, queue: &CommandQueue, texture: &Texture, slice: u32, layers: u32) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        clear(&command_buffer, texture, slice, layers);
        ran(name, &command_buffer);
    }

    /// The views `texture` keeps, each its level, first layer and layer count, in order.
    fn views(texture: &Texture) -> Vec<(u32, u32, u32)> {
        let mut views = TextureObject::attachment_views(texture);
        views.sort_unstable();
        views
    }

    /// The views of level 0 at each `(slice, layers)` of `passes`, in order.
    fn of(passes: &[(u32, u32)]) -> Vec<(u32, u32, u32)> {
        let mut views: Vec<_> = (passes.iter()).map(|&(s, l)| (0, s, l)).collect();
        views.sort_unstable();
        views
    }

    /// A cube's six faces one by one, then the six layered: seven views, the cube's bound (each
    /// face alone, and one layered view), and a second round of the same passes makes none.
    #[test]
    fn every_device_keeps_a_cubes_faces_and_its_layered_view() {
        each_device(|name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.gauges().attachment_views;
            let cube = target(&device, TextureType::Cube, 1);
            let passes: Vec<(u32, u32)> = (0..6).map(|face| (face, 1)).chain([(0, 6)]).collect();
            for round in 0..2 {
                for &(slice, layers) in &passes {
                    run(name, &queue, &cube, slice, layers);
                }
                assert_eq!(views(&cube), of(&passes), "{name}: round {round}");
                assert_eq!(
                    counters.gauges().attachment_views,
                    before + 7,
                    "{name}: round {round}"
                );
            }
            drop(cube);
            within("the cube's views freed", || {
                counters.gauges().attachment_views == before
            });
            drop((queue, device));
        });
    }

    /// A 2D array of four slices, whose bound is five views (each slice alone, and one layered
    /// view), rendered at each of its ten first slices and layer counts. The first, all four from
    /// slice 0, stays with the texture. The second, one layer from slice 0, is rendered by a command
    /// buffer that then waits at an event, in flight, while the other eight render on another
    /// queue, each retired before the next: past the bound each new view evicts the least recently
    /// rendered idle one, so the texture keeps five, the first and the held one among them, though
    /// they are the least recently rendered. Once the held command buffer retires, a view rendered
    /// again after its eviction evicts the held one, now idle, and never the first.
    #[test]
    fn every_device_bounds_an_arrays_views_and_keeps_a_held_one_until_it_retires() {
        each_device(|name, _, device| {
            const SLICES: u32 = 4;
            const BOUND: usize = 5;
            let queue = device.new_command_queue(4).expect("a queue");
            let other = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.gauges().attachment_views;
            let array = target(&device, TextureType::Type2DArray, SLICES);
            let (ran, release) = (shared_event(&device), shared_event(&device));

            let first = (0, SLICES);
            run(name, &other, &array, first.0, first.1);

            // Held: its pass renders one layer from slice 0 and runs, then it waits for `release`.
            let held = queue.command_buffer().expect("a command buffer");
            clear(&held, &array, 0, 1);
            (held.encode_signal_event(ran.as_event(), 1)).expect("a signal");
            (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            assert!(
                (ran.wait_until_signaled_value(1, PATIENCE)).expect("a wait"),
                "{name}: the held command buffer's pass ran"
            );

            let others: Vec<(u32, u32)> = (0..SLICES)
                .flat_map(|slice| (1..=SLICES - slice).map(move |layers| (slice, layers)))
                .filter(|&pass| pass != (0, 1) && pass != first)
                .collect();
            assert_eq!(others.len(), 8, "{name}: every first slice and layer count");
            for (n, &(slice, layers)) in others.iter().enumerate() {
                run(name, &other, &array, slice, layers);
                let kept = views(&array);
                assert!(
                    kept.contains(&(0, 0, 1)) && kept.contains(&(0, 0, SLICES)),
                    "{name}: the held view and the first, {} views later: {kept:?}",
                    n + 1
                );
                assert!(
                    kept.len() <= BOUND,
                    "{name}: {} views past the bound of {BOUND}, {} views later: {kept:?}",
                    kept.len(),
                    n + 1
                );
            }
            let mut kept = others[others.len() - (BOUND - 2)..].to_vec();
            kept.extend([first, (0, 1)]);
            assert_eq!(
                views(&array),
                of(&kept),
                "{name}: the first view, the held one and the three rendered last"
            );
            within("the evicted views freed", || {
                counters.gauges().attachment_views == before + BOUND as u64
            });
            assert_eq!(
                held.status(),
                crate::CommandBufferStatus::Committed,
                "{name}: in flight throughout"
            );

            // Retired, the held view is idle and, but for the first, the least recently rendered.
            release.set_signaled_value(1);
            finished(name, &held);
            assert_eq!(held.error(), None, "{name}");
            let again = others[0];
            run(name, &other, &array, again.0, again.1);
            let mut kept = others[others.len() - (BOUND - 2)..].to_vec();
            kept.extend([first, again]);
            assert_eq!(
                views(&array),
                of(&kept),
                "{name}: the retired view gave its place to the one rendered again"
            );
            within("the retired view freed", || {
                counters.gauges().attachment_views == before + BOUND as u64
            });

            drop((array, held, ran, release));
            within("the array's views freed", || {
                counters.gauges().attachment_views == before
            });
            drop((queue, other, device));
        });
    }
}
