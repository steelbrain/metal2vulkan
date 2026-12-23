//! A draw that reads one slice of an image through a view of that slice alone, in a pass that
//! renders the slice beside another: the view is a 2D texture, a 2D array texture of one slice or
//! a multisample texture, and the pass renders both slices, as the two layers of one attachment
//! (`renderTargetArrayLength` 2) or as two colour attachments. The draw covers the other slice, so
//! no fragment writes what it reads, and Metal's answer is the slice as the pass loaded it.
//!
//! Under a device cfg, on every device of the cfg's kind, with the attachment feedback loop and
//! without it: each case from slice 0 into slice 1 and from slice 1 into slice 0, read through the
//! loop where the device has it, and elsewhere in place, as the pass's input attachment, where the
//! slice is an attachment of its own read through a 2D view, and through one copy of the one slice
//! where it is not; and both slices hold the read slice's colour after the pass.
//!
//! `layer_reads/layer_reads` holds the functions. `llvm-as` assembles it; without it the test skips
//! visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::floor::DriverBug;
    use crate::tests::command::on_device::{each_device_and_without, Without};
    use crate::tests::draw::on_device::{library, read, run, state, target, SIDE};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        ColorAttachmentDescriptor, CommandBuffer, Device, FunctionDescriptor, IndexClass,
        LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor,
        StageSource, StorageMode, StoreAction, Texture, TextureDescriptor, TexturePlace,
        TextureType, TextureUsage,
    };
    use metal2vulkan::metal::{ColorWriteMask, PrimitiveTopologyClass};
    use metal2vulkan_devtools::fixtures_dir;
    use std::sync::atomic::Ordering;

    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    /// The samples of a multisampled case's image.
    const SAMPLES: u32 = 4;
    /// What the pass loads in each slice.
    const SLICES: [[u8; 4]; 2] = [[255, 0, 0, 255], [0, 0, 255, 255]];

    /// One view of a slice and one pass that renders it.
    struct Case {
        what: &'static str,
        /// The fragment function that reads the view.
        fragment: &'static str,
        view: TextureType,
        /// Two colour attachments of one slice each, else one attachment of two layers.
        apart: bool,
    }

    const CASES: [Case; 6] = [
        Case {
            what: "a one-slice 2D array view, the slices one attachment's layers",
            fragment: "lrd_array",
            view: TextureType::Type2DArray,
            apart: false,
        },
        Case {
            what: "a multisample view, the slices one attachment's layers",
            fragment: "lrd_samples",
            view: TextureType::Type2DMultisample,
            apart: false,
        },
        Case {
            what: "a 2D view, the slices one attachment's layers",
            fragment: "lrd_plane",
            view: TextureType::Type2D,
            apart: false,
        },
        Case {
            what: "a one-slice 2D array view, the slices two attachments",
            fragment: "lrd_array",
            view: TextureType::Type2DArray,
            apart: true,
        },
        Case {
            what: "a multisample view, the slices two attachments",
            fragment: "lrd_samples",
            view: TextureType::Type2DMultisample,
            apart: true,
        },
        Case {
            what: "a 2D view, the slices two attachments",
            fragment: "lrd_plane",
            view: TextureType::Type2D,
            apart: true,
        },
    ];

    impl Case {
        fn multisampled(&self) -> bool {
            self.view == TextureType::Type2DMultisample
        }

        /// The state that draws `fragment` into the pass's first attachment, writing no other.
        fn pipeline(&self, library: &crate::Library) -> RenderPipelineDescriptor {
            let function = |name| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(name).expect("the function"),
                ))
            };
            // A pass of one layer takes a vertex function that names none.
            let mut d = RenderPipelineDescriptor::new(function(match self.apart {
                true => "lrd_plain_vertex",
                false => "lrd_vertex",
            }));
            d.fragment = Some(function(self.fragment));
            d.input_primitive_topology = PrimitiveTopologyClass::Triangle;
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
            if self.apart {
                let mut masked = ColorAttachmentDescriptor::new(FORMAT);
                masked.write_mask = ColorWriteMask::NONE;
                d.color_attachments[1] = Some(masked);
            }
            if self.multisampled() {
                d.raster_sample_count = SAMPLES;
            }
            d
        }

        /// The image of two slices, and the case's view of each.
        fn image(&self, device: &Device) -> (Texture, [Texture; 2]) {
            let ty = match self.multisampled() {
                true => TextureType::Type2DMultisampleArray,
                false => TextureType::Type2DArray,
            };
            let mut d = TextureDescriptor::new(ty, FORMAT, SIDE, SIDE);
            d.array_length = 2;
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            if self.multisampled() {
                d.sample_count = SAMPLES;
            }
            let root = device.new_texture_for_views(&d).expect("the image");
            let views = [0u32, 1].map(|slice| {
                (root.new_texture_view(
                    FORMAT,
                    self.view,
                    0..1,
                    slice..slice + 1,
                    Some(4096 + slice),
                ))
                .unwrap_or_else(|error| panic!("{}: slice {slice}: {error}", self.what))
            });
            (root, views)
        }
    }

    /// A pass that loads and stores slice `slice` of `root` as its first colour attachment.
    fn on(root: &Texture, slice: u32) -> RenderPassDescriptor {
        let mut pass = RenderPassDescriptor::default();
        let c = &mut pass.color_attachments[0];
        c.texture = Some(root.clone());
        c.slice = slice;
        c.load_action = LoadAction::Load;
        c.store_action = StoreAction::Store;
        pass
    }

    /// Records slice `slice` of `root` into a texture the CPU reads: resolved where it is
    /// multisampled, blitted elsewhere.
    fn seen(command: &CommandBuffer, device: &Device, root: &Texture, slice: u32) -> Texture {
        let seen = target(device, FORMAT, TextureUsage::RENDER_TARGET);
        if root.descriptor().sample_count > 1 {
            let mut pass = on(root, slice);
            let c = &mut pass.color_attachments[0];
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(seen.clone());
            command
                .render_command_encoder(&pass)
                .expect("a resolve")
                .end_encoding();
        } else {
            let mut blit = command.blit_command_encoder().expect("a blit encoder");
            let place = |slice| TexturePlace {
                slice,
                level: 0,
                origin: [0; 3],
            };
            (blit.copy_from_texture(root, place(slice), [SIDE, SIDE, 1], &seen, place(0)))
                .expect("a copy");
            blit.end_encoding();
        }
        seen
    }

    #[test]
    fn every_device_reads_the_slice_of_a_one_slice_view_whatever_its_type() {
        let Some(library) = library(&fixtures_dir().join("layer_reads/layer_reads.ll")) else {
            return;
        };
        let pipelines = CASES.each_ref().map(|case| case.pipeline(&library));
        each_device_and_without(
            Label::LayerReads,
            Without::FeedbackLoop,
            |name, _, device| {
                device
                    .grant_indices(IndexClass::Texture, 4096, 2)
                    .expect("a grant");
                let queue = device.new_command_queue(4).expect("a queue");
                let counters = device.counters();
                let mut refused = Vec::new();
                for (case, pipeline) in CASES.iter().zip(&pipelines) {
                    let pipeline = state(name, &device, pipeline);
                    for from in [0u32, 1] {
                        let to = 1 - from;
                        let what = format!("{name}: {}: slice {from} into {to}", case.what);
                        let (root, views) = case.image(&device);
                        let command = queue.command_buffer().expect("a command buffer");
                        for (slice, color) in SLICES.iter().enumerate() {
                            let mut prime = on(&root, slice as u32);
                            let c = &mut prime.color_attachments[0];
                            c.load_action = LoadAction::Clear;
                            let [r, g, b, a] = color.map(|unit| f64::from(unit) / 255.0);
                            c.clear_color = crate::ClearColor::new(r, g, b, a);
                            command
                                .render_command_encoder(&prime)
                                .unwrap_or_else(|error| panic!("{what}: {error}"))
                                .end_encoding();
                        }
                        let mut pass = on(&root, if case.apart { to } else { 0 });
                        if case.apart {
                            pass.color_attachments[1] = pass.color_attachments[0].clone();
                            pass.color_attachments[1].slice = from;
                        } else {
                            pass.render_target_array_length = 2;
                        }
                        let before = counters.metrics();
                        let mut e = (command.render_command_encoder(&pass))
                            .unwrap_or_else(|error| panic!("{what}: {error}"));
                        e.set_render_pipeline_state(&pipeline).expect("pipeline");
                        if !case.apart {
                            e.set_vertex_bytes(&to.to_le_bytes(), 0).expect("layer");
                        }
                        // The view's own slice 0.
                        e.set_fragment_bytes(&0u32.to_le_bytes(), 0).expect("slice");
                        e.set_fragment_texture(Some(&views[from as usize]), 0)
                            .expect("the view");
                        let drawn = e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                        e.end_encoding();
                        let seen = [0, 1].map(|slice| seen(&command, &device, &root, slice));
                        run(name, &command);
                        if let Err(error) = drawn {
                            refused.push(format!("{what}: {error:?}"));
                            continue;
                        }
                        let after = counters.metrics();
                        let looped = u64::from(views[0].looped());
                        // Of a 2D view of an attachment of one slice, whose pass takes each of
                        // its colours as an input, the slice is read in place.
                        let in_place = case.apart
                            && case.view == TextureType::Type2D
                            && looped == 0
                            && views.iter().all(|view| view.takes_input());
                        let in_place = u64::from(in_place);
                        assert_eq!(
                            [
                                after.attachment_loop_reads - before.attachment_loop_reads,
                                after.attachment_in_place_reads - before.attachment_in_place_reads,
                                after.attachment_read_copies - before.attachment_read_copies,
                            ],
                            [looped, in_place, 1 - looped - in_place],
                            "{what}: loop reads, in-place reads and copies"
                        );
                        for (slice, seen) in seen.iter().enumerate() {
                            assert_eq!(
                                read(seen, 4),
                                SLICES[from as usize].repeat((SIDE * SIDE) as usize),
                                "{what}: slice {slice} after the pass"
                            );
                        }
                        println!("{what}: read as loaded, through the loop {looped}");
                    }
                }
                assert!(refused.is_empty(), "refused:\n{}", refused.join("\n"));
            },
        );
    }

    /// A draw reads its first colour attachment as `[[color(0)]]` beside a texture of its second,
    /// another slice of the same image: its first holds its own red, then the other's. So do two
    /// draws of a pass that renders both slices as one attachment's layers, each into a layer of
    /// its own and reading that layer, the second beside what the first drew.
    #[test]
    fn every_device_fetches_a_colour_beside_another_slice_of_its_image() {
        let Some(library) = library(&fixtures_dir().join("layer_reads/layer_reads.ll")) else {
            return;
        };
        let case = Case {
            what: "a colour fetched beside a 2D view",
            fragment: "lrd_fetch",
            view: TextureType::Type2D,
            apart: true,
        };
        let pipeline = case.pipeline(&library);
        let layered = Case {
            apart: false,
            ..case
        }
        .pipeline(&library);
        each_device_and_without(
            Label::LayerFetches,
            Without::FeedbackLoop,
            |name, _, device| {
                device
                    .grant_indices(IndexClass::Texture, 4096, 3)
                    .expect("a grant");
                let queue = device.new_command_queue(4).expect("a queue");
                let pipeline = state(name, &device, &pipeline);
                let layered = state(name, &device, &layered);
                for from in [0u32, 1] {
                    let to = 1 - from;
                    let (root, views) = case.image(&device);
                    let command = queue.command_buffer().expect("a command buffer");
                    let mut pass = RenderPassDescriptor::default();
                    for (at, slice) in [to, from].into_iter().enumerate() {
                        let c = &mut pass.color_attachments[at];
                        *c = on(&views[slice as usize], 0).color_attachments[0].clone();
                        c.load_action = LoadAction::Clear;
                        let [r, g, b, a] =
                            SLICES[slice as usize].map(|unit| f64::from(unit) / 255.0);
                        c.clear_color = crate::ClearColor::new(r, g, b, a);
                    }
                    let mut e = command.render_command_encoder(&pass).expect("a pass");
                    e.set_render_pipeline_state(&pipeline).expect("pipeline");
                    e.set_fragment_texture(Some(&views[from as usize]), 0)
                        .expect("the view");
                    (e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                        .unwrap_or_else(|error| panic!("{name}: slice {from} into {to}: {error}"));
                    e.end_encoding();
                    let after = [to, from].map(|slice| seen(&command, &device, &root, slice));
                    run(name, &command);
                    let drawn = [SLICES[to as usize][0], SLICES[from as usize][0], 64, 255];
                    for (seen, want) in after.iter().zip([drawn, SLICES[from as usize]]) {
                        assert_eq!(
                            read(seen, 4),
                            want.repeat((SIDE * SIDE) as usize),
                            "{name}: slice {from} into {to}"
                        );
                    }

                    // The same two slices as the layers of one attachment. Without the loop, once
                    // as the device answers and once with images refused the input attachment
                    // usage: each draw then fetches its colour through a shadow.
                    let looped = views[0].looped();
                    for inputs in [true, false]
                        .into_iter()
                        .filter(|&inputs| inputs || !looped)
                    {
                        let what = format!(
                        "{name}: layer {to} beside {from}, then {from} beside {to}, inputs {inputs}"
                    );
                        let refused = &device.core().stands.inputs_refused;
                        refused.store(!inputs, Ordering::Relaxed);
                        let (root, views) = case.image(&device);
                        refused.store(false, Ordering::Relaxed);
                        let command = queue.command_buffer().expect("a command buffer");
                        for (slice, color) in SLICES.iter().enumerate() {
                            let mut prime = on(&root, slice as u32);
                            let c = &mut prime.color_attachments[0];
                            c.load_action = LoadAction::Clear;
                            let [r, g, b, a] = color.map(|unit| f64::from(unit) / 255.0);
                            c.clear_color = crate::ClearColor::new(r, g, b, a);
                            (command.render_command_encoder(&prime).expect("a pass"))
                                .end_encoding();
                        }
                        // A colour a draw fetches has an index, which the root was made without.
                        let both = (root.new_texture_view(
                            FORMAT,
                            TextureType::Type2DArray,
                            0..1,
                            0..2,
                            Some(4098),
                        ))
                        .unwrap_or_else(|error| panic!("{what}: both slices: {error}"));
                        let mut pass = on(&both, 0);
                        pass.render_target_array_length = 2;
                        let before = device.counters().metrics().attachment_in_place_reads;
                        let mut e = command.render_command_encoder(&pass).expect("a pass");
                        e.set_render_pipeline_state(&layered).expect("pipeline");
                        for (into, beside) in [(to, from), (from, to)] {
                            e.set_vertex_bytes(&into.to_le_bytes(), 0).expect("layer");
                            e.set_fragment_texture(Some(&views[beside as usize]), 0)
                                .expect("the view");
                            (e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                                .unwrap_or_else(|error| panic!("{what}: into {into}: {error}"));
                            // The second draw's texture reads what the first drew.
                            e.memory_barrier().expect("a barrier");
                        }
                        e.end_encoding();
                        let seen = [to, from].map(|slice| seen(&command, &device, &root, slice));
                        run(name, &command);
                        let reads = device.counters().metrics().attachment_in_place_reads - before;
                        if !looped {
                            // Of a pass of two layers, none on the driver that would read
                            // layer 0 for both.
                            let misread = device.core().has_bug(DriverBug::LayeredInputReads);
                            let takes = inputs && both.takes_input() && !misread;
                            assert_eq!(reads, 2 * u64::from(takes), "{what}: in-place reads");
                        }
                        let seen = seen.each_ref().map(|seen| read(seen, 4));
                        // The second draw's texture holds what the first drew, compared first.
                        let wants = [
                            [SLICES[to as usize][0], SLICES[from as usize][0], 64, 255],
                            [SLICES[from as usize][0], seen[0][0], 64, 255],
                        ];
                        for (seen, (slice, want)) in
                            seen.iter().zip([to, from].into_iter().zip(wants))
                        {
                            assert_eq!(
                                *seen,
                                want.repeat((SIDE * SIDE) as usize),
                                "{what}: slice {slice}"
                            );
                        }
                        println!("{what}: each read its own layer, {reads} in place");
                    }
                }
            },
        );
    }
}
