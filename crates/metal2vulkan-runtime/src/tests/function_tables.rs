//! Visible-function tables of compute and render pipeline states (`crate::function_table`), under a device
//! cfg on every device of the cfg's kind, through the owned engine fixtures
//! `visible_table_caller` and `visible_table_functions`: `visible_table_dispatch` calls entry
//! `tid % size` of the table at buffer 1 with `(tid, 3)` and writes the result at `out[tid]`,
//! 0xffffffff for a null table, 0xfffffffe for a table of no entries and 0xfffffffd for a null
//! entry. Its state links `table_add` and `table_mul` in `functions` and `table_sub` in
//! `private_functions`.
//!
//! - The device answers `supportsFunctionPointers` YES.
//! - The handles are the two callable functions', in their list's order; a private function and
//!   an unlinked one have none, Metal's nil.
//! - A dispatch calls the function each entry holds, exactly: a table of `[add, mul]` and one of
//!   `[mul, add]` (written by `setFunctions:withRange:`) write different words; a null entry, a
//!   table of no entries and an unbound slot write their markers; an entry set after the dispatch
//!   is encoded and before the commit is the one called.
//! - A table in a block the consumer names, at an offset, is one of null entries whatever the
//!   block held, calls as one of its own block does, and writes no byte outside the size its size
//!   call answers; its bytes put back over a table made anew there call the same. A block or an
//!   offset it does not take is refused by name.
//! - A function pointer, and the table bound at a slot, that a linked visible function returns
//!   inside a struct are the ones called, with the struct's integer beside them, and the table a
//!   default constructor makes there is the null one (the owned fixtures `struct_call_caller` and
//!   `struct_call_functions`): the words Metal writes on an Apple M3 Max.
//! - A table whose resource ID an argument buffer holds is the one called, its size and entries read
//!   there, with nothing said of it to the encoder: a member's, an array element's or a selected
//!   one's; an empty table, a null entry and the resource ID 0 write their markers (the owned
//!   fixture `uni_argument_tables`): the words Metal writes on an Apple M3 Max.
//! - A state made of another by adding binary functions answers the first state's handles and one
//!   for each function added, and its dispatch calls the added functions, through a table of its own
//!   and through one the first state made; the first state answers none for them. A function not
//!   compiled to a binary is refused, and one named for a stage a render state lacks is added to
//!   nothing.
//! - An entry past the table's size is `Refusal::FunctionTableIndex` and writes nothing; two
//!   tables answer two non-zero resource IDs.
//!
//! A draw calls through its vertex and its fragment function's tables the same way, through the
//! owned fixtures `vft_vertex_caller` and `vft_fragment_caller`.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{dispatched, each_device, ran, Arena};
    use crate::tests::draw::on_device::fixture;
    use crate::{
        AddedFunctionsCause, Buffer, ColorAttachmentDescriptor, ComputeCommandEncoder,
        ComputePipelineDescriptor, ComputePipelineState, DispatchType, DrawInputCause, Error,
        FunctionDescriptor, FunctionHandle, Gap, Library, LinkedFunction, LoadAction, MemoryClass,
        PixelFormat, PrimitiveType, Refusal, RenderPassDescriptor, RenderPipelineDescriptor,
        RenderPipelineFunctionsDescriptor, RenderPipelineKind, RenderPipelineState, SizeAndAlign,
        StageSource, StoreAction, TextureDescriptor, TextureType, TextureUsage,
        VisibleFunctionTable, VisibleFunctionTableDescriptor,
    };
    use metal2vulkan::pipeline::{LinkedFunctions, Stage};

    /// The threads of each dispatch, and the words each writes.
    const THREADS: u32 = 12;

    /// A function a table entry calls, as the CPU computes it.
    type Op = fn(u32, u32) -> u32;

    /// The words of `buffer`, read once its writer completed.
    fn words(buffer: &Buffer) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the work that wrote the buffer completed; it holds at least `THREADS` words.
        let words = unsafe {
            std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), THREADS as usize)
        };
        words.to_vec()
    }

    /// What `visible_table_dispatch` writes for thread `tid` through a table of `entries`, each
    /// the function an entry calls (`None` for a null entry), at its index.
    fn expected(entries: &[Option<Op>]) -> Vec<u32> {
        (0..THREADS)
            .map(
                |tid| match entries.get((tid as usize) % entries.len().max(1)) {
                    None => 0xffff_fffe,
                    Some(None) => 0xffff_fffd,
                    Some(Some(f)) => f(tid, 3),
                },
            )
            .collect()
    }

    /// One dispatch of `THREADS` threads writing `out`, with `table` at buffer 1.
    fn dispatch(
        encoder: &mut ComputeCommandEncoder,
        out: &Buffer,
        table: Option<&VisibleFunctionTable>,
    ) {
        encoder.set_buffer(Some(out), 0, 0).expect("out");
        encoder
            .set_visible_function_table(table, 1)
            .expect("the table");
        (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])).expect("a dispatch");
    }

    #[test]
    fn every_device_calls_the_function_each_entry_of_a_table_holds() {
        let (caller, functions) = (
            fixture("visible_table_caller"),
            fixture("visible_table_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        let linked = LinkedFunctions::new()
            .with_function(function("table_add"))
            .with_function(function("table_mul"))
            .with_private_function(function("table_sub"));
        let kernel = caller
            .function("visible_table_dispatch")
            .expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(kernel).with_linked(linked),
        ));
        let add: Op = |a, b| a + b;
        let mul: Op = |a, b| a * b;
        each_device(|name, _, device| {
            assert!(device.supports_function_pointers(), "{name}");
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let handle = |f: &str| state.function_handle(&LinkedFunction::new(function(f)));
            let words_of = |f: &str| handle(f).map(FunctionHandle::word);
            assert_eq!(words_of("table_add"), Some(2), "{name}: table_add");
            assert_eq!(words_of("table_mul"), Some(3), "{name}: table_mul");
            assert_eq!(words_of("table_sub"), None, "{name}: a private function");
            assert_eq!(words_of("table_half"), None, "{name}: an unlinked function");
            let (h_add, h_mul) = (handle("table_add"), handle("table_mul"));
            let table = |count: u64| {
                (state.new_visible_function_table(&VisibleFunctionTableDescriptor::new(count)))
                    .unwrap_or_else(|error| panic!("{name}: a table: {error}"))
            };
            let pair = table(2);
            pair.set_function(h_add, 0).expect("entry 0");
            pair.set_function(h_mul, 1).expect("entry 1");
            let swapped = table(2);
            swapped
                .set_functions(&[h_mul, h_add], 0)
                .expect("the range");
            let holed = table(3);
            holed
                .set_functions(&[h_add, None, h_mul], 0)
                .expect("the range");
            let empty = table(0);
            let late = table(2);
            late.set_functions(&[h_add, h_add], 0).expect("the range");
            // Past the size: refused, and nothing written.
            for refused in [
                late.set_function(h_mul, 2),
                late.set_functions(&[h_mul; 2], 1),
            ] {
                assert!(
                    matches!(
                        refused,
                        Err(Error::Refused(Refusal::FunctionTableIndex { count: 2, .. }))
                    ),
                    "{name}: {refused:?}"
                );
            }
            let (a, b) = (pair.gpu_resource_id(), swapped.gpu_resource_id());
            assert!(
                a != 0 && b != 0 && a != b,
                "{name}: resource IDs {a:#x} {b:#x}"
            );

            let mut arena = Arena::new(&device);
            let outs: Vec<Buffer> = (0..6).map(|_| arena.buffer()).collect();
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&state)
                .expect("the state");
            let tables = [
                Some(&pair),
                Some(&swapped),
                Some(&holed),
                Some(&empty),
                None,
            ];
            for (out, table) in outs.iter().zip(tables) {
                dispatch(&mut encoder, out, table);
            }
            dispatch(&mut encoder, &outs[5], Some(&late));
            encoder.end_encoding();
            // Set after the encoding, before the commit: the entry the dispatch calls.
            late.set_function(h_mul, 1).expect("entry 1");
            ran(name, &command_buffer);
            let expect = [
                expected(&[Some(add), Some(mul)]),
                expected(&[Some(mul), Some(add)]),
                expected(&[Some(add), None, Some(mul)]),
                expected(&[]),
                vec![0xffff_ffff; THREADS as usize],
                expected(&[Some(add), Some(mul)]),
            ];
            for (at, (out, expect)) in outs.iter().zip(expect).enumerate() {
                assert_eq!(words(out), expect, "{name}: dispatch {at}");
            }
            println!("{name}: every entry called the function it holds");
        });
    }

    /// `newComputePipelineStateWithAdditionalBinaryFunctions:` and the render state's call: the
    /// words of the handles, the function each entry calls, and what is refused.
    #[test]
    fn every_device_adds_binary_functions_to_a_made_state() {
        let (caller, vertices, functions) = (
            fixture("visible_table_caller"),
            fixture("vft_vertex_caller"),
            fixture("visible_table_functions"),
        );
        let plain = |name: &str| LinkedFunction::new(functions.function(name).expect(name));
        let binary = |name: &str| plain(name).with_precompiled(true);
        let source = |library: &Library, name: &str| {
            let linked = LinkedFunctions::new().with_function(plain("table_add"));
            StageSource::Function(
                FunctionDescriptor::new(library.function(name).expect(name)).with_linked(linked),
            )
        };
        let kernel = ComputePipelineDescriptor::new(source(&caller, "visible_table_dispatch"));
        let mut points = RenderPipelineDescriptor::new(source(&vertices, "vft_vertex_dispatch"));
        points.rasterization_enabled = false;
        let (add, mul, minus): (Op, Op, Op) =
            (|a, b| a + b, |a, b| a * b, |a, b| a.wrapping_sub(b));
        let refused = |error: Option<Error>, index: usize, case: &str| {
            assert!(
                matches!(
                    error,
                    Some(Error::Refused(Refusal::AddedFunctions {
                        cause: AddedFunctionsCause::NotPrecompiled { index: at },
                    })) if at == index
                ),
                "{case}: {error:?}"
            );
        };
        each_device(|name, _, device| {
            let samplers = crate::tests::no_constexpr_samplers;
            let first = (device.new_compute_pipeline_state(&kernel, samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let more = |of: &ComputePipelineState, added: &[LinkedFunction]| {
                of.new_compute_pipeline_state_with_additional_binary_functions(added, samplers)
            };
            let made = |of: &ComputePipelineState, added: &[LinkedFunction]| {
                more(of, added).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let second = made(&first, &[binary("table_mul")]);
            let third = made(&second, &[binary("table_sub"), binary("table_add")]);
            let alike = made(&second, &[]);
            for (state, linked) in [(&first, 1), (&second, 2), (&third, 3), (&alike, 2)] {
                for (at, function) in (0u32..).zip(["table_add", "table_mul", "table_sub"]) {
                    let word = (state.function_handle(&plain(function))).map(FunctionHandle::word);
                    assert_eq!(
                        word,
                        (at < linked).then_some(2 + at),
                        "{name}: {function} of the state that links {linked}"
                    );
                }
            }
            let added = [binary("table_mul"), plain("table_sub")];
            refused(more(&first, &added).err(), 1, name);

            let table = |state: &ComputePipelineState, entries: &[&str]| {
                let wanted = VisibleFunctionTableDescriptor::new(entries.len() as u64);
                let table = (state.new_visible_function_table(&wanted)).expect("a table");
                let handles: Vec<_> = (entries.iter())
                    .map(|entry| state.function_handle(&plain(entry)))
                    .collect();
                table.set_functions(&handles, 0).expect("the range");
                table
            };
            let of_first = table(&first, &["table_add"]);
            let of_third = table(&third, &["table_sub", "table_add", "table_mul"]);
            let mut arena = Arena::new(&device);
            let outs = [(); 3].map(|()| arena.buffer());
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let runs = [
                (&first, &of_first),
                (&third, &of_first),
                (&third, &of_third),
            ];
            for (out, (state, table)) in outs.iter().zip(runs) {
                encoder.set_compute_pipeline_state(state).expect("a state");
                dispatch(&mut encoder, out, Some(table));
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let expect = [
                expected(&[Some(add)]),
                expected(&[Some(add)]),
                expected(&[Some(minus), Some(add), Some(mul)]),
            ];
            for (at, (out, expect)) in outs.iter().zip(expect).enumerate() {
                assert_eq!(words(out), expect, "{name}: dispatch {at}");
            }

            // A render state without a fragment function: the vertex function's alone.
            let first = (device.new_render_pipeline_state(&points, samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut added = RenderPipelineFunctionsDescriptor::new();
            added.vertex_additional_binary_functions = vec![binary("table_mul")];
            added.fragment_additional_binary_functions = vec![plain("table_sub")];
            added.tile_additional_binary_functions = vec![plain("table_sub")];
            let second = first
                .new_render_pipeline_state_with_additional_binary_functions(&added, samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let handle = |state: &RenderPipelineState, function, stage| {
                (state.function_handle(&plain(function), stage)).map(FunctionHandle::word)
            };
            assert_eq!(handle(&first, "table_mul", Stage::Vertex), None, "{name}");
            for (function, word) in [("table_add", 2), ("table_mul", 3)] {
                let found = handle(&second, function, Stage::Vertex);
                assert_eq!(found, Some(word), "{name}: {function}");
            }
            assert_eq!(
                handle(&second, "table_sub", Stage::Fragment),
                None,
                "{name}"
            );
            added.vertex_additional_binary_functions = vec![plain("table_mul")];
            let error = first
                .new_render_pipeline_state_with_additional_binary_functions(&added, samplers)
                .err();
            refused(error, 0, name);
            println!("{name}: a state with functions added calls them");
        });
    }

    /// A draw calls through its vertex function's table and through its fragment function's, as a
    /// dispatch calls through its kernel's (the owned fixtures `vft_vertex_caller`, whose vertex
    /// `vid` writes `out[vid]` of a draw of points with rasterization disabled, and
    /// `vft_fragment_caller`, whose fragment at pixel `x` writes `out[x]`): the function each
    /// entry holds, a null entry's marker, an unbound slot's, and an entry set after the encoding.
    /// A handle is the stage's that links the function: the other stage, and a mesh or a kernel's,
    /// answers none.
    #[test]
    fn every_device_calls_through_the_tables_of_a_draw() {
        let (vertices, fragments, functions) = (
            fixture("vft_vertex_caller"),
            fixture("vft_fragment_caller"),
            fixture("visible_table_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        let linked = LinkedFunctions::new()
            .with_function(function("table_add"))
            .with_function(function("table_mul"));
        let source = |library: &Library, name: &str| {
            FunctionDescriptor::new(library.function(name).expect(name))
        };
        let attachment = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        let mut points = RenderPipelineDescriptor::new(StageSource::Function(
            source(&vertices, "vft_vertex_dispatch").with_linked(linked.clone()),
        ));
        points.rasterization_enabled = false;
        points.color_attachments[0] = attachment;
        let mut pixels = RenderPipelineDescriptor::new(StageSource::Function(source(
            &fragments,
            "vft_fragment_vertex",
        )));
        pixels.fragment = Some(StageSource::Function(
            source(&fragments, "vft_fragment_dispatch").with_linked(linked),
        ));
        pixels.color_attachments[0] = attachment;
        let mut commands = points.clone();
        commands.support_indirect_command_buffers = true;
        let add: Op = |a, b| a + b;
        let mul: Op = |a, b| a * b;
        each_device(|name, _, device| {
            assert!(device.supports_function_pointers_from_render(), "{name}");
            // No command of an indirect command buffer binds a table.
            let refused =
                device.new_render_pipeline_state(&commands, crate::tests::no_constexpr_samplers);
            assert!(
                matches!(
                    refused,
                    Err(Error::Unsupported(Gap::RenderPipeline {
                        kind: RenderPipelineKind::DrawInput {
                            cause: DrawInputCause::Slot
                        }
                    }))
                ),
                "{name}: {:?}",
                refused.err()
            );
            let mut arena = Arena::new(&device);
            let mut target =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, THREADS, 1);
            target.usage = TextureUsage::RENDER_TARGET;
            let target = (device.new_texture_for_views(&target))
                .unwrap_or_else(|error| panic!("{name}: the target: {error}"));
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(target);
            pass.color_attachments[0].load_action = LoadAction::Clear;
            pass.color_attachments[0].store_action = StoreAction::Store;
            let queue = device.new_command_queue(1).expect("a queue");
            for (descriptor, stage) in [(&points, Stage::Vertex), (&pixels, Stage::Fragment)] {
                let case = format!("{name}: {stage:?}");
                let state = (device
                    .new_render_pipeline_state(descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{case}: {error}"));
                let linked = |f: &str| LinkedFunction::new(function(f));
                for other in [
                    Stage::Vertex,
                    Stage::Fragment,
                    Stage::Object,
                    Stage::Mesh,
                    Stage::Kernel,
                ] {
                    let word = (state.function_handle(&linked("table_add"), other))
                        .map(FunctionHandle::word);
                    assert_eq!(word, (other == stage).then_some(2), "{case}: {other:?}");
                }
                assert_eq!(state.function_handle(&linked("table_sub"), stage), None);
                let handle = |f: &str| state.function_handle(&linked(f), stage);
                let (h_add, h_mul) = (handle("table_add"), handle("table_mul"));
                let table = |entries: &[Option<FunctionHandle>]| {
                    let count = entries.len() as u64;
                    let table = state
                        .new_visible_function_table(&VisibleFunctionTableDescriptor::new(count))
                        .unwrap_or_else(|error| panic!("{case}: a table: {error}"));
                    table.set_functions(entries, 0).expect("the range");
                    table
                };
                let late = table(&[h_mul, h_mul]);
                let tables = [
                    Some(table(&[h_add, h_mul])),
                    Some(table(&[h_mul, h_add])),
                    Some(table(&[h_add, None, h_mul])),
                    None,
                    Some(late.clone()),
                ];
                let outs = [(); 5].map(|()| arena.buffer());
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                (encoder.set_render_pipeline_state(&state)).expect("the state");
                for (out, table) in outs.iter().zip(&tables) {
                    let table = table.as_ref();
                    match stage {
                        Stage::Vertex => {
                            encoder.set_vertex_buffer(Some(out), 0, 0).expect("out");
                            (encoder.set_vertex_visible_function_table(table, 1))
                                .expect("the table");
                            encoder.draw_primitives(PrimitiveType::Point, 0, THREADS, 1, 0)
                        }
                        _ => {
                            encoder.set_fragment_buffer(Some(out), 0, 0).expect("out");
                            (encoder.set_fragment_visible_function_table(table, 1))
                                .expect("the table");
                            encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        }
                    }
                    .unwrap_or_else(|error| panic!("{case}: a draw: {error}"));
                }
                encoder.end_encoding();
                // Set after the encoding, before the commit: the entry the draw calls.
                late.set_function(h_add, 0).expect("entry 0");
                ran(&case, &command_buffer);
                let expect = [
                    expected(&[Some(add), Some(mul)]),
                    expected(&[Some(mul), Some(add)]),
                    expected(&[Some(add), None, Some(mul)]),
                    vec![0xffff_ffff; THREADS as usize],
                    expected(&[Some(add), Some(mul)]),
                ];
                for (at, (out, expect)) in outs.iter().zip(expect).enumerate() {
                    assert_eq!(words(out), expect, "{case}: draw {at}");
                }
            }
            println!("{name}: a draw's functions called through their tables");
        });
    }

    #[test]
    fn every_device_calls_through_a_table_placed_in_a_block() {
        /// The words' offset in their block.
        const AT: u64 = 256;
        let (caller, functions) = (
            fixture("visible_table_caller"),
            fixture("visible_table_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        let linked = LinkedFunctions::new()
            .with_function(function("table_add"))
            .with_function(function("table_mul"));
        let kernel = caller
            .function("visible_table_dispatch")
            .expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(kernel).with_linked(linked),
        ));
        each_device(|name, _, device| {
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let handle = |f: &str| state.function_handle(&LinkedFunction::new(function(f)));
            let d = VisibleFunctionTableDescriptor::new(3);
            let SizeAndAlign { size, align } =
                (state.visible_function_table_size_and_align(&d)).expect("a size");
            assert_eq!((size, align), (8 + 3 * 4, 256), "{name}: the size");
            let block = (device.take_block(MemoryClass::Shared, 65536)).expect("a block");
            let contents = block.contents.expect("a Shared block's bytes");
            let (from, to) = (AT as usize, (AT + size) as usize);
            // SAFETY: the block's bytes, which no command and no table writes while the slice
            // lives: each use of it ends before the next call that writes them.
            let bytes =
                || unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), block.len as usize) };
            bytes().fill(0xa5);
            let make = || (state.new_visible_function_table_in(&d, block.id, AT)).expect("a table");
            let table = make();
            assert_eq!(
                Some(table.gpu_resource_id()),
                block.gpu_address.map(|address| address + AT),
                "{name}: the words' address"
            );
            let called = |table: &VisibleFunctionTable| {
                let mut arena = Arena::new(&device);
                let out = arena.buffer();
                dispatched(name, &device, &state, |encoder| {
                    dispatch(encoder, &out, Some(table));
                    Ok(())
                });
                words(&out)
            };
            assert_eq!(
                called(&table),
                expected(&[None; 3]),
                "{name}: a table of null entries"
            );
            (table.set_functions(&[handle("table_mul"), None, handle("table_add")], 0))
                .expect("the entries");
            let add: Op = |a, b| a + b;
            let mul: Op = |a, b| a * b;
            let expect = expected(&[Some(mul), None, Some(add)]);
            assert_eq!(called(&table), expect, "{name}: the placed table");
            let kept = bytes()[from..to].to_vec();
            assert!(
                (bytes()[..from].iter().chain(&bytes()[to..])).all(|&byte| byte == 0xa5),
                "{name}: a byte outside the words was written"
            );
            drop(table);
            let anew = make();
            assert_eq!(called(&anew), expected(&[None; 3]), "{name}: made anew");
            bytes()[from..to].copy_from_slice(&kept);
            assert_eq!(called(&anew), expect, "{name}: its bytes put back");

            let refused = |block, at| match state.new_visible_function_table_in(&d, block, at) {
                Err(Error::Refused(refusal)) => refusal,
                Err(error) => panic!("{name}: {error}"),
                Ok(_) => panic!("{name}: a table at {at} of {block:?}"),
            };
            let private = (device.take_block(MemoryClass::Private, 65536)).expect("a block");
            assert!(
                matches!(
                    refused(private.id, 0),
                    Refusal::PlacedBlock {
                        class: MemoryClass::Shared,
                        ..
                    }
                ),
                "{name}: a Private block"
            );
            assert!(
                matches!(
                    refused(block.id, 4),
                    Refusal::PlacedAlignment { offset: 4, .. }
                ),
                "{name}: an offset of 4"
            );
            assert!(
                matches!(
                    refused(block.id, block.len),
                    Refusal::BufferPastBlock { length, .. } if length == size
                ),
                "{name}: past the block"
            );
            println!("{name}: a placed table called the functions its entries hold");
        });
    }

    /// The kernels of `uni_argument_tables`, with the byte of its argument buffer each reads its
    /// first resource ID at, the operand its calls take beside `tid`, and the tables ([`tables_by_id`])
    /// whose resource IDs lie there.
    const BY_ID: [(&str, usize, u32, [usize; 2]); 8] = [
        ("argument_table_dispatch", 0, 3, [0, 3]),
        ("argument_table_dispatch", 0, 3, [1, 3]),
        ("argument_table_dispatch", 0, 3, [2, 3]),
        ("argument_table_dispatch", 0, 3, [3, 0]),
        ("argument_table_array_dispatch", 8, 5, [0, 1]),
        ("argument_table_array_dispatch", 8, 5, [3, 2]),
        ("argument_table_select", 0, 7, [0, 1]),
        ("argument_table_select", 0, 7, [1, 3]),
    ];

    /// A table's entries, each a visible function's name and what it computes, or none.
    type Entries = Vec<Option<(&'static str, Op)>>;

    /// The tables [`BY_ID`] names, each its entries: two of two orders, the second with a null
    /// entry, one of no entries, and the null table, whose resource ID is 0.
    fn tables_by_id() -> [Option<Entries>; 4] {
        let add: (&str, Op) = ("table_add", |a, b| a + b);
        let mul: (&str, Op) = ("table_mul", |a, b| a * b);
        [
            Some(vec![Some(add), Some(mul)]),
            Some(vec![Some(mul), None, Some(add)]),
            Some(vec![]),
            None,
        ]
    }

    /// What `kernel` writes for thread `tid` through the tables `at` of [`BY_ID`]: the first
    /// kernel through the first table, the others through one picked by the thread.
    fn by_id(kernel: &str, k: u32, at: [usize; 2], tid: u32) -> u32 {
        let (table, i) = match kernel {
            "argument_table_dispatch" => (at[0], tid),
            "argument_table_array_dispatch" => (at[(tid & 1) as usize], tid >> 1),
            _ => (at[(!tid & 1) as usize], tid >> 1),
        };
        match &tables_by_id()[table] {
            None => 0xffff_ffff,
            Some(entries) if entries.is_empty() => 0xffff_fffe,
            Some(entries) => match entries[i as usize % entries.len()] {
                None => 0xffff_fffd,
                Some((_, f)) => f(tid, k),
            },
        }
    }

    #[test]
    fn every_device_calls_through_the_table_an_argument_buffer_holds() {
        let (caller, functions) = (
            fixture("uni_argument_tables"),
            fixture("visible_table_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            // Each case's state, the state's own tables, the argument buffer, and what it writes.
            let made = BY_ID.map(|(kernel, first, _, at)| {
                let linked = LinkedFunctions::new()
                    .with_function(function("table_add"))
                    .with_function(function("table_mul"));
                let caller = caller.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(caller).with_linked(linked),
                ));
                let state = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                let tables = tables_by_id().map(|entries| {
                    let entries = entries?;
                    let descriptor = VisibleFunctionTableDescriptor::new(entries.len() as u64);
                    let table = (state.new_visible_function_table(&descriptor))
                        .unwrap_or_else(|error| panic!("{name}: a table: {error}"));
                    let handles: Vec<_> = (entries.iter())
                        .map(|entry| {
                            let (f, _) = (*entry)?;
                            state.function_handle(&LinkedFunction::new(function(f)))
                        })
                        .collect();
                    table.set_functions(&handles, 0).expect("the range");
                    Some(table)
                });
                let ids = at.map(|t| tables[t].as_ref().map_or(0, |t| t.gpu_resource_id()));
                let (out, args) = (arena.buffer(), arena.buffer());
                let contents = args.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds 256 bytes, and no work that reads it is committed yet.
                unsafe {
                    let ids_at = contents.as_ptr().cast::<u8>().add(first);
                    ids_at.cast::<[u64; 2]>().write_unaligned(ids);
                }
                (state, tables, args, out)
            });
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            for (state, _, args, out) in &made {
                encoder
                    .set_compute_pipeline_state(state)
                    .expect("the state");
                encoder.set_buffer(Some(out), 0, 0).expect("out");
                encoder.set_buffer(Some(args), 0, 1).expect("the arguments");
                (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])).expect("a dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            for ((kernel, _, k, at), (.., out)) in BY_ID.into_iter().zip(&made) {
                let expect: Vec<u32> = (0..THREADS).map(|t| by_id(kernel, k, at, t)).collect();
                assert_eq!(words(out), expect, "{name}: {kernel} through {at:?}");
            }
            println!("{name}: called through the tables an argument buffer held");
        });
    }

    /// What `held_call_dispatch`, `held_table_dispatch` and `no_table_dispatch` write for thread
    /// `tid`, the table `[add, mul]`: the function's word with the struct's integer above it, the
    /// table's size between them; and the third struct's integer, inverted.
    fn returned(tid: u32) -> [u32; 3] {
        let (add, mul) = (tid + 5, tid * 5);
        let (pointer, table) = match tid % 2 {
            1 => (add + (tid << 16), mul),
            _ => (mul + ((tid * 3) << 16), add),
        };
        [pointer, table + (2 << 12) + ((tid * 3) << 16), !(tid * 7)]
    }

    #[test]
    fn every_device_calls_what_a_visible_function_returns_inside_a_struct() {
        let (caller, functions) = (
            fixture("struct_call_caller"),
            fixture("struct_call_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        let names = [
            "struct_add",
            "struct_mul",
            "held_call",
            "held_table",
            "no_table",
        ];
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let kernels = [
                "held_call_dispatch",
                "held_table_dispatch",
                "no_table_dispatch",
            ];
            // Each kernel's state, a table of the state's own, and what the kernel writes.
            let made = kernels.map(|kernel| {
                let linked = names.iter().fold(LinkedFunctions::new(), |linked, name| {
                    linked.with_function(function(name))
                });
                let caller = caller.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(caller).with_linked(linked),
                ));
                let state = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                let table = (state
                    .new_visible_function_table(&VisibleFunctionTableDescriptor::new(2)))
                .unwrap_or_else(|error| panic!("{name}: a table: {error}"));
                let entries = ["struct_add", "struct_mul"]
                    .map(|f| state.function_handle(&LinkedFunction::new(function(f))));
                table.set_functions(&entries, 0).expect("the range");
                (state, table, arena.buffer())
            });
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            for (state, table, out) in &made {
                encoder
                    .set_compute_pipeline_state(state)
                    .expect("the state");
                encoder.set_buffer(Some(out), 0, 0).expect("out");
                encoder
                    .set_visible_function_table(Some(table), 1)
                    .expect("the table");
                (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])).expect("a dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            for (at, (_, _, out)) in made.iter().enumerate() {
                let expect: Vec<u32> = (0..THREADS).map(|tid| returned(tid)[at]).collect();
                assert_eq!(words(out), expect, "{name}: {}", kernels[at]);
            }
            println!("{name}: called what the struct held");
        });
    }
}
