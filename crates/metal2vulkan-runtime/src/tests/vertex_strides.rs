//! A render pipeline state whose vertex descriptor has a layout of `MTLBufferLayoutStrideDynamic`
//! draws each vertex at the stride the encoder bound its buffer with
//! (`setVertexBuffer:offset:attributeStride:atIndex:` and its forms), through fixed-function vertex
//! input and through the shader's fetch of a state made for indirect command buffers, as an Apple
//! M3 Max draws it (the conformance crate's `vertex-stride-*` recordings). At a stride vertex input
//! does not fetch at, a draw goes through the content's pulled twin. A device without unified
//! memory fetches every attribute in the shader, for both states.
//! A static layout outside the device's offset, stride or alignment limits reads the same
//! attribute in the shader, even for direct draws. So does an integer input read as a float
//! when its scaled format is unavailable, and one of a 32-bit format, which has none.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::render::PulledBuffer;
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{first_words, library, pass, state, target, Buffers};
    use crate::{
        ColorAttachmentDescriptor, CullMode, Device, Error, FunctionDescriptor, PixelFormat,
        PrimitiveType, RenderCommandEncoder, RenderPipelineDescriptor, StageSource, TextureUsage,
    };
    use metal2vulkan::metal::VertexFormat;
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The fixture's vertex function: `out[vid] = (v, vid)`, `v` its one `uint` attribute.
    const ENTRY: &str = "icb_render_stride_template";

    /// The vertex buffer index the attribute's layout reads; 0 is the function's `out`.
    const ATTRIBUTES: u32 = 1;

    /// Vertices each draw fetches.
    const VERTICES: u32 = 4;

    /// Bytes of `out` one draw writes: a `uint2` a vertex.
    const SEGMENT: u64 = VERTICES as u64 * 8;

    /// The words the attribute buffer holds, `0x10 + e` at element `e`.
    const ELEMENTS: u32 = 64;

    fn ok<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The attribute bytes: `0x10 + e` at element `e`.
    fn attribute_bytes() -> Vec<u8> {
        (0..ELEMENTS)
            .flat_map(|e| (0x10 + e).to_le_bytes())
            .collect()
    }

    /// The fixture's state, rasterization disabled, into an `RGBA32Uint` target, its attribute at
    /// a layout of `MTLBufferLayoutStrideDynamic`; made for indirect command buffers where
    /// `pulled`, which fetches the attribute in the shader.
    fn descriptor(fixture: &crate::Library, entry: &str, pulled: bool) -> RenderPipelineDescriptor {
        let function = (fixture.function(entry)).expect("the function");
        let mut d =
            RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.rasterization_enabled = false;
        d.support_indirect_command_buffers = pulled;
        let mut vertex = VertexDescriptor::new();
        let attribute = VertexAttributeDescriptor::new(VertexFormat::UInt, 0, ATTRIBUTES);
        vertex.attributes.insert(0, attribute);
        (vertex.layouts).insert(ATTRIBUTES, VertexBufferLayoutDescriptor::new(None));
        d.vertex_descriptor = Some(vertex);
        d
    }

    /// One encoder over an `RGBA32Uint` target drawing through `state` as `body` encodes it, run
    /// to completion. Returns whether the shader pulled the sole attribute.
    fn drawn(
        name: &str,
        device: &Device,
        d: &RenderPipelineDescriptor,
        body: impl FnOnce(&mut RenderCommandEncoder),
    ) -> bool {
        let state = state(name, device, d);
        let color = target(device, PixelFormat::RGBA32Uint, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut e = ok(
            name,
            command_buffer.render_command_encoder(&pass(&color, None)),
        );
        ok(name, e.set_render_pipeline_state(&state));
        e.set_cull_mode(CullMode::None);
        body(&mut e);
        e.end_encoding();
        ran(name, &command_buffer);
        state.inner.compiled.draws.bindings.is_empty()
    }

    /// Two vertices of `bytes`, 8 bytes each, read in `format` by the fixture's `float4` and `half4`
    /// attributes hold `want`, and the shader fetched them.
    fn reads_as_floats(
        name: &str,
        device: &Device,
        library: &crate::Library,
        format: VertexFormat,
        bytes: [u8; 16],
        want: [f32; 8],
    ) {
        let mut buffers = Buffers::new(device);
        let attributes = buffers.of(device, &bytes);
        for entry in ["int_attribute_to_float4", "int_attribute_to_half4"] {
            // 2049 is halfway between two half values. The half entry's conversion to
            // 16 bit is the device's own answer (rule 1): rounding to even gives 2048,
            // and a compiler that folds the float -> half -> float round trip returns
            // the fetched 2049 (the conformance ledger's int_attribute_to_half4 rows).
            // That one element takes either value; every other element is exact. This
            // narrows to 2048 alone when the module's half conversion is made exact
            // against such a fold.
            let halfway = format == VertexFormat::Short3 && entry == "int_attribute_to_half4";
            let label = format!("{name}, {format:?}, {entry}");
            let mut d = descriptor(library, entry, false);
            let v = d.vertex_descriptor.as_mut().expect("a descriptor");
            v.attributes.get_mut(&0).expect("attribute").format = format;
            v.layouts.get_mut(&ATTRIBUTES).expect("layout").stride = Some(8);
            let out = buffers.of(device, &[0xee; 32]);
            let pulled = drawn(&label, device, &d, |e| {
                ok(&label, e.set_vertex_buffer(Some(&out), 0, 0));
                ok(
                    &label,
                    e.set_vertex_buffer(Some(&attributes), 0, ATTRIBUTES),
                );
                ok(&label, e.draw_primitives(PrimitiveType::Point, 0, 2, 1, 0));
            });
            assert!(pulled, "{label}");
            let got = first_words(&out, 8);
            let mut want = want.map(f32::to_bits);
            if halfway {
                let read = f32::from_bits(got[6]);
                assert!(
                    read == 2048.0 || read == 2049.0,
                    "{label}: the halfway element reads {read}, not 2048 or 2049"
                );
                want[6] = got[6];
            }
            assert_eq!(got, want, "{label}");
        }
    }

    /// Even with an aligned layout, a device missing the scaled vertex formats must fetch the
    /// integer components in the shader. The unused bytes differ from the missing lanes' 0 and 1.
    #[test]
    fn missing_scaled_formats_pull_integer_attributes_as_floats() {
        use crate::tests::command::on_device::each_device_with;
        use crate::DeviceOptions;
        use metal2vulkan::vk::Format;
        let library = library(&engine_dir().join("dsx_int_attributes.ll"));
        let options = || DeviceOptions {
            described: Some(|mut d| {
                d.formats.formats.remove(&Format::R8G8_USCALED);
                d.formats.formats.remove(&Format::R16G16B16_SSCALED);
                d
            }),
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            for (format, bytes, want) in [
                (
                    VertexFormat::UChar2,
                    [255, 128, 3, 4, 5, 6, 7, 8, 3, 254, 9, 10, 11, 12, 13, 14],
                    [255.0, 128.0, 0.0, 1.0, 3.0, 254.0, 0.0, 1.0],
                ),
                (
                    VertexFormat::Short3,
                    [0, 128, 0, 4, 253, 255, 7, 8, 31, 0, 1, 254, 1, 8, 13, 14],
                    [-32768.0, 1024.0, -3.0, 1.0, 31.0, -511.0, 2049.0, 1.0],
                ),
            ] {
                reads_as_floats(name, &device, &library, format, bytes, want);
            }
        });
    }

    /// No Vulkan vertex format hands a float attribute a 32-bit integer's value, so on every device
    /// the shader fetches and converts it: each component's integer value, the missing ones 0, 0
    /// and 1.
    #[test]
    fn wide_integer_formats_read_as_floats() {
        let library = library(&engine_dir().join("dsx_int_attributes.ll"));
        each_device(|name, _, device| {
            for (format, words, want) in [
                (
                    VertexFormat::UInt,
                    [2047, 9, 31, 9],
                    [2047.0, 0.0, 0.0, 1.0, 31.0, 0.0, 0.0, 1.0],
                ),
                (
                    VertexFormat::Int2,
                    [-2048, 1024, -3, 65504],
                    [-2048.0, 1024.0, 0.0, 1.0, -3.0, 65504.0, 0.0, 1.0],
                ),
            ] {
                let mut bytes = [0; 16];
                let (chunks, _) = bytes.as_chunks_mut::<4>();
                for (to, word) in chunks.iter_mut().zip::<[i32; 4]>(words) {
                    *to = word.to_le_bytes();
                }
                reads_as_floats(name, &device, &library, format, bytes, want);
            }
        });
    }

    /// Give each vertex a distinct word, with padding around it. The draw has no indirect
    /// commands. The device must pull the attribute for each layout its binding cannot fetch.
    #[test]
    fn static_attributes_outside_fixed_function_are_read_in_the_shader() {
        let library = library(&engine_dir().join("icb_render_stride_template.ll"));
        each_device(|name, _, device| {
            let limit = device.core().limits.max_vertex_stride;
            for (offset, stride) in [(0, 4096), (1, 8), (0, 7)] {
                let label = format!("{name}, offset {offset}, stride {stride}, limit {limit}");
                let mut d = descriptor(&library, ENTRY, false);
                let v = d.vertex_descriptor.as_mut().expect("a descriptor");
                v.attributes.get_mut(&0).expect("attribute").offset = offset;
                v.layouts.get_mut(&ATTRIBUTES).expect("layout").stride = Some(stride);
                let mut bytes = vec![0xcc; (stride * VERTICES) as usize];
                let mut want = Vec::new();
                for vertex in 0..VERTICES {
                    let word = 0x9876_5400 + vertex;
                    let at = (offset + vertex * stride) as usize;
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                    want.extend([word, vertex]);
                }
                let mut buffers = Buffers::new(&device);
                let attributes = buffers.of(&device, &bytes);
                let out = buffers.of(&device, &[0xee; SEGMENT as usize]);
                let pulled = drawn(&label, &device, &d, |e| {
                    ok(&label, e.set_vertex_buffer(Some(&out), 0, 0));
                    ok(
                        &label,
                        e.set_vertex_buffer(Some(&attributes), 0, ATTRIBUTES),
                    );
                    ok(
                        &label,
                        e.draw_primitives(PrimitiveType::Point, 0, VERTICES, 1, 0),
                    );
                });
                assert_eq!(first_words(&out, want.len()), want, "{label}");
                if stride > limit || offset % 4 != 0 || stride % 4 != 0 {
                    assert!(pulled, "{label}");
                }
                println!("{label}, pulled {pulled}");
            }
        });
    }

    /// The two pulled layouts of the conformance case vertex-fetch-past-4gib-small-buffer.
    /// A 32-bit multiply would fetch from byte 2 of the 64-byte buffer. Check the ids too:
    /// the fixture stores the attribute and the id sum at the sum's low two bits.
    #[test]
    fn a_pulled_static_stride_does_not_wrap_into_a_small_binding() {
        use metal2vulkan::metal::VertexStepFunction::{PerInstance, PerVertex};
        let library = library(&engine_dir().join("vertex_fetch_reach.ll"));
        const FIRST: u32 = 715_827_883;
        each_device(|name, _, device| {
            for step in [PerVertex, PerInstance] {
                let mut d = descriptor(&library, "vertex_fetch_reach", false);
                let v = d.vertex_descriptor.as_mut().expect("a descriptor");
                let layout = v.layouts.get_mut(&ATTRIBUTES).expect("layout");
                layout.stride = Some(6);
                layout.step_function = step;
                let mut buffers = Buffers::new(&device);
                let attributes = buffers.of(&device, &[0x55; 64]);
                let out = buffers.of(&device, &[0xee; SEGMENT as usize]);
                let pulled = drawn(name, &device, &d, |e| {
                    ok(name, e.set_vertex_buffer(Some(&out), 0, 0));
                    ok(name, e.set_vertex_buffer(Some(&attributes), 0, ATTRIBUTES));
                    let draw = if step == PerVertex {
                        e.draw_primitives(PrimitiveType::Point, FIRST, VERTICES, 1, 0)
                    } else {
                        e.draw_primitives(PrimitiveType::Point, 0, 1, VERTICES, FIRST)
                    };
                    ok(name, draw);
                });
                assert!(pulled, "{name}, {step:?}");
                let got = first_words(&out, SEGMENT as usize / 4);
                for id in FIRST..FIRST + VERTICES {
                    let slot = (id & 3) as usize * 2;
                    assert_eq!(&got[slot..slot + 2], &[0, id], "{name}, {step:?}");
                }
            }
        });
    }

    /// An attribute whose step is `Constant`, fetched in the shader, is checked against its buffer
    /// as any other fetch is. Its displacement is a constant, so nothing but the check keeps one
    /// past the end of a 16-byte buffer out of the next buffer's bytes, which lie in the same block:
    /// it reads zero there, and the buffer's last word where its element ends with the buffer,
    /// whether the attribute's offset takes it that far or the bind's does.
    #[test]
    fn a_constant_step_reads_none_of_the_bytes_past_its_buffer() {
        use metal2vulkan::metal::VertexStepFunction;
        let library = library(&engine_dir().join("icb_render_stride_template.ll"));
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let words: Vec<u8> = (0x10u32..0x14).flat_map(u32::to_le_bytes).collect();
            let attributes = buffers.of(&device, &words);
            let next = buffers.of(&device, &[0x55; 256]);
            let past = next.gpu_address() - attributes.gpu_address();
            // Buffers of one block, 256 bytes apart: the reads past the first lie in the second.
            assert_eq!(past, 256, "{name}");
            for (bind, offset, want) in [
                (0, 0, 0x10),
                (0, 12, 0x13),
                (12, 0, 0x13),
                (0, past, 0),
                (12, past, 0),
            ] {
                let label = format!("{name}, bind offset {bind}, attribute offset {offset}");
                let mut d = descriptor(&library, ENTRY, true);
                let v = d.vertex_descriptor.as_mut().expect("a descriptor");
                v.attributes.get_mut(&0).expect("attribute").offset = offset as u32;
                let layout = v.layouts.get_mut(&ATTRIBUTES).expect("layout");
                layout.stride = Some(offset as u32 + 4);
                layout.step_function = VertexStepFunction::Constant;
                layout.step_rate = 0;
                let out = buffers.of(&device, &[0xee; SEGMENT as usize]);
                let pulled = drawn(&label, &device, &d, |e| {
                    ok(&label, e.set_vertex_buffer(Some(&out), 0, 0));
                    ok(
                        &label,
                        e.set_vertex_buffer(Some(&attributes), bind, ATTRIBUTES),
                    );
                    ok(
                        &label,
                        e.draw_primitives(PrimitiveType::Point, 0, VERTICES, 1, 0),
                    );
                });
                assert!(pulled, "{label}");
                let want: Vec<u32> = (0..VERTICES).flat_map(|v| [want, v]).collect();
                assert_eq!(first_words(&out, want.len()), want, "{label}");
            }
        });
    }

    /// Each draw binds `out` at its own segment and the attributes at a stride of its own, by each
    /// stride-taking bind: 4 and 8 by `set_vertex_buffer_with_attribute_stride`, 12 from bind
    /// offset 4 by `set_vertex_buffer_offset_with_attribute_stride`, 8 by
    /// `set_vertex_bytes_with_attribute_stride`, and 0. Every vertex of every draw writes the
    /// element its stride reaches, `(0x10 + (offset + v · stride) / 4, v)`, through fixed-function
    /// vertex input and through a state made for indirect command buffers alike (in the shader for
    /// both on a device without unified memory).
    #[test]
    fn every_device_draws_each_vertex_at_the_stride_its_bind_set() {
        let library = library(&engine_dir().join("icb_render_stride_template.ll"));
        // Each draw: its bind offset and stride.
        const DRAWS: [(u64, u64); 5] = [(0, 4), (0, 8), (4, 12), (0, 8), (0, 0)];
        let mut want = Vec::new();
        for (at, (offset, stride)) in DRAWS.into_iter().enumerate() {
            for v in 0..u64::from(VERTICES) {
                let element = (offset + v * stride) / 4;
                want.extend([0x10 + element as u32, v as u32]);
            }
            assert_eq!(want.len() as u64, (at as u64 + 1) * SEGMENT / 4);
        }
        each_device(|name, _, device| {
            let pulls = !device.has_unified_memory();
            for pulled in [false, true] {
                let label = format!("{name}, pulled {pulled}");
                let mut buffers = Buffers::new(&device);
                let attributes = buffers.of(&device, &attribute_bytes());
                let out = buffers.of(&device, &vec![0xee; DRAWS.len() * SEGMENT as usize]);
                let in_shader = drawn(&label, &device, &descriptor(&library, ENTRY, pulled), |e| {
                    let draw = |e: &mut RenderCommandEncoder, at: u64| {
                        ok(&label, e.set_vertex_buffer(Some(&out), at * SEGMENT, 0));
                        ok(
                            &label,
                            e.draw_primitives(PrimitiveType::Point, 0, VERTICES, 1, 0),
                        );
                    };
                    let attribute_stride = |e: &mut RenderCommandEncoder, stride| {
                        e.set_vertex_buffer_with_attribute_stride(
                            Some(&attributes),
                            0,
                            stride,
                            ATTRIBUTES,
                        )
                    };
                    ok(&label, attribute_stride(e, 4));
                    draw(e, 0);
                    ok(&label, attribute_stride(e, 8));
                    draw(e, 1);
                    let moved = e.set_vertex_buffer_offset_with_attribute_stride(4, 12, ATTRIBUTES);
                    ok(&label, moved);
                    draw(e, 2);
                    let bytes =
                        e.set_vertex_bytes_with_attribute_stride(&attribute_bytes(), 8, ATTRIBUTES);
                    ok(&label, bytes);
                    draw(e, 3);
                    ok(&label, attribute_stride(e, 0));
                    draw(e, 4);
                });
                assert_eq!(in_shader, pulled || pulls, "{label}");
                let got = first_words(&out, want.len());
                assert_eq!(got, want, "{label}: each vertex's element and id");
            }
            println!("{name}: each vertex at its bind's stride, fixed-function and pulled");
        });
    }

    /// Strides Vulkan's vertex input fetches at none of: 1, 2 and 6, off the attribute's four
    /// bytes, 3 at a bind offset of 4, and `MTLAttributeStrideStatic`, past every device's limit.
    /// Each vertex reads the four bytes its stride reaches, zeros past the buffer, as an Apple M3
    /// Max does (`vertex-stride-buffers-misaligned`, `vertex-stride-buffers-static`), and draws at
    /// 8 before, between and after them read theirs. One content that fetches in the shader
    /// serves them all: the state's pulled twin, or, on a device without unified memory, the state's
    /// own, which fetches so already.
    #[test]
    fn every_device_draws_at_strides_vertex_input_does_not_fetch_at() {
        let library = library(&engine_dir().join("icb_render_stride_template.ll"));
        const DRAWS: [(u64, u64); 8] = [
            (0, 8),
            (0, 1),
            (0, 2),
            (0, 8),
            (4, 3),
            (0, 6),
            (8, u64::MAX),
            (0, 8),
        ];
        let bytes = attribute_bytes();
        let mut want = Vec::new();
        for (offset, stride) in DRAWS {
            for v in 0..VERTICES {
                // The shader's displacement: the vertex times the stride's low 32 bits.
                let at = offset + u64::from(v) * u64::from(stride as u32);
                let element = usize::try_from(at)
                    .ok()
                    .and_then(|at| bytes.get(at..at + 4))
                    .map_or(0, |word| {
                        u32::from_le_bytes(word.try_into().expect("a word"))
                    });
                want.extend([element, v]);
            }
        }
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let attributes = buffers.of(&device, &bytes);
            let out = buffers.of(&device, &vec![0xee; DRAWS.len() * SEGMENT as usize]);
            let before = device.counters().metrics().pulled_twins;
            drawn(name, &device, &descriptor(&library, ENTRY, false), |e| {
                for (at, (offset, stride)) in (0..).zip(DRAWS) {
                    ok(name, e.set_vertex_buffer(Some(&out), at * SEGMENT, 0));
                    let bound = e.set_vertex_buffer_with_attribute_stride(
                        Some(&attributes),
                        offset,
                        stride,
                        ATTRIBUTES,
                    );
                    ok(name, bound);
                    ok(
                        name,
                        e.draw_primitives(PrimitiveType::Point, 0, VERTICES, 1, 0),
                    );
                }
            });
            let got = first_words(&out, want.len());
            assert_eq!(got, want, "{name}: each vertex's element and id");
            let made = device.counters().metrics().pulled_twins - before;
            let pulls = !device.has_unified_memory();
            let twins = u64::from(!pulls);
            assert_eq!(
                made, twins,
                "{name}: one pulled twin for every such draw, pulls {pulls}"
            );
            println!("{name}: each vertex at a stride vertex input does not fetch at");
        });
    }

    /// Bind offsets that are no multiple of the attribute's component size: a draw fetches from
    /// the multiple below, as an Apple M3 Max does (`vertex-offset-misaligned`), whether the offset
    /// comes with the buffer or alone, at a layout's own stride and at the bind's. Vulkan's vertex
    /// input fetches at no other address (`VUID-vkCmdDraw-format-10389`), and where the shader
    /// fetches, in a state made for indirect command buffers and in every state of a device without
    /// unified memory, the draw gives it the multiple below. The buffer ends where the last draw's
    /// last element does, so a check against the offset bound reads zero there.
    #[test]
    fn every_device_rounds_a_vertex_bind_s_offset_down_to_the_component() {
        let library = library(&engine_dir().join("icb_render_stride_template.ll"));
        const OFFSETS: [u64; 6] = [0, 1, 2, 3, 5, 7];
        // Byte `b` holds `0x10 + b`, so an element names the bytes read.
        let bytes: Vec<u8> = (0x10..0x24).collect();
        each_device(|name, _, device| {
            let pulls = !device.has_unified_memory();
            for (format, size) in [
                (VertexFormat::UInt, 4),
                (VertexFormat::UShort, 2),
                (VertexFormat::UChar, 1),
            ] {
                let mut want = Vec::new();
                for offset in OFFSETS {
                    for v in 0..VERTICES {
                        let at = (offset as usize / size) * size + 4 * v as usize;
                        let mut element = [0; 4];
                        element[..size].copy_from_slice(&bytes[at..at + size]);
                        want.extend([u32::from_le_bytes(element), v]);
                    }
                }
                let binds = [(Some(4), false), (Some(4), true), (None, false)];
                let forms = binds.map(|bind| [(bind, false), (bind, true)]);
                for ((stride, alone), pulled) in forms.into_iter().flatten() {
                    let label = format!(
                        "{name}, {format:?}, stride {stride:?}, alone {alone}, pulled {pulled}"
                    );
                    let mut d = descriptor(&library, ENTRY, pulled);
                    let v = d.vertex_descriptor.as_mut().expect("a descriptor");
                    v.attributes.get_mut(&0).expect("attribute").format = format;
                    v.layouts.get_mut(&ATTRIBUTES).expect("layout").stride = stride;
                    let mut buffers = Buffers::new(&device);
                    let attributes = buffers.of(&device, &bytes);
                    let out = buffers.of(&device, &vec![0xee; OFFSETS.len() * SEGMENT as usize]);
                    let in_shader = drawn(&label, &device, &d, |e| {
                        for (at, offset) in (0..).zip(OFFSETS) {
                            ok(&label, e.set_vertex_buffer(Some(&out), at * SEGMENT, 0));
                            let bound = match (stride, alone && at > 0) {
                                (None, _) => e.set_vertex_buffer_with_attribute_stride(
                                    Some(&attributes),
                                    offset,
                                    4,
                                    ATTRIBUTES,
                                ),
                                (_, true) => e.set_vertex_buffer_offset(offset, ATTRIBUTES),
                                (_, false) => {
                                    e.set_vertex_buffer(Some(&attributes), offset, ATTRIBUTES)
                                }
                            };
                            ok(&label, bound);
                            ok(
                                &label,
                                e.draw_primitives(PrimitiveType::Point, 0, VERTICES, 1, 0),
                            );
                        }
                    });
                    assert_eq!(in_shader, pulled || pulls, "{label}");
                    let got = first_words(&out, want.len());
                    assert_eq!(got, want, "{label}: each vertex's element and id");
                }
            }
            println!("{name}: each bind offset rounded down to the component");
        });
    }

    /// A draw rounds the offset of a buffer the shader reads for its attributes alone, and of no
    /// other: a vertex function that takes the buffer as its argument too reads the argument at the
    /// offset itself.
    #[test]
    fn every_device_rounds_no_offset_of_a_buffer_an_argument_takes_too() {
        let library = library(&engine_dir().join("icb_render_stride_template.ll"));
        each_device(|name, _, device| {
            for (index, rounded) in [(ATTRIBUTES, vec![(ATTRIBUTES, 3)]), (0, vec![])] {
                let mut d = descriptor(&library, ENTRY, true);
                let v = d.vertex_descriptor.as_mut().expect("a descriptor");
                let layout = v.layouts.remove(&ATTRIBUTES).expect("layout");
                v.layouts.insert(index, layout);
                v.attributes.get_mut(&0).expect("attribute").buffer_index = index;
                let state = state(name, &device, &d);
                let pulled = state.inner.compiled.draws.pulled.iter();
                let masks: Vec<_> = pulled.map(|pulled| (pulled.index, pulled.mask)).collect();
                assert_eq!(masks, rounded, "{name}: attributes from buffer {index}");
            }
        });
    }

    /// What a draw reads of a buffer whose attributes the shader fetches is known by its layout: how
    /// it steps, its stride, or the bind's, and where its attributes end.
    #[test]
    fn every_device_knows_a_pulled_buffer_by_its_layout() {
        use metal2vulkan::metal::VertexStepFunction::{Constant, PerInstance, PerVertex};
        let library = library(&engine_dir().join("stage_io.ll"));
        let mut vertex = VertexDescriptor::new();
        for (attribute, format, offset, index) in [
            (0, VertexFormat::Float3, 0, 0),
            (1, VertexFormat::Half2, 12, 0),
            (4, VertexFormat::UShort2, 2, 2),
            (7, VertexFormat::UChar4, 0, 3),
        ] {
            let read = VertexAttributeDescriptor::new(format, offset, index);
            vertex.attributes.insert(attribute, read);
        }
        for (index, stride, step, rate) in [
            (0, None, PerVertex, 1),
            (2, Some(32), PerInstance, 1),
            (3, Some(32), Constant, 0),
        ] {
            let mut layout = VertexBufferLayoutDescriptor::new(stride);
            (layout.step_function, layout.step_rate) = (step, rate);
            vertex.layouts.insert(index, layout);
        }
        let known = [
            (0, 3, 16, None, true),
            (2, 1, 6, Some(32), false),
            (3, 0, 4, Some(0), true),
        ]
        .map(|(index, mask, end, stride, per_vertex)| PulledBuffer {
            index,
            mask,
            end,
            stride,
            per_vertex,
        });
        each_device(|name, _, device| {
            let mut d = descriptor(&library, "stage_io_vertex", true);
            d.vertex_descriptor = Some(vertex.clone());
            let state = state(name, &device, &d);
            assert_eq!(state.inner.compiled.draws.pulled, known, "{name}");
        });
    }
}
