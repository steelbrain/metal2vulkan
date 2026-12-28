//! The buffer slots' accesses a compute pipeline state answers, under a device cfg on every device
//! of the cfg's kind. The harness's `scale_offset` reads slot 0 (`device const float4 *`), writes
//! slot 1 (`device float4 *`, which Metal's reflection answers `ReadWrite`) and reads slot 2
//! (`constant float2 &`): `ReadOnly`, `WriteOnly` and `ReadOnly`. `lcg_step` reads and writes
//! slot 0 and reads slot 1: `ReadWrite` and `ReadOnly`. Each is the slot list a dispatch of the
//! state marks in its hazards.
//!
//! A render state answers each stage's: a vertex function's arguments and the buffers its vertex
//! descriptor fetches from, a patch's among them, a fragment function's, and a mesh state's object
//! and mesh functions'. Every state answers whether a function of it may write past its bound
//! slots, as the owned kernels of `engine/a8r_buffers`, `ob2_loaded_pointer`,
//! `ubh_untyped_buffer_handles` and `resident_draws` do through an argument buffer's texture, an
//! address, a resource ID read from an untyped buffer and an indirect command buffer; and a command
//! buffer of one dispatch or draw of a state answers what the state does. Under every cfg, the
//! check a debug build makes of each later content of a state, that it writes no more than the
//! state answers, tells one that does.
//!
//! The states' bitmasks of buffer slots are the same facts, a bit a slot: a compute state's
//! `(used, writable)`, and a render state's `(vertex, fragment)`, used and writable, whose
//! `colored_vertex` reads slots 0 and 1 beside a fragment function of no buffer.
//!
//! A state also answers the slots whose address a function of it may keep, a bit a slot
//! (`kept_addresses`): `ob1_device_address`'s slot 1, whose address it writes out as an integer,
//! and the slot whose address a vertex and a fragment function store; no slot a function only
//! reads and writes through, and none only a vertex descriptor fetches from; and every slot where
//! the state has no function to read.

use crate::hazard::Access;
use crate::pipeline::writes_no_more;

/// A content of a state that writes slot 0 and reads and writes slot 1, reading slot 2, writes no
/// more than the state answers where it writes those or fewer, and more where it writes another
/// slot or past them; a state that may write past them answers for a content that may not.
#[test]
fn a_content_that_writes_what_its_state_does_not_answer_is_told() {
    let (read, write, both) = (Access::Read, Access::Write, Access::ReadWrite);
    let state = [(0, write), (1, both), (2, read)];
    let no_more = |past, later: &[(u32, Access)], later_past| {
        writes_no_more(
            (past, state.iter().copied()),
            (later_past, later.iter().copied()),
        )
    };
    for later in [&state[..], &[], &[(0, both), (1, write)], &[(5, read)]] {
        assert!(no_more(false, later, false), "{later:?}");
    }
    for later in [&[(2, write)], &[(2, both)], &[(3, write)]] {
        assert!(!no_more(false, later, false), "{later:?}");
    }
    assert!(!no_more(false, &state, true), "a write past the slots");
    assert!(no_more(true, &state, false), "none past the slots");
    assert!(no_more(true, &state, true), "both past the slots");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, fixture, kernel_state, library, pass, stage, state, target, Buffers,
    };
    use crate::tests::no_constexpr_samplers;
    use crate::tests::skips::skipped;
    use crate::{
        BindingAccess, ColorAttachmentDescriptor, ComputePipelineDescriptor, Device, DispatchType,
        Error, FunctionDescriptor, Library, MeshPipelineDescriptor, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, RenderPipelineState, Stage, StageSource, TextureUsage,
    };
    use metal2vulkan::metal::{VertexFormat, VertexStepFunction};
    use metal2vulkan::pipeline::{
        LoweringInputs, TessellationDescriptor, VertexAttributeDescriptor,
        VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble_text};

    const READ: BindingAccess = BindingAccess::ReadOnly;
    const WRITE: BindingAccess = BindingAccess::WriteOnly;
    const BOTH: BindingAccess = BindingAccess::ReadWrite;

    /// `result`'s value on device `name`.
    fn ok<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Each kernel's `writes_unbound`, and the same answer of a command buffer that holds one
    /// dispatch of it. Nothing is committed.
    #[test]
    fn every_device_answers_whether_a_kernel_writes_past_its_slots() {
        let workloads = library(&fixtures_dir().join("harness/workloads.ll"));
        let resident = fixture("resident_draws");
        let kernels = [
            (&workloads, "scale_offset", false),
            (&workloads, "lcg_step", false),
            (&resident, "rd_touch", false),
            // An argument buffer's textures, one read and one only written.
            (&fixture("a8r_buffers"), "a8r_held", true),
            // The address a buffer holds.
            (&fixture("ob2_loaded_pointer"), "ob2_loaded_pointer", true),
            // The resource IDs of a buffer declared `void *`.
            (&fixture("ubh_untyped_buffer_handles"), "ubh_storage", true),
            // The indirect command buffer an argument buffer names.
            (&resident, "rd_encode", true),
        ];
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let zeros = buffers.of(&device, &[0; 256]);
            let queue = ok(name, device.new_command_queue(4));
            for (library, kernel, want) in kernels {
                let case = format!("{name}: {kernel}");
                let state = kernel_state(&device, library, kernel);
                assert_eq!(state.writes_unbound(), want, "{case}");
                let command_buffer = ok(name, queue.command_buffer());
                assert!(!command_buffer.writes_unbound(), "{case}: no command");
                let mut encoder = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                ok(name, encoder.set_compute_pipeline_state(&state));
                for index in 0..3 {
                    ok(name, encoder.set_buffer(Some(&zeros), 0, index));
                }
                ok(name, encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]));
                encoder.end_encoding();
                assert_eq!(
                    command_buffer.writes_unbound(),
                    state.writes_unbound(),
                    "{case}: one dispatch"
                );
            }
        });
    }

    /// The state of `vertex` with `fragment` into one `color` target, or with rasterization
    /// disabled where there is no fragment function.
    fn render(
        vertex: StageSource,
        fragment: Option<(StageSource, PixelFormat)>,
    ) -> RenderPipelineDescriptor {
        let mut d = RenderPipelineDescriptor::new(vertex);
        match fragment {
            Some((fragment, color)) => {
                d.fragment = Some(fragment);
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(color));
            }
            None => d.rasterization_enabled = false,
        }
        d
    }

    /// The vertex descriptor of `attributes` (format, offset, buffer), in index order, over
    /// `layouts` (stride, step function), in buffer order.
    fn fetches(
        attributes: &[(u32, VertexFormat, u32, u32)],
        layouts: &[(u32, VertexStepFunction)],
    ) -> VertexDescriptor {
        let mut d = VertexDescriptor::new();
        for &(at, format, offset, buffer) in attributes {
            let attribute = VertexAttributeDescriptor::new(format, offset, buffer);
            d.attributes.insert(at, attribute);
        }
        for (buffer, &(stride, step)) in (0..).zip(layouts) {
            let mut layout = VertexBufferLayoutDescriptor::new(Some(stride));
            layout.step_function = step;
            d.layouts.insert(buffer, layout);
        }
        d
    }

    /// `state`'s accesses are `vertex`'s and `fragment`'s, and none for a stage it does not have.
    fn answers(
        case: &str,
        state: &RenderPipelineState,
        vertex: &[(u32, BindingAccess)],
        fragment: &[(u32, BindingAccess)],
    ) {
        let of = |stage| state.buffer_accesses(stage);
        assert_eq!(of(Stage::Vertex), vertex, "{case}: the vertex function");
        assert_eq!(
            of(Stage::Fragment),
            fragment,
            "{case}: the fragment function"
        );
        for other in [Stage::Object, Stage::Mesh, Stage::Kernel] {
            assert_eq!(of(other), [], "{case}: {other:?}");
        }
    }

    /// Each stage's buffer accesses of a state of a vertex and a fragment function, the buffers a
    /// vertex descriptor fetches from among the vertex function's, and `writes_unbound`; a command
    /// buffer that holds one draw of the state answers it too. Nothing is committed.
    #[test]
    fn every_device_answers_a_render_state_s_accesses() {
        let (examples, resident) = (examples(), fixture("resident_draws"));
        let (ids, inputs) = (fixture("primitive_ids"), fixture("ob3_vertex_input"));
        let color = PixelFormat::RGBA8Unorm;
        let plain = |fragment| Some((stage(&resident, fragment), color));
        let counts = || stage(&ids, "pi_counts");
        let mut fetching = render(stage(&inputs, "ob3_vertex_input"), None);
        fetching.vertex_descriptor = Some(fetches(
            &[(0, VertexFormat::UInt, 0, 0)],
            &[(4, VertexStepFunction::PerVertex)],
        ));
        // The vertex function's slots, the fragment function's, and a write past them.
        type Case<'a> = (
            &'a str,
            RenderPipelineDescriptor,
            &'a [(u32, BindingAccess)],
            &'a [(u32, BindingAccess)],
            bool,
        );
        let cases: [Case; 5] = [
            (
                "two slots read",
                descriptor(&examples, "colored_fragment", color),
                &[(0, READ), (1, READ)],
                &[],
                false,
            ),
            (
                "a slot counted into beside two read",
                render(counts(), plain("rd_color_fragment")),
                &[(0, READ), (1, READ), (2, BOTH)],
                &[],
                false,
            ),
            (
                "a fetched buffer beside a written slot",
                fetching,
                &[(0, READ), (1, WRITE)],
                &[],
                false,
            ),
            (
                "an argument buffer read by each function",
                render(
                    stage(&resident, "rd_entry_vertex"),
                    plain("rd_entry_fragment"),
                ),
                &[(0, READ)],
                &[(0, READ)],
                false,
            ),
            (
                "an address the fragment function counts through",
                render(counts(), plain("rd_tally_fragment")),
                &[(0, READ), (1, READ), (2, BOTH)],
                &[(0, READ)],
                true,
            ),
        ];
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let zeros = buffers.of(&device, &[0; 256]);
            let target = target(&device, color, TextureUsage::RENDER_TARGET);
            let queue = ok(name, device.new_command_queue(4));
            for (what, descriptor, vertex, fragment, past) in &cases {
                let case = format!("{name}: {what}");
                let state = state(name, &device, descriptor);
                answers(&case, &state, vertex, fragment);
                assert_eq!(state.writes_unbound(), *past, "{case}");
                let command_buffer = ok(name, queue.command_buffer());
                let mut encoder = ok(
                    name,
                    command_buffer.render_command_encoder(&pass(&target, None)),
                );
                ok(name, encoder.set_render_pipeline_state(&state));
                for index in 0..3 {
                    ok(name, encoder.set_vertex_buffer(Some(&zeros), 0, index));
                }
                ok(name, encoder.set_fragment_buffer(Some(&zeros), 0, 0));
                ok(
                    name,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                );
                encoder.end_encoding();
                assert_eq!(
                    command_buffer.writes_unbound(),
                    state.writes_unbound(),
                    "{case}: one draw"
                );
            }
        });
    }

    /// A post-tessellation vertex function's accesses: the buffers its control points and its
    /// patch's inputs are fetched from, beside the slot it writes; and its state's write past the
    /// slots is its fragment function's.
    #[test]
    fn every_device_answers_a_patch_state_s_accesses() {
        let color = PixelFormat::RGBA8Unorm;
        let tally = stage(&fixture("resident_draws"), "rd_tally_fragment");
        let steps = [
            VertexStepFunction::PerPatchControlPoint,
            VertexStepFunction::PerPatch,
        ];
        let points = stage(&fixture("tessellation"), "tess_triangle_points");
        let mut past = render(points, Some((tally, color)));
        past.vertex_descriptor = Some(fetches(
            &[
                (0, VertexFormat::Float4, 0, 0),
                (1, VertexFormat::Half2, 16, 0),
                (2, VertexFormat::UChar4, 20, 0),
                (5, VertexFormat::Float4, 0, 1),
            ],
            &[(24, steps[0]), (16, steps[1])],
        ));
        let writes = stage(&fixture("ob3_control_point"), "ob3_control_point");
        let mut writes = render(writes, None);
        writes.vertex_descriptor = Some(fetches(
            &[(0, VertexFormat::UInt, 0, 0), (1, VertexFormat::UInt, 0, 1)],
            &[(4, steps[0]), (4, steps[1])],
        ));
        for d in [&mut past, &mut writes] {
            d.tessellation = Some(TessellationDescriptor::default());
        }
        each_device(|name, _, device| {
            let writes = state(name, &device, &writes);
            answers(name, &writes, &[(0, READ), (1, READ), (2, WRITE)], &[]);
            assert!(!writes.writes_unbound(), "{name}: a slot written");
            let past = state(name, &device, &past);
            answers(name, &past, &[(0, READ), (1, READ)], &[(0, READ)]);
            assert!(past.writes_unbound(), "{name}: an address written");
        });
    }

    /// The library of the fixture `stem`, the one `from` of its text replaced with `to`.
    fn edited(stem: &str, from: &str, to: &str) -> Library {
        let path = engine_dir().join(format!("{stem}.ll"));
        let text = std::fs::read_to_string(&path).expect("the fixture");
        assert_eq!(text.matches(from).count(), 1, "{stem}: one place");
        Library::from_air(&llvm_assemble_text(&text.replace(from, to))).expect("the library")
    }

    /// The slots whose address each kernel may keep, asked twice: none of one that only reads and
    /// writes through its slots, or stores an address it loaded; the slot of one that writes its
    /// address out; and every slot of a kernel the consumer compiled.
    #[test]
    fn every_device_answers_the_slots_whose_address_a_kernel_keeps() {
        let workloads = library(&fixtures_dir().join("harness/workloads.ll"));
        let address = fixture("ob1_device_address");
        let kernels = [
            (&workloads, "scale_offset", 0),
            (&workloads, "lcg_step", 0),
            (&fixture("ob2_loaded_pointer"), "ob2_loaded_pointer", 0),
            (&address, "ob1_device_address", 0b010),
        ];
        each_device(|name, _, device| {
            for (library, kernel, want) in kernels {
                let state = kernel_state(&device, library, kernel);
                for asked in ["first", "again"] {
                    let kept = state.kept_addresses();
                    assert_eq!(kept, want, "{name}: {kernel}: {asked}: {kept:#b}");
                }
            }
            let function = FunctionDescriptor::new(workloads.function("lcg_step").expect("it"));
            let compiled = (device.translator())
                .compile_function(&function, &LoweringInputs::new(), &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: compiled: {error}"));
            let descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
            let state = ok(
                name,
                device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers),
            );
            assert_eq!(state.kept_addresses(), u32::MAX, "{name}: compiled");
        });
    }

    /// The slots whose address each stage's function of a render state may keep: none of two that
    /// only read; the slot whose address a vertex function stores, beside a slot only its vertex
    /// descriptor fetches from; and the slot whose address a fragment function stores. Another
    /// stage keeps none, a function the consumer compiled every slot, and a mesh state answers
    /// every slot for each.
    #[test]
    fn every_device_answers_the_slots_whose_address_a_draw_s_functions_keep() {
        let color = PixelFormat::RGBA8Unorm;
        let (examples, ids) = (examples(), fixture("primitive_ids"));
        let points = edited(
            "ob3_vertex_input",
            "store i32 %0, ptr addrspace(1) %5, align 4",
            "store ptr addrspace(1) %5, ptr addrspace(1) %1, align 8",
        );
        let mut vertex = render(stage(&points, "ob3_vertex_input"), None);
        vertex.vertex_descriptor = Some(fetches(
            &[(0, VertexFormat::UInt, 0, 0)],
            &[(4, VertexStepFunction::PerVertex)],
        ));
        let tally = edited(
            "resident_draws",
            "  %5 = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) captures(none) %4, i32 1, i32 0, i32 2, i1 true) #7\n  ret <4 x half>",
            "  store ptr addrspace(2) %0, ptr addrspace(1) %4, align 8\n  ret <4 x half>",
        );
        let cases = [
            (
                "read alone",
                descriptor(&examples, "colored_fragment", color),
                (0, 0),
            ),
            ("a vertex function's", vertex, (0b10, 0)),
            (
                "a fragment function's",
                render(
                    stage(&ids, "pi_counts"),
                    Some((stage(&tally, "rd_tally_fragment"), color)),
                ),
                (0, 0b1),
            ),
        ];
        let barrier = fixture("mesh_barrier");
        let mut mesh = MeshPipelineDescriptor::new(stage(&barrier, "mesh_barrier_writer"));
        mesh.fragment = Some(stage(&barrier, "mesh_barrier_fragment"));
        mesh.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        each_device(|name, _, device| {
            for (what, descriptor, want) in &cases {
                let state = state(name, &device, descriptor);
                for asked in ["first", "again"] {
                    let kept = (
                        state.kept_addresses(Stage::Vertex),
                        state.kept_addresses(Stage::Fragment),
                    );
                    assert_eq!(kept, *want, "{name}: {what}: {asked}");
                }
                assert_eq!(state.kept_addresses(Stage::Mesh), 0, "{name}: {what}");
            }
            let mut d = descriptor(&examples, "colored_fragment", color);
            let StageSource::Function(function) = &d.vertex else {
                unreachable!("a Function descriptor");
            };
            let compiled = (device.translator())
                .compile_function(function, &LoweringInputs::new(), &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: compiled: {error}"));
            d.vertex = StageSource::Compiled(compiled);
            let kept = state(name, &device, &d).kept_addresses(Stage::Vertex);
            assert_eq!(kept, u32::MAX, "{name}: a compiled vertex function");
            if !(device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME)
            {
                skipped(name, "no mesh set");
                return;
            }
            let state = ok(
                name,
                device.new_mesh_render_pipeline_state(&mesh, no_constexpr_samplers),
            );
            for stage in [Stage::Object, Stage::Mesh, Stage::Fragment, Stage::Vertex] {
                assert_eq!(state.kept_addresses(stage), u32::MAX, "{name}: {stage:?}");
            }
        });
    }

    /// The library of the fixture `stem`, `slot` of its text (a store or an address of the buffer
    /// at a slot) in its place with the buffer whose address the slot's first word holds.
    fn through_an_address(stem: &str, slot: &str, held: &str) -> Library {
        let path = engine_dir().join(format!("{stem}.ll"));
        let text = std::fs::read_to_string(&path).expect("the fixture");
        assert_eq!(text.matches(slot).count(), 1, "{stem}: one place");
        let load = format!("  %held = load ptr addrspace(1), ptr addrspace(1) {held}, align 8\n");
        let past = load + &slot.replace(held, "%held");
        Library::from_air(&llvm_assemble_text(&text.replace(slot, &past))).expect("the library")
    }

    /// A mesh state's object, mesh and fragment functions each answer their own accesses, and a
    /// write past the slots of any one of the three is the state's.
    #[test]
    fn every_device_answers_a_mesh_state_s_accesses() {
        let (barrier, grid) = (fixture("mesh_barrier"), fixture("mesh_object_grid"));
        let resident = fixture("resident_draws");
        let mesh_past = through_an_address(
            "mesh_barrier",
            "  store <4 x i32> <i32 3, i32 2, i32 1, i32 7>, ptr addrspace(1) %1,",
            "%1",
        );
        let object_past = through_an_address(
            "mesh_object_grid",
            "  %18 = getelementptr inbounds %\"struct.metal::_atomic\", ptr addrspace(1) %5,",
            "%5",
        );
        let made = |device: &Device, functions: [Option<(&Library, &str)>; 3], color| {
            let [object, mesh, fragment] =
                functions.map(|function| function.map(|(library, name)| stage(library, name)));
            let mut d = MeshPipelineDescriptor::new(mesh.expect("a mesh function"));
            d.object = object;
            d.fragment = fragment;
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(color));
            device.new_mesh_render_pipeline_state(&d, no_constexpr_samplers)
        };
        let words = PixelFormat::RGBA32Uint;
        let fragment = Some((&barrier, "mesh_barrier_fragment"));
        let grid_mesh = Some((&grid, "mesh_object_grid_mesh"));
        let grid_fragment = Some((&grid, "mesh_object_grid_fragment"));
        // Each case's object, mesh and fragment functions, their slots, and a write past them.
        type Accesses<'a> = [&'a [(u32, BindingAccess)]; 3];
        type Functions<'a> = [Option<(&'a Library, &'a str)>; 3];
        let cases: [(Functions, PixelFormat, Accesses, bool); 6] = [
            (
                [
                    Some((&barrier, "mesh_barrier_object")),
                    Some((&barrier, "mesh_barrier_mesh")),
                    Some((&barrier, "mesh_barrier_fragment_writer")),
                ],
                words,
                [&[(0, READ)], &[], &[(0, WRITE)]],
                false,
            ),
            (
                [None, Some((&barrier, "mesh_barrier_writer")), fragment],
                words,
                [&[], &[(0, WRITE)], &[]],
                false,
            ),
            (
                [
                    Some((&grid, "mesh_object_grid_object")),
                    grid_mesh,
                    grid_fragment,
                ],
                words,
                [&[(0, BOTH)], &[], &[]],
                false,
            ),
            (
                [None, grid_mesh, Some((&resident, "rd_tally_fragment"))],
                PixelFormat::RGBA8Unorm,
                [&[], &[], &[(0, READ)]],
                true,
            ),
            (
                [None, Some((&mesh_past, "mesh_barrier_writer")), fragment],
                words,
                [&[], &[(0, READ)], &[]],
                true,
            ),
            (
                [
                    Some((&object_past, "mesh_object_grid_object")),
                    grid_mesh,
                    grid_fragment,
                ],
                words,
                [&[(0, BOTH)], &[], &[]],
                true,
            ),
        ];
        each_device(|name, _, device| {
            if !(device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME)
            {
                skipped(name, "no mesh set");
                return;
            }
            for (functions, color, slots, past) in &cases {
                let case = format!("{name}: {:?}", functions.map(|f| f.map(|(_, name)| name)));
                let state = ok(&case, made(&device, *functions, *color));
                let accesses = [Stage::Object, Stage::Mesh, Stage::Fragment]
                    .map(|stage| state.buffer_accesses(stage));
                assert_eq!(accesses, slots.map(<[_]>::to_vec), "{case}");
                assert_eq!(state.buffer_accesses(Stage::Vertex), [], "{case}");
                assert_eq!(state.writes_unbound(), *past, "{case}");
                // The first mask is the object's and the mesh's slots together; a write past the
                // slots answers every one.
                let masks = |written: bool| {
                    let [object, mesh, fragment] = slots.map(|of| {
                        (of.iter())
                            .filter(|(_, access)| !written || *access != READ)
                            .fold(0, |mask, (slot, _)| mask | 1 << slot)
                    });
                    match past {
                        true => (u32::MAX, u32::MAX),
                        false => (object | mesh, fragment),
                    }
                };
                assert_eq!(state.used_buffer_masks(), masks(false), "{case}: used");
                assert_eq!(
                    state.writable_buffer_masks(),
                    masks(true),
                    "{case}: writable"
                );
            }
        });
    }

    #[test]
    fn every_device_answers_a_state_s_buffer_accesses() {
        let workloads = library(&fixtures_dir().join("harness/workloads.ll"));
        let cases = [
            (
                "scale_offset",
                vec![
                    (0, BindingAccess::ReadOnly),
                    (1, BindingAccess::WriteOnly),
                    (2, BindingAccess::ReadOnly),
                ],
                (0b111, 0b010),
            ),
            (
                "lcg_step",
                vec![(0, BindingAccess::ReadWrite), (1, BindingAccess::ReadOnly)],
                (0b11, 0b01),
            ),
        ];
        each_device(|name, _, device| {
            for (kernel, want, masks) in &cases {
                let function = workloads.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                assert_eq!(&state.buffer_accesses(), want, "{name}: {kernel}");
                assert_eq!(state.buffer_masks(), *masks, "{name}: {kernel}: masks");
            }
            println!("{name}: two kernels' buffer accesses answered");
        });
    }

    #[test]
    fn every_device_answers_a_render_state_s_buffer_masks() {
        let library = examples();
        each_device(|name, _, device| {
            let descriptor = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            let state = state(name, &device, &descriptor);
            assert_eq!(state.used_buffer_masks(), (0b11, 0), "{name}: used");
            assert_eq!(state.writable_buffer_masks(), (0, 0), "{name}: writable");
            println!("{name}: a render state's buffer masks answered");
        });
    }
}
