//! A function's constant tables past the floor (`crate::constants`), under a device cfg on every
//! device of the cfg's kind: two tables of the shape of a marching cubes kernel's, `edges[256]` and
//! `triangles[r][16]`, whose elements say their place, at `r` 496 (32 KiB, which a chunk of
//! the ring holds) and 3392 (218,112 bytes, a block of their own). The kernel `cells`, the vertex
//! function `cells_vertex` and the fragment function `cells_fragment` each read both tables at
//! elements a buffer names, every element of `triangles` and `edges` among them, and one 4 MiB past
//! the tables' end, which reads zero.
//!
//! Each content holds its data once, whatever its dispatches and draws, and nothing before the
//! first of them.
//!
//! A state's other modules hold data of their own. The kernels `grouped` and `summed` show their
//! threadgroup in what they write, so that a grid that ends in a partial threadgroup runs the
//! partial-threadgroups variant, and `summed` adds a sum over its SIMD group, so that a threadgroup
//! of 48 threads runs an emulated-SIMD-group module where the state's own module runs only whole
//! groups. The module that ran holds its data when the dispatch is recorded, which the test looks
//! at before it commits the work.
//!
//! The kernel `chosen` reads a table of 256 elements, which the module could hold, through a
//! pointer that is the table where the address its argument buffer holds is null and that address
//! where it is not.
//!
//! `llvm-as` assembles the functions; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::encoder::{decide, Module};
    use crate::pipeline::Need;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{run, state as render_state, Buffers};
    use crate::tests::indirect::on_device::function;
    use crate::tests::labels::Label;
    use crate::{
        Buffer, ComputePipelineDescriptor, Dispatch, DispatchType, Library, PrimitiveType,
        RenderPassDescriptor, RenderPipelineDescriptor, Resource, ResourceUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The pass's width: a draw's fragments are `WIDTH` elements a row.
    const WIDTH: u32 = 256;

    /// Element `i` of `edges`.
    fn edge(i: u32) -> u32 {
        i.wrapping_mul(0x9E37_79B9) >> 20
    }

    /// Element `i` of `triangles`, its rows end to end: never of `edges`' bits.
    fn triangle(i: u32) -> u32 {
        (i.wrapping_mul(2_654_435_761) ^ 0x5555_5555) & !0xFFF
    }

    /// What a function of `rows` rows of triangles writes for element `i`.
    fn want(rows: u32, i: u32) -> u32 {
        let triangle = if i < 16 * rows { triangle(i) } else { 0 };
        triangle ^ edge(i & 255)
    }

    /// The functions over `rows` rows of triangles.
    fn module(rows: u32) -> String {
        let list = |words: std::ops::Range<u32>, of: fn(u32) -> u32| {
            let words: Vec<String> = words.map(|i| format!("i32 {}", of(i) as i32)).collect();
            format!("[{}]", words.join(", "))
        };
        let triangles: Vec<String> = (0..rows)
            .map(|r| format!("[16 x i32] {}", list(16 * r..16 * r + 16, triangle)))
            .collect();
        // The element `b1[%at]` names.
        let read = format!(
            "  %to = zext i32 %at to i64
  %from = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %to
  %i = load i32, ptr addrspace(1) %from, align 4
  %row = lshr i32 %i, 4
  %column = and i32 %i, 15
  %t = getelementptr inbounds [{rows} x [16 x i32]], ptr addrspace(2) @triangles, i32 0, i32 %row, i32 %column
  %x = load i32, ptr addrspace(2) %t, align 4
  %low = and i32 %i, 255
  %e = getelementptr inbounds [256 x i32], ptr addrspace(2) @edges, i32 0, i32 %low
  %y = load i32, ptr addrspace(2) %e, align 4
  %z = xor i32 %x, %y"
        );
        // `word`, stored at `b0[%at]`.
        let write = |word: &str| {
            format!(
                "  %out = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %to
  store i32 {word}, ptr addrspace(1) %out, align 4"
            )
        };
        let cell = format!("{read}\n{}", write("%z"));
        let write = write("%shown");
        format!(
            r#"; Owned synthetic functions: constant tables read at elements a buffer names.
source_filename = "constant_data.metal"

@triangles = internal addrspace(2) constant [{rows} x [16 x i32]] [{triangles}], align 4
@edges = internal addrspace(2) constant [256 x i32] {edges}, align 4

define void @cells(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %at) {{
{cell}
  ret void
}}

define void @grouped(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %at, i32 %group) {{
{read}
  %shown = add i32 %z, %group
{write}
  ret void
}}

define void @summed(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %at, i32 %group) {{
{read}
  %threads = tail call i32 @air.simd_sum.u.i32(i32 1) #0
  %high = shl i32 %group, 8
  %own = add i32 %high, %threads
  %shown = add i32 %z, %own
{write}
  ret void
}}

declare i32 @air.simd_sum.u.i32(i32) #0

attributes #0 = {{ convergent nounwind }}

define <4 x float> @cells_vertex(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %at) {{
{cell}
  %right = and i32 %at, 1
  %up = lshr i32 %at, 1
  %r = uitofp i32 %right to float
  %u = uitofp i32 %up to float
  %r4 = fmul float %r, 4.0
  %u4 = fmul float %u, 4.0
  %px = fadd float %r4, -1.0
  %py = fadd float %u4, -1.0
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %px, i64 0
  %p1 = insertelement <4 x float> %p0, float %py, i64 1
  ret <4 x float> %p1
}}

define void @cells_fragment(<4 x float> %pos, ptr addrspace(1) %b0, ptr addrspace(1) %b1) {{
  %fx = extractelement <4 x float> %pos, i64 0
  %fy = extractelement <4 x float> %pos, i64 1
  %cx = fptoui float %fx to i32
  %cy = fptoui float %fy to i32
  %line = mul i32 %cy, {WIDTH}
  %at = add i32 %line, %cx
{cell}
  ret void
}}

!air.kernel = !{{!0, !17, !18}}
!air.vertex = !{{!1}}
!air.fragment = !{{!2}}
!0 = !{{ptr @cells, !3, !4}}
!1 = !{{ptr @cells_vertex, !5, !6}}
!2 = !{{ptr @cells_fragment, !3, !7}}
!3 = !{{}}
!4 = !{{!10, !11, !12}}
!5 = !{{!8}}
!6 = !{{!10, !11, !13}}
!7 = !{{!14, !15, !16}}
!8 = !{{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!10 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b0"}}
!11 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b1"}}
!12 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}}
!13 = !{{i32 2, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}}
!14 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}}
!15 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b0"}}
!16 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b1"}}
!17 = !{{ptr @grouped, !3, !19}}
!18 = !{{ptr @summed, !3, !19}}
!19 = !{{!10, !11, !12, !20}}
!20 = !{{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"group"}}
"#,
            triangles = triangles.join(", "),
            edges = list(0..256, edge),
        )
    }

    /// `words` as a buffer's bytes.
    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The first `count` words of `buffer`, whose writers completed.
    fn words(buffer: &Buffer, count: usize) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the work that wrote the buffer completed, and its writes reach the host; the
        // buffer holds at least `count` words.
        unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), count) }.to_vec()
    }

    #[test]
    fn every_device_reads_constant_tables_past_the_floor_in_every_stage() {
        for (rows, label) in [
            (496u32, Label::ConstantDataChunk),
            (3392, Label::ConstantDataBlock),
        ] {
            let bitcode = match llvm_assemble_text(&module(rows)) {
                Ok(bitcode) => bitcode,
                Err(AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: {why}");
                    return;
                }
                Err(error) => panic!("constant_data: {error:?}"),
            };
            let library = Library::from_air(&bitcode).expect("the library");
            // Every element, one far past the end, then whole rows of the draw's pass.
            let mut at: Vec<u32> = (0..16 * rows).collect();
            at.push(1 << 20);
            while !at.len().is_multiple_of(WIDTH as usize) {
                at.push(at.len() as u32 % (16 * rows));
            }
            let count = at.len();
            let of_each: Vec<u32> = at.iter().map(|&i| want(rows, i)).collect();
            each_device(label, |name, _, device| {
                let what = format!("{name}: {rows} rows");
                let queue = device.new_command_queue(2).expect("a queue");
                let mut buffers = Buffers::sized(&device, 4 << 20);
                let input = buffers.of(&device, &bytes(&at));
                let mut out = || buffers.of(&device, &bytes(&vec![0xEEEE_EEEE; count]));
                let (first, second, drawn) = (out(), out(), out());
                let vertices = out();

                let descriptor = ComputePipelineDescriptor::new(function(&library, "cells"));
                let kernel = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
                let data = (kernel.inner.compiled.whole.interface.constant_data.as_ref())
                    .unwrap_or_else(|| panic!("{what}: the module holds the tables"));
                assert_eq!(data.address(), 0, "{what}: held before a dispatch");
                let commands = queue.command_buffer().expect("a command buffer");
                let mut encoder =
                    (commands.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                encoder.set_compute_pipeline_state(&kernel).expect("state");
                encoder.set_buffer(Some(&input), 0, 1).expect("b1");
                let mut held = Vec::new();
                for out in [&first, &second] {
                    encoder.set_buffer(Some(out), 0, 0).expect("b0");
                    (encoder.dispatch_threads([count as u32, 1, 1], [64, 1, 1]))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    held.push(data.address());
                }
                encoder.end_encoding();
                run(name, &commands);
                assert!(held[0] != 0 && held[0] % 16 == 0, "{what}: {held:x?}");
                assert_eq!(held[0], held[1], "{what}: held once");
                for out in [&first, &second] {
                    assert!(
                        words(out, count) == of_each,
                        "{what}: the kernel's elements"
                    );
                }

                let mut d = RenderPipelineDescriptor::new(function(&library, "cells_vertex"));
                d.fragment = Some(function(&library, "cells_fragment"));
                let render = render_state(name, &device, &d);
                assert_eq!(
                    render.inner.compiled.draws.constant_data.len(),
                    2,
                    "{what}: each function's"
                );
                let pass = RenderPassDescriptor {
                    render_target_width: WIDTH,
                    render_target_height: count as u32 / WIDTH,
                    default_raster_sample_count: 1,
                    ..RenderPassDescriptor::default()
                };
                let commands = queue.command_buffer().expect("a command buffer");
                let mut encoder = (commands.render_command_encoder(&pass)).expect("an encoder");
                encoder.set_render_pipeline_state(&render).expect("state");
                (encoder.set_vertex_buffer(Some(&vertices), 0, 0)).expect("b0");
                (encoder.set_vertex_buffer(Some(&input), 0, 1)).expect("b1");
                (encoder.set_fragment_buffer(Some(&drawn), 0, 0)).expect("b0");
                (encoder.set_fragment_buffer(Some(&input), 0, 1)).expect("b1");
                (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                encoder.end_encoding();
                run(name, &commands);
                assert_eq!(words(&vertices, 3), of_each[..3], "{what}: the vertices'");
                assert!(words(&drawn, count) == of_each, "{what}: the fragments'");
                println!("{what}: {count} elements in each of three stages");
            });
        }
    }

    #[test]
    fn every_device_holds_the_constant_data_of_the_module_a_dispatch_runs() {
        const ROWS: u32 = 496;
        /// Every element and 32 more: a whole number of threadgroups of 48.
        const WHOLE: u32 = 16 * ROWS + 32;
        /// No whole number of threadgroups of 64 or 48.
        const RAGGED: u32 = WHOLE - 18;
        let bitcode = match llvm_assemble_text(&module(ROWS)) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("constant_data: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let at: Vec<u32> = (0..WHOLE).map(|i| i % (16 * ROWS)).collect();
        each_device(Label::ConstantDataModules, |name, _, device| {
            let queue = device.new_command_queue(1).expect("a queue");
            let mut buffers = Buffers::sized(&device, 1 << 20);
            let input = buffers.of(&device, &bytes(&at));
            for (entry, grid, size, ragged) in [
                ("grouped", RAGGED, 64u32, true),
                ("summed", RAGGED, 64, true),
                ("summed", WHOLE, 48, false),
                ("summed", RAGGED, 48, true),
            ] {
                let what = format!("{name}: {entry}, {grid} threads by {size}");
                let out = buffers.of(&device, &bytes(&[0xEEEE_EEEE; WHOLE as usize]));
                // A state of its own, no module of which holds its data yet.
                let descriptor = ComputePipelineDescriptor::new(function(&library, entry));
                let state = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
                let before = device.counters().metrics();
                let commands = queue.command_buffer().expect("a command buffer");
                let mut encoder =
                    (commands.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("state");
                encoder.set_buffer(Some(&out), 0, 0).expect("b0");
                encoder.set_buffer(Some(&input), 0, 1).expect("b1");
                (encoder.dispatch_threads([grid, 1, 1], [size, 1, 1]))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                encoder.end_encoding();
                // What the dispatch ran, decided as it decided it: a variant it lowered is made.
                let size3 = [size, 1, 1];
                let max = device.core().limits.max_shared_memory;
                let direct = Dispatch::Threads([grid, 1, 1]).direct(size3);
                let (_, module, kernel) =
                    (decide(&state.inner.compiled, direct, size3, max, Need::Key))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                let data = (kernel.interface.constant_data.as_ref())
                    .unwrap_or_else(|| panic!("{what}: the module {module:?} holds the tables"));
                // Before the commit: no device runs a module whose tables are nowhere.
                assert_ne!(data.address(), 0, "{what}: the data of {module:?}");
                run(name, &commands);
                let after = device.counters().metrics();
                let emulated = matches!(module, Module::Emulated | Module::EmulatedPartial);
                assert_eq!(
                    (
                        after.partial_variant_ragged_grids - before.partial_variant_ragged_grids,
                        after.emulated_simdgroup_dispatches - before.emulated_simdgroup_dispatches,
                    ),
                    (u64::from(ragged), u64::from(emulated)),
                    "{what}: {module:?}"
                );
                let shown = |i: u32| {
                    let (group, first) = (i / size, i / size * size);
                    let threads = size.min(grid - first) - (i - first) / 32 * 32;
                    match entry {
                        "grouped" => group,
                        _ => (group << 8) + threads.min(32),
                    }
                };
                let expected: Vec<u32> = (0..WHOLE)
                    .map(|i| match i < grid {
                        true => want(ROWS, at[i as usize]).wrapping_add(shown(i)),
                        false => 0xEEEE_EEEE,
                    })
                    .collect();
                let got = words(&out, WHOLE as usize);
                let wrong = (0..WHOLE as usize).find(|&i| got[i] != expected[i]);
                assert_eq!(wrong, None, "{what}: the first wrong element of {module:?}");
                println!("{what}: {module:?}");
            }
        });
    }

    /// `chosen`: `b0[at] = (*b1 ? *b1 : edges)[at]`.
    fn chosen() -> String {
        let edges: Vec<String> = (0..256)
            .map(|i| format!("i32 {}", edge(i) as i32))
            .collect();
        format!(
            r#"; Owned synthetic function: a table or the buffer an argument buffer names.
source_filename = "chosen.metal"

@edges = internal addrspace(2) constant [256 x i32] [{}], align 4

define void @chosen(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %at) {{
  %given = load ptr addrspace(2), ptr addrspace(1) %b1, align 8
  %null = icmp eq ptr addrspace(2) %given, null
  %w = select i1 %null, ptr addrspace(2) @edges, ptr addrspace(2) %given
  %to = zext i32 %at to i64
  %from = getelementptr inbounds i32, ptr addrspace(2) %w, i64 %to
  %x = load i32, ptr addrspace(2) %from, align 4
  %out = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %to
  store i32 %x, ptr addrspace(1) %out, align 4
  ret void
}}

!air.kernel = !{{!0}}
!0 = !{{ptr @chosen, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b0"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"b1"}}
!5 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}}
"#,
            edges.join(", ")
        )
    }

    #[test]
    fn every_device_reads_a_table_where_a_loaded_address_is_null() {
        let bitcode = match llvm_assemble_text(&chosen()) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("chosen: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let table: Vec<u32> = (0..256).map(edge).collect();
        let own: Vec<u32> = (0..256).map(triangle).collect();
        each_device(Label::ConstantDataChosen, |name, _, device| {
            let queue = device.new_command_queue(1).expect("a queue");
            let mut buffers = Buffers::sized(&device, 1 << 20);
            let given = buffers.of(&device, &bytes(&own));
            let named = buffers.of(&device, &given.gpu_address().to_le_bytes());
            let null = buffers.of(&device, &[0; 8]);
            let mut out = || buffers.of(&device, &bytes(&[0xEEEE_EEEE; 256]));
            let outs = [out(), out()];
            let descriptor = ComputePipelineDescriptor::new(function(&library, "chosen"));
            let kernel = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let commands = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (commands.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&kernel).expect("state");
            (encoder.use_resource(Resource::Buffer(&given), ResourceUsage::READ)).expect("given");
            for (arguments, out) in [&null, &named].into_iter().zip(&outs) {
                encoder.set_buffer(Some(out), 0, 0).expect("b0");
                encoder.set_buffer(Some(arguments), 0, 1).expect("b1");
                (encoder.dispatch_threads([256, 1, 1], [64, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            encoder.end_encoding();
            run(name, &commands);
            assert!(words(&outs[0], 256) == table, "{name}: the table");
            assert!(words(&outs[1], 256) == own, "{name}: the buffer");
            println!("{name}: a table and a loaded address through one pointer");
        });
    }
}
