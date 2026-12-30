//! Indirect command buffers (`crate::indirect`).
//!
//! - The bounds an execution pushes for a command's slot are the widest a checked access passes,
//!   and not the all-ones pair of a slot bound to nothing.
//! - A bind offset past every buffer pushes the bounds of nothing bound.
//! - An execution's tokens: one push constant token for each run of slot words a content pushes
//!   at consecutive offsets for consecutive places of a command, none for a slot past the
//!   command's count; a content that reads no execution range, a slot word outside its push bytes
//!   or a fixed-function vertex binding is refused. Fourteen slots apart take 17 tokens; plain
//!   draws take one fewer, no index buffer token. A patch draw's factors' and patch indices'
//!   addresses take a token each from the index token's place, and patch draws no index buffer
//!   token; an indexed patch draw's control-point indices' address takes one more, past the index
//!   token's place and before the sequence index's; a factors' address outside the push bytes is
//!   refused.
//! - Under a device cfg, on every device of the cfg's kind, with the owned fixtures
//!   `engine/icb_merged_indexed.ll` and `engine/icb_indexed_extras.ll`, by
//!   `VK_EXT_device_generated_commands` where the device has it and as multi-draws over the
//!   commands' records on a view of it without:
//!   - four commands a kernel encodes (indexed triangles of 16-bit indices, three vertex and one
//!     fragment buffer each, base vertices and instances of their own) draw what the same draws
//!     direct draw: an execution of all four; of commands 1 and 2, a range the CPU gives from a
//!     non-zero location; of commands 2 and 3, the range a buffer holds at an offset; and of
//!     commands 0 and 1, then a direct draw of command 2, then command 3, the direct draw drawing
//!     after an execution as it does alone. A range past the commands, and a range buffer's
//!     offset or place in its block off a multiple of 4, are refused.
//!   - the same four commands in a buffer that inherits the encoder's buffers draw as the draws
//!     direct through the buffers the encoder binds, and not through those their encoding bound:
//!     a mark bound again between two executions; a frame bound at a multiple of 4 below its
//!     alignment; positions whose buffer ends before the last command's, which reads zeros past
//!     it, its slot checked; and the range a buffer holds.
//!   - indexed commands whose vertex function (`engine/icb_inherited_draws.ll`) reads a vertex
//!     descriptor's attribute beside its vertex id and base instance hand their fragments each
//!     command's own, over the range the CPU gives and over one a buffer holds.
//!   - a thousand commands the CPU encodes, more bytes than one `vkCmdUpdateBuffer` takes, draw as
//!     their draws direct: whole, and commands 1 and 2; after a reset of one, of a range, an
//!     encoding of one of these again and a draw set over another's whose buffers stay; and in an
//!     execution encoded before the CPU's calls and committed after them, the buffer's last handle
//!     dropped between. A command, a slot or a range past the buffer's are refused.
//!   - commands a kernel gives a primitive type each, which it finds as it runs, or one it names,
//!     draw as their draws direct.
//!   - four plain triangle draws a kernel encodes (`engine/icb_merged_draws.ll`: three vertex
//!     buffers, vertex starts, one or two instances and base instances of their own) draw what
//!     the same draws direct draw, in the same four executions.
//!   - a buffer of plain and indexed draws, and one of every draw kind, draws its commands in
//!     command order: plain, indexed and plain commands, each drawn over half of the last one's
//!     rows, each encoded as the other kind first, draw as their draws direct, whole, from command
//!     1, and over two ranges a buffer holds.
//!   - four patch draws a kernel encodes (`engine/icb_merged_patches.ll`: three vertex buffers,
//!     one quad patch from patch `i`, factors of their own, no patch index buffer, one or two
//!     instances and base instances of their own) draw what the same draws direct draw, in the
//!     same four executions; a buffer of patch draws on a device whose executions run no
//!     tessellation stage is `IndirectCommandsKind::TessellationStages`.
//!   - four indexed patch draws a kernel encodes (`engine/icb_merged_ipatches.ll`: as the patch
//!     draws, each patch of four control points stored out of order and named in order by its
//!     16-bit control-point indices) draw what the same draws direct draw, in the same four
//!     executions.
//!   - a buffer of both patch kinds, and one of every draw kind, draws its patch draws with the
//!     patch state and its indexed patch draws with the indexed patch state, each as their draws
//!     direct; without tessellation stages the first is refused at its making and the second at
//!     an execution of patches (`IndirectCommandsKind::TessellationStages`).
//!   - an execution of three parts and eight commands (a part the most commands whose preprocess
//!     bytes the device puts at or under 2 MiB), its scene in a block sized from the part, draws
//!     as its draws direct, each arm printed as it passes: a CPU range across three parts; ranges
//!     a buffer holds, which the count kernel reads: at location 0 through all but the last
//!     command (every part's count above 0) and across two parts (later parts' counts 0); all of
//!     it; from inside the second part; past the commands, clamped to them; and of length 0.
//!   - at the widest layout the device can take, the part of an execution of the most commands it
//!     takes has queried preprocess bytes at or under 2 MiB.
//!   - an execution over a range a buffer holds runs as a `Boolean` visibility mode's first draw,
//!     its word nonzero, and after a draw of a mode, whose query its count kernel splits
//!     (counted), its samples count in the mode's word with the draws' around it.
//!   - an execution over a range a dispatch of the same command buffer wrote, as its pass's first
//!     command, draws the commands that range names, with a barrier recorded between the writing
//!     dispatch and the count kernel's.
//!   - an execution over a range written through a texture over its buffer, in an image of its
//!     own, reads that range: the copy back goes before the count kernel's dispatch.
//!   - an execution refused at its draw keeps the buffer of its range: its count kernel, recorded
//!     ahead of the draw, reads it.
//!   - an execution over a range a buffer holds, of more parts than the device takes workgroups,
//!     counts them in dispatches within that limit, and draws what its range names.
//!   - a dispatch after executions over ranges a buffer holds (all four commands, none, and the
//!     first record again), in the same command buffer, reads its texture through set 1, texel
//!     for texel: the count kernel, the command buffer's first compute pipeline, leaves set 1
//!     bound at the compute bind point (`VUID-vkCmdDispatch-None-08600` in the layer's log
//!     otherwise).
//!   - a kernel's reset of command 1 and a blit's reset of command 3 leave commands 0 and 2 to
//!     draw; an optimize records nothing; a blit reset past the commands is refused.
//!   - the words past an argument buffer whose first member is the commands' word, indexed by a
//!     signed run-time index (`engine/icb_encoder_tail.ll`): a kernel's threads read and write
//!     words there, the encoder's own bytes kept; a vertex function with rasterization disabled
//!     rebinds each command's vertex and fragment buffer 0 from the addresses there, and the
//!     commands, executed by a later render encoder of the draw's command buffer, draw as the
//!     same draws direct through those buffers; where those addresses are 0 (nil), the commands
//!     draw as the same draws direct with nothing bound there (lavapipe, or a GPU's hazard set).
//!   - a command's slots go unchecked on both sides: a vertex function that reads four elements
//!     before its slot's address, inside the buffer, reads the buffer's bytes there, and one that
//!     reads past the end of the buffer its command named reads the bytes past it, each drawing
//!     as the same draw direct, through the buffer bound at that offset, draws.
//!   - a state whose fourteen slots apart take 17 tokens is `IndirectCommandsKind::Tokens` on a
//!     device that takes fewer (lavapipe's 16), and executes on one that takes as many, in a push
//!     window of 256 bytes; in one of 128 (`push_window_128`), whose vertex function pushes 9 slot
//!     words at most and reads the rest in its command's record, it executes on every device, each
//!     command's draw as its draw direct.
//!   - commands placed in a block the consumer names, and kept across a device's end, draw as
//!     their draws direct (`indirect_placed`).
//!   - the device's caches hold at most their capacities past them: 16 templates, 256 execution
//!     shapes and 64 command layouts.
//!   - an execution whose preprocess region's first allocation fails for want of memory has the
//!     pool's idle allocation freed, and draws.
//!   - the preprocess pool: regions held past 64 MiB in use all go back, the idle bytes at most
//!     64 MiB after them; as many taken again at once count the regions made again past the
//!     bound; past the idle age the idle bytes reach 0, the pool at rest; 200 executions keep the
//!     regions' bytes flat between the 100th and the 200th; every indirect gauge is zero once the
//!     device is dropped.

use crate::command_functions::Stated;
use crate::indirect::{tokens, CommandDraw, Commands, PartCounts, Tokens, UNCHECKED_BOUNDS};
use crate::pipeline::FieldValue;
use crate::render::{Addresses, BindingStride, DrawBinding, DrawPlace, Draws, FRAGMENT, VERTEX};
use crate::IndirectCommandsKind;
use metal2vulkan::pipeline::IndirectDrawLayout;

/// The blocks the count kernel writes the counts of an execution's parts into: each starts at a
/// multiple of 8, where the one before it ends, and holds no more parts than the device takes
/// workgroups; each part's count is the kernel's for its workgroup, from whichever part the
/// counts begin at.
#[test]
fn the_counts_of_an_execution_lie_in_blocks_the_device_can_dispatch() {
    use crate::ring::Placed;
    use metal2vulkan::pipeline::ExecutionCounts;
    let limits = [1, 2, 3, 4, 65_535, 65_536, u32::MAX].map(PartCounts::block);
    assert_eq!(limits, [1, 1, 3, 3, 65_535, 65_535, u32::MAX]);
    let blocks = Placed {
        address: 0x1_0000,
        buffer: ash::vk::Buffer::null(),
        offset: 64,
    };
    let head = u64::from(ExecutionCounts::COUNTS_AT);
    let counts = PartCounts::new(blocks, 3);
    for part in 0..10 {
        let block = counts.block_of(part);
        assert_eq!(block, 0x1_0000 + u64::from(part / 3) * (head + 12));
        assert_eq!(block % 8, 0, "part {part}'s block");
        for first in 0..=part {
            let placed = counts.past(first).of(part - first);
            assert_eq!(placed.address, block + head + u64::from(part % 3) * 4);
            assert_eq!(placed.address - 0x1_0000, placed.offset - 64);
        }
    }
}

/// A content of `fields`, reading nothing else.
fn draws(fields: Vec<(DrawPlace, usize, FieldValue)>) -> Draws {
    Draws {
        constant_data: Vec::new(),
        buffers: Vec::new(),
        textures: Vec::new(),
        queried: Vec::new(),
        texel_buffers: Vec::new(),
        usages: Vec::new(),
        stored: Vec::new(),
        extended_slots: [0; 4],
        storage_reads: Vec::new(),
        formatless: Vec::new(),
        own_pixel: Vec::new(),
        fetched: Vec::new(),
        planes_fetched: Vec::new(),
        in_place_colors: Vec::new(),
        in_place_textures: Vec::new(),
        bicubic: Vec::new(),
        levels: Vec::new(),
        bindings: Vec::new(),
        pulled: Vec::new(),
        strides: false,
        mesh_records: false,
        blend_color_order: Default::default(),
        pushes_blend_color: false,
        early: None,
        reads_unbound: false,
        copies_commands: false,
        encodes: Stated::default(),
        reaches_commands: false,
        handle_float_images: false,
        handle_float_writes: false,
        handle_texel_reads: false,
        handle_samplers: false,
        texel_swizzles: [false; crate::render::TABLES],
        planes: false,
        inputs: false,
        writes_unbound: false,
        unbound_storage: false,
        writes_handles: false,
        asks_textures: false,
        reaches_unbound: false,
        writes_memory: false,
        slots_alone: false,
        texture_slots: [0; crate::render::TABLES],
        push_len: 128,
        addresses: Addresses::of(&fields),
        fields,
        offsets: None,
        pushes_levels: false,
        ids: None,
        taken: None,
        blocks: [None; crate::render::TABLES],
        spills: false,
        first_instance_zero: false,
        patches: false,
        factor_stride: false,
        factor_scale: false,
        control_point_index_type: metal2vulkan::metal::TessellationControlPointIndexType::None,
        records: false,
        patch_records: false,
        selects_viewport: false,
        stencil_values: None,
        lasts: true,
        plain: false,
    }
}

fn slot(slot: u32) -> FieldValue {
    FieldValue::BufferAddress { slot, mask: 0 }
}

/// The execution range at push byte 96, the command at 104 and its part's first at 108, a vertex
/// function's.
fn ranged(mut fields: Vec<(DrawPlace, usize, FieldValue)>) -> Vec<(DrawPlace, usize, FieldValue)> {
    fields.push((DrawPlace::Push(96), VERTEX, FieldValue::IndirectRange));
    fields.push((DrawPlace::Push(104), VERTEX, FieldValue::IndirectSequence));
    fields.push((DrawPlace::Push(108), VERTEX, FieldValue::IndirectBase));
    fields
}

#[test]
fn a_commands_slots_are_pushed_with_the_widest_bounds() {
    assert_eq!(
        UNCHECKED_BOUNDS,
        crate::encoder::bounds(u64::from(u32::MAX), 0x7fff_ffff)
    );
    assert_ne!(UNCHECKED_BOUNDS, [0xff; 8], "not a slot bound to nothing");
}

/// A bind offset past every buffer pushes the bounds of nothing bound: pushed as it is, or as
/// `u32::MAX`, an access past the buffer's end would sum with it past 32 bits and pass the
/// shader's check (`in_buffer`). The largest offset a buffer has is pushed as it is.
#[test]
fn a_bind_offset_past_every_buffer_pushes_bounds_no_access_passes() {
    let most = crate::MAX_BUFFER_LENGTH;
    for offset in [most + 1, 0xffff_f000, 1 << 32, u64::MAX - 15] {
        assert_eq!(crate::encoder::bounds(4096, offset), [0; 8], "{offset:#x}");
    }
    let held = crate::encoder::bounds(4096, most);
    assert_eq!(held[..4], (most as u32).to_le_bytes());
    assert_eq!(held[4..], 4096_u32.to_le_bytes());
}

#[test]
fn an_executions_tokens_are_a_token_per_slot_word() {
    let bind = |layout| Commands {
        layout,
        inherits_buffers: false,
    };
    let layout = IndirectDrawLayout::new(3, 2).expect("a layout");
    // Vertex slots 0 to 2 and fragment slot 0 lie at consecutive offsets of both the push bytes
    // and the command, and still take a token each. Fragment slot 1 follows in the command but
    // not in the push bytes, and vertex slot 3 is past the command's count.
    let fields = ranged(vec![
        (DrawPlace::Push(0), VERTEX, slot(0)),
        (DrawPlace::Push(8), VERTEX, slot(1)),
        (DrawPlace::Push(16), VERTEX, slot(2)),
        (DrawPlace::Push(24), FRAGMENT, slot(0)),
        (DrawPlace::Push(40), FRAGMENT, slot(1)),
        (DrawPlace::Push(48), VERTEX, slot(3)),
    ]);
    let found = tokens(&draws(fields), bind(layout), CommandDraw::Indexed).expect("tokens");
    assert_eq!(found.pushes, [(0, 0), (8, 8), (16, 16), (24, 24), (32, 40)]);
    assert_eq!((found.sequence, found.base, found.count()), (104, 108, 8));
    // Plain draws take the same tokens less the index buffer's.
    let plain = Tokens {
        draw: CommandDraw::Plain,
        ..found.clone()
    };
    assert_eq!(plain.count(), 7);
    // And so do strips', whose index buffer the execution binds.
    let strips = Tokens {
        draw: CommandDraw::Strips,
        ..found.clone()
    };
    assert_eq!(strips.count(), 7);

    // Commands that inherit the encoder's buffers take none of a slot's, wherever its word lies,
    // and draw with the stride a bind set.
    let inherit = Commands {
        layout,
        inherits_buffers: true,
    };
    let fields = ranged(vec![
        (DrawPlace::Push(0), VERTEX, slot(0)),
        (DrawPlace::Block(FRAGMENT, 0), FRAGMENT, slot(1)),
        (DrawPlace::Push(8), VERTEX, FieldValue::VertexStride(1)),
    ]);
    let inherited = tokens(&draws(fields), inherit, CommandDraw::Indexed).expect("tokens");
    assert_eq!((inherited.pushes.len(), inherited.count()), (0, 3));

    // Fourteen slots, two apart in the command and consecutive in the push bytes: a token each.
    let wide = IndirectDrawLayout::new(27, 0).expect("a layout");
    let fields = ranged(
        (0..14)
            .map(|n| (DrawPlace::Push(8 * n), VERTEX, slot(2 * n)))
            .collect(),
    );
    assert_eq!(
        tokens(&draws(fields), bind(wide), CommandDraw::Indexed)
            .expect("tokens")
            .count(),
        17
    );

    // A patch draw's factors' and patch indices' addresses, which a control stage pushes, take a
    // token each from the index token's place, and no index buffer token is counted.
    let fields = ranged(vec![
        (DrawPlace::Push(0), VERTEX, slot(0)),
        (DrawPlace::Push(16), VERTEX, FieldValue::TessellationFactors),
        (DrawPlace::Push(24), VERTEX, FieldValue::PatchIndices),
    ]);
    let patches = tokens(&draws(fields), bind(layout), CommandDraw::Patches).expect("tokens");
    let (factors, indices) = (layout.factors(), layout.patch_indices());
    assert_eq!((factors, indices), (layout.index(), layout.index() + 8));
    assert_eq!(patches.pushes, [(0, 0), (factors, 16), (indices, 24)]);
    assert_eq!(patches.count(), 5);
    // An indexed patch draw's control-point indices' address too, past the index token's place
    // and before the sequence index's, so every token's offset is at or past the one before it, and
    // a patch draw's factor scale, a token of its own, at the sequence index's place.
    let fields = ranged(vec![
        (DrawPlace::Push(0), VERTEX, slot(0)),
        (DrawPlace::Push(16), VERTEX, FieldValue::TessellationFactors),
        (DrawPlace::Push(24), VERTEX, FieldValue::PatchIndices),
        (DrawPlace::Push(32), VERTEX, FieldValue::ControlPointIndices),
        (DrawPlace::Push(40), VERTEX, FieldValue::CommandFactorScale),
    ]);
    let indexed =
        tokens(&draws(fields), bind(layout), CommandDraw::IndexedPatches).expect("tokens");
    let points = layout.control_point_indices();
    assert_eq!(points, layout.index() + 16);
    assert_eq!(layout.factor_scale(), points + 8);
    assert!(layout.factor_scale() <= layout.sequence() && layout.sequence() < layout.draw());
    assert_eq!((patches.scale, indexed.scale), (None, Some(40)));
    assert_eq!(
        indexed.pushes,
        [(0, 0), (factors, 16), (indices, 24), (points, 32)]
    );
    assert_eq!(indexed.count(), 7);
    let spilled = ranged(vec![(
        DrawPlace::Block(VERTEX, 0),
        VERTEX,
        FieldValue::TessellationFactors,
    )]);
    assert_eq!(
        tokens(&draws(spilled), bind(layout), CommandDraw::Patches).err(),
        Some(IndirectCommandsKind::DrawInput),
        "a factors' address in a parameter block"
    );

    let refused = |fields, why| {
        assert_eq!(
            tokens(&draws(fields), bind(layout), CommandDraw::Indexed).err(),
            Some(why)
        );
    };
    // No execution range: a state made without `supportIndirectCommandBuffers`.
    refused(
        vec![(DrawPlace::Push(0), VERTEX, slot(0))],
        IndirectCommandsKind::UnflaggedState,
    );
    // A slot word the command holds in a parameter block, which takes no token where the vertex
    // function reads such words in its command's record. A fragment function reads none there.
    let vertex = (DrawPlace::Block(VERTEX, 0), VERTEX, slot(1));
    refused(ranged(vec![vertex]), IndirectCommandsKind::DrawInput);
    let header = (
        DrawPlace::Block(VERTEX, 8),
        VERTEX,
        FieldValue::CommandHeader,
    );
    let fields = vec![(DrawPlace::Push(0), VERTEX, slot(0)), vertex, header];
    let spilled = tokens(&draws(ranged(fields)), bind(layout), CommandDraw::Indexed);
    let spilled = spilled.expect("tokens");
    assert_eq!(
        (spilled.pushes.as_slice(), spilled.count()),
        (&[(0, 0)][..], 4)
    );
    let fragment = (DrawPlace::Block(FRAGMENT, 0), FRAGMENT, slot(1));
    refused(
        ranged(vec![vertex, header, fragment]),
        IndirectCommandsKind::DrawInput,
    );
    let mut bound = draws(ranged(vec![(DrawPlace::Push(0), VERTEX, slot(0))]));
    bound.bindings.push(DrawBinding {
        binding: 0,
        index: 0,
        stride: BindingStride::Static(4),
        mask: 3,
        end: 4,
        per_vertex: true,
    });
    assert_eq!(
        tokens(&bound, bind(layout), CommandDraw::Indexed).err(),
        Some(IndirectCommandsKind::DrawInput),
        "a fixed-function vertex binding"
    );
    // A pulled layout's stride set per bind is one for an execution's commands, and no token's.
    let strided = ranged(vec![
        (DrawPlace::Push(0), VERTEX, slot(1)),
        (DrawPlace::Push(8), VERTEX, FieldValue::VertexStride(1)),
    ]);
    let strided = tokens(&draws(strided), bind(layout), CommandDraw::Indexed).expect("tokens");
    assert_eq!(
        (strided.pushes.as_slice(), strided.count()),
        (&[(8, 0)][..], 4)
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::command::COUNTED_DRAWS;
    use crate::command_states::Primitives;
    use crate::device::lock;
    use crate::indirect::{
        CommandDraw, Commands, Records, Tokens, IDLE_BYTES, LAYOUTS, PART_BYTES, SHAPES, TEMPLATES,
    };
    use crate::memory::{IDLE_AGE_NANOS, IDLE_EVENTS};
    use crate::render::{DepthClip, Raster};
    use crate::tests::allocation_retries::{holds, idle};
    use crate::tests::command::on_device::{
        each_device, each_device_and_without, each_device_with, finished, open_each_device,
        pass_events, push_window_128, ran, stocked, within, Options, Without,
    };
    use crate::tests::compute::on_device::{step, WORDS};
    use crate::tests::draw::on_device::{library, pass, read, stage, state, target, Buffers};
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, ColorAttachmentDescriptor, CompareFunction, ComputePipelineDescriptor,
        ComputePipelineState, CullMode, DepthStencilDescriptor, Device, DeviceOptions,
        DispatchType, Error, Gap, HostBytes, IndexBuffer, IndexClass, IndexType,
        IndirectCommandBuffer, IndirectCommandBufferDescriptor, IndirectCommandType,
        IndirectCommandsKind, Instance, Library, LoadAction, MemoryClass, PassCut,
        PatchIndexBuffers, PixelFormat, PrimitiveType, Refusal, Region, RenderCommandEncoder,
        RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage, TextureDescriptor,
        TextureType, TextureUsage, VisibilityResultMode,
    };
    use ash::vk;
    use metal2vulkan::metal::{
        TessellationControlPointIndexType, VertexFormat, VertexStepFunction,
    };
    use metal2vulkan::pipeline::{
        IndirectDrawLayout, TessellationDescriptor, VertexAttributeDescriptor,
        VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble_text};
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    /// The commands the scene's kernel encodes.
    pub(crate) const N: u32 = 4;
    /// Each command's mark and tint: its index plus these.
    const MARK: u32 = 10;
    const TINT: u32 = 20;

    pub(crate) fn ok<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// [`each_device`], for a test of executions, which a device runs in one of two forms
    /// (`crate::indirect::Form`): [`each_device_and_without`] `VK_EXT_device_generated_commands`,
    /// whose view runs them as multi-draws over the commands' records.
    pub(crate) fn each_form(body: impl FnMut(&str, &Instance, Device)) {
        each_device_and_without(Without::GeneratedCommands, body);
    }

    /// Whether `device` runs executions as generated commands, printed where not: what a test of
    /// both forms asks where they differ.
    pub(crate) fn generates(name: &str, device: &Device) -> bool {
        let generates =
            (device.core().indirect.as_ref()).is_some_and(|indirect| !indirect.reads_records());
        if !generates {
            println!("{name}: no VK_EXT_device_generated_commands: nothing generated");
        }
        generates
    }

    /// Whether a test of generated commands alone, of their layouts, shapes and preprocess
    /// regions, leaves `device` out: it runs executions in the other form.
    fn without_generated(name: &str, device: &Device) -> bool {
        let without = !generates(name, device);
        if without {
            skipped(name, "no VK_EXT_device_generated_commands");
        }
        without
    }

    /// Commands of indexed draws that inherit the pipeline state and bind `vertex` vertex and
    /// `fragment` fragment buffers each.
    pub(crate) fn descriptor(vertex: u32, fragment: u32) -> IndirectCommandBufferDescriptor {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::DRAW_INDEXED;
        d.inherit_pipeline_state = true;
        d.max_vertex_buffer_bind_count = vertex;
        d.max_fragment_buffer_bind_count = fragment;
        d
    }

    /// A buffer of `count` commands of `d`, or `None` (printed) on a device with neither form of
    /// executions, which refuses it by name.
    pub(crate) fn commands(
        name: &str,
        device: &Device,
        d: &IndirectCommandBufferDescriptor,
        count: u32,
    ) -> Option<IndirectCommandBuffer> {
        match device.new_indirect_command_buffer(d, count) {
            Ok(commands) => Some(commands),
            Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::Extension,
            })) => {
                assert!(device.core().indirect.is_none(), "{name}");
                skipped(name, "no form of indirect command buffers");
                None
            }
            Err(error) => panic!("{name}: {error}"),
        }
    }

    /// A buffer of command types the runtime does not build is refused naming the descriptor's
    /// types, so that a log line of the refusal says which: dispatches beside a draw, and beside a
    /// mesh draw. A mesh draw beside a plain draw, which Metal takes, is a refusal of its own.
    #[test]
    fn every_device_names_the_command_types_it_refuses() {
        each_form(|name, _, device| {
            if device.core().indirect.is_none() {
                skipped(name, "no form of indirect command buffers");
                return;
            }
            for types in [
                IndirectCommandType::DRAW | IndirectCommandType::CONCURRENT_DISPATCH,
                IndirectCommandType::DRAW_MESH_THREADS | IndirectCommandType::CONCURRENT_DISPATCH,
            ] {
                let mut d = descriptor(1, 0);
                d.command_types = types;
                match device.new_indirect_command_buffer(&d, N).err() {
                    Some(Error::Unsupported(Gap::IndirectCommandBuffers {
                        kind: IndirectCommandsKind::CommandTypes { types: named },
                    })) if named == types => {}
                    other => panic!("{name}: {types:?}: {other:?}"),
                }
            }
            let mut d = descriptor(1, 0);
            d.command_types = IndirectCommandType::DRAW | IndirectCommandType::DRAW_MESH_THREADS;
            match device.new_indirect_command_buffer(&d, N).err() {
                Some(Error::Unsupported(Gap::IndirectCommandBuffers {
                    kind: IndirectCommandsKind::DrawsAndMeshDraws,
                })) => {}
                other => panic!("{name}: draws and mesh draws: {other:?}"),
            }
            println!("{name}: a refusal of command types names them");
        });
    }

    /// A state of `vertex` and `fragment` of `library` into an `RGBA32Uint` target, made for
    /// indirect command buffers.
    pub(crate) fn flagged(
        name: &str,
        device: &Device,
        library: &Library,
        (vertex, fragment): (&str, &str),
    ) -> RenderPipelineState {
        let mut d = RenderPipelineDescriptor::new(stage(library, vertex));
        d.fragment = Some(stage(library, fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.support_indirect_command_buffers = true;
        let made = state(name, device, &d);
        assert!(made.support_indirect_command_buffers(), "{name}");
        made
    }

    pub(crate) fn kernel(
        name: &str,
        device: &Device,
        library: &Library,
        entry: &str,
    ) -> ComputePipelineState {
        let d = ComputePipelineDescriptor::new(stage(library, entry));
        ok(
            name,
            device.new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])),
        )
    }

    pub(crate) fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The pixel corners of the quad over rows `2 * band` and `2 * band + 1` of the target.
    pub(crate) fn quad(band: u32) -> [f32; 8] {
        let (top, bottom) = ((2 * band) as f32, (2 * band + 2) as f32);
        [0.0, top, 8.0, top, 0.0, bottom, 8.0, bottom]
    }

    /// The scene's buffers: the argument buffer holding the commands' `gpuResourceID`, each
    /// command's draw (first index, count, instances, base vertex, base instance), mark and tint,
    /// the frame, the four quads' corners and two copies of a quad's six 16-bit indices.
    pub(crate) struct Scene {
        pub(crate) arguments: Buffer,
        pub(crate) draws: Buffer,
        pub(crate) marks: Buffer,
        pub(crate) frame: Buffer,
        pub(crate) xy: Buffer,
        pub(crate) tints: Buffer,
        pub(crate) indices: Buffer,
    }

    /// Command `i`'s first index: the second copy of the indices for an odd one.
    pub(crate) fn first(i: u32) -> u32 {
        6 * (i % 2)
    }

    impl Scene {
        pub(crate) fn new(
            device: &Device,
            buffers: &mut Buffers,
            commands: &IndirectCommandBuffer,
        ) -> Scene {
            Scene::of(device, buffers, commands, N)
        }

        /// The scene of `count` commands, command `i` drawing band `i % 4` with mark `MARK + i`
        /// and tint `TINT + i`.
        fn of(
            device: &Device,
            buffers: &mut Buffers,
            commands: &IndirectCommandBuffer,
            count: u32,
        ) -> Scene {
            let draws: Vec<u32> = (0..count)
                .flat_map(|i| [first(i), 6, 1, 4 * i, i])
                .collect();
            let xy: Vec<f32> = (0..count).flat_map(|i| quad(i % 4)).collect();
            let marks: Vec<u32> = (0..count).map(|i| MARK + i).collect();
            let tints: Vec<u32> = (0..count).map(|i| TINT + i).collect();
            let indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
                .repeat(2)
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect();
            Scene {
                arguments: buffers.of(device, &commands.gpu_resource_id().to_le_bytes()),
                draws: buffers.of(device, &words(&draws)),
                marks: buffers.of(device, &words(&marks)),
                frame: buffers.of(device, &floats(&[8.0, 8.0, 0.0, 0.0])),
                xy: buffers.of(device, &floats(&xy)),
                tints: buffers.of(device, &words(&tints)),
                indices: buffers.of(device, &indices),
            }
        }
    }

    /// `threads` threads of `kernel` (`icb_indexed_16`) encode the scene's commands into
    /// `commands`, the vertex positions those of `xy` at `xy_offset`.
    pub(crate) fn encode(
        name: &str,
        device: &Device,
        kernel: &ComputePipelineState,
        commands: &IndirectCommandBuffer,
        (s, xy, xy_offset): (&Scene, &Buffer, u64),
        threads: u32,
    ) {
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut e = ok(
            name,
            command_buffer.compute_command_encoder(DispatchType::Serial),
        );
        ok(name, e.set_compute_pipeline_state(kernel));
        let bound = [
            &s.arguments,
            &s.draws,
            &s.marks,
            &s.frame,
            xy,
            &s.tints,
            &s.indices,
        ];
        for (index, buffer) in bound.into_iter().enumerate() {
            let offset = if index == 4 { xy_offset } else { 0 };
            ok(name, e.set_buffer(Some(buffer), offset, index as u32));
        }
        ok(
            name,
            e.use_resource(
                Resource::IndirectCommandBuffer(commands),
                ResourceUsage::WRITE,
            ),
        );
        ok(
            name,
            e.dispatch_threads([threads, 1, 1], [threads.min(64), 1, 1]),
        );
        e.end_encoding();
        ran(name, &command_buffer);
    }

    /// Command `i` drawn direct, its positions those of `xy` at `xy_offset` from base vertex
    /// `base`.
    pub(crate) fn direct(
        name: &str,
        e: &mut RenderCommandEncoder,
        (s, xy, xy_offset): (&Scene, &Buffer, u64),
        i: u32,
        base: i32,
    ) {
        ok(
            name,
            e.set_vertex_buffer(Some(&s.marks), 4 * u64::from(i), 0),
        );
        ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
        ok(name, e.set_vertex_buffer(Some(xy), xy_offset, 2));
        ok(
            name,
            e.set_fragment_buffer(Some(&s.tints), 4 * u64::from(i), 0),
        );
        let indices = IndexBuffer {
            buffer: &s.indices,
            offset: 2 * u64::from(first(i)),
            index_type: IndexType::UInt16,
        };
        ok(
            name,
            e.draw_indexed_primitives(PrimitiveType::Triangle, 6, indices, 1, base, i),
        );
    }

    /// The `RGBA32Uint` texels a pass of `state` that `body` records draws, from opaque black.
    pub(crate) fn drawn(
        name: &str,
        device: &Device,
        state: &RenderPipelineState,
        body: impl FnOnce(&mut RenderCommandEncoder),
    ) -> Vec<u8> {
        let color = target(device, PixelFormat::RGBA32Uint, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut e = ok(
            name,
            command_buffer.render_command_encoder(&pass(&color, None)),
        );
        ok(name, e.set_render_pipeline_state(state));
        e.set_cull_mode(CullMode::None);
        let before = device.counters().metrics().indirect_execution_commands;
        body(&mut e);
        e.end_encoding();
        let executed = command_buffer
            .metrics_for_test()
            .indirect_execution_commands;
        assert!(
            command_buffer.orders_memory() || executed == before,
            "{name}: an execution, which writes its preprocess buffer"
        );
        ran(name, &command_buffer);
        read(&color, 16)
    }

    /// The mark of each row of `texels`, every pixel of a row holding the same mark (its first
    /// word; the second is the provoking vertex's `vid`, which differs between a quad's two
    /// triangles).
    pub(crate) fn marks(name: &str, texels: &[u8]) -> Vec<u32> {
        let mark = |pixel: &[u8]| u32::from_le_bytes(pixel[..4].try_into().expect("a word"));
        (texels.chunks(16 * 8).enumerate())
            .map(|(row, pixels)| {
                assert!(
                    pixels.chunks(16).all(|p| mark(p) == mark(pixels)),
                    "{name}: row {row} holds one mark"
                );
                mark(pixels)
            })
            .collect()
    }

    /// The marks of rows whose commands in `drawn` drew, 0 where they did not.
    pub(crate) fn want(drawn: &[u32]) -> Vec<u32> {
        (0..2 * N)
            .map(|row| {
                let i = row / 2;
                if drawn.contains(&i) {
                    MARK + i
                } else {
                    0
                }
            })
            .collect()
    }

    #[test]
    fn every_device_draws_encoded_commands_as_their_draws_direct() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let at = (&s, &s.xy, 0);
            encode(name, &device, &kernel, &commands, at, N);
            let direct_of = |range: std::ops::Range<u32>| {
                drawn(name, &device, &state, |e| {
                    for i in range {
                        direct(name, e, at, i, 4 * i as i32);
                    }
                })
            };
            // Each execution counts once, with the commands its range names: a range the CPU
            // gives by its length, a range a buffer holds by the commands' size.
            let executions = || {
                let m = device.counters().metrics();
                (m.indirect_executions, m.indirect_execution_commands)
            };
            let counted = |before: (u64, u64), want: (u64, u64), what: &str| {
                let after = executions();
                let got = (after.0 - before.0, after.1 - before.1);
                assert_eq!(
                    got, want,
                    "{name}: {what}: the executions and their commands"
                );
            };
            // What the encoder records to order the commands: nothing, their functions reading no
            // colour of the pass.
            let ordering = || {
                let m = device.counters().metrics();
                [
                    m.in_pass_barriers,
                    m.attachment_read_copies,
                    m.rendering_interrupts,
                ]
            };
            let (before, unordered) = (executions(), ordering());
            let all = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            counted(before, (1, u64::from(N)), "all four");
            assert_eq!(ordering(), unordered, "{name}: between the commands");
            // On the form without generated commands, one multi-draw over the four records.
            assert_eq!(
                device.counters().metrics().indirect_record_draws,
                u64::from(!generates(name, &device)),
                "{name}: the multi-draws of one execution"
            );
            assert_eq!(all, direct_of(0..N), "{name}: all four");
            assert_eq!(marks(name, &all), want(&[0, 1, 2, 3]), "{name}");
            let before = executions();
            let middle = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 1..3))
            });
            counted(before, (1, 2), "commands 1 and 2");
            assert_eq!(middle, direct_of(1..3), "{name}: commands 1 and 2");
            assert_eq!(marks(name, &middle), want(&[1, 2]), "{name}");
            // The range a buffer holds 8 bytes in: location 2, length 2.
            let range = buffers.of(&device, &words(&[7, 7, 2, 2]));
            let before = executions();
            let held = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, 8),
                )
            });
            counted(before, (1, u64::from(N)), "the range the buffer holds");
            assert_eq!(held, direct_of(2..N), "{name}: the range the buffer holds");
            assert_eq!(marks(name, &held), want(&[2, 3]), "{name}");
            // A direct draw between two executions pushes and binds its own.
            let before = executions();
            let mixed = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..2));
                direct(name, e, at, 2, 8);
                ok(name, e.execute_commands_in_buffer(&commands, 3..N));
            });
            counted(
                before,
                (2, u64::from(N) - 1),
                "executions around a direct draw",
            );
            let before = executions();
            assert_eq!(mixed, all, "{name}: a direct draw after an execution");
            drawn(name, &device, &state, |e| {
                match e.execute_commands_in_buffer(&commands, 3..N + 1) {
                    Err(Error::Refused(Refusal::CommandRange)) => {}
                    other => panic!("{name}: a range past the commands: {other:?}"),
                }
                match e.execute_commands_in_buffer_with_range(&commands, &range, 6) {
                    Err(Error::Refused(Refusal::CommandRange)) => {}
                    other => panic!("{name}: a range buffer offset of 6: {other:?}"),
                }
                // A buffer 2 bytes past a multiple of 256 in its block: the count kernel would load
                // its words off a multiple of 4.
                let skewed = buffers.at(&device, &words(&[0, N]), 2);
                match e.execute_commands_in_buffer_with_range(&commands, &skewed, 0) {
                    Err(Error::Refused(Refusal::ArgumentPlace {
                        place,
                        alignment: 4,
                    })) if place % 4 == 2 => {}
                    other => panic!("{name}: a range at byte 2 of its block: {other:?}"),
                }
            });
            counted(before, (0, 0), "the refused executions");
            println!(
                "{name}: four encoded commands, commands 1 and 2, the range 2 and 3 a buffer \
                 holds, and executions around a direct draw each draw as their draws direct"
            );
        });
    }

    #[test]
    fn every_device_draws_commands_that_inherit_the_encoders_buffers() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let mut d = descriptor(3, 1);
            d.inherit_buffers = true;
            let Some(commands) = commands(name, &device, &d, N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &kernel, &commands, (&s, &s.xy, 0), N);
            let off_frame = buffers.of(&device, &floats(&[9.0, 8.0, 8.0, 0.0, 0.0]));
            let three: Vec<f32> = (0..N - 1).flat_map(quad).collect();
            let short = buffers.of(&device, &floats(&three));
            let range = buffers.of(&device, &words(&[1, 2]));
            let bind = |e: &mut RenderCommandEncoder, mark: u32, frame: (&Buffer, u64), xy| {
                let mark = 4 * u64::from(mark);
                ok(name, e.set_vertex_buffer(Some(&s.marks), mark, 0));
                ok(name, e.set_vertex_buffer(Some(frame.0), frame.1, 1));
                ok(name, e.set_vertex_buffer(Some(xy), 0, 2));
                ok(name, e.set_fragment_buffer(Some(&s.tints), mark, 0));
            };
            // Commands `range` executed, or the same draws direct, through what the encoder bound.
            let draw = |e: &mut RenderCommandEncoder,
                        executed: bool,
                        range: std::ops::Range<u32>| {
                if executed {
                    return ok(name, e.execute_commands_in_buffer(&commands, range));
                }
                for i in range {
                    let indices = IndexBuffer {
                        buffer: &s.indices,
                        offset: 2 * u64::from(first(i)),
                        index_type: IndexType::UInt16,
                    };
                    let base = 4 * i as i32;
                    ok(
                        name,
                        e.draw_indexed_primitives(PrimitiveType::Triangle, 6, indices, 1, base, i),
                    );
                }
            };
            let both =
                |what: &str, want: [u32; 4], body: &dyn Fn(&mut RenderCommandEncoder, bool)| {
                    let executed = drawn(name, &device, &state, |e| body(e, true));
                    let direct = drawn(name, &device, &state, |e| body(e, false));
                    assert_eq!(executed, direct, "{name}: {what}");
                    let rows: Vec<u32> = want.into_iter().flat_map(|mark| [mark; 2]).collect();
                    assert_eq!(marks(name, &executed), rows, "{name}: {what}");
                };
            let [one, two] = [MARK + 1, MARK + 2];
            both(
                "a mark bound again",
                [one, one, two, two],
                &|e, executed| {
                    bind(e, 1, (&s.frame, 0), &s.xy);
                    draw(e, executed, 0..2);
                    bind(e, 2, (&s.frame, 0), &s.xy);
                    draw(e, executed, 2..N);
                },
            );
            both("a frame below its alignment", [two; 4], &|e, executed| {
                bind(e, 2, (&off_frame, 4), &s.xy);
                draw(e, executed, 0..N);
            });
            both(
                "positions past their buffer",
                [one, one, one, 0],
                &|e, executed| {
                    bind(e, 1, (&s.frame, 0), &short);
                    draw(e, executed, 0..N);
                },
            );
            both(
                "the range a buffer holds",
                [0, one, one, 0],
                &|e, executed| {
                    bind(e, 1, (&s.frame, 0), &s.xy);
                    match executed {
                        true => ok(
                            name,
                            e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                        ),
                        false => draw(e, false, 1..3),
                    }
                },
            );
            println!(
                "{name}: commands that inherit the encoder's buffers draw as their draws direct"
            );
        });
    }

    #[test]
    fn every_device_reads_an_indexed_commands_vertex_beside_its_pulled_attributes() {
        let inherited = library(&engine_dir().join("icb_inherited_draws.ll"));
        each_form(|name, _, device| {
            let mut d = descriptor(0, 0);
            d.inherit_buffers = true;
            let Some(commands) = commands(name, &device, &d, N) else {
                return;
            };
            let mut p = RenderPipelineDescriptor::new(stage(&inherited, "icb_inherited_vertex"));
            p.fragment = Some(stage(&inherited, "icb_inherited_fragment"));
            p.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            p.support_indirect_command_buffers = true;
            let mut positions = VertexDescriptor::new();
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 2);
            positions.attributes.insert(0, attribute);
            let layout = VertexBufferLayoutDescriptor::new(Some(8));
            positions.layouts.insert(2, layout);
            p.vertex_descriptor = Some(positions);
            let state = state(name, &device, &p);
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, false);
            }
            let range = buffers.of(&device, &words(&[1, 3]));
            let texels = |body: &dyn Fn(&mut RenderCommandEncoder)| {
                drawn(name, &device, &state, |e| {
                    ok(name, e.set_vertex_buffer(Some(&s.marks), 0, 0));
                    ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                    ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                    ok(name, e.set_fragment_buffer(Some(&s.tints), 0, 0));
                    body(e);
                })
            };
            let direct = |range: std::ops::Range<u32>| {
                texels(&|e| {
                    for i in range.clone() {
                        let indices = IndexBuffer {
                            buffer: &s.indices,
                            offset: 2 * u64::from(first(i)),
                            index_type: IndexType::UInt16,
                        };
                        let base = 4 * i as i32;
                        let triangles = PrimitiveType::Triangle;
                        ok(
                            name,
                            e.draw_indexed_primitives(triangles, 6, indices, 1, base, i),
                        );
                    }
                })
            };
            let whole = texels(&|e| ok(name, e.execute_commands_in_buffer(&commands, 0..N)));
            // Each command's two rows hold the vertices of its own four and its base instance.
            for (row, pixels) in whole.chunks(16 * 8).enumerate() {
                for pixel in pixels.chunks(16) {
                    let word = |at: usize| {
                        u32::from_le_bytes(pixel[at..at + 4].try_into().expect("a word"))
                    };
                    let i = row as u32 / 2;
                    assert_eq!((word(4) / 4, word(8)), (i, i), "{name}: row {row}");
                }
            }
            assert_eq!(whole, direct(0..N), "{name}: every command");
            let held = texels(&|e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                )
            });
            assert_eq!(held, direct(1..N), "{name}: the range a buffer holds");
            println!("{name}: indexed commands read their vertex beside their pulled attributes");
        });
    }

    /// The scene's command `i` encoded by the CPU: what [`encode`]'s kernel encodes, or its draw
    /// alone.
    pub(crate) fn encode_on_cpu(
        name: &str,
        commands: &IndirectCommandBuffer,
        s: &Scene,
        i: u32,
        bind: bool,
    ) {
        let command = ok(name, commands.indirect_render_command(i));
        let own = 4 * u64::from(i);
        if bind {
            ok(name, command.set_vertex_buffer(Some(&s.marks), own, 0));
            ok(name, command.set_vertex_buffer(Some(&s.frame), 0, 1));
            ok(name, command.set_vertex_buffer(Some(&s.xy), 0, 2));
            ok(name, command.set_fragment_buffer(Some(&s.tints), own, 0));
        }
        let indices = IndexBuffer {
            buffer: &s.indices,
            offset: 2 * u64::from(first(i)),
            index_type: IndexType::UInt16,
        };
        let base = 4 * i as i32;
        ok(
            name,
            command.draw_indexed_primitives(PrimitiveType::Triangle, 6, indices, 1, base, i),
        );
    }

    /// An execution in a render encoder that goes on in the rendering of the one before it
    /// (`crate::joined`), whose commands may write what that one's draws read: generated commands go
    /// behind one barrier, across one end of the rendering, and draw what they set.
    #[test]
    fn every_device_orders_an_execution_behind_the_encoder_it_goes_on_from() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let entries = ("icb_indexed_vertex", "icb_indexed_fragment");
            let state = flagged(name, &device, &indexed, entries);
            let mut buffers = Buffers::new(&device);
            let s = Scene::of(&device, &mut buffers, &commands, N);
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
            }
            let at = (&s, &s.xy, 0);
            let expected = drawn(name, &device, &state, |e| {
                direct(name, e, at, 0, 0);
                direct(name, e, at, 1, 4);
            });
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let before = device.counters().metrics();
            for executes in [false, true] {
                let mut d = pass(&color, None);
                if executes {
                    d.color_attachments[0].load_action = LoadAction::Load;
                }
                let mut e = ok(name, command_buffer.render_command_encoder(&d));
                ok(name, e.set_render_pipeline_state(&state));
                e.set_cull_mode(CullMode::None);
                match executes {
                    false => direct(name, &mut e, at, 0, 0),
                    true => ok(name, e.execute_commands_in_buffer(&commands, 1..2)),
                }
                e.end_encoding();
            }
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(read(&color, 16), expected, "{name}: both draws");
            let joined = after.renderings_joined - before.renderings_joined;
            let ended = after.rendering_interrupts - before.rendering_interrupts;
            println!("{name}: {joined} joined, {ended} renderings ended inside a pass");
            assert_eq!(joined, 1, "{name}");
            if generates(name, &device) {
                assert_eq!(ended, 1, "{name}: the execution waits for the draw");
            }
        });
    }

    #[test]
    fn every_device_draws_commands_the_cpu_encodes() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            // More commands than one `vkCmdUpdateBuffer` holds the bytes of.
            const MANY: u32 = 1000;
            let Some(commands) = commands(name, &device, &descriptor(3, 1), MANY) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::of(&device, &mut buffers, &commands, MANY);
            let at = (&s, &s.xy, 0);
            let direct_of = |of: &[u32]| {
                drawn(name, &device, &state, |e| {
                    for &i in of {
                        direct(name, e, at, i, 4 * i as i32);
                    }
                })
            };
            let executed = |range: std::ops::Range<u32>| {
                drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, range))
                })
            };
            assert_eq!(executed(0..MANY), direct_of(&[]), "{name}: none encoded");
            for i in 0..MANY {
                encode_on_cpu(name, &commands, &s, i, true);
            }
            let last: Vec<u32> = (MANY - 4..MANY).collect();
            assert_eq!(executed(0..MANY), direct_of(&last), "{name}: every command");
            assert_eq!(executed(1..3), direct_of(&[1, 2]), "{name}: two of them");
            // One reset, a range reset and one of its commands bound and encoded again, and a
            // draw set over another whose buffers stay.
            ok(name, commands.indirect_render_command(0)).reset();
            ok(name, commands.reset(2..4));
            encode_on_cpu(name, &commands, &s, 3, true);
            encode_on_cpu(name, &commands, &s, 1, false);
            assert_eq!(executed(0..4), direct_of(&[1, 3]), "{name}: after resets");
            // An execution encoded before the CPU's calls and committed after them draws what
            // they set, and the command buffer alone keeps the records by then.
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(&commands, 0..4));
            e.end_encoding();
            encode_on_cpu(name, &commands, &s, 0, true);
            encode_on_cpu(name, &commands, &s, 2, true);
            let refused = |result: Result<(), Error>, what: &str| match result {
                Err(Error::Refused(_) | Error::Unsupported(Gap::IndirectCommandBuffers { .. })) => {
                }
                other => panic!("{name}: {what}: {other:?}"),
            };
            refused(
                commands.indirect_render_command(MANY).map(drop),
                "a command past the buffer's",
            );
            refused(
                commands.reset(MANY - 1..MANY + 1),
                "a range past the buffer's",
            );
            let command = ok(name, commands.indirect_render_command(4));
            refused(
                command.set_vertex_buffer(None, 0, 3),
                "a fourth vertex buffer",
            );
            drop((command, commands));
            ran(name, &command_buffer);
            assert_eq!(
                read(&color, 16),
                direct_of(&[0, 1, 2, 3]),
                "{name}: encoded after the execution"
            );
            println!("{name}: {MANY} commands the CPU encodes draw as their draws direct");
        });
    }

    /// The commands the CPU encodes before a command buffer's commit are in their records ahead of
    /// it, whatever commit on another thread is writing them there: one that took them off the
    /// device's list and is held before it records them, of a command buffer that uses none of
    /// them, while the command buffer that executes them is committed. It is held until that second
    /// commit returned, or waits for it.
    #[test]
    fn every_device_draws_the_commands_another_thread_s_commit_is_writing() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_device(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let functions = ("icb_indexed_vertex", "icb_indexed_fragment");
            let state = flagged(name, &device, &indexed, functions);
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let queue = device.new_command_queue(4).expect("a queue");
            let none = || queue.command_buffer().expect("a command buffer");
            // What making the buffer and the scene uploads goes first.
            ran(name, &none());
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let executes = none();
            let mut e = ok(name, executes.render_command_encoder(&pass(&color, None)));
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(&commands, 0..N));
            e.end_encoding();
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
            }
            let encoded = commands.encoded();
            let (took, taken) = std::sync::mpsc::channel();
            let (go, held) = std::sync::mpsc::channel::<()>();
            let held = Mutex::new(held);
            *lock(&encoded.taken) = Some(Arc::new(move || {
                took.send(()).expect("the test waits for it");
                // Let go too by the test's end, a failed one's.
                let _ = lock(&held).recv();
            }));
            let other = none();
            std::thread::scope(|threads| {
                let go = go;
                let first = threads.spawn(|| other.commit());
                taken.recv().expect("the first commit takes the commands");
                *lock(&encoded.taken) = None;
                let (done, second) = std::sync::mpsc::channel();
                let executes = &executes;
                threads.spawn(move || {
                    let committed = executes.commit();
                    done.send(committed).expect("the test waits for it");
                });
                let mut committed = None;
                within("the second commit, or its wait for the first", || {
                    committed = second.try_recv().ok();
                    committed.is_some() || encoded.waited.load(Ordering::SeqCst)
                });
                go.send(()).expect("the first commit is held");
                ok(name, first.join().expect("the first commit"));
                let second = || second.recv().expect("the second commit");
                ok(name, committed.unwrap_or_else(second));
            });
            for command_buffer in [&other, &executes] {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            let at = (&s, &s.xy, 0);
            let direct = drawn(name, &device, &state, |e| {
                for i in 0..N {
                    direct(name, e, at, i, 4 * i as i32);
                }
            });
            assert_eq!(
                read(&color, 16),
                direct,
                "{name}: the commands encoded before"
            );
        });
    }

    /// The commands the CPU encodes outlive a commit whose upload cannot begin for want of memory:
    /// the commit is refused, and a commit again draws them. What the CPU sets while that commit
    /// records, the last of each word, stands over what it was recording; and of a buffer made
    /// meanwhile over the same bytes of the same block, nothing encoded in the one before is
    /// written.
    #[test]
    fn every_device_draws_the_commands_a_failed_commit_was_writing() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let d = descriptor(3, 1);
            if commands(name, &device, &d, N).is_none() {
                return;
            }
            let functions = ("icb_indexed_vertex", "icb_indexed_fragment");
            let state = flagged(name, &device, &indexed, functions);
            let size = ok(name, device.indirect_command_buffer_size_and_align(&d, N)).size;
            let block = ok(name, device.take_block(MemoryClass::Private, size));
            let block_id = block.id;
            let commands = ok(
                name,
                device.new_indirect_command_buffer_in(&d, N, block_id, 0),
            );
            let mut buffers = Buffers::new(&device);
            let s = Arc::new(Scene::new(&device, &mut buffers, &commands));
            let queue = device.new_command_queue(4).expect("a queue");
            let none = || queue.command_buffer().expect("a command buffer");
            let encoded = commands.encoded();
            let at = (&*s, &s.xy, 0);
            let direct_of = |of: &[u32]| {
                drawn(name, &device, &state, |e| {
                    for &i in of {
                        direct(name, e, at, i, 4 * i as i32);
                    }
                })
            };
            let executed = |commands: &IndirectCommandBuffer| {
                drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(commands, 0..N))
                })
            };
            // A commit whose upload's first command buffer cannot begin, then the same again.
            let again = |what: &str| {
                let command_buffer = none();
                let left = &device.core().stands.fail_record_begins;
                match command_buffer.commit() {
                    Err(Error::Vulkan {
                        call: "vkBeginCommandBuffer",
                        result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    }) => {}
                    other => panic!("{name}: {what}: the commit: {other:?}"),
                }
                assert_eq!(left.load(Ordering::Relaxed), 0, "{name}: {what}");
                ran(name, &command_buffer);
            };
            let fail = |device: &Device| {
                (device.core().stands.fail_record_begins).store(1, Ordering::Relaxed);
            };

            // What the buffers' making uploads goes first, so the commit begins an upload.
            ran(name, &none());
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
            }
            fail(&device);
            again("every command encoded");
            let every: Vec<u32> = (0..N).collect();
            assert_eq!(
                executed(&commands),
                direct_of(&every),
                "{name}: the commands encoded before the failed commit"
            );

            // Commands 0 and 1 bound, encoded and taken by the commit; meanwhile 0's draw alone is
            // set again, 1 is reset, and 2 is bound and encoded.
            ran(name, &none());
            ok(name, commands.reset(0..N));
            encode_on_cpu(name, &commands, &s, 0, true);
            encode_on_cpu(name, &commands, &s, 1, true);
            let hook = {
                let (name, s, commands) = (name.to_owned(), Arc::clone(&s), commands.clone());
                move || {
                    *lock(&commands.encoded().taken) = None;
                    encode_on_cpu(&name, &commands, &s, 0, false);
                    ok(&name, commands.reset(1..2));
                    encode_on_cpu(&name, &commands, &s, 2, true);
                }
            };
            *lock(&encoded.taken) = Some(Arc::new(hook));
            fail(&device);
            again("commands set meanwhile");
            assert_eq!(
                executed(&commands),
                direct_of(&[0, 2]),
                "{name}: what was set while the failed commit recorded, over what it recorded"
            );

            // Every command encoded and taken; meanwhile another buffer is made in their place, its
            // reset submitted.
            ran(name, &none());
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
            }
            let made = Arc::new(Mutex::new(None));
            let hook = {
                let (name, device, made) = (name.to_owned(), device.clone(), Arc::clone(&made));
                let taken = commands.clone();
                move || {
                    *lock(&taken.encoded().taken) = None;
                    let d = descriptor(3, 1);
                    let other = ok(
                        &name,
                        device.new_indirect_command_buffer_in(&d, N, block_id, 0),
                    );
                    assert_eq!(other.gpu_resource_id(), taken.gpu_resource_id(), "{name}");
                    *lock(&made) = Some(other);
                    let core = device.core();
                    ok(&name, core.done.wait(core, core.work.flush()));
                    (core.stands.fail_record_begins).store(1, Ordering::Relaxed);
                }
            };
            *lock(&encoded.taken) = Some(Arc::new(hook));
            again("another buffer made in the same place");
            let other = lock(&made).take().expect("the buffer made meanwhile");
            assert_eq!(
                executed(&other),
                direct_of(&[]),
                "{name}: a new buffer's commands are reset"
            );
            println!("{name}: a failed commit keeps what the CPU encoded");
        });
    }

    /// Indexed commands of either index type, from an index buffer offset that is no multiple of 4
    /// for the 16-bit ones and past their index buffer's first index, at a base vertex below 0 and
    /// one above it, each of two instances from a base instance of its own, draw as their draws
    /// direct: the texels hold the vertex and instance ids.
    #[test]
    fn every_device_draws_indexed_commands_of_both_index_types() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            // Command `i`'s indices lie `shift` past the quad's, which its base vertex takes back.
            let kinds = [
                (IndexType::UInt16, 0),
                (IndexType::UInt32, 0),
                (IndexType::UInt16, 20),
                (IndexType::UInt32, 20),
            ];
            let held = kinds.map(|(ty, shift)| {
                let indices = [900, 0, 1, 2, 2, 1, 3].map(|index| index + shift);
                let bytes: Vec<u8> = match ty {
                    IndexType::UInt16 => {
                        (indices.iter().flat_map(|&i| (i as u16).to_le_bytes())).collect()
                    }
                    IndexType::UInt32 => words(&indices),
                };
                buffers.of(&device, &bytes)
            });
            let draw = |i: u32| {
                let (index_type, shift) = kinds[i as usize];
                let size = match index_type {
                    IndexType::UInt16 => 2,
                    IndexType::UInt32 => 4,
                };
                let indices = IndexBuffer {
                    buffer: &held[i as usize],
                    offset: size,
                    index_type,
                };
                (indices, 4 * i as i32 - shift as i32, 3 * i + 1)
            };
            for i in 0..N {
                let own = 4 * u64::from(i);
                let command = ok(name, commands.indirect_render_command(i));
                ok(name, command.set_vertex_buffer(Some(&s.marks), own, 0));
                ok(name, command.set_vertex_buffer(Some(&s.frame), 0, 1));
                ok(name, command.set_vertex_buffer(Some(&s.xy), 0, 2));
                ok(name, command.set_fragment_buffer(Some(&s.tints), own, 0));
                let (indices, base, first) = draw(i);
                let triangles = PrimitiveType::Triangle;
                let drawn = command.draw_indexed_primitives(triangles, 6, indices, 2, base, first);
                ok(name, drawn);
            }
            let executed = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            let direct = drawn(name, &device, &state, |e| {
                for i in 0..N {
                    let own = 4 * u64::from(i);
                    ok(name, e.set_vertex_buffer(Some(&s.marks), own, 0));
                    ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                    ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                    ok(name, e.set_fragment_buffer(Some(&s.tints), own, 0));
                    let (indices, base, first) = draw(i);
                    let triangles = PrimitiveType::Triangle;
                    let drawn = e.draw_indexed_primitives(triangles, 6, indices, 2, base, first);
                    ok(name, drawn);
                }
            });
            assert_eq!(executed, direct, "{name}");
            assert_eq!(marks(name, &executed), want(&[0, 1, 2, 3]), "{name}");
            // Rows of command `i`: the provoking vertex's id, and its second instance's.
            for (row, pixels) in executed.chunks(16 * 8).enumerate() {
                let i = row as u32 / 2;
                let word =
                    |at: usize| u32::from_le_bytes(pixels[at..at + 4].try_into().expect("4"));
                assert!(
                    (4 * i..4 * i + 4).contains(&word(4)),
                    "{name}: vertex id {}",
                    word(4)
                );
                assert_eq!(word(8), 3 * i + 2, "{name}: instance id");
            }
            println!("{name}: indexed commands of both index types draw as their draws direct");
        });
    }

    /// Command `i` of the plain scene: its draw (vertex start, vertex count, instances, base
    /// instance), two instances for an odd command, drawn over each other.
    fn plain_draw(i: u32) -> [u32; 4] {
        [6 * i, 6, 1 + i % 2, i]
    }

    /// The plain scene's buffers ([`plain_draw`]): the argument buffer holding the commands'
    /// `gpuResourceID`, each command's draw and mark, the frame and each command's two triangles
    /// over band `i`.
    struct PlainScene {
        arguments: Buffer,
        draws: Buffer,
        marks: Buffer,
        frame: Buffer,
        xy: Buffer,
    }

    impl PlainScene {
        fn new(
            device: &Device,
            buffers: &mut Buffers,
            commands: &IndirectCommandBuffer,
        ) -> PlainScene {
            let draws: Vec<u32> = (0..N).flat_map(plain_draw).collect();
            let xy: Vec<f32> = (0..N)
                .flat_map(|i| {
                    let [x0, top, x1, _, _, bottom, ..] = quad(i);
                    [
                        x0, top, x1, top, x0, bottom, x0, bottom, x1, top, x1, bottom,
                    ]
                })
                .collect();
            let marks: Vec<u32> = (0..N).map(|i| MARK + i).collect();
            PlainScene {
                arguments: buffers.of(device, &commands.gpu_resource_id().to_le_bytes()),
                draws: buffers.of(device, &words(&draws)),
                marks: buffers.of(device, &words(&marks)),
                frame: buffers.of(device, &floats(&[8.0, 8.0, 0.0, 0.0])),
                xy: buffers.of(device, &floats(&xy)),
            }
        }

        /// Command `i` drawn direct.
        fn direct(&self, name: &str, e: &mut RenderCommandEncoder, i: u32) {
            self.direct_as(name, e, i, PrimitiveType::Triangle);
        }

        /// Command `i` drawn direct as draws of `of`.
        fn direct_as(&self, name: &str, e: &mut RenderCommandEncoder, i: u32, of: PrimitiveType) {
            ok(
                name,
                e.set_vertex_buffer(Some(&self.marks), 4 * u64::from(i), 0),
            );
            ok(name, e.set_vertex_buffer(Some(&self.frame), 0, 1));
            ok(name, e.set_vertex_buffer(Some(&self.xy), 0, 2));
            let [start, count, instances, base] = plain_draw(i);
            ok(name, e.draw_primitives(of, start, count, instances, base));
        }
    }

    /// Commands a kernel encodes of a primitive type it finds as it runs, of lines, a line strip,
    /// triangles and a triangle strip, draw as their draws direct, in order: over a range the CPU
    /// gives and one a buffer holds, each command an execution under each type. Commands every
    /// kernel gives one type, a triangle strip, are one execution, once the CPU reset the others'.
    /// (`engine/icb_merged_draws.ll`'s `icb_merged_triangles` with another type.)
    #[test]
    fn every_device_draws_commands_of_the_types_a_kernel_gives_them() {
        let path = engine_dir().join("icb_merged_draws.ll");
        let text = std::fs::read_to_string(&path).expect("the fixture");
        // The type of the triangles' draw, its third argument.
        let draw = "captures(none) %8, i32 %5, i32 3, i32 %15";
        assert_eq!(text.matches(draw).count(), 1, "the triangles' draw");
        let strips = text.replace(draw, &draw.replace("i32 3", "i32 4"));
        let count = "  %17 = load i32,";
        let (before, triangles) = text.split_at(text.find("@icb_merged_triangles(").expect("it"));
        let kind = format!("  %kind = add i32 %5, 1\n{count}");
        let read = (triangles.replacen(count, &kind, 1))
            .replace(draw, &draw.replace("i32 3", "i32 %kind"));
        let [read, strips] = [format!("{before}{read}"), strips]
            .map(|text| Library::from_air(&llvm_assemble_text(&text)).expect("a library"));
        each_form(|name, _, device| {
            let mut d = descriptor(3, 0);
            d.command_types = IndirectCommandType::DRAW;
            let Some(commands) = commands(name, &device, &d, N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &strips,
                ("icb_merged_vertex", "icb_merged_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = PlainScene::new(&device, &mut buffers, &commands);
            let encode = |library: &Library| {
                let kernel = kernel(name, &device, library, "icb_merged_triangles");
                let bound = [&s.arguments, &s.draws, &s.marks, &s.frame, &s.xy];
                dispatch(name, &device, &kernel, &commands, &bound, N);
            };
            let runs = || device.counters().metrics().indirect_state_runs;
            let executed = |range: std::ops::Range<u32>| {
                let before = runs();
                let drew = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, range))
                });
                (drew, runs() - before)
            };
            let direct = |range: std::ops::Range<u32>, of: fn(u32) -> PrimitiveType| {
                drawn(name, &device, &state, |e| {
                    range.for_each(|i| s.direct_as(name, e, i, of(i)))
                })
            };
            let each = |i: u32| PrimitiveType::ALL[i as usize + 1];
            encode(&read);
            for range in [0..N, 1..3] {
                let several = 5 * range.len() as u64;
                let want = (direct(range.clone(), each), several);
                assert_eq!(executed(range.clone()), want, "{name}: {range:?}");
            }
            let range = buffers.of(&device, &words(&[7, 7, 2, 2]));
            let held = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, 8),
                )
            });
            assert_eq!(held, direct(2..N, each), "{name}: the range a buffer holds");
            // Over the commands' records each command is a counted multi-draw under each of its five
            // types: more in one pass than two Vulkan command buffers take. The pass goes on in the
            // next with what it drew, which command 0 did in the first alone.
            let times = 2 * COUNTED_DRAWS / (5 * (N - 1)) + 1;
            let cuts = || device.counters().metrics().rendering_interrupts;
            let before = cuts();
            let many = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..1));
                for _ in 0..times {
                    ok(name, e.execute_commands_in_buffer(&commands, 1..N));
                }
            });
            assert_eq!(many, direct(0..N, each), "{name}: {times} executions");
            let over_records = !generates(name, &device);
            let want = if over_records { 2 } else { 0 };
            assert_eq!(cuts() - before, want, "{name}: {times} executions' cuts");
            let strip = |_: u32| PrimitiveType::TriangleStrip;
            encode(&strips);
            let (drew, _) = executed(0..N);
            assert_eq!(drew, direct(0..N, strip), "{name}: strips over the others");
            ok(name, commands.reset(0..N));
            encode(&strips);
            let one = (direct(0..N, strip), 0);
            assert_eq!(
                executed(0..N),
                one,
                "{name}: strips alone, in one execution"
            );
            println!("{name}: commands draw the primitive types a kernel gives them");
        });
    }

    /// Executions over ranges a buffer holds draw as their draws direct where they are more
    /// multi-draws than a Vulkan command buffer takes over the commands' records: one execution of
    /// commands of two kinds, each a multi-draw a kind, and many of one kind in a pass.
    #[test]
    fn every_device_draws_past_the_most_counted_draws_of_a_command_buffer() {
        const COMMANDS: u32 = COUNTED_DRAWS + 45;
        let plain = library(&engine_dir().join("icb_merged_draws.ll"));
        let one = IndirectCommandType::DRAW;
        each_form(|name, _, device| {
            let state = flagged(
                name,
                &device,
                &plain,
                ("icb_merged_vertex", "icb_merged_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            for (types, count, times) in [
                (one | IndirectCommandType::DRAW_INDEXED, COMMANDS, 1),
                (one, N, 2 * COUNTED_DRAWS),
            ] {
                let mut d = descriptor(3, 0);
                d.command_types = types;
                let Some(commands) = commands(name, &device, &d, count) else {
                    return;
                };
                let s = PlainScene::new(&device, &mut buffers, &commands);
                // The last commands alone draw the scene's; those before them draw one band.
                let scene = |i: u32| (i + N).saturating_sub(count);
                for i in 0..count {
                    let command = ok(name, commands.indirect_render_command(i));
                    let mark = 4 * u64::from(scene(i));
                    ok(name, command.set_vertex_buffer(Some(&s.marks), mark, 0));
                    ok(name, command.set_vertex_buffer(Some(&s.frame), 0, 1));
                    ok(name, command.set_vertex_buffer(Some(&s.xy), 0, 2));
                    let [start, vertices, instances, base] = plain_draw(scene(i));
                    let triangles = PrimitiveType::Triangle;
                    ok(
                        name,
                        command.draw_primitives(triangles, start, vertices, instances, base),
                    );
                }
                let range = buffers.of(&device, &words(&[0, count]));
                let held = drawn(name, &device, &state, |e| {
                    for _ in 0..times {
                        ok(
                            name,
                            e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                        );
                    }
                });
                let direct = drawn(name, &device, &state, |e| {
                    (0..N).for_each(|i| s.direct(name, e, i))
                });
                assert_eq!(
                    held, direct,
                    "{name}: {times} executions of {count} commands"
                );
            }
        });
    }

    /// A command's strip changes kind: a kernel's plain strips over the CPU's indexed ones, whose
    /// indices the buffer kept, draw as their draws direct, and so do the CPU's indexed strips over
    /// two of those, in one range with the kernel's plain ones.
    #[test]
    fn every_device_draws_the_strip_a_command_was_given_last() {
        let path = engine_dir().join("icb_merged_draws.ll");
        let text = std::fs::read_to_string(&path).expect("the fixture");
        let draw = "captures(none) %8, i32 %5, i32 3, i32 %15";
        assert_eq!(text.matches(draw).count(), 1, "the triangles' draw");
        let strips = text.replace(draw, &draw.replace("i32 3", "i32 4"));
        let strips = Library::from_air(&llvm_assemble_text(&strips)).expect("a library");
        each_form(|name, _, device| {
            let mut d = descriptor(3, 0);
            d.command_types = IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
            let Some(commands) = commands(name, &device, &d, N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &strips,
                ("icb_merged_vertex", "icb_merged_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = PlainScene::new(&device, &mut buffers, &commands);
            // The first four vertices of a command, which a strip draws as two triangles, last
            // first.
            let order: Vec<u32> = (0..N)
                .flat_map(|i| (0..4).map(move |v| 6 * i + 3 - v))
                .collect();
            let order = buffers.of(&device, &words(&order));
            let indices = |i: u32| IndexBuffer {
                buffer: &order,
                offset: 16 * u64::from(i),
                index_type: IndexType::UInt32,
            };
            let strip = PrimitiveType::TriangleStrip;
            let indexed = |i: u32| {
                let command = ok(name, commands.indirect_render_command(i));
                let mark = 4 * u64::from(i);
                ok(name, command.set_vertex_buffer(Some(&s.marks), mark, 0));
                ok(name, command.set_vertex_buffer(Some(&s.frame), 0, 1));
                ok(name, command.set_vertex_buffer(Some(&s.xy), 0, 2));
                ok(
                    name,
                    command.draw_indexed_primitives(strip, 4, indices(i), 1, 0, i),
                );
            };
            let executed = || {
                drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, 0..N))
                })
            };
            let direct = |of: fn(u32) -> bool| {
                drawn(name, &device, &state, |e| {
                    for i in 0..N {
                        if of(i) {
                            let mark = 4 * u64::from(i);
                            ok(name, e.set_vertex_buffer(Some(&s.marks), mark, 0));
                            ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                            ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                            ok(
                                name,
                                e.draw_indexed_primitives(strip, 4, indices(i), 1, 0, i),
                            );
                        } else {
                            s.direct_as(name, e, i, strip);
                        }
                    }
                })
            };
            (0..N).for_each(indexed);
            assert_eq!(
                executed(),
                direct(|_| true),
                "{name}: the CPU's indexed strips"
            );
            let kernel = kernel(name, &device, &strips, "icb_merged_triangles");
            let bound = [&s.arguments, &s.draws, &s.marks, &s.frame, &s.xy];
            dispatch(name, &device, &kernel, &commands, &bound, N);
            assert_eq!(
                executed(),
                direct(|_| false),
                "{name}: plain strips over them"
            );
            (1..3).for_each(indexed);
            let some = direct(|i| (1..3).contains(&i));
            assert_eq!(executed(), some, "{name}: indexed strips over two of those");
            println!("{name}: a command draws the strip it was given last");
        });
    }

    /// Triangle strips a vertex function encodes, in an encoder that drew twice with another state
    /// before, draw as their draws direct: a strip of four corners is two triangles, where a command
    /// of triangles would draw one. The buffer is declared before the drawing state is set, so the
    /// draw gives it the type, and so it does where the pass goes on in another command buffer in
    /// between (`RenderCommandEncoder::continue_in`). (`engine/icb_merged_draws.ll`, its kernels
    /// made vertex functions and its triangles strips.)
    #[test]
    fn every_device_draws_the_strips_a_vertex_function_encodes() {
        let path = engine_dir().join("icb_merged_draws.ll");
        let mut text = std::fs::read_to_string(&path).expect("the fixture");
        let strips = (
            "captures(none) %8, i32 %5, i32 3",
            "captures(none) %8, i32 %5, i32 4",
        );
        let position = (
            "!{i32 5, !\"air.thread_position_in_grid\"",
            "!{i32 5, !\"air.vertex_id\"",
        );
        let functions = (
            "!air.kernel = !{!9, !21, !22}\n!air.vertex = !{!23}",
            "!air.vertex = !{!9, !21, !22, !23}",
        );
        for (from, to) in [strips, position, functions] {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            text = text.replace(from, to);
        }
        let library = Library::from_air(&llvm_assemble_text(&text)).expect("a library");
        let whole_and_cut = |name: &str, device: &Device, cut: bool| {
            let mut d = descriptor(3, 0);
            d.command_types = IndirectCommandType::DRAW;
            let Some(commands) = commands(name, device, &d, N) else {
                return;
            };
            let entries = ("icb_merged_vertex", "icb_merged_fragment");
            let drawing = flagged(name, device, &library, entries);
            let mut d = RenderPipelineDescriptor::new(stage(&library, "icb_merged_triangles"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.rasterization_enabled = false;
            let encoding = state(name, device, &d);
            let mut buffers = Buffers::new(device);
            let s = PlainScene::new(device, &mut buffers, &commands);
            let draws: Vec<u32> = (0..N).flat_map(|i| [4 * i, 4, 1, i]).collect();
            let draws = buffers.of(device, &words(&draws));
            let corners: Vec<f32> = (0..N).flat_map(quad).collect();
            let xy = buffers.of(device, &floats(&corners));
            let strip = PrimitiveType::TriangleStrip;
            let direct = |e: &mut RenderCommandEncoder, i: u32| {
                ok(
                    name,
                    e.set_vertex_buffer(Some(&s.marks), 4 * u64::from(i), 0),
                );
                ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                ok(name, e.set_vertex_buffer(Some(&xy), 0, 2));
                ok(name, e.draw_primitives(strip, 4 * i, 4, 1, i));
            };
            let format = PixelFormat::RGBA32Uint;
            let unseen = target(device, format, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut command_buffer = queue.command_buffer().expect("a command buffer");
            let first = command_buffer.render_command_encoder(&pass(&unseen, None));
            let mut e = ok(name, first);
            let written = Resource::IndirectCommandBuffer(&commands);
            ok(name, e.use_resource(written, ResourceUsage::WRITE));
            ok(name, e.set_render_pipeline_state(&drawing));
            direct(&mut e, 0);
            direct(&mut e, 1);
            if cut {
                let next = queue.command_buffer().expect("a command buffer");
                assert_eq!(ok(name, e.continue_in(&next)), PassCut::Cut, "{name}");
                ok(name, command_buffer.commit());
                command_buffer = next;
            }
            ok(name, e.set_render_pipeline_state(&encoding));
            let bound = [&s.arguments, &draws, &s.marks, &s.frame, &xy];
            for (index, buffer) in (0..).zip(bound) {
                ok(name, e.set_vertex_buffer(Some(buffer), 0, index));
            }
            ok(name, e.draw_primitives(PrimitiveType::Point, 0, N, 1, 0));
            e.end_encoding();
            ran(name, &command_buffer);
            let executed = drawn(name, device, &drawing, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            let direct = drawn(name, device, &drawing, |e| {
                (0..N).for_each(|i| direct(e, i))
            });
            assert_eq!(executed, direct, "{name}: the pass cut: {cut}");
            println!(
                "{name}: strips a vertex function encodes draw as strips, the pass cut: {cut}"
            );
        };
        each_form(|name, _, device| {
            for cut in [false, true] {
                whole_and_cut(name, &device, cut);
            }
        });
    }

    /// Four plain triangle draws a kernel encodes (`engine/icb_merged_draws.ll`'s
    /// `icb_merged_triangles`: three vertex buffers each, vertex starts of their own, one or two
    /// instances and a base instance of their own, which the fragment function returns beside
    /// the mark, the provoking vertex and the instance) draw what the same draws direct draw: an
    /// execution of all four, of commands 1 and 2, of the range 2 and 3 a buffer holds, and of
    /// commands 0 and 1, then a direct draw of command 2, then command 3.
    #[test]
    fn every_device_draws_encoded_plain_draws_as_their_draws_direct() {
        let plain = library(&engine_dir().join("icb_merged_draws.ll"));
        each_form(|name, _, device| {
            let mut d = descriptor(3, 0);
            d.command_types = IndirectCommandType::DRAW;
            let Some(commands) = commands(name, &device, &d, N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &plain,
                ("icb_merged_vertex", "icb_merged_fragment"),
            );
            let kernel = kernel(name, &device, &plain, "icb_merged_triangles");
            let mut buffers = Buffers::new(&device);
            let s = PlainScene::new(&device, &mut buffers, &commands);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&kernel));
            let bound = [&s.arguments, &s.draws, &s.marks, &s.frame, &s.xy];
            for (index, buffer) in bound.into_iter().enumerate() {
                ok(name, e.set_buffer(Some(buffer), 0, index as u32));
            }
            ok(
                name,
                e.use_resource(
                    Resource::IndirectCommandBuffer(&commands),
                    ResourceUsage::WRITE,
                ),
            );
            ok(name, e.dispatch_threads([N, 1, 1], [N, 1, 1]));
            e.end_encoding();
            ran(name, &command_buffer);
            let direct_of = |range: std::ops::Range<u32>| {
                drawn(name, &device, &state, |e| {
                    for i in range {
                        s.direct(name, e, i);
                    }
                })
            };
            let all = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            assert_eq!(all, direct_of(0..N), "{name}: all four");
            assert_eq!(marks(name, &all), want(&[0, 1, 2, 3]), "{name}");
            let middle = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 1..3))
            });
            assert_eq!(middle, direct_of(1..3), "{name}: commands 1 and 2");
            assert_eq!(marks(name, &middle), want(&[1, 2]), "{name}");
            // The range a buffer holds 8 bytes in: location 2, length 2.
            let range = buffers.of(&device, &words(&[7, 7, 2, 2]));
            let held = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, 8),
                )
            });
            assert_eq!(held, direct_of(2..N), "{name}: the range the buffer holds");
            assert_eq!(marks(name, &held), want(&[2, 3]), "{name}");
            let mixed = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..2));
                s.direct(name, e, 2);
                ok(name, e.execute_commands_in_buffer(&commands, 3..N));
            });
            assert_eq!(mixed, all, "{name}: a direct draw after an execution");
            println!(
                "{name}: four encoded plain draws, commands 1 and 2, the range 2 and 3 a buffer \
                 holds, and executions around a direct draw each draw as their draws direct"
            );
        });
    }

    /// `threads` threads of `kernel` over `bound` (from buffer 0), which write `commands`, in a
    /// command buffer of their own.
    fn dispatch(
        name: &str,
        device: &Device,
        kernel: &ComputePipelineState,
        commands: &IndirectCommandBuffer,
        bound: &[&Buffer],
        threads: u32,
    ) {
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut e = ok(
            name,
            command_buffer.compute_command_encoder(DispatchType::Serial),
        );
        ok(name, e.set_compute_pipeline_state(kernel));
        for (index, buffer) in bound.iter().enumerate() {
            ok(name, e.set_buffer(Some(buffer), 0, index as u32));
        }
        ok(
            name,
            e.use_resource(
                Resource::IndirectCommandBuffer(commands),
                ResourceUsage::WRITE,
            ),
        );
        ok(name, e.dispatch_threads([threads, 1, 1], [threads, 1, 1]));
        e.end_encoding();
        ran(name, &command_buffer);
    }

    /// The pixel corners of command `i`'s quad in the order scene: rows `2 * i` to `2 * i + 3`,
    /// over the last two rows of command `i - 1`'s and under the first two of command `i + 1`'s.
    fn tall(i: u32) -> [f32; 8] {
        let (top, bottom) = ((2 * i) as f32, (2 * i + 4) as f32);
        [0.0, top, 8.0, top, 0.0, bottom, 8.0, bottom]
    }

    /// A buffer of plain and indexed draws executes its commands in command order: commands 0 and
    /// 2 plain draws (`engine/icb_merged_draws.ll`'s `icb_merged_triangles`), command 1 an indexed
    /// draw (`engine/icb_merged_indexed.ll`'s `icb_indexed_16`), each drawn over half of the last
    /// one's rows, the later draw's texels kept there, so an execution that ran either kind's
    /// commands before the other's would keep other texels. The kernels encode commands 0 to 2 as
    /// indexed draws, then as plain draws, then 0 and 1 as indexed draws, then 0 as a plain draw,
    /// so each kind's encoding overwrites the other's. Executions of the three, of commands 1 and
    /// 2, and of the ranges 0 to 2 and 1 and 2 a buffer holds draw what the same draws direct
    /// draw, with a state of the indexed fixture's functions, in a buffer of plain and indexed
    /// draws and in one of every draw kind (whose patch draws a state that is not
    /// post-tessellation does not run).
    #[test]
    fn every_device_draws_plain_and_indexed_commands_of_one_buffer_in_command_order() {
        let plain = library(&engine_dir().join("icb_merged_draws.ll"));
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let plain_kernel = kernel(name, &device, &plain, "icb_merged_triangles");
            let indexed_kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let both = IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
            let every = both
                | IndirectCommandType::DRAW_PATCHES
                | IndirectCommandType::DRAW_INDEXED_PATCHES;
            for types in [both, every] {
                let mut d = descriptor(3, 1);
                d.command_types = types;
                let Some(commands) = commands(name, &device, &d, 3) else {
                    return;
                };
                let mut buffers = Buffers::new(&device);
                let arguments = buffers.of(&device, &commands.gpu_resource_id().to_le_bytes());
                let mark_words = buffers.of(&device, &words(&[MARK, MARK + 1, MARK + 2]));
                let tints = buffers.of(&device, &words(&[TINT, TINT + 1, TINT + 2]));
                let frame = buffers.of(&device, &floats(&[8.0, 8.0, 0.0, 0.0]));
                // Command `i` as a plain draw: vertices `6i` to `6i + 5`, base instance `i`; as an
                // indexed draw: the six 16-bit indices from base vertex `4i`, base instance `i`.
                let plain_draws: Vec<u32> = (0..3).flat_map(|i| [6 * i, 6, 1, i]).collect();
                let indexed_draws: Vec<u32> = (0..3).flat_map(|i| [0, 6, 1, 4 * i, i]).collect();
                let plain_xy: Vec<f32> = (0..3)
                    .flat_map(|i| {
                        let [x0, top, x1, _, _, bottom, ..] = tall(i);
                        [
                            x0, top, x1, top, x0, bottom, x0, bottom, x1, top, x1, bottom,
                        ]
                    })
                    .collect();
                let indexed_xy: Vec<f32> = (0..3).flat_map(tall).collect();
                let indices: Vec<u8> = ([0u16, 1, 2, 2, 1, 3].iter())
                    .flat_map(|i| i.to_le_bytes())
                    .collect();
                let plain_draws = buffers.of(&device, &words(&plain_draws));
                let indexed_draws = buffers.of(&device, &words(&indexed_draws));
                let plain_xy = buffers.of(&device, &floats(&plain_xy));
                let indexed_xy = buffers.of(&device, &floats(&indexed_xy));
                let indices = buffers.of(&device, &indices);
                let as_plain = [&arguments, &plain_draws, &mark_words, &frame, &plain_xy];
                let as_indexed = [
                    &arguments,
                    &indexed_draws,
                    &mark_words,
                    &frame,
                    &indexed_xy,
                    &tints,
                    &indices,
                ];
                for (kernel, bound, threads) in [
                    (&indexed_kernel, &as_indexed[..], 3),
                    (&plain_kernel, &as_plain[..], 3),
                    (&indexed_kernel, &as_indexed[..], 2),
                    (&plain_kernel, &as_plain[..], 1),
                ] {
                    dispatch(name, &device, kernel, &commands, bound, threads);
                }
                let direct = |e: &mut RenderCommandEncoder, i: u32| {
                    ok(
                        name,
                        e.set_vertex_buffer(Some(&mark_words), 4 * u64::from(i), 0),
                    );
                    ok(name, e.set_vertex_buffer(Some(&frame), 0, 1));
                    ok(
                        name,
                        e.set_fragment_buffer(Some(&tints), 4 * u64::from(i), 0),
                    );
                    if i == 1 {
                        ok(name, e.set_vertex_buffer(Some(&indexed_xy), 0, 2));
                        let indices = IndexBuffer {
                            buffer: &indices,
                            offset: 0,
                            index_type: IndexType::UInt16,
                        };
                        let drawn =
                            e.draw_indexed_primitives(PrimitiveType::Triangle, 6, indices, 1, 4, 1);
                        ok(name, drawn);
                    } else {
                        ok(name, e.set_vertex_buffer(Some(&plain_xy), 0, 2));
                        let drawn = e.draw_primitives(PrimitiveType::Triangle, 6 * i, 6, 1, i);
                        ok(name, drawn);
                    }
                };
                let direct_of = |range: std::ops::Range<u32>| {
                    drawn(name, &device, &state, |e| {
                        for i in range {
                            direct(e, i);
                        }
                    })
                };
                let what = format!("{name}: {types:?}");
                // Rows 0 and 1 command 0's, 2 and 3 command 1's, 4 to 7 command 2's.
                let order = [0, 0, 1, 1, 2, 2, 2, 2].map(|i| MARK + i);
                let all = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, 0..3))
                });
                assert_eq!(all, direct_of(0..3), "{what}: all three");
                assert_eq!(marks(name, &all), order, "{what}: in command order");
                let late = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, 1..3))
                });
                assert_eq!(late, direct_of(1..3), "{what}: commands 1 and 2");
                // The ranges a buffer holds 8 and 16 bytes in: location 0, length 3; location 1,
                // length 2.
                let ranges = buffers.of(&device, &words(&[7, 7, 0, 3, 1, 2]));
                for (offset, range) in [(8, 0..3), (16, 1..3)] {
                    let held = drawn(name, &device, &state, |e| {
                        ok(
                            name,
                            e.execute_commands_in_buffer_with_range(&commands, &ranges, offset),
                        )
                    });
                    assert_eq!(held, direct_of(range.clone()), "{what}: held {range:?}");
                }
                println!(
                    "{what}: plain, indexed and plain commands, each drawn over the last, draw in \
                     command order as their draws direct: whole, from command 1, and over two \
                     ranges a buffer holds"
                );
            }
        });
    }

    /// A buffer of patch draws and indexed patch draws, and one of every draw kind, executes each
    /// patch kind with a state of its control-point index type: `engine/icb_merged_patches.ll`'s
    /// kernel encodes four patch draws, which an execution with the patch state draws as the same
    /// draws direct, then `engine/icb_merged_ipatches.ll`'s encodes the four as indexed patch
    /// draws, which an execution with the indexed patch state draws as the same draws direct. On a
    /// device whose executions run no tessellation stage, the buffer of patch kinds alone is
    /// refused at its making and the buffer of every kind at an execution of patches
    /// (`IndirectCommandsKind::TessellationStages`).
    #[test]
    fn every_device_draws_both_patch_kinds_of_one_buffer_with_their_states() {
        let patches = library(&engine_dir().join("icb_merged_patches.ll"));
        let ipatches = library(&engine_dir().join("icb_merged_ipatches.ll"));
        each_form(|name, _, device| {
            let Some(indirect) = device.core().indirect.as_ref() else {
                skipped(name, "no form of indirect command buffers");
                return;
            };
            let stages = indirect.limits.tessellation_stages;
            let stages_refused = |result: Result<(), Error>, what: &str| match result {
                Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                    kind: IndirectCommandsKind::TessellationStages,
                })) => {}
                other => panic!("{name}: {what} without tessellation stages: {other:?}"),
            };
            let patch_state = flagged(
                name,
                &device,
                &patches,
                ("icb_merged_patch_vertex", "icb_merged_patch_fragment"),
            );
            let ipatch_state = indexed_patch_state(name, &device, &ipatches);
            let pair =
                IndirectCommandType::DRAW_PATCHES | IndirectCommandType::DRAW_INDEXED_PATCHES;
            let every = pair | IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
            for types in [pair, every] {
                let mut d = descriptor(3, 0);
                d.command_types = types;
                if !stages && types == pair {
                    let made = device.new_indirect_command_buffer(&d, N).map(|_| ());
                    stages_refused(made, "a buffer of patch kinds alone");
                    continue;
                }
                let Some(commands) = commands(name, &device, &d, N) else {
                    return;
                };
                for (library, fixture, state, indexed) in [
                    (&patches, "icb_merged_patches", &patch_state, false),
                    (&ipatches, "icb_merged_ipatches", &ipatch_state, true),
                ] {
                    let kernel = kernel(name, &device, library, fixture);
                    let mut buffers = Buffers::new(&device);
                    let s = PatchScene::new(&device, &mut buffers, &commands, indexed);
                    dispatch(name, &device, &kernel, &commands, &s.bound(), N);
                    let what = format!("{name}: {types:?}, {fixture}");
                    if !stages {
                        drawn(name, &device, state, |e| {
                            let executed = e.execute_commands_in_buffer(&commands, 0..N);
                            stages_refused(executed, &what);
                        });
                        continue;
                    }
                    let all = drawn(name, &device, state, |e| {
                        ok(name, e.execute_commands_in_buffer(&commands, 0..N))
                    });
                    let direct = drawn(name, &device, state, |e| {
                        for i in 0..N {
                            s.direct(name, e, i);
                        }
                    });
                    assert_eq!(all, direct, "{what}");
                    assert_eq!(marks(name, &all), want(&[0, 1, 2, 3]), "{what}");
                }
            }
            match stages {
                true => println!(
                    "{name}: patch and indexed patch draws of one buffer, and of a buffer of \
                     every kind, draw with their states as their draws direct"
                ),
                false => println!(
                    "{name}: without tessellation stages, a buffer of patch kinds alone refused \
                     at its making and one of every kind at an execution of patches"
                ),
            }
        });
    }

    /// The user-space instructions an `execute_commands_in_buffer` call retires on the encoding
    /// thread, over 1 command and over 16, in a buffer of indexed draws (one execution a call) and
    /// in one of plain and indexed draws (two executions a command), and over 16 indexed draws
    /// that set their own pipeline state, one state for all (one execution) and two by turns (16),
    /// each call made 16 times in one encoder after one uncounted, over reset commands, which draw
    /// nothing; and over 1 and over 16 the CPU encoded of indexed strips of no instances from one
    /// index buffer, and over 16 from 16. The device is opened without the validation layer, so the
    /// count is the runtime's and the driver's, and once more through the view without generated
    /// commands, whose executions are multi-draws. Printed where the kernel offers the counter
    /// (Linux), and held to no bound: the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md
    /// carry a release build's counts.
    #[test]
    fn every_device_counts_an_execution_s_instructions() {
        const CALLS: u32 = 16;
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let records = || DeviceOptions {
            without: &[crate::dgc::NAME],
            ..DeviceOptions::default()
        };
        let arms: [Options; 2] = [DeviceOptions::default, records];
        for options in arms {
            let instance = crate::tests::validation::unlayered();
            open_each_device(&instance, options, |name, _, device| {
                let Some(mut counter) = crate::tests::budget::open(name) else {
                    return;
                };
                let state = flagged(
                    name,
                    &device,
                    &indexed,
                    ("icb_indexed_vertex", "icb_indexed_fragment"),
                );
                let queue = device.new_command_queue(4).expect("a queue");
                // A call over the first `n` of `commands`, under `state` where they inherit it.
                let mut count = |commands: &IndirectCommandBuffer, n, state: Option<_>| {
                    let color = target(
                        &device,
                        PixelFormat::RGBA32Uint,
                        TextureUsage::RENDER_TARGET,
                    );
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut e = ok(
                        name,
                        command_buffer.render_command_encoder(&pass(&color, None)),
                    );
                    if let Some(state) = state {
                        ok(name, e.set_render_pipeline_state(state));
                    }
                    ok(name, e.execute_commands_in_buffer(commands, 0..n));
                    let ((), counted) = (counter.measure(|| {
                        for _ in 0..CALLS {
                            ok(name, e.execute_commands_in_buffer(commands, 0..n));
                        }
                    }))
                    .expect("a count");
                    e.end_encoding();
                    ran(name, &command_buffer);
                    counted / u64::from(CALLS)
                };
                let one = IndirectCommandType::DRAW_INDEXED;
                let both = IndirectCommandType::DRAW | one;
                let mut per_call = Vec::new();
                for (types, n) in [(one, 1), (both, 1), (one, 16), (both, 16)] {
                    let mut d = descriptor(3, 1);
                    d.command_types = types;
                    let Some(commands) = commands(name, &device, &d, n) else {
                        return;
                    };
                    per_call.push(count(&commands, n, Some(&state)));
                }
                let other = {
                    let mut d =
                        RenderPipelineDescriptor::new(stage(&indexed, "icb_indexed_vertex"));
                    d.fragment = Some(stage(&indexed, "icb_indexed_fragment"));
                    d.color_attachments[0] =
                        Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                    d.support_indirect_command_buffers = true;
                    crate::tests::draw::on_device::state(name, &device, &d)
                };
                for by_turns in [false, true] {
                    let mut d = descriptor(3, 1);
                    d.inherit_pipeline_state = false;
                    let commands = ok(name, device.new_indirect_command_buffer(&d, 16));
                    for i in 0..16 {
                        let of = [&state, &other][usize::from(by_turns && i % 2 == 1)];
                        let command = ok(name, commands.indirect_render_command(i));
                        ok(name, command.set_render_pipeline_state(of));
                    }
                    per_call.push(count(&commands, 16, None));
                }
                let generated = generates(name, &device);
                let bytes: Vec<u8> = (0u16..4).flat_map(u16::to_le_bytes).collect();
                // The strips' indices in one buffer, and in one a strip, each a block.
                let strips = [1, 16].map(|blocks| {
                    let indices: Vec<Buffer> = (0..blocks)
                        .map(|_| Buffers::new(&device).of(&device, &bytes))
                        .collect();
                    let made = device.new_indirect_command_buffer(&descriptor(3, 1), 16);
                    let strips = ok(name, made);
                    for i in 0..16 {
                        let of = IndexBuffer {
                            buffer: &indices[i % blocks],
                            offset: 0,
                            index_type: IndexType::UInt16,
                        };
                        let command = ok(name, strips.indirect_render_command(i as u32));
                        let strip = PrimitiveType::TriangleStrip;
                        ok(name, command.draw_indexed_primitives(strip, 4, of, 0, 0, 0));
                    }
                    (strips, indices)
                });
                let [one, many] = [1, 16].map(|n| count(&strips[0].0, n, Some(&state)));
                println!(
                        "{name}: generated commands {generated}: user-space instructions an execute call: {one} over 1 \
                         command of an indexed strip, {many} over 16 (1 execution)"
                    );
                let runs = || device.counters().metrics().indirect_state_runs;
                let before = runs();
                let apart = count(&strips[1].0, 16, Some(&state));
                let runs = (runs() - before) / u64::from(CALLS + 1);
                println!(
                        "{name}: generated commands {generated}: user-space instructions an execute call: {apart} over 16 \
                         commands of indexed strips of 16 index buffers in 16 blocks ({} executions)",
                        runs.max(1)
                    );
                println!(
                "{name}: generated commands {generated}: user-space instructions an execute call: {} over 16 commands that set one \
                 pipeline state (1 execution), {} over 16 that set two by turns (16 executions)",
                per_call[4], per_call[5]
            );
                println!(
                "{name}: generated commands {generated}: user-space instructions an execute call: {} over 1 command of indexed \
                 draws (1 execution), {} over 1 of plain and indexed draws (2 executions), {} \
                 over 16 of indexed draws (1 execution), {} over 16 of plain and indexed draws \
                 (32 executions)",
                per_call[0], per_call[1], per_call[2], per_call[3]
            );
            });
        }
    }

    /// What commands that may each be of several primitive types cost: of 1,024 commands the CPU
    /// gave a triangle each, in a buffer no function gives another type, in one a function gives
    /// lines and in one a function may give any, the user-space instructions an
    /// `execute_commands_in_buffer` call over 16 retires, and the GPU time of a command buffer that
    /// executes them all, the median of 9 by turns. Printed, and held to no bound:
    /// the known gaps in docs/runtime/INDIRECT-COMMAND-BUFFERS.md carry a release build's figures.
    #[test]
    fn every_device_measures_commands_of_several_types() {
        const COMMANDS: u32 = 1_024;
        const CALLS: u32 = 16;
        const TURNS: usize = 9;
        let plain = library(&engine_dir().join("icb_merged_draws.ll"));
        let records = || DeviceOptions {
            without: &[crate::dgc::NAME],
            ..DeviceOptions::default()
        };
        let arms: [Options; 2] = [DeviceOptions::default, records];
        for options in arms {
            let instance = crate::tests::validation::unlayered();
            open_each_device(&instance, options, |name, _, device| {
                let mut d = descriptor(3, 0);
                d.command_types = IndirectCommandType::DRAW;
                let state = flagged(
                    name,
                    &device,
                    &plain,
                    ("icb_merged_vertex", "icb_merged_fragment"),
                );
                let queue = device.new_command_queue(4).expect("a queue");
                let mut buffers = Buffers::new(&device);
                let line = [PrimitiveType::Line];
                let given: [&[PrimitiveType]; 3] = [&[], &line, PrimitiveType::ALL];
                let mut made = Vec::new();
                for each in given {
                    let Some(commands) = commands(name, &device, &d, COMMANDS) else {
                        return;
                    };
                    let s = PlainScene::new(&device, &mut buffers, &commands);
                    for i in 0..COMMANDS {
                        let command = ok(name, commands.indirect_render_command(i));
                        let mark = 4 * u64::from(i % N);
                        ok(name, command.set_vertex_buffer(Some(&s.marks), mark, 0));
                        ok(name, command.set_vertex_buffer(Some(&s.frame), 0, 1));
                        ok(name, command.set_vertex_buffer(Some(&s.xy), 0, 2));
                        let [start, count, ..] = plain_draw(i % N);
                        let triangles = PrimitiveType::Triangle;
                        ok(name, command.draw_primitives(triangles, start, count, 1, 0));
                    }
                    let by = crate::command_states::Uncommitted::of(0);
                    let types = crate::tests::command_states::types(each);
                    assert!(commands.states().join_draws(&by, types).is_ok(), "{name}");
                    made.push((commands, s));
                }
                let mut counter = crate::tests::budget::open(name);
                let mut execute = |commands: &IndirectCommandBuffer, calls: u32| {
                    let color = target(
                        &device,
                        PixelFormat::RGBA32Uint,
                        TextureUsage::RENDER_TARGET,
                    );
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut e = ok(
                        name,
                        command_buffer.render_command_encoder(&pass(&color, None)),
                    );
                    ok(name, e.set_render_pipeline_state(&state));
                    let mut called = None;
                    match calls {
                        0 => ok(name, e.execute_commands_in_buffer(commands, 0..COMMANDS)),
                        _ => {
                            ok(name, e.execute_commands_in_buffer(commands, 0..16));
                            let mut each = || {
                                for _ in 0..calls {
                                    ok(name, e.execute_commands_in_buffer(commands, 0..16));
                                }
                            };
                            called = (counter.as_mut())
                                .and_then(|counter| counter.measure(&mut each).ok())
                                .map(|((), counted)| counted / u64::from(calls));
                        }
                    }
                    e.end_encoding();
                    ran(name, &command_buffer);
                    let gpu = command_buffer.gpu_end_time() - command_buffer.gpu_start_time();
                    (called, gpu)
                };
                let called: Vec<_> = (made.iter())
                    .map(|(commands, _)| execute(commands, CALLS).0)
                    .collect();
                let mut times = [const { Vec::new() }; 3];
                for _ in 0..TURNS {
                    for ((commands, _), times) in made.iter().zip(&mut times) {
                        times.push(execute(commands, 0).1);
                    }
                }
                let medians = times.map(|mut times: Vec<u64>| {
                    times.sort_unstable();
                    (times[TURNS / 2], times[0], times[TURNS - 1])
                });
                println!(
                    "{name}: generated commands {}: commands of 1, 2 and 5 types: user-space \
                     instructions an execute call over 16 {called:?}; GPU nanoseconds of {COMMANDS} \
                     (median, least, most) {medians:?}",
                    generates(name, &device)
                );
            });
        }
    }

    /// An `execute_commands_in_buffer` call retires as many user-space instructions on the encoding
    /// thread with 512 more preprocess regions idle on the device as with the few it takes: the
    /// call takes the last region of its shape to go idle, wherever the others lie. Each arm has
    /// its regions go idle by a command buffer of as many calls, completed, the idle clock held;
    /// then 64 calls are counted, after one uncounted. The device is opened without the validation
    /// layer. Printed, and held within a tenth, in an optimised build where the kernel offers the
    /// counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_executes_past_many_idle_preprocess_regions_at_no_cost() {
        const CALLS: u32 = 64;
        const MANY: u32 = 512;
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let Some(commands) = commands(name, &device, &descriptor(3, 1), 1) else {
                crate::tests::budget::not_offered(name, "indirect command buffers");
                return;
            };
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let mut executed = |calls: u32| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.render_command_encoder(&pass(&color, None)),
                );
                ok(name, e.set_render_pipeline_state(&state));
                ok(name, e.execute_commands_in_buffer(&commands, 0..1));
                let ((), counted) = (counter.measure(|| {
                    for _ in 1..calls {
                        ok(name, e.execute_commands_in_buffer(&commands, 0..1));
                    }
                }))
                .expect("a count");
                e.end_encoding();
                ran(name, &command_buffer);
                let deadline = Instant::now() + Duration::from_secs(5);
                while device.counters().gauges().preprocess_used_bytes > 0 {
                    assert!(Instant::now() < deadline, "{name}: regions back");
                    std::thread::sleep(Duration::from_millis(1));
                }
                counted / u64::from(calls - 1)
            };
            let clock = device.core().pool.hold_idle_clock();
            let mut arms = Vec::new();
            for idle in [CALLS, CALLS + MANY] {
                executed(idle + 1);
                let bytes = device.counters().gauges().preprocess_idle_bytes;
                arms.push((executed(CALLS + 1), bytes));
            }
            drop(clock);
            let [(few, few_bytes), (many, many_bytes)] = arms[..] else {
                unreachable!("two arms");
            };
            println!(
                "{name}: user-space instructions an execute call: {few} with {few_bytes} bytes of \
                 preprocess regions idle, {many} with {many_bytes}"
            );
            crate::tests::budget::measured(name);
            assert!(
                many * 10 <= few * 11,
                "{name}: an execute call past {MANY} more idle regions: {many} instructions \
                 against {few}"
            );
        });
    }

    /// Command `i` of the patch scene: its patch draw (patch start, patch count, instances, base
    /// instance), patch `i` alone, two instances for an odd command, drawn over each other.
    fn patch_draw(i: u32) -> [u32; 4] {
        [i, 1, 1 + i % 2, i]
    }

    /// Where an indexed patch scene stores corner `j` of patch `i`'s four points: point
    /// `4i + PLACES[j]`, which the control-point index at `4i + j` names.
    const PLACES: [u32; 4] = [2, 0, 3, 1];

    /// The patch scene's buffers ([`patch_draw`]): the argument buffer holding the commands'
    /// `gpuResourceID`, each command's patch draw and mark, the frame, vertex buffer 2, and a quad
    /// factor record of `half` 1.0 (four edge and two inside factors) for each patch. Vertex
    /// buffer 2 holds each patch's rectangle over band `i` (its top left and bottom right
    /// corners); for indexed patch draws it holds instead each patch's four corners (top left,
    /// top right, bottom left, bottom right) at their [`PLACES`], and `points` the 16-bit
    /// control-point indices that name them in order.
    struct PatchScene {
        arguments: Buffer,
        draws: Buffer,
        marks: Buffer,
        frame: Buffer,
        xy: Buffer,
        points: Option<Buffer>,
        factors: Buffer,
    }

    impl PatchScene {
        fn new(
            device: &Device,
            buffers: &mut Buffers,
            commands: &IndirectCommandBuffer,
            indexed: bool,
        ) -> PatchScene {
            let draws: Vec<u32> = (0..N).flat_map(patch_draw).collect();
            let (xy, points) = match indexed {
                false => {
                    let xy: Vec<f32> = (0..N)
                        .flat_map(|i| {
                            let [x0, top, x1, _, _, _, _, bottom] = quad(i);
                            [x0, top, x1, bottom]
                        })
                        .collect();
                    (xy, None)
                }
                true => {
                    let mut corners = vec![0f32; 8 * N as usize];
                    let mut points = Vec::new();
                    for i in 0..N {
                        for (j, xy) in quad(i).chunks(2).enumerate() {
                            let at = 4 * i + PLACES[j];
                            corners[2 * at as usize..][..2].copy_from_slice(xy);
                            points.extend((at as u16).to_le_bytes());
                        }
                    }
                    (corners, Some(buffers.of(device, &points)))
                }
            };
            let marks: Vec<u32> = (0..N).map(|i| MARK + i).collect();
            // `half` 1.0 is 0x3c00.
            let factors: Vec<u8> = ([0x3c00u16; 6].repeat(N as usize).iter())
                .flat_map(|f| f.to_le_bytes())
                .collect();
            PatchScene {
                arguments: buffers.of(device, &commands.gpu_resource_id().to_le_bytes()),
                draws: buffers.of(device, &words(&draws)),
                marks: buffers.of(device, &words(&marks)),
                frame: buffers.of(device, &floats(&[8.0, 8.0, 0.0, 0.0])),
                xy: buffers.of(device, &floats(&xy)),
                points,
                factors: buffers.of(device, &factors),
            }
        }

        /// The kernel's buffers, from buffer 0.
        fn bound(&self) -> Vec<&Buffer> {
            let mut bound = vec![
                &self.arguments,
                &self.draws,
                &self.marks,
                &self.frame,
                &self.xy,
            ];
            bound.extend(&self.points);
            bound.push(&self.factors);
            bound
        }

        /// Command `i` drawn direct.
        fn direct(&self, name: &str, e: &mut RenderCommandEncoder, i: u32) {
            ok(
                name,
                e.set_vertex_buffer(Some(&self.marks), 4 * u64::from(i), 0),
            );
            ok(name, e.set_vertex_buffer(Some(&self.frame), 0, 1));
            ok(name, e.set_vertex_buffer(Some(&self.xy), 0, 2));
            ok(
                name,
                e.set_tessellation_factor_buffer(Some(&self.factors), 0, 0),
            );
            let [start, count, instances, base] = patch_draw(i);
            match &self.points {
                None => ok(name, e.draw_patches(1, start, count, None, instances, base)),
                Some(points) => {
                    let indices = PatchIndexBuffers {
                        patches: None,
                        control_points: (points, 0),
                    };
                    let result = e.draw_indexed_patches(4, start, count, indices, instances, base);
                    ok(name, result)
                }
            }
        }
    }

    /// A state of `engine/icb_merged_ipatches.ll`'s indexed patch functions into an `RGBA32Uint`
    /// target, made for indirect command buffers: a `float2` corner at attribute 0 of vertex
    /// buffer 2, stepped per patch control point at 8 bytes, under the `UInt16` control-point
    /// index type.
    fn indexed_patch_state(name: &str, device: &Device, library: &Library) -> RenderPipelineState {
        let vertex = stage(library, "icb_merged_ipatch_vertex");
        let mut d = RenderPipelineDescriptor::new(vertex);
        d.fragment = Some(stage(library, "icb_merged_ipatch_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.support_indirect_command_buffers = true;
        let mut v = VertexDescriptor::new();
        v.attributes.insert(
            0,
            VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 2),
        );
        let mut corners = VertexBufferLayoutDescriptor::new(Some(8));
        corners.step_function = VertexStepFunction::PerPatchControlPoint;
        v.layouts.insert(2, corners);
        d.vertex_descriptor = Some(v);
        let mut t = TessellationDescriptor::default();
        t.control_point_index_type = TessellationControlPointIndexType::UInt16;
        d.tessellation = Some(t);
        let made = state(name, device, &d);
        assert!(made.support_indirect_command_buffers(), "{name}");
        made
    }

    /// Four patch draws a kernel encodes (`engine/icb_merged_patches.ll`'s `icb_merged_patches`:
    /// three vertex buffers each, one quad patch of one control point from patch `i`, no patch
    /// index buffer, factors of level 1, one or two instances and a base instance of their own,
    /// which the fragment function returns beside the mark, the patch index and the instance)
    /// draw what the same draws direct draw: an execution of all four, of commands 1 and 2, of
    /// the range 2 and 3 a buffer holds, and of commands 0 and 1, then a direct draw of command
    /// 2, then command 3. A buffer of patch draws on a device whose executions run no
    /// tessellation stage is refused (`IndirectCommandsKind::TessellationStages`).
    #[test]
    fn every_device_draws_encoded_patch_draws_as_their_draws_direct() {
        encoded_patch_draws(false);
    }

    /// Four indexed patch draws a kernel encodes (`engine/icb_merged_ipatches.ll`'s
    /// `icb_merged_ipatches`: as the patch draws, but each patch of four control points, its
    /// corners stored out of order and named in order by its 16-bit control-point indices) draw
    /// what the same draws direct draw, in the same executions; a patch that read other indices
    /// than its own would draw off its band. A buffer of indexed patch draws on a device whose
    /// executions run no tessellation stage is refused
    /// (`IndirectCommandsKind::TessellationStages`).
    #[test]
    fn every_device_draws_encoded_indexed_patch_draws_as_their_draws_direct() {
        encoded_patch_draws(true);
    }

    /// The patch draws' test ([`every_device_draws_encoded_patch_draws_as_their_draws_direct`]),
    /// of indexed patch draws where `indexed`, under the label `test`.
    fn encoded_patch_draws(indexed: bool) {
        let (fixture, kind) = match indexed {
            false => ("icb_merged_patches", IndirectCommandType::DRAW_PATCHES),
            true => (
                "icb_merged_ipatches",
                IndirectCommandType::DRAW_INDEXED_PATCHES,
            ),
        };
        let patches = library(&engine_dir().join(format!("{fixture}.ll")));
        each_form(|name, _, device| {
            let mut d = descriptor(3, 0);
            d.command_types = kind;
            let indirect = device.core().indirect.as_ref();
            if indirect.is_some_and(|i| !i.limits.tessellation_stages) {
                match device.new_indirect_command_buffer(&d, N).err() {
                    Some(Error::Unsupported(Gap::IndirectCommandBuffers {
                        kind: IndirectCommandsKind::TessellationStages,
                    })) => {
                        skipped(name, "no tessellation stages in an execution");
                        return;
                    }
                    other => panic!("{name}: patch draws without tessellation stages: {other:?}"),
                }
            }
            let Some(commands) = commands(name, &device, &d, N) else {
                return;
            };
            let state = match indexed {
                false => flagged(
                    name,
                    &device,
                    &patches,
                    ("icb_merged_patch_vertex", "icb_merged_patch_fragment"),
                ),
                true => indexed_patch_state(name, &device, &patches),
            };
            let kernel = kernel(name, &device, &patches, fixture);
            let mut buffers = Buffers::new(&device);
            let s = PatchScene::new(&device, &mut buffers, &commands, indexed);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&kernel));
            for (index, buffer) in s.bound().into_iter().enumerate() {
                ok(name, e.set_buffer(Some(buffer), 0, index as u32));
            }
            ok(
                name,
                e.use_resource(
                    Resource::IndirectCommandBuffer(&commands),
                    ResourceUsage::WRITE,
                ),
            );
            ok(name, e.dispatch_threads([N, 1, 1], [N, 1, 1]));
            e.end_encoding();
            ran(name, &command_buffer);
            let direct_of = |range: std::ops::Range<u32>| {
                drawn(name, &device, &state, |e| {
                    for i in range {
                        s.direct(name, e, i);
                    }
                })
            };
            let all = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            assert_eq!(all, direct_of(0..N), "{name}: all four");
            assert_eq!(marks(name, &all), want(&[0, 1, 2, 3]), "{name}");
            let middle = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 1..3))
            });
            assert_eq!(middle, direct_of(1..3), "{name}: commands 1 and 2");
            assert_eq!(marks(name, &middle), want(&[1, 2]), "{name}");
            // The range a buffer holds 8 bytes in: location 2, length 2.
            let range = buffers.of(&device, &words(&[7, 7, 2, 2]));
            let held = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, 8),
                )
            });
            assert_eq!(held, direct_of(2..N), "{name}: the range the buffer holds");
            assert_eq!(marks(name, &held), want(&[2, 3]), "{name}");
            let mixed = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..2));
                s.direct(name, e, 2);
                ok(name, e.execute_commands_in_buffer(&commands, 3..N));
            });
            assert_eq!(mixed, all, "{name}: a direct draw after an execution");
            let what = match indexed {
                false => {
                    "patch draws, commands 1 and 2, the range 2 and 3 a buffer holds, and \
                          executions around a direct draw each draw as their draws direct"
                }
                true => {
                    "indexed patch draws, commands 1 and 2, the range 2 and 3 a buffer holds, \
                         and executions around a direct draw each draw as their draws direct"
                }
            };
            println!("{name}: four encoded {what}");
        });
    }

    /// An execution over a range as its pass's first command, the range written by a dispatch
    /// before the pass in its command buffer (`x * 2 + 1` of each word: 0 and 1 become the
    /// location 1 and the length 3): the count kernel, which runs ahead of the pass's rendering,
    /// reads the range the dispatch wrote, a barrier recorded between the two dispatches.
    #[test]
    fn every_device_orders_the_count_kernel_after_the_dispatch_that_wrote_its_range() {
        use crate::tests::layouts::{submitted, Ordered, Recording};
        let _recording = Recording::start();
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let encoding = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &encoding, &commands, (&s, &s.xy, 0), N);
            let step = step(&device);
            let range = buffers.of(&device, &words(&[0, 1].repeat(WORDS / 2)));
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&step));
            ok(name, e.set_buffer(Some(&range), 0, 0));
            ok(name, e.dispatch_threadgroups([4, 1, 1], [16, 1, 1]));
            e.end_encoding();
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            ok(
                name,
                e.execute_commands_in_buffer_with_range(&commands, &range, 0),
            );
            e.end_encoding();
            ran(name, &command_buffer);
            let submitted = submitted(device.core().device.handle());
            let drawn = marks(name, &read(&color, 16));
            let order = submitted.last().expect("the command buffer's commands");
            println!("{name}: a range a dispatch wrote, executed first in its pass: {order:?}");
            let at: Vec<usize> = (order.iter().enumerate())
                .filter(|(_, command)| **command == Ordered::Dispatch)
                .map(|(at, _)| at)
                .collect();
            let [writes, reads] = at[..] else {
                panic!("{name}: not the two dispatches: {order:?}");
            };
            assert!(
                order[writes..reads].contains(&Ordered::Barrier),
                "{name}: no barrier between the range's write and its read: {order:?}"
            );
            assert_eq!(drawn, want(&[1, 2, 3]), "{name}");
        });
    }

    /// An execution over a range that a draw of its own pass wrote, behind a memory barrier: the
    /// count kernel's dispatch follows a barrier recorded after the pass's first rendering began,
    /// which is the memory barrier's, as the kernel records none ahead of itself. The buffer held
    /// command 0 alone there; the draw writes the location 1 and the length 3.
    #[test]
    fn every_device_counts_a_range_that_a_draw_of_the_pass_wrote() {
        use crate::tests::layouts::{submitted, Ordered, Recording};
        use crate::tests::transient_resolve::{storing, STORED};
        let _recording = Recording::start();
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let mut storing = storing(PixelFormat::RGBA32Uint);
        storing.raster_sample_count = 1;
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state_of = ("icb_indexed_vertex", "icb_indexed_fragment");
            let executing = flagged(name, &device, &indexed, state_of);
            let storing = state(name, &device, &storing);
            let encoding = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &encoding, &commands, (&s, &s.xy, 0), N);
            let range = buffers.of(&device, &words(&[0, 1].repeat(STORED.len() / 8)));
            // Where the vertex function writes vertex 1 of instance 3: the two, then the draw's
            // base vertex and base instance.
            let at = 16 * (3 * 8 + 1);
            let interrupts = || device.counters().metrics().rendering_interrupts;
            let before = interrupts();
            let drawn = drawn(name, &device, &executing, |e| {
                ok(name, e.set_render_pipeline_state(&storing));
                ok(name, e.set_vertex_buffer(Some(&range), 0, 0));
                ok(name, e.draw_primitives(PrimitiveType::Point, 1, 1, 1, 3));
                ok(name, e.memory_barrier());
                ok(name, e.set_render_pipeline_state(&executing));
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, at),
                );
            });
            // The last command buffer is the read-back's, which dispatches nothing.
            let submitted = submitted(device.core().device.handle());
            let order = (submitted.iter().rev())
                .find(|order| order.contains(&Ordered::Dispatch))
                .expect("the command buffer that counts the range");
            println!("{name}: a range a draw of the pass wrote: {order:?}");
            let first = |of| order.iter().position(|command| *command == of);
            let (Some(begun), Some(counted)) =
                (first(Ordered::Rendering), first(Ordered::Dispatch))
            else {
                panic!("{name}: no rendering in it: {order:?}");
            };
            assert!(
                begun < counted && order[begun..counted].contains(&Ordered::Barrier),
                "{name}: no barrier between the range's write and its read: {order:?}"
            );
            assert_eq!(
                interrupts() - before,
                2,
                "{name}: the memory barrier's interruption and the count kernel's"
            );
            assert_eq!(marks(name, &drawn), want(&[1, 2, 3]), "{name}");
        });
    }

    /// Two executions of one buffer's commands, the second as its pass's last command with nothing
    /// set since the first, draw as their draws direct: with a memory barrier between them that
    /// ends the rendering, as a draw before them wrote memory, and with none.
    #[test]
    fn every_device_draws_an_execution_behind_an_interruption_with_nothing_set_again() {
        each_form(|name, _, device| {
            executes_across_an_interruption(name, &device, false);
        });
    }

    /// [`every_device_draws_an_execution_behind_an_interruption_with_nothing_set_again`]'s passes
    /// over transient samples, whose first rendering records into a secondary command buffer. As
    /// draws over the records, the first execution lies in the secondary and the one behind the
    /// interruption in the primary. A generated one lies in the primary alone: it ends the
    /// secondary that a draw before it opened, and opens none (the validation layer names each
    /// that lies in one, `VUID-vkCmdExecuteGeneratedCommandsEXT-bufferlevel`).
    #[test]
    fn every_device_draws_executions_in_a_transient_resolve_s_secondary() {
        /// [`crate::floor::ATTACHMENT_READ_EXTENSIONS`] and generated commands.
        const RECORDS: &[&std::ffi::CStr] = &[
            ash::ext::attachment_feedback_loop_layout::NAME,
            ash::ext::attachment_feedback_loop_dynamic_state::NAME,
            ash::khr::dynamic_rendering_local_read::NAME,
            crate::dgc::NAME,
        ];
        let arms: [Options; 2] = [crate::tests::resolve::on_device::transient_options, || {
            DeviceOptions {
                without: RECORDS,
                ..DeviceOptions::default()
            }
        }];
        for options in arms {
            each_device_with(options, |name, _, device| {
                let simulated = &device.core().stands.simulate_lazily_allocated;
                simulated.store(true, Ordering::Relaxed);
                executes_across_an_interruption(name, &device, true);
            });
        }
    }

    /// Commands 1 and 3 executed in one pass, each in an execution of its own, with an
    /// interruption between the two and without; `resolved`, over transient samples that the pass
    /// resolves, in one colour.
    fn executes_across_an_interruption(name: &str, device: &Device, resolved: bool) {
        use crate::render_pass::log_begins;
        use crate::tests::transient_resolve::{black, resolving, samples, storing, STORED};
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let constant = library(&fixtures_dir().join("fragment_constant_color.ll"));
        let (format, fragment, count) = match resolved {
            true => (
                PixelFormat::RGBA8Unorm,
                stage(&constant, "fragment_constant_color"),
                4,
            ),
            false => (
                PixelFormat::RGBA32Uint,
                stage(&indexed, "icb_indexed_fragment"),
                1,
            ),
        };
        let mut storing = storing(format);
        storing.raster_sample_count = count;
        let Some(commands) = commands(name, device, &descriptor(3, 1), N) else {
            return;
        };
        let mut d = RenderPipelineDescriptor::new(stage(&indexed, "icb_indexed_vertex"));
        d.fragment = Some(fragment);
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        d.raster_sample_count = count;
        d.support_indirect_command_buffers = true;
        let [executing, storing] = [&d, &storing].map(|d| state(name, device, d));
        let encoding = kernel(name, device, &indexed, "icb_indexed_16");
        let mut buffers = Buffers::new(device);
        let s = Scene::new(device, &mut buffers, &commands);
        let at = (&s, &s.xy, 0);
        encode(name, device, &encoding, &commands, at, N);
        let out = buffers.of(device, &STORED);
        let queue = device.new_command_queue(4).expect("a queue");
        let generated = generates(name, device);
        // `opens`: its first draw opens a secondary, where the samples are transient.
        let render = |what: &str, opens: bool, body: &dyn Fn(&mut RenderCommandEncoder)| {
            let into = target(device, format, TextureUsage::RENDER_TARGET);
            let mut d = pass(&into, None);
            if resolved {
                let source = samples(device, format, crate::StorageMode::Memoryless);
                resolving(&mut d, 0, (&source, &into), black());
                log_begins();
            }
            let before = device.counters().metrics().rendering_interrupts;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(name, command_buffer.render_command_encoder(&d));
            e.set_cull_mode(CullMode::None);
            body(&mut e);
            e.end_encoding();
            if resolved {
                let begins = device.core().render_passes.begins();
                println!("{name}: {what}: {begins:?}");
                let at: Vec<usize> = (begins.iter().enumerate())
                    .filter(|(_, begin)| begin.starts_with("secondary"))
                    .map(|(at, _)| at)
                    .collect();
                let first: &[usize] = if opens { &[0] } else { &[] };
                assert_eq!(at, first, "{name}: {what}: {begins:?}");
            }
            let interrupts = command_buffer.metrics_for_test().rendering_interrupts;
            let interrupted = interrupts - before;
            ran(name, &command_buffer);
            (read(&into, if resolved { 4 } else { 16 }), interrupted)
        };
        let (want, _) = render("the draws direct", true, &|e| {
            ok(name, e.set_render_pipeline_state(&executing));
            for i in [1, 3] {
                direct(name, e, at, i, 4 * i as i32);
            }
        });
        let row = want.len() / 8;
        let empty = |y: usize| want[y * row..][..row] == want[..row];
        assert_eq!(
            [0, 1, 2, 3, 4, 5, 6, 7].map(empty),
            [true, true, false, false, true, true, false, false],
            "{name}: the rows the two draws cover"
        );
        // The generated execution that ends the secondary leaves the memory barrier behind it
        // nothing to order: one interruption either way.
        for interrupted in [true, false] {
            let what = match interrupted {
                true => "two executions around an interruption",
                false => "two executions",
            };
            let (got, interrupts) = render(what, interrupted || !generated, &|e| {
                if interrupted {
                    ok(name, e.set_render_pipeline_state(&storing));
                    ok(name, e.set_vertex_buffer(Some(&out), 0, 0));
                    ok(name, e.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0));
                }
                ok(name, e.set_render_pipeline_state(&executing));
                ok(name, e.execute_commands_in_buffer(&commands, 1..2));
                if interrupted {
                    ok(name, e.memory_barrier());
                }
                ok(name, e.execute_commands_in_buffer(&commands, 3..4));
            });
            assert_eq!(interrupts, u64::from(interrupted), "{name}: {what}");
            assert_eq!(got, want, "{name}: {what}");
        }
        println!("{name}: executions around an interruption draw as their draws direct");
    }

    /// A pass whose counted draws are more than a Vulkan command buffer takes keeps across its cut
    /// what the program left to it alone: colour samples no store keeps, which the pass resolves,
    /// and a depth texture without a store, both transient. The first execution draws in front, red
    /// alone; those after it, behind it and of every channel, pass no sample, before the cut and
    /// after it: the resolve holds red, and a `Counting` mode over the pass each sample once.
    #[test]
    fn every_device_cuts_a_pass_with_transient_samples_and_depth_as_its_draws_direct() {
        use crate::render_pass::log_begins;
        use crate::tests::transient_resolve::{black, resolving, samples};
        use crate::{CompareFunction, DepthStencilDescriptor, Viewport};
        use metal2vulkan::metal::ColorWriteMask;
        const RECORDS: &[&std::ffi::CStr] = &[
            ash::ext::attachment_feedback_loop_layout::NAME,
            ash::ext::attachment_feedback_loop_dynamic_state::NAME,
            ash::khr::dynamic_rendering_local_read::NAME,
            crate::dgc::NAME,
        ];
        let arms: [Options; 2] = [crate::tests::resolve::on_device::transient_options, || {
            DeviceOptions {
                without: RECORDS,
                ..DeviceOptions::default()
            }
        }];
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let constant = library(&fixtures_dir().join("fragment_constant_color.ll"));
        let (format, depth) = (PixelFormat::RGBA8Unorm, PixelFormat::Depth32Float);
        let body = |name: &str, _: &_, device: Device| {
            let simulated = &device.core().stands.simulate_lazily_allocated;
            simulated.store(true, Ordering::Relaxed);
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let [front, behind] = [ColorWriteMask::RED, ColorWriteMask::ALL].map(|mask| {
                let mut color = ColorAttachmentDescriptor::new(format);
                color.write_mask = mask;
                let mut d = RenderPipelineDescriptor::new(stage(&indexed, "icb_indexed_vertex"));
                d.fragment = Some(stage(&constant, "fragment_constant_color"));
                d.color_attachments[0] = Some(color);
                d.depth_format = Some(depth);
                d.raster_sample_count = 4;
                d.support_indirect_command_buffers = true;
                state(name, &device, &d)
            });
            let mut less = DepthStencilDescriptor::default();
            less.depth_compare_function = CompareFunction::Less;
            less.depth_write_enabled = true;
            let less = device.new_depth_stencil_state(&less);
            let encoding = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let at = (&s, &s.xy, 0);
            encode(name, &device, &encoding, &commands, at, N);
            let range = buffers.of(&device, &words(&[0, N]));
            let queue = device.new_command_queue(4).expect("a queue");
            let over_records = !generates(name, &device);
            // The passes the program counts samples in, and those it does not, whose first
            // rendering a secondary holds.
            let mut render = |counting: bool, times: Option<u32>| {
                let into = target(&device, format, TextureUsage::RENDER_TARGET);
                let counts = buffers.of(&device, &[0xaa; 8]);
                let mut d = pass(&into, None);
                let source = samples(&device, format, crate::StorageMode::Memoryless);
                resolving(&mut d, 0, (&source, &into), black());
                let z = &mut d.depth_attachment;
                z.texture = Some(samples(&device, depth, crate::StorageMode::Memoryless));
                z.load_action = crate::LoadAction::Clear;
                z.clear_depth = 1.0;
                z.store_action = crate::StoreAction::DontCare;
                if counting {
                    d.visibility_result_buffer = Some(counts.clone());
                }
                log_begins();
                let before = device.counters().metrics().rendering_interrupts;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&d));
                e.set_cull_mode(CullMode::None);
                ok(name, e.set_depth_stencil_state(Some(&less)));
                if counting {
                    ok(
                        name,
                        e.set_visibility_result_mode(VisibilityResultMode::Counting, 0),
                    );
                }
                for (state, z, times) in [(&front, 0.25, times.map(|_| 1)), (&behind, 0.75, times)]
                {
                    ok(name, e.set_render_pipeline_state(state));
                    let viewport = Viewport {
                        origin_x: 0.0,
                        origin_y: 0.0,
                        width: 8.0,
                        height: 8.0,
                        znear: z,
                        zfar: z,
                    };
                    ok(name, e.set_viewport(viewport));
                    match times {
                        None => (0..N).for_each(|i| direct(name, &mut e, at, i, 4 * i as i32)),
                        Some(times) => (0..times).for_each(|_| {
                            ok(
                                name,
                                e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                            )
                        }),
                    }
                }
                e.end_encoding();
                let begins = device.core().render_passes.begins();
                let cuts = command_buffer.metrics_for_test().rendering_interrupts - before;
                ran(name, &command_buffer);
                println!("{name}: counting {counting}, {times:?}: {cuts} cuts, {begins:?}");
                if over_records && times.is_some() {
                    assert!(cuts > 0, "{name}: the pass was cut");
                    let secondary = begins[0].starts_with("secondary");
                    assert_eq!(secondary, !counting, "{name}: {begins:?}");
                }
                let contents = counts.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds 8 bytes, which the finished command buffer may have
                // written and whose writes reach the host.
                let word = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 8) }.to_vec();
                (read(&into, 4), word)
            };
            for counting in [false, true] {
                let (texels, word) = render(counting, None);
                let red = |texel: &[u8; 4]| texel[0] != 0 && texel[1..] == [0, 0, 255];
                assert!(
                    texels.as_chunks::<4>().0.iter().all(red),
                    "{name}: the draws direct leave red alone"
                );
                let samples = if counting {
                    (8 * 8 * 4_u64).to_le_bytes()
                } else {
                    [0xaa; 8]
                };
                assert_eq!(word, samples, "{name}: the samples the draws direct pass");
                let cut = render(counting, Some(2 * COUNTED_DRAWS));
                assert_eq!(cut, (texels, word), "{name}: counting {counting}");
            }
        };
        for options in arms {
            each_device_with(options, body);
        }
    }

    /// An execution over a range that a texture over its buffer wrote, in an image of its own,
    /// reads the texture's texels: the copy back goes before the count kernel. The buffer's own
    /// bytes name no command, the texels a blit wrote before the pass name all four.
    #[test]
    fn every_device_counts_a_range_that_a_texture_over_its_buffer_wrote() {
        use crate::tests::copy_over::on_device as over;
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &kernel, &commands, (&s, &s.xy, 0), N);
            let (block, range, texture) = over::copied(name, &device, TextureUsage::SHADER_READ);
            let mut texels = words(&[0, N]);
            texels.resize(over::TEXELS, 0);
            let source = over::plain(name, &device, &texels);
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            over::blit(&command_buffer, &source, &texture);
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            let copies = || device.counters().metrics().over_copies;
            let before = copies();
            ok(
                name,
                e.execute_commands_in_buffer_with_range(&commands, &range, 0),
            );
            assert_eq!(copies() - before, 1, "{name}: the texture's copy back");
            e.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                marks(name, &read(&color, 16)),
                want(&[0, 1, 2, 3]),
                "{name}: the commands the texels name"
            );
            println!("{name}: an execution's range written through a texture names its commands");
            drop((texture, range, source, queue));
            ok(name, device.release_block(block));
        });
    }

    /// An execution of commands of a buffer of two draw kinds, each command a part of its own, on a
    /// device whose `maxComputeWorkGroupCount` is read as 3: over a range a buffer holds, the count
    /// kernel runs the four parts in two dispatches, and the commands the range names draw as their
    /// draws direct: all four, those either side of the split, the one past it, and those before
    /// it.
    #[test]
    fn every_device_counts_more_parts_than_it_takes_workgroups_in_dispatches_within() {
        use crate::tests::layouts::{submitted, Ordered, Recording};
        let _recording = Recording::start();
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let three = || DeviceOptions {
            group_count_cap: Some(3),
            ..DeviceOptions::default()
        };
        let records_three = || DeviceOptions {
            group_count_cap: Some(3),
            without: &[crate::dgc::NAME],
            ..DeviceOptions::default()
        };
        let arms: [Options; 2] = [three, records_three];
        for options in arms {
            each_device_with(options, |name, _, device| {
                let mut d = descriptor(3, 1);
                d.command_types = IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
                let Some(commands) = commands(name, &device, &d, N) else {
                    return;
                };
                let state = flagged(
                    name,
                    &device,
                    &indexed,
                    ("icb_indexed_vertex", "icb_indexed_fragment"),
                );
                let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
                let mut buffers = Buffers::new(&device);
                let s = Scene::new(&device, &mut buffers, &commands);
                let at = (&s, &s.xy, 0);
                encode(name, &device, &kernel, &commands, at, N);
                for range in [0..N, 2..N, 3..N, 0..3] {
                    let held = buffers.of(&device, &words(&[range.start, range.len() as u32]));
                    let executed = drawn(name, &device, &state, |e| {
                        ok(
                            name,
                            e.execute_commands_in_buffer_with_range(&commands, &held, 0),
                        )
                    });
                    let submitted = submitted(device.core().device.handle());
                    let counted = (submitted.iter().rev())
                        .map(|order| order.iter().filter(|c| **c == Ordered::Dispatch).count())
                        .find(|&dispatches| dispatches > 0);
                    assert_eq!(
                        counted,
                        Some(2),
                        "{name}: {range:?}: the kernel's dispatches"
                    );
                    let drawn = drawn(name, &device, &state, |e| {
                        for i in range.clone() {
                            direct(name, e, at, i, 4 * i as i32);
                        }
                    });
                    assert_eq!(executed, drawn, "{name}: {range:?}");
                }
                println!("{name}: the counts of four parts in two dispatches of at most three");
            });
        }
    }

    /// An execution refused at its draw, after its count kernel is recorded: under a stencil test in
    /// a pass without a stencil attachment. The kernel reads the range the buffer holds all the same, so the
    /// command buffer keeps that buffer past the program's last hold, and runs.
    #[test]
    fn every_device_keeps_the_range_of_an_execution_refused_at_its_draw() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let entries = ("icb_indexed_vertex", "icb_indexed_fragment");
            let state = flagged(name, &device, &indexed, entries);
            let range = Buffers::new(&device).of(&device, &words(&[0, N]));
            let object = Arc::downgrade(crate::buffer::BufferObject::object(&range));
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&state));
            let mut tests = DepthStencilDescriptor::default();
            for face in [&mut tests.front_face_stencil, &mut tests.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::Equal;
            }
            let tests = device.new_depth_stencil_state(&tests);
            ok(name, e.set_depth_stencil_state(Some(&tests)));
            match e.execute_commands_in_buffer_with_range(&commands, &range, 0) {
                Err(Error::Refused(Refusal::StencilAttachment)) => {}
                other => panic!("{name}: a stencil test without a stencil: {other:?}"),
            }
            e.end_encoding();
            drop(range);
            assert!(
                object.upgrade().is_some(),
                "{name}: the command buffer keeps the range its count kernel reads"
            );
            ran(name, &command_buffer);
            assert_eq!(marks(name, &read(&color, 16)), want(&[]), "{name}");
            println!("{name}: an execution refused at its draw keeps the buffer of its range");
        });
    }

    /// An execution of more commands than one part holds runs its parts in order, each command
    /// tested against the range as its own, against the same draws direct, at the device's own
    /// part, in this order, each arm printed as it passes: (a) over a CPU range across three parts;
    /// over ranges a buffer holds, which the count kernel reads, (b) at location 0 through all but
    /// the last command, every part's count above 0, and (c) at location 0 across two parts, the
    /// last two parts' counts 0; then whole, from a location inside the second part (the part's commands
    /// before it run and draw nothing, the first part's count 0), past the commands, clamped to
    /// them, and of length 0, every part's count 0. The scene's block is sized from the part.
    #[test]
    fn every_device_draws_an_execution_of_several_parts_as_its_draws_direct() {
        // Multi-draws over the records of at most 60 commands, whatever the device takes.
        let records = || DeviceOptions {
            without: &[crate::dgc::NAME],
            record_draws_cap: Some(60),
            ..DeviceOptions::default()
        };
        let arms: [Options; 2] = [DeviceOptions::default, records];
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        for options in arms {
            each_device_with(options, |name, _, device| {
                several_parts(name, &device, &indexed);
            });
        }
    }

    /// [`every_device_draws_an_execution_of_several_parts_as_its_draws_direct`] on one device.
    fn several_parts(name: &str, device: &Device, indexed: &Library) {
        let state = flagged(
            name,
            device,
            indexed,
            ("icb_indexed_vertex", "icb_indexed_fragment"),
        );
        // The device's part for this state, from a buffer of as many commands as it takes up
        // to 2^16.
        let most = (device.core().indirect.as_ref()).map_or(1, |i| i.limits.sequences);
        let Some(sized) = commands(name, device, &descriptor(3, 1), most.min(1 << 16)) else {
            return;
        };
        let mut part = 0;
        drawn(name, device, &state, |e| {
            part = ok(
                name,
                e.execution_part(&sized, &Primitives::new(PrimitiveType::Triangle)),
            );
        });
        drop(sized);
        let many = (3 * part + 8).min(most.min(1 << 16));
        let parts = many.div_ceil(part);
        println!("{name}: a part of {part} commands: {many} commands in {parts} parts");
        if parts == 1 {
            println!("{name}: one part of every command: several are the capped run's");
            return;
        }
        let commands = commands(name, device, &descriptor(3, 1), many).expect("a buffer");
        let kernel = kernel(name, device, indexed, "icb_indexed_16");
        // The scene's 60 bytes a command and its few small buffers, each at a multiple of 256.
        let mut buffers = Buffers::sized(
            device,
            (64 * u64::from(many)).next_multiple_of(1 << 16) + (1 << 16),
        );
        let s = Scene::of(device, &mut buffers, &commands, many);
        let at = (&s, &s.xy, 0);
        encode(name, device, &kernel, &commands, at, many);
        let direct_of = |range: std::ops::Range<u32>| {
            drawn(name, device, &state, |e| {
                for i in range {
                    direct(name, e, at, i, 4 * i as i32);
                }
            })
        };
        // Each band's mark is the last command of `range` that draws it.
        let last = |range: std::ops::Range<u32>| -> Vec<u32> {
            (0..8)
                .map(|row| {
                    let band = row / 2;
                    range
                        .clone()
                        .rev()
                        .find(|i| i % 4 == band)
                        .map_or(0, |i| MARK + i)
                })
                .collect()
        };
        let check = |what: &str, texels: Vec<u8>, range: std::ops::Range<u32>| {
            assert_eq!(texels, direct_of(range.clone()), "{name}: {what}");
            assert_eq!(marks(name, &texels), last(range), "{name}: {what}");
        };
        // Each arm printed as it passes, so a run that ends early shows the arms before it.
        let arm = |what: &str, texels: Vec<u8>, range: std::ops::Range<u32>| {
            check(what, texels, range);
            println!("{name}: {what}: ran, and drew as its draws direct");
        };
        let across = part / 2..(2 * part + part / 2).min(many);
        let cpu = drawn(name, device, &state, |e| {
            ok(
                name,
                e.execute_commands_in_buffer(&commands, across.clone()),
            )
        });
        arm("(a) a CPU range across three parts", cpu, across);
        let mut held = |location: u32, length: u32| {
            let range = buffers.of(device, &words(&[location, length]));
            drawn(name, device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                )
            })
        };
        arm(
                "(b) a held range at location 0 through all but the last command, every part's count above 0",
                held(0, many - 1),
                0..many - 1,
            );
        arm(
            "(c) a held range at location 0 across two parts, the parts after them at count 0",
            held(0, part + 5),
            0..(part + 5).min(many),
        );
        let all = drawn(name, device, &state, |e| {
            ok(name, e.execute_commands_in_buffer(&commands, 0..many))
        });
        arm("all", all, 0..many);
        let inside = part + part / 2;
        arm(
            "a held range from inside the second part, the first part at count 0",
            held(inside, part),
            inside..(inside + part).min(many),
        );
        arm(
            "a held range past the commands",
            held(many - 6, 100),
            many - 6..many,
        );
        arm(
            "a held range of length 0, every part at count 0",
            held(0, 0),
            0..0,
        );
    }

    /// An execution over a range a buffer holds, as a `Boolean` mode's first draw, runs and its
    /// word is nonzero: its count kernel ends the rendering before the mode's query begins. After a
    /// draw of a `Counting` mode, whose query then counts, its count kernel splits that query
    /// (counted), and its samples count in the mode's word with the draws' before and after it.
    #[test]
    fn every_device_counts_a_held_range_in_a_visibility_mode_before_and_after_a_draw() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let at = (&s, &s.xy, 0);
            encode(name, &device, &kernel, &commands, at, N);
            let range = buffers.of(&device, &words(&[0, N]));
            let visibility = buffers.of(&device, &[0xaa; 16]);
            let counters = device.counters();
            let before = counters.metrics().visibility_queries_split;
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(visibility.clone());
            let mut e = ok(name, command_buffer.render_command_encoder(&d));
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            let (boolean, counting) = (
                VisibilityResultMode::Boolean,
                VisibilityResultMode::Counting,
            );
            ok(name, e.set_visibility_result_mode(boolean, 0));
            ok(
                name,
                e.execute_commands_in_buffer_with_range(&commands, &range, 0),
            );
            ok(name, e.set_visibility_result_mode(counting, 8));
            direct(name, &mut e, at, 0, 0);
            ok(
                name,
                e.execute_commands_in_buffer_with_range(&commands, &range, 0),
            );
            direct(name, &mut e, at, 1, 4);
            e.end_encoding();
            ran(name, &command_buffer);
            let splits = counters.metrics().visibility_queries_split - before;
            assert_eq!(splits, 1, "{name}: the query split");
            let contents = visibility.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 16 bytes, which the finished command buffer wrote and whose
            // writes reach the host.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 16) };
            let counts: Vec<u64> = (bytes.as_chunks::<8>().0.iter())
                .map(|word| u64::from_le_bytes(*word))
                .collect();
            // Each command draws a band of 16 pixels: the executions' four each, the two direct
            // draws'.
            assert_ne!(
                counts[0], 0,
                "{name}: the Boolean mode's word, 64 samples passed"
            );
            assert_eq!(counts[1], 96, "{name}: the Counting mode's samples");
            println!(
                "{name}: an execution over a held range as a Boolean mode's first draw left its \
                 word nonzero; after a draw of the next mode it split the query, and the mode \
                 counted 96"
            );
        });
    }

    /// The texture [`every_device_reads_set_1_in_a_dispatch_after_held_executions`] reads: its
    /// size, and texel (x, y), whose channels no zero, no other texel and no earlier contents hold.
    const TEXELS: [u32; 2] = [8, 4];

    fn texel(x: u32, y: u32) -> [u8; 4] {
        [
            17 + 8 * x + y,
            101 + 30 * y + x,
            230 - x - 8 * y,
            255 - 7 * y,
        ]
        .map(|c| c as u8)
    }

    /// A dispatch after executions over ranges a buffer holds, in the same command buffer, reads
    /// its texture through set 1: the count kernel is the command buffer's first compute pipeline,
    /// and set 1 is bound at the compute bind point before it, as before a program's first. The
    /// pass executes the commands over a range of all four, over a range of length 0 and over the
    /// first range again (two executions of one record); then a kernel (`rows_read`) reads the
    /// texture into a buffer, checked texel for texel. Without set 1 bound there, the validation
    /// layer reports `VUID-vkCmdDispatch-None-08600` and the test fails on its log, whatever the
    /// read returned.
    #[test]
    fn every_device_reads_set_1_in_a_dispatch_after_held_executions() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let rows = library(&fixtures_dir().join("examples/texel_rows.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let reader = kernel(name, &device, &rows, "rows_read");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            // Two records: all four commands at byte 0, none at byte 8.
            let ranges = buffers.of(&device, &words(&[0, N, 0, 0]));
            let index = IndexClass::Texture.range().start;
            let _grant = ok(name, device.grant_indices(IndexClass::Texture, index, 1));
            let [width, height] = TEXELS;
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, height);
            d.usage = TextureUsage::SHADER_READ;
            let texture = ok(name, device.new_texture(&d, Some(index)));
            let texels: Vec<u8> = (0..height)
                .flat_map(|y| (0..width).flat_map(move |x| texel(x, y)))
                .collect();
            let whole = Region {
                origin: [0; 3],
                size: [width, height, 1],
            };
            let row = u64::from(4 * width);
            ok(
                name,
                texture.replace_region(
                    whole,
                    0,
                    0,
                    HostBytes::from(&texels[..]),
                    row,
                    row * u64::from(height),
                ),
            );
            let out = buffers.of(&device, &vec![0; 4 * texels.len()]);
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            for offset in [0, 8, 0] {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &ranges, offset),
                );
            }
            e.end_encoding();
            let mut c = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, c.set_compute_pipeline_state(&reader));
            ok(name, c.set_texture(Some(&texture), 0));
            ok(name, c.set_buffer(Some(&out), 0, 0));
            ok(name, c.set_bytes(&width.to_le_bytes(), 1));
            ok(
                name,
                c.dispatch_threads([width, height, 1], [width, height, 1]),
            );
            c.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                marks(name, &read(&color, 16)),
                want(&[0, 1, 2, 3]),
                "{name}: the executions"
            );
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds a float for each texel byte, which the finished command
            // buffer wrote and whose writes reach the host.
            let floats = unsafe {
                std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), texels.len())
            };
            let got: Vec<u8> = (floats.iter())
                .map(|&v| (v * 255.0).round() as u8)
                .collect();
            assert_eq!(got, texels, "{name}: the dispatch's texels, through set 1");
            println!(
                "{name}: after executions over held ranges (all four, none, all four again) in a \
                 pass, a dispatch in the same command buffer read its texture through set 1"
            );
        });
    }

    /// A kernel's reset of command 1 and a blit's of command 3 leave commands 0 and 2 to draw: in a
    /// pass of the resets' own command buffer, which an execution of all four before the resets
    /// begins, and in a command buffer after it.
    #[test]
    fn every_device_resets_commands_by_kernel_and_by_blit() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let extras = library(&engine_dir().join("icb_indexed_extras.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let reset = kernel(name, &device, &extras, "icb_extras_reset");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let at = (&s, &s.xy, 0);
            encode(name, &device, &encoder, &commands, at, N);
            let first = buffers.of(&device, &words(&[1]));
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let executed = || {
                let color = target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                );
                let pass = pass(&color, None);
                let mut e = ok(name, command_buffer.render_command_encoder(&pass));
                ok(name, e.set_render_pipeline_state(&state));
                e.set_cull_mode(CullMode::None);
                ok(name, e.execute_commands_in_buffer(&commands, 0..N));
                e.end_encoding();
                color
            };
            let before = executed();
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&reset));
            ok(name, e.set_buffer(Some(&s.arguments), 0, 0));
            ok(name, e.set_buffer(Some(&first), 0, 1));
            ok(name, e.dispatch_threadgroups([1, 1, 1], [1, 1, 1]));
            e.end_encoding();
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(name, blit.reset_commands_in_buffer(&commands, 3..N));
            ok(name, blit.optimize_indirect_command_buffer(&commands, 0..N));
            match blit.reset_commands_in_buffer(&commands, 3..N + 1) {
                Err(Error::Refused(Refusal::CommandRange)) => {}
                other => panic!("{name}: a reset past the commands: {other:?}"),
            }
            blit.end_encoding();
            let behind = executed();
            ran(name, &command_buffer);
            let [before, behind] = [before, behind].map(|color| marks(name, &read(&color, 16)));
            assert_eq!(before, want(&[0, 1, 2, 3]), "{name}: before the resets");
            assert_eq!(behind, want(&[0, 2]), "{name}: behind the resets");
            let after = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            let direct = drawn(name, &device, &state, |e| {
                for i in [0, 2] {
                    direct(name, e, at, i, 4 * i as i32);
                }
            });
            assert_eq!(after, direct, "{name}: commands 0 and 2");
            assert_eq!(marks(name, &after), want(&[0, 2]), "{name}");
            println!(
                "{name}: a kernel's reset of command 1 and a blit's of command 3 leave 0 and 2"
            );
        });
    }

    /// A blit's copies of commands: the first three of four encoded commands into a second buffer,
    /// from its command 1, after which the first buffer's commands are reset, then command 3 of
    /// the second over its command 0. Each copy draws with the buffers and the indices of the
    /// command it copies, so the second buffer's executions draw what the first's commands drew.
    /// Then a copy of two commands onto the second of them writes each as it stood before. A copy
    /// past either buffer's commands and one between buffers of different slots are refused.
    #[test]
    fn every_device_copies_commands_by_blit() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let d = descriptor(3, 1);
            let Some(from) = commands(name, &device, &d, N) else {
                return;
            };
            let into = ok(name, device.new_indirect_command_buffer(&d, N));
            let wider = ok(
                name,
                device.new_indirect_command_buffer(&descriptor(4, 1), N),
            );
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &from);
            encode(name, &device, &encoder, &from, (&s, &s.xy, 0), N);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(
                name,
                blit.copy_indirect_command_buffer(&from, 0..3, &into, 1),
            );
            ok(name, blit.reset_commands_in_buffer(&from, 0..N));
            ok(
                name,
                blit.copy_indirect_command_buffer(&into, 3..N, &into, 0),
            );
            ok(
                name,
                blit.copy_indirect_command_buffer(&from, 2..2, &into, N),
            );
            for (source, range, to) in [
                (&from, 0..N + 1, 0),
                (&from, 0..2, N - 1),
                (&from, 0..2, u32::MAX),
                (&from, std::ops::Range { start: 2, end: 1 }, 0),
            ] {
                match blit.copy_indirect_command_buffer(source, range.clone(), &into, to) {
                    Err(Error::Refused(Refusal::CommandRange)) => {}
                    other => panic!("{name}: a copy of {range:?} to {to}: {other:?}"),
                }
            }
            match blit.copy_indirect_command_buffer(&wider, 0..1, &into, 0) {
                Err(Error::Refused(Refusal::CommandSlots {
                    source: [4, 1],
                    destination: [3, 1],
                })) => {}
                other => panic!("{name}: a copy between buffers of two layouts: {other:?}"),
            }
            blit.end_encoding();
            ran(name, &command_buffer);
            for (range, drawing) in [(1..N, vec![0, 1, 2]), (0..1, vec![2]), (1..2, vec![0])] {
                let copied = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&into, range.clone()))
                });
                let direct = drawn(name, &device, &state, |e| {
                    for &i in &drawing {
                        direct(name, e, (&s, &s.xy, 0), i, 4 * i as i32);
                    }
                });
                assert_eq!(copied, direct, "{name}: the copies {range:?}");
                assert_eq!(marks(name, &copied), want(&drawing), "{name}: {range:?}");
            }
            let reset = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&from, 0..N))
            });
            assert_eq!(marks(name, &reset), want(&[]), "{name}: the source, reset");
            // Commands 1 and 2 (the draws 0 and 1) over 2 and 3 of the same buffer: the one-run
            // copy would write draw 0 over both.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(
                name,
                blit.copy_indirect_command_buffer(&into, 1..3, &into, 2),
            );
            blit.end_encoding();
            ran(name, &command_buffer);
            for (at, i) in [(1, 0), (2, 0), (3, 1)] {
                let copied = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&into, at..at + 1))
                });
                assert_eq!(
                    marks(name, &copied),
                    want(&[i]),
                    "{name}: over itself, {at}"
                );
            }
            println!("{name}: a blit's copies of commands drew as the commands they copy");
        });
    }

    /// A shader's copies of commands (`render_command::copy_command`), by a kernel and by a vertex
    /// function (`engine/icb_command_copies.ll`): four commands of one buffer into another in
    /// another order. Executed, each copy draws as the command it copies; a copy of a command past
    /// the source's, or over one past the destination's, writes nothing.
    #[test]
    fn every_device_copies_commands_by_kernel_and_by_vertex_function() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let copier = library(&engine_dir().join("icb_command_copies.ll"));
        each_form(|name, _, device| {
            let d = descriptor(3, 1);
            let Some(from) = commands(name, &device, &d, N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &from);
            encode(name, &device, &encoder, &from, (&s, &s.xy, 0), N);
            // Each copy's destination and source command; the last two reach past a buffer.
            let copies = [[3u32, 0], [0, 2], [1, 3], [2, 1], [N, 0], [0, N]];
            let count = copies.len() as u32;
            let copies = buffers.of(&device, &words(&copies.concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            for by_vertex in [false, true] {
                let into = ok(name, device.new_indirect_command_buffer(&d, N));
                let mut ids = into.gpu_resource_id().to_le_bytes().to_vec();
                ids.extend(from.gpu_resource_id().to_le_bytes());
                let arguments = buffers.of(&device, &ids);
                let used = [(&from, ResourceUsage::READ), (&into, ResourceUsage::WRITE)];
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if by_vertex {
                    let mut d =
                        RenderPipelineDescriptor::new(stage(&copier, "icb_copies_render_vertex"));
                    d.rasterization_enabled = false;
                    d.color_attachments[0] =
                        Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                    let copy = crate::tests::draw::on_device::state(name, &device, &d);
                    let color = target(
                        &device,
                        PixelFormat::RGBA32Uint,
                        TextureUsage::RENDER_TARGET,
                    );
                    let mut e = ok(
                        name,
                        command_buffer.render_command_encoder(&pass(&color, None)),
                    );
                    ok(name, e.set_render_pipeline_state(&copy));
                    ok(name, e.set_vertex_buffer(Some(&arguments), 0, 0));
                    ok(name, e.set_vertex_buffer(Some(&copies), 0, 1));
                    for (commands, usage) in used {
                        ok(
                            name,
                            e.use_resource(Resource::IndirectCommandBuffer(commands), usage),
                        );
                    }
                    ok(
                        name,
                        e.draw_primitives(PrimitiveType::Point, 0, count, 1, 0),
                    );
                    e.end_encoding();
                } else {
                    let copy = kernel(name, &device, &copier, "icb_copies_render");
                    let mut e = ok(
                        name,
                        command_buffer.compute_command_encoder(DispatchType::Serial),
                    );
                    ok(name, e.set_compute_pipeline_state(&copy));
                    ok(name, e.set_buffer(Some(&arguments), 0, 0));
                    ok(name, e.set_buffer(Some(&copies), 0, 1));
                    for (commands, usage) in used {
                        ok(
                            name,
                            e.use_resource(Resource::IndirectCommandBuffer(commands), usage),
                        );
                    }
                    ok(name, e.dispatch_threads([count, 1, 1], [count, 1, 1]));
                    e.end_encoding();
                }
                ran(name, &command_buffer);
                for (at, i) in [2, 3, 1, 0].into_iter().enumerate() {
                    let at = at as u32;
                    let copied = drawn(name, &device, &state, |e| {
                        ok(name, e.execute_commands_in_buffer(&into, at..at + 1))
                    });
                    let direct = drawn(name, &device, &state, |e| {
                        direct(name, e, (&s, &s.xy, 0), i, 4 * i as i32);
                    });
                    let by = if by_vertex {
                        "vertex function"
                    } else {
                        "kernel"
                    };
                    assert_eq!(copied, direct, "{name}: a {by}'s copy of {i} at {at}");
                    assert_eq!(marks(name, &copied), want(&[i]), "{name}: {by}, {at}");
                }
            }
            println!("{name}: a kernel's and a vertex function's copies drew as their commands");
        });
    }

    /// `command_buffer::size` in a kernel (`engine/icb_command_buffer_size.ll`): the commands each
    /// of two buffers of one descriptor was made to hold.
    #[test]
    fn every_device_reads_how_many_commands_a_buffer_holds() {
        let shaders = library(&engine_dir().join("icb_command_buffer_size.ll"));
        each_device(|name, _, device| {
            let d = descriptor(3, 1);
            let Some(few) = commands(name, &device, &d, 1) else {
                return;
            };
            let many = ok(name, device.new_indirect_command_buffer(&d, 1000));
            let sizes = kernel(name, &device, &shaders, "icb_sizes");
            let mut buffers = Buffers::new(&device);
            let mut ids = few.gpu_resource_id().to_le_bytes().to_vec();
            ids.extend(many.gpu_resource_id().to_le_bytes());
            let arguments = buffers.of(&device, &ids);
            let read = buffers.of(&device, &[0xAA; 8]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&sizes));
            ok(name, e.set_buffer(Some(&arguments), 0, 0));
            ok(name, e.set_buffer(Some(&read), 0, 1));
            for commands in [&few, &many] {
                ok(
                    name,
                    e.use_resource(
                        Resource::IndirectCommandBuffer(commands),
                        ResourceUsage::READ,
                    ),
                );
            }
            ok(name, e.dispatch_threads([1, 1, 1], [1, 1, 1]));
            e.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(bytes(&read, 8), words(&[1, 1000]), "{name}: the sizes");
            println!("{name}: a kernel read the sizes of two command buffers");
        });
    }

    /// A buffer made for no command: a kernel reads its size as 0, a blit's reset, optimization and
    /// copy of none of its commands record nothing, and in a pass its executions, over a range of
    /// the CPU's and over one a buffer holds, which names commands it has not, draw nothing and
    /// leave the execution behind them to draw. So for commands that inherit the encoder's pipeline
    /// state and for ones that set their own.
    #[test]
    fn every_device_runs_a_buffer_of_no_command_as_nothing() {
        let shaders = library(&engine_dir().join("icb_command_buffer_size.ll"));
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let entries = ("icb_indexed_vertex", "icb_indexed_fragment");
            let state = flagged(name, &device, &indexed, entries);
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let sizes = kernel(name, &device, &shaders, "icb_sizes");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            let range = buffers.of(&device, &words(&[0, N]));
            for inherits in [true, false] {
                let mut d = descriptor(3, 1);
                d.inherit_pipeline_state = inherits;
                let none = ok(name, device.new_indirect_command_buffer(&d, 0));
                assert_eq!(none.size(), 0, "{name}");
                let mut ids = none.gpu_resource_id().to_le_bytes().to_vec();
                ids.extend(commands.gpu_resource_id().to_le_bytes());
                let arguments = buffers.of(&device, &ids);
                let held = buffers.of(&device, &[0xAA; 8]);
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                ok(name, e.set_compute_pipeline_state(&sizes));
                ok(name, e.set_buffer(Some(&arguments), 0, 0));
                ok(name, e.set_buffer(Some(&held), 0, 1));
                for commands in [&none, &commands] {
                    let resource = Resource::IndirectCommandBuffer(commands);
                    ok(name, e.use_resource(resource, ResourceUsage::READ));
                }
                ok(name, e.dispatch_threads([1, 1, 1], [1, 1, 1]));
                e.end_encoding();
                let mut blit = ok(name, command_buffer.blit_command_encoder());
                ok(name, blit.reset_commands_in_buffer(&none, 0..0));
                ok(name, blit.optimize_indirect_command_buffer(&none, 0..0));
                ok(
                    name,
                    blit.copy_indirect_command_buffer(&none, 0..0, &none, 0),
                );
                blit.end_encoding();
                ran(name, &command_buffer);
                assert_eq!(bytes(&held, 8), words(&[0, N]), "{name}: the sizes");
                let texels = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&none, 0..0));
                    ok(
                        name,
                        e.execute_commands_in_buffer_with_range(&none, &range, 0),
                    );
                    ok(name, e.execute_commands_in_buffer(&commands, 0..N));
                });
                assert_eq!(
                    marks(name, &texels),
                    want(&[0, 1, 2, 3]),
                    "{name}: the commands behind"
                );
            }
            println!("{name}: a buffer of no command is made, read, reset, copied and executed");
        });
    }

    /// A GPU hazard (`m2v_gpu_hazards`, docs/VALIDATION.md; a CPU device runs it always): a
    /// kernel's reset of commands of a nil command buffer, whose `gpuResourceID` its encoder holds
    /// as 0, as a guest's encoder does once the runtime refused to make its command buffer. The
    /// translator reads no byte at address 0 for it and writes nothing, so the command buffer
    /// completes with no error, and the fill its blit encoder runs after the dispatch reaches the
    /// buffer it fills; a read at address 0 would end the process on a CPU device, and lose the
    /// device on a GPU.
    #[cfg(any(m2v_cpu_icd, all(m2v_gpu, m2v_gpu_hazards)))]
    #[test]
    fn every_device_runs_a_kernels_reset_of_a_nil_command_buffer_as_nothing() {
        let extras = library(&engine_dir().join("icb_indexed_extras.ll"));
        each_form(|name, _, device| {
            let reset = kernel(name, &device, &extras, "icb_extras_reset");
            let mut buffers = Buffers::new(&device);
            // The encoder's command buffer word: a nil command buffer's resource ID.
            let nil = buffers.of(&device, &[0; 16]);
            let first = buffers.of(&device, &words(&[0]));
            let sentinel = buffers.of(&device, &[0; 16]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&reset));
            ok(name, e.set_buffer(Some(&nil), 0, 0));
            ok(name, e.set_buffer(Some(&first), 0, 1));
            ok(name, e.dispatch_threadgroups([4, 1, 1], [1, 1, 1]));
            e.end_encoding();
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(name, blit.fill_buffer(&sentinel, 0..16, 0x5A));
            blit.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                bytes(&sentinel, 16),
                [0x5A; 16],
                "{name}: the fill after it"
            );
            assert_eq!(bytes(&nil, 16), [0; 16], "{name}: the encoder");
            println!("{name}: a kernel's reset of a nil command buffer's commands ran as nothing");
        });
    }

    /// Two buffers over one block's bytes: `whole` of `bytes`, and the first `part` bytes of it.
    fn aliased(device: &Device, bytes: &[u8], part: u64) -> (crate::Block, Buffer, Buffer) {
        let block = (device.take_block(MemoryClass::Shared, 65536)).expect("a block");
        let len = bytes.len() as u64;
        let whole = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let first = (device.new_buffer(block.id, 0, part, None)).expect("a buffer");
        let contents = whole.contents().expect("a Shared buffer");
        // SAFETY: the range lies in the buffer, which is alive, and no GPU work uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
        (block, whole, first)
    }

    /// How the commands that draw nothing in a part are made ([`empties_in_a_part`]).
    #[derive(Clone, Copy, Debug)]
    enum Empty {
        /// A blit's reset of the encoded commands.
        Reset,
        /// Encoded with 0 instances and their indices.
        NoInstances,
        /// Encoded with their instances and 0 indices.
        NoIndices,
    }

    /// One cell of the parts' empties: the kernel encodes 64 commands, each drawing band `i % 4`
    /// with its own mark, those of `empties` made by `empty` to draw nothing; one execution of
    /// `executed` (at most a part) leaves each band with the mark of its last command that
    /// draws, or none. Each cell is a test of its own, one process each, so a device fault stops
    /// at its cell. On NVIDIA's driver (620.70.06, an RTX 2080) runs of slot words in one push
    /// constant token lost the draws after leading empties (`crate::indirect::Tokens`).
    fn empties_in_a_part(
        empty: Empty,
        empties: std::ops::Range<u32>,
        executed: std::ops::Range<u32>,
    ) {
        const COUNT: u32 = 64;
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), COUNT) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let mut s = Scene::of(&device, &mut buffers, &commands, COUNT);
            if !matches!(empty, Empty::Reset) {
                let draws: Vec<u32> = (0..COUNT)
                    .flat_map(|i| {
                        let inside = empties.contains(&i);
                        let count = match (inside, empty) {
                            (true, Empty::NoIndices) => 0,
                            _ => 6,
                        };
                        let instances = match (inside, empty) {
                            (true, Empty::NoInstances) => 0,
                            _ => 1,
                        };
                        [first(i), count, instances, 4 * i, i]
                    })
                    .collect();
                s.draws = buffers.of(&device, &words(&draws));
            }
            encode(name, &device, &kernel, &commands, (&s, &s.xy, 0), COUNT);
            if matches!(empty, Empty::Reset) && !empties.is_empty() {
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = ok(name, command_buffer.blit_command_encoder());
                ok(
                    name,
                    blit.reset_commands_in_buffer(&commands, empties.clone()),
                );
                blit.end_encoding();
                ran(name, &command_buffer);
            }
            let texels = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer(&commands, executed.clone()),
                )
            });
            let got = marks(name, &texels);
            let want: Vec<u32> = (0..8)
                .map(|row| {
                    (executed.clone().rev())
                        .find(|i| i % 4 == row / 2 && !empties.contains(i))
                        .map_or(0, |i| MARK + i)
                })
                .collect();
            let bands = |m: &[u32]| -> Vec<i64> {
                (m.iter().step_by(2))
                    .map(|&v| i64::from(v) - i64::from(MARK))
                    .collect()
            };
            let verdict = if got == want { "right" } else { "WRONG" };
            println!(
                "MATRIX {name}: {empty:?} {empties:?}, executed {executed:?}: {verdict}; bands {:?}, \
                 want {:?}",
                bands(&got),
                bands(&want)
            );
            assert_eq!(
                got, want,
                "{name}: {empty:?} {empties:?}, executed {executed:?}"
            );
        });
    }

    #[test]
    fn every_device_draws_a_part_of_no_empties() {
        empties_in_a_part(Empty::Reset, 0..0, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_after_its_first_half_reset() {
        empties_in_a_part(Empty::Reset, 0..32, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_after_its_first_quarter_reset() {
        empties_in_a_part(Empty::Reset, 0..16, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_after_its_first_command_reset() {
        empties_in_a_part(Empty::Reset, 0..1, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_around_its_second_quarter_reset() {
        empties_in_a_part(Empty::Reset, 16..32, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_before_its_second_half_reset() {
        empties_in_a_part(Empty::Reset, 32..64, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_of_32_after_its_first_half_reset() {
        empties_in_a_part(Empty::Reset, 0..16, 0..32);
    }

    #[test]
    fn every_device_draws_a_part_of_16_after_its_first_half_reset() {
        empties_in_a_part(Empty::Reset, 0..8, 0..16);
    }

    #[test]
    fn every_device_draws_a_part_after_commands_of_no_instances() {
        empties_in_a_part(Empty::NoInstances, 0..32, 0..64);
    }

    #[test]
    fn every_device_draws_a_part_after_commands_of_no_indices() {
        empties_in_a_part(Empty::NoIndices, 0..32, 0..64);
    }

    #[test]
    fn every_device_reads_a_commands_slots_unchecked_on_both_sides() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let extras = library(&engine_dir().join("icb_indexed_extras.ll"));
        each_form(|name, _, device| {
            let Some(before) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let after = (commands(name, &device, &descriptor(3, 1), N)).expect("a second buffer");
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            // Command 0's quad, then corners far outside the target.
            let far = [1000.0f32; 8];
            let quad_then_far = floats(&[quad(0), far].concat());
            let far_then_quad = floats(&[far, quad(0)].concat());

            // Before: buffer 2 starts 32 bytes into the corners, and the vertex function reads
            // four elements before it, which the buffer holds.
            let back = flagged(
                name,
                &device,
                &extras,
                ("icb_extras_back_vertex", "icb_extras_back_fragment"),
            );
            let s = Scene::new(&device, &mut buffers, &before);
            let corners = buffers.of(&device, &quad_then_far);
            encode(name, &device, &kernel, &before, (&s, &corners, 32), 1);
            let encoded = drawn(name, &device, &back, |e| {
                ok(name, e.execute_commands_in_buffer(&before, 0..1))
            });
            let direct_back = drawn(name, &device, &back, |e| {
                direct(name, e, (&s, &corners, 32), 0, 0)
            });
            assert_eq!(
                encoded, direct_back,
                "{name}: a read before the slot's address"
            );
            assert_eq!(marks(name, &encoded), want(&[0]), "{name}: before");

            // Past: buffer 2 is the first 32 bytes of the corners, and the draw's base vertex of
            // 4 reads the 32 bytes past its end, which the block holds.
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let s = Scene::new(&device, &mut buffers, &after);
            let (_block, whole, part) = aliased(&device, &far_then_quad, 32);
            // The kernel's draw 0 takes base vertex 4.
            let draws = buffers.of(&device, &words(&[0, 6, 1, 4, 0]));
            let s = Scene { draws, ..s };
            encode(name, &device, &kernel, &after, (&s, &part, 0), 1);
            let encoded = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&after, 0..1))
            });
            let direct_past = drawn(name, &device, &state, |e| {
                direct(name, e, (&s, &whole, 0), 0, 4)
            });
            assert_eq!(
                encoded, direct_past,
                "{name}: a read past the slot's buffer"
            );
            assert_eq!(marks(name, &encoded), want(&[0]), "{name}: past");
            println!(
                "{name}: a command's slot reads the buffer's bytes 32 before its address and \
                 32 past the end of the buffer it named, as the draws direct do"
            );
        });
    }

    #[test]
    fn every_device_refuses_a_state_of_more_tokens_than_it_takes() {
        let extras = library(&engine_dir().join("icb_indexed_extras.ll"));
        let records = || DeviceOptions {
            without: &[crate::dgc::NAME],
            ..DeviceOptions::default()
        };
        let records_128 = || DeviceOptions {
            without: &[crate::dgc::NAME],
            ..push_window_128()
        };
        let arms: [Options; 4] = [
            DeviceOptions::default,
            push_window_128,
            records,
            records_128,
        ];
        for options in arms {
            each_device_with(options, |name, _, device| {
                let Some(commands) = commands(name, &device, &descriptor(27, 0), 1) else {
                    return;
                };
                let wide = flagged(
                    name,
                    &device,
                    &extras,
                    ("icb_extras_wide_vertex", "icb_extras_fragment"),
                );
                let tokens = (device.core().indirect.as_ref())
                    .expect("the extension")
                    .limits
                    .tokens;
                // The slot words the vertex function's window holds beside the execution range,
                // the sequence and the part's first command, below its tail word: 25 at 256
                // bytes, 9 at 128.
                let window = device.translator().profile().push_window();
                // Past them the function reads its command's record, which takes no token.
                let words = (window - 8 - 16 - 28) / 8;
                let want = match words >= 14 && tokens < 17 {
                    // Multi-draws over the records take no tokens, and their functions read a
                    // command's slots from its record, wherever its own words would lie.
                    _ if !generates(name, &device) => None,
                    true => Some(IndirectCommandsKind::Tokens),
                    false => None,
                };
                drawn(name, &device, &wide, |e| {
                    match (e.execute_commands_in_buffer(&commands, 0..1), want) {
                        (
                            Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind })),
                            Some(want),
                        ) if kind == want => {}
                        (Ok(()), None) => {}
                        (other, _) => panic!(
                            "{name}: 17 tokens on a device of {tokens}, a window of {window}: \
                             {other:?}, not {want:?}"
                        ),
                    }
                });
                println!(
                    "{name}: a state of 17 tokens on a device that takes {tokens}, \
                     the push window {window} bytes, {words} slot words"
                );
            });
        }
    }

    /// In a push window of 128 bytes the vertex function of `icb_extras_wide_vertex` pushes eight of
    /// its fourteen buffer slots' words. Two commands bind a buffer of their own at each of the
    /// fourteen, and each draws as its draw direct, in one execution: a quad moved by the thirteen
    /// words' sum, a word of the other command's or of no command's a pixel or more away. Commands
    /// that inherit the encoder's buffers draw through those.
    #[test]
    fn every_device_reads_the_slots_past_its_push_window_in_the_commands_record() {
        let extras = library(&engine_dir().join("icb_indexed_extras.ll"));
        let records = || DeviceOptions {
            without: &[crate::dgc::NAME],
            ..push_window_128()
        };
        for options in [push_window_128 as Options, records] {
            each_device_with(options, |name, _, device| {
                let mut d = descriptor(27, 0);
                d.command_types = IndirectCommandType::DRAW;
                let Some(own) = commands(name, &device, &d, 2) else {
                    return;
                };
                d.inherit_buffers = true;
                let inherits = commands(name, &device, &d, 2).expect("a second buffer");
                let entries = ("icb_extras_wide_vertex", "icb_extras_fragment");
                let wide = flagged(name, &device, &extras, entries);
                let mut buffers = Buffers::new(&device);
                // Command `i`'s word at slot `2 * n`, one of 13 past the corners at slot 0, and the
                // corners less their sum: the strip of a quad of 4 pixels a side.
                let word = |i: u32, n: u32| (1.0 - 2.0 * i as f32) * 0.25 * (1 + n % 2) as f32;
                let data: Vec<f32> = (0..2)
                    .flat_map(|i| {
                        let sum: f32 = (1..14).map(|n| word(i, n)).sum();
                        let from = i as f32 - 1.0 - sum;
                        let corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
                        let corners = corners.map(|corner: [f32; 2]| corner.map(|at| from + at));
                        let words = (0..14).map(move |n| word(i, n));
                        corners.into_iter().flatten().chain(words).chain([0.0; 2])
                    })
                    .collect();
                let data = buffers.of(&device, &floats(&data));
                let at = |i: u32, n: u32| match n {
                    0 => 96 * u64::from(i),
                    _ => 96 * u64::from(i) + 32 + 4 * u64::from(n),
                };
                let strip = PrimitiveType::TriangleStrip;
                for i in 0..2 {
                    let command = ok(name, own.indirect_render_command(i));
                    for n in 0..14 {
                        let bound = command.set_vertex_buffer(Some(&data), at(i, n), 2 * n);
                        ok(name, bound);
                    }
                    ok(name, command.draw_primitives(strip, 0, 4, 1, 0));
                    let command = ok(name, inherits.indirect_render_command(i));
                    ok(name, command.draw_primitives(strip, 0, 4, 1, 0));
                }
                let bind = |e: &mut RenderCommandEncoder, i: u32| {
                    for n in 0..14 {
                        ok(name, e.set_vertex_buffer(Some(&data), at(i, n), 2 * n));
                    }
                };
                let direct = |of: std::ops::Range<u32>| {
                    drawn(name, &device, &wide, |e| {
                        for i in of {
                            bind(e, i);
                            ok(name, e.draw_primitives(strip, 0, 4, 1, 0));
                        }
                    })
                };
                let executed = |commands: &IndirectCommandBuffer, range: std::ops::Range<u32>| {
                    drawn(name, &device, &wide, |e| {
                        bind(e, 1);
                        ok(name, e.execute_commands_in_buffer(commands, range))
                    })
                };
                let (both, second) = (direct(0..2), direct(1..2));
                let covered = |texels: &[u8]| texels.chunks(16).filter(|p| p[0] != 0).count();
                assert_eq!((covered(&both), covered(&second)), (32, 16), "{name}");
                assert_eq!(executed(&own, 0..2), both, "{name}: both commands");
                assert_eq!(executed(&own, 1..2), second, "{name}: the second alone");
                assert_eq!(executed(&inherits, 0..2), second, "{name}: the encoder's");
                println!("{name}: a command's slots past the push window are its record's");
            });
        }
    }

    /// A state made for indirect command buffers fetches its vertex function's `[[stage_in]]`
    /// attributes in the shader, as a command binds its vertex buffers by address alone
    /// (`icb_render_stride_template`, rasterization disabled): a direct draw of vertices 1 to 3
    /// reads each vertex's word at the layout's stride of 8 bytes past its buffer's bind offset of
    /// 4, and writes it with its vertex id to `out[vid]`. The same state with its layout at
    /// `MTLBufferLayoutStrideDynamic` reads the same words at the stride of 8 its bind sets
    /// (`set_vertex_buffer_with_attribute_stride`), which a draw pushes.
    #[test]
    fn every_device_pulls_a_flagged_states_stage_in_at_its_layouts_or_its_binds_stride() {
        let fetched = library(&engine_dir().join("icb_render_stride_template.ll"));
        let descriptor = |stride| {
            let mut d =
                RenderPipelineDescriptor::new(stage(&fetched, "icb_render_stride_template"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.rasterization_enabled = false;
            d.support_indirect_command_buffers = true;
            let mut vertex = VertexDescriptor::new();
            let attribute = VertexAttributeDescriptor::new(VertexFormat::UInt, 0, 1);
            vertex.attributes.insert(0, attribute);
            vertex
                .layouts
                .insert(1, VertexBufferLayoutDescriptor::new(stride));
            d.vertex_descriptor = Some(vertex);
            d
        };
        // Word 1 + 2v holds 0xb0 + v, a filler between: a stride of 4 or no offset reads a filler.
        let mut data = [0x5555_5555u32; 16];
        for v in 0..6 {
            data[1 + 2 * v] = 0xb0 + v as u32;
        }
        each_form(|name, _, device| {
            let mut want = [0u32; 16];
            for v in 1..4u32 {
                want[2 * v as usize..2 * v as usize + 2].copy_from_slice(&[0xb0 + v, v]);
            }
            for layout in [Some(8), None] {
                let state = state(name, &device, &descriptor(layout));
                assert!(state.support_indirect_command_buffers(), "{name}");
                let mut buffers = Buffers::new(&device);
                let attributes = buffers.of(&device, &words(&data));
                let out = buffers.of(&device, &[0u8; 8 * 8]);
                drawn(name, &device, &state, |e| {
                    ok(name, e.set_vertex_buffer(Some(&out), 0, 0));
                    let bound = match layout {
                        Some(_) => e.set_vertex_buffer(Some(&attributes), 4, 1),
                        None => {
                            e.set_vertex_buffer_with_attribute_stride(Some(&attributes), 4, 8, 1)
                        }
                    };
                    ok(name, bound);
                    ok(name, e.draw_primitives(PrimitiveType::Triangle, 1, 3, 1, 0));
                });
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds 16 words, which the finished draw wrote and whose
                // writes reach the host.
                let got =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 16) };
                assert_eq!(
                    got, want,
                    "{name}: layout {layout:?}: each vertex's word and id"
                );
            }
            println!("{name}: an attribute pulled at its layout's stride and at its bind's");
        });
    }

    /// Commands of a buffer made with `supportDynamicAttributeStride` fetch at the stride each
    /// binds its vertex buffer with, where the state's layout is of
    /// `MTLBufferLayoutStrideDynamic`: two commands of one buffer at 8 and at 4 bytes, and one that
    /// binds it with no stride, which reads the element at the bind's offset for every vertex: all
    /// in one run.
    #[test]
    fn every_device_fetches_a_command_s_attributes_at_its_own_stride() {
        let fetched = library(&engine_dir().join("icb_render_stride_template.ll"));
        let mut d = RenderPipelineDescriptor::new(stage(&fetched, "icb_render_stride_template"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.rasterization_enabled = false;
        d.support_indirect_command_buffers = true;
        let mut vertex = VertexDescriptor::new();
        let attribute = VertexAttributeDescriptor::new(VertexFormat::UInt, 0, 1);
        vertex.attributes.insert(0, attribute);
        (vertex.layouts).insert(1, VertexBufferLayoutDescriptor::new(None));
        d.vertex_descriptor = Some(vertex);
        each_form(|name, _, device| {
            let mut of = descriptor(2, 0);
            of.command_types = IndirectCommandType::DRAW;
            of.support_dynamic_attribute_stride = true;
            let Some(commands) = commands(name, &device, &of, 4) else {
                return;
            };
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let data: Vec<u32> = (0..16).map(|word| 0xb0 + word).collect();
            let attributes = buffers.of(&device, &words(&data));
            let out = buffers.of(&device, &[0u8; 4 * 4 * 8]);
            let strides = [Some(8), Some(4), Some(4), None];
            for (i, stride) in (0u32..).zip(strides) {
                let command = ok(name, commands.indirect_render_command(i));
                let own = 32 * u64::from(i);
                ok(name, command.set_vertex_buffer(Some(&out), own, 0));
                let bound = match stride {
                    Some(stride) => command.set_vertex_buffer_with_attribute_stride(
                        Some(&attributes),
                        4,
                        stride,
                        1,
                    ),
                    None => command.set_vertex_buffer(Some(&attributes), 4, 1),
                };
                ok(name, bound);
                let points = PrimitiveType::Point;
                ok(name, command.draw_primitives(points, 0, 4, 1, 0));
            }
            let runs = || device.counters().metrics().indirect_state_runs;
            let before = runs();
            drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..4))
            });
            assert_eq!(runs() - before, 0, "{name}: one run, whatever the strides");
            let want: Vec<u32> = (strides.iter())
                .flat_map(|stride| {
                    (0..4).flat_map(move |v| [0xb1 + v * stride.unwrap_or(0) as u32 / 4, v])
                })
                .collect();
            assert_eq!(
                bytes(&out, 128),
                words(&want),
                "{name}: each vertex's word and id"
            );
            println!("{name}: commands fetch at their own strides");
        });
    }

    /// The bytes of Shared `buffer`, `len` of them, once the work that wrote them has finished.
    fn bytes(buffer: &Buffer, len: usize) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds `len` bytes, which the finished work wrote and whose writes
        // reach the host.
        unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u8>(), len) }.to_vec()
    }

    /// The encoder `icb_encoder_tail`'s functions take: the commands' word, then `counts`, then
    /// `tail`, the words past the structure.
    fn encoder_tail(commands: &IndirectCommandBuffer, counts: [u32; 2], tail: &[u8]) -> Vec<u8> {
        let mut bytes = commands.gpu_resource_id().to_le_bytes().to_vec();
        bytes.extend(words(&counts));
        bytes.extend_from_slice(tail);
        bytes
    }

    /// `tail_count` (`icb_encoder_tail`) indexes the words past an encoder whose first member is
    /// the commands' word by a signed run-time index: thread `t` writes entry `2t` as entry
    /// `2t + 1` plus 7. Each written word is that sum, each other word and the encoder's own bytes
    /// keep theirs.
    #[test]
    fn every_device_reads_and_writes_the_words_past_an_encoder() {
        let tail = library(&engine_dir().join("icb_encoder_tail.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(1, 1), N) else {
                return;
            };
            let kernel = kernel(name, &device, &tail, "tail_count");
            let entries: Vec<u32> = (0..2 * N).map(|e| 0x100 * e + 0x55).collect();
            let start = encoder_tail(&commands, [2, 7], &words(&entries));
            let mut buffers = Buffers::new(&device);
            let encoder = buffers.of(&device, &start);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&kernel));
            ok(name, e.set_buffer(Some(&encoder), 0, 0));
            ok(name, e.dispatch_threads([N, 1, 1], [N, 1, 1]));
            e.end_encoding();
            ran(name, &command_buffer);
            let mut want = entries.clone();
            for t in 0..N as usize {
                want[2 * t] = entries[2 * t + 1] + 7;
            }
            assert_eq!(
                bytes(&encoder, start.len()),
                encoder_tail(&commands, [2, 7], &words(&want)),
                "{name}: the words past the encoder"
            );
            println!("{name}: {N} words written past an encoder, each the word after it plus 7");
        });
    }

    /// `tail_bind` (`icb_encoder_tail`), a vertex function with rasterization disabled drawn as
    /// `N` instances of a point, binds command `iid`'s vertex buffer 0 and fragment buffer 0 to
    /// the addresses past its encoder at entries `2 iid` and `2 iid + 1`, which a signed run-time
    /// index reads, over the commands `icb_indexed_16` encoded: command `i` then draws its
    /// triangles as the same draw direct with the scene's mark and tint of command `N - 1 - i`.
    /// The draw and the execution are two render encoders of one command buffer: an execution
    /// that read the commands as the kernel left them would draw command `i`'s own mark.
    #[test]
    fn every_device_binds_commands_from_the_words_past_an_encoder() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let tail = library(&engine_dir().join("icb_encoder_tail.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let drawing = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            encode(name, &device, &kernel, &commands, (&s, &s.xy, 0), N);
            let picked = |i: u32| N - 1 - i;
            let addresses: Vec<u64> = (0..N)
                .flat_map(|i| {
                    let at = 4 * u64::from(picked(i));
                    [s.marks.gpu_address() + at, s.tints.gpu_address() + at]
                })
                .collect();
            let tail_bytes: Vec<u8> = addresses.iter().flat_map(|a| a.to_le_bytes()).collect();
            let encoder = buffers.of(&device, &encoder_tail(&commands, [2, 0], &tail_bytes));
            let mut d = RenderPipelineDescriptor::new(stage(&tail, "tail_bind"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.rasterization_enabled = false;
            let producer = state(name, &device, &d);
            let unseen = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&unseen, None)),
            );
            ok(name, e.set_render_pipeline_state(&producer));
            ok(name, e.set_vertex_buffer(Some(&encoder), 0, 0));
            ok(
                name,
                e.use_resource(
                    Resource::IndirectCommandBuffer(&commands),
                    ResourceUsage::WRITE,
                ),
            );
            ok(name, e.draw_primitives(PrimitiveType::Point, 0, 1, N, 0));
            e.end_encoding();
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&drawing));
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(&commands, 0..N));
            e.end_encoding();
            ran(name, &command_buffer);
            let executed = read(&color, 16);
            let direct = drawn(name, &device, &drawing, |e| {
                for i in 0..N {
                    let at = 4 * u64::from(picked(i));
                    ok(name, e.set_vertex_buffer(Some(&s.marks), at, 0));
                    ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                    ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                    ok(name, e.set_fragment_buffer(Some(&s.tints), at, 0));
                    let indices = IndexBuffer {
                        buffer: &s.indices,
                        offset: 2 * u64::from(first(i)),
                        index_type: IndexType::UInt16,
                    };
                    let triangles = PrimitiveType::Triangle;
                    let base = 4 * i as i32;
                    ok(
                        name,
                        e.draw_indexed_primitives(triangles, 6, indices, 1, base, i),
                    );
                }
            });
            assert_eq!(executed, direct, "{name}: the rebound commands");
            let rows: Vec<u32> = (0..2 * N).map(|row| MARK + picked(row / 2)).collect();
            assert_eq!(marks(name, &executed), rows, "{name}");
            println!(
                "{name}: {N} commands a draw rebound from the addresses past an encoder, executed \
                 later in its command buffer, draw as their draws direct"
            );
        });
    }

    /// `tail_bind` (`icb_encoder_tail`) over words past its encoder that are all 0, a nil
    /// buffer's address: every command's vertex buffer 0 and fragment buffer 0 are bound to nil.
    /// The encoding writes the nil buffer's address in their place, so an execution of the commands
    /// `icb_indexed_16` encoded draws as the same draws direct with nothing bound at those slots,
    /// reading the nil buffer's zeros, and reads no byte at address 0, which on lavapipe ends the
    /// process. On a GPU such a read can lose the device: there it runs only as a hazard test.
    #[cfg(any(m2v_cpu_icd, all(m2v_gpu, m2v_gpu_hazards)))]
    #[test]
    fn every_device_executes_commands_bound_to_nil_as_draws_with_nothing_bound() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let tail = library(&engine_dir().join("icb_encoder_tail.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let drawing = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            encode(name, &device, &kernel, &commands, (&s, &s.xy, 0), N);
            let nil = vec![0u8; 16 * N as usize];
            let encoder = buffers.of(&device, &encoder_tail(&commands, [2, 0], &nil));
            let mut d = RenderPipelineDescriptor::new(stage(&tail, "tail_bind"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.rasterization_enabled = false;
            let producer = state(name, &device, &d);
            let unseen = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&unseen, None)),
            );
            ok(name, e.set_render_pipeline_state(&producer));
            ok(name, e.set_vertex_buffer(Some(&encoder), 0, 0));
            ok(
                name,
                e.use_resource(
                    Resource::IndirectCommandBuffer(&commands),
                    ResourceUsage::WRITE,
                ),
            );
            ok(name, e.draw_primitives(PrimitiveType::Point, 0, 1, N, 0));
            e.end_encoding();
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&drawing));
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(&commands, 0..N));
            e.end_encoding();
            ran(name, &command_buffer);
            let executed = read(&color, 16);
            let direct = drawn(name, &device, &drawing, |e| {
                for i in 0..N {
                    ok(name, e.set_vertex_buffer(None, 0, 0));
                    ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                    ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                    ok(name, e.set_fragment_buffer(None, 0, 0));
                    let indices = IndexBuffer {
                        buffer: &s.indices,
                        offset: 2 * u64::from(first(i)),
                        index_type: IndexType::UInt16,
                    };
                    let triangles = PrimitiveType::Triangle;
                    let base = 4 * i as i32;
                    ok(
                        name,
                        e.draw_indexed_primitives(triangles, 6, indices, 1, base, i),
                    );
                }
            });
            assert_eq!(executed, direct, "{name}: the commands bound to nil");
            println!(
                "{name}: {N} commands whose vertex and fragment buffer 0 a function bound to nil \
                 draw as their draws direct with nothing bound there"
            );
        });
    }

    #[test]
    fn every_device_bounds_its_indirect_caches() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_device(|name, _, device| {
            if without_generated(name, &device) {
                return;
            }
            let Some(_commands) = commands(name, &device, &descriptor(3, 1), 1) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let core = device.core();
            let indirect = (core.indirect.as_ref()).expect("the extension");
            let compiled = &state.inner.compiled;
            let pipeline = ok(
                name,
                compiled.pipeline(
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    Raster::default(),
                    false,
                    true,
                ),
            );
            let layout =
                |vertex, fragment| IndirectDrawLayout::new(vertex, fragment).expect("a layout");
            let own = |vertex, fragment| Commands {
                layout: layout(vertex, fragment),
                inherits_buffers: false,
            };
            // A pipeline of another raster state sizes its own shape (the preprocess requirements
            // are queried with the execution's pipeline, the shape's key).
            let clamped = Raster {
                clip: DepthClip::Clamp,
                ..Raster::default()
            };
            let other = ok(
                name,
                compiled.pipeline(vk::PrimitiveTopology::TRIANGLE_LIST, clamped, false, true),
            );
            let before = indirect.held().1;
            ok(
                name,
                indirect.shape(
                    core,
                    (compiled, pipeline),
                    (own(3, 1), CommandDraw::Indexed),
                    1,
                ),
            );
            ok(
                name,
                indirect.shape(
                    core,
                    (compiled, other),
                    (own(3, 1), CommandDraw::Indexed),
                    1,
                ),
            );
            assert_eq!(
                indirect.held().1,
                before + 2,
                "{name}: a shape for each pipeline, one for each raster state here"
            );
            for vertex in 0..=TEMPLATES as u32 {
                let layout = Records::Draws(layout(vertex, 0));
                ok(name, indirect.template(core, layout));
            }
            for capacity in 1..=SHAPES as u32 + 1 {
                ok(
                    name,
                    indirect.shape(
                        core,
                        (compiled, pipeline),
                        (own(3, 1), CommandDraw::Indexed),
                        capacity,
                    ),
                );
            }
            let layouts =
                (3..=31).flat_map(|vertex| (1..=3).map(move |fragment| (vertex, fragment)));
            for (vertex, fragment) in layouts.take(LAYOUTS + 1) {
                ok(
                    name,
                    indirect.shape(
                        core,
                        (compiled, pipeline),
                        (own(vertex, fragment), CommandDraw::Indexed),
                        1,
                    ),
                );
            }
            assert_eq!(indirect.held(), (TEMPLATES, SHAPES, LAYOUTS), "{name}");
            println!("{name}: {TEMPLATES} templates, {SHAPES} shapes and {LAYOUTS} layouts held past them");
        });
    }

    /// The part's bound, checked on the device: at the widest layout the device can take (as many
    /// 8-byte slot words as its tokens allow, at most the push bytes less the word of the sequence
    /// index and the part's first command), the part of an execution of the most commands the
    /// device takes has queried preprocess bytes at or under `PART_BYTES`.
    #[test]
    fn every_device_keeps_the_part_of_its_widest_layout_under_the_bound() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_device(|name, _, device| {
            if without_generated(name, &device) {
                return;
            }
            let Some(_commands) = commands(name, &device, &descriptor(3, 1), 1) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let core = device.core();
            let indirect = (core.indirect.as_ref()).expect("the extension");
            let pipeline = ok(
                name,
                (state.inner.compiled).pipeline(
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    Raster::default(),
                    false,
                    true,
                ),
            );
            let layout = IndirectDrawLayout::new(31, 31).expect("a layout");
            let room = core.translator.profile().push_window() / 8 - 1;
            let words = room.min(indirect.limits.tokens.saturating_sub(3));
            let slots = (0..31)
                .map(|slot| layout.vertex_slot(slot))
                .chain((0..31).map(|slot| layout.fragment_slot(slot)));
            let tokens = Tokens {
                layout,
                draw: CommandDraw::Indexed,
                pushes: slots
                    .take(words as usize)
                    .zip((0..).map(|w| 8 * w))
                    .collect(),
                scale: None,
                sequence: 8 * room,
                base: 8 * room + 4,
            };
            let commands = ok(name, indirect.layout(core, &tokens));
            let most = indirect.limits.sequences;
            let (part, need) = indirect.part(core, &commands, pipeline, most);
            assert!(
                part >= 1 && need.size <= PART_BYTES,
                "{name}: {} tokens: a part of {part} commands takes {} preprocess bytes",
                tokens.count(),
                need.size
            );
            println!(
                "{name}: {} tokens: a part of {part} of the most {most} commands takes {} \
                 preprocess bytes, at most {PART_BYTES}",
                tokens.count(),
                need.size
            );
        });
    }

    /// An execution whose preprocess region's allocation fails for want of memory, while the pool
    /// holds an idle allocation, has the idle one freed and makes the region on its second call, as
    /// an allocation of the pool does (`tests::allocation_retries`): the execution draws.
    #[test]
    fn every_device_makes_a_preprocess_region_again_after_a_free() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_device(|name, _, device| {
            if without_generated(name, &device) {
                return;
            }
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
            }
            let direct = drawn(name, &device, &state, |e| {
                for i in 0..N {
                    direct(name, e, (&s, &s.xy, 0), i, 4 * i as i32);
                }
            });
            let core = device.core();
            // The makes ahead of need held: the execution alone meets the stand-in. The idle clock
            // held: the idle allocation stays idle until then.
            let _stocked = stocked(core);
            let unit = MemoryClass::Private.block_len();
            let allocation = idle(name, &device, MemoryClass::Private, 2 * unit);
            let counters = device.counters();
            let before = counters.metrics();
            let mut left = 0;
            let kind = crate::own_buffer::OwnKind::Preprocess { bits: 0 };
            let fails = &core.stands.fail_own[kind.place()];
            let executed = drawn(name, &device, &state, |e| {
                fails.store(1, Ordering::Relaxed);
                let executed = e.execute_commands_in_buffer(&commands, 0..N);
                left = fails.swap(0, Ordering::Relaxed);
                ok(name, executed);
            });
            assert_eq!(left, 0, "{name}: the region's first call failed");
            let now = counters.metrics();
            let retries = [
                now.allocation_retries - before.allocation_retries,
                now.allocation_retries_made - before.allocation_retries_made,
            ];
            println!("{name}: a region out of memory: retries and those that went {retries:?}");
            assert_eq!(retries, [1, 1], "{name}: the retry, which went");
            assert!(
                !holds(&device, MemoryClass::Private, allocation),
                "{name}: the idle allocation freed"
            );
            assert_eq!(executed, direct, "{name}: as the draws direct");
        });
    }

    #[test]
    fn every_device_bounds_its_preprocess_pool_and_drops_it() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_device(|name, _, device| {
            if without_generated(name, &device) {
                return;
            }
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let counters = device.counters();
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            {
                let core = device.core();
                let indirect = (core.indirect.as_ref()).expect("the extension");
                let compiled = &state.inner.compiled;
                let pipeline = ok(
                    name,
                    compiled.pipeline(
                        vk::PrimitiveTopology::TRIANGLE_LIST,
                        Raster::default(),
                        false,
                        true,
                    ),
                );
                let commands = Commands {
                    layout: IndirectDrawLayout::new(3, 1).expect("a layout"),
                    inherits_buffers: false,
                };
                // Regions of about 8 MiB, so a few dozen pass the bound: parts of a shape of 1024
                // commands, each at most `PART_BYTES`.
                let shapes = ok(
                    name,
                    indirect.shapes(
                        core,
                        (compiled, pipeline),
                        commands,
                        &[CommandDraw::Indexed],
                        1024,
                    ),
                );
                let parts = ((8 << 20) / shapes.part_stride().max(1)).max(1) as u32;
                let mut held = Vec::new();
                while counters.gauges().preprocess_used_bytes <= IDLE_BYTES {
                    held.push(ok(name, indirect.executed(core, &shapes, parts)).0);
                }
                let regions = held.len();
                // The idle clock held until the regions are taken again: those kept do not reach
                // the idle age, nor the evictions pass the second a region made again is counted
                // in, however late this thread runs.
                let clock = core.pool.hold_idle_clock();
                drop(held);
                // The regions past the bound go on the block-maker thread, their bytes idle until
                // then.
                let settled = |done: &dyn Fn(u64) -> bool| {
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        let idle = counters.gauges().preprocess_idle_bytes;
                        if done(idle) || Instant::now() > deadline {
                            return idle;
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                };
                let kept = settled(&|idle| idle <= IDLE_BYTES);
                assert_eq!(counters.gauges().preprocess_used_bytes, 0, "{name}");
                assert!(0 < kept && kept <= IDLE_BYTES, "{name}: {kept} idle bytes");
                // Those freed past the bound are freed ranges of a lost device's report.
                let freed = (core.spans.freed_kept().iter())
                    .filter(|range| range.kind == crate::RangeKind::Preprocess)
                    .count();
                assert!(
                    freed > 0,
                    "{name}: no preprocess region among the freed ranges"
                );
                let before = counters.metrics().preprocess_regions_remade;
                let again: Vec<_> = (0..regions)
                    .map(|_| ok(name, indirect.executed(core, &shapes, parts)).0)
                    .collect();
                let remade = counters.metrics().preprocess_regions_remade - before;
                assert!(remade > 0, "{name}: regions made again past the bound");
                drop(again);
                // Passed over, the idle age and the idle events gone by, every idle region goes.
                let since = Instant::now();
                clock.advance(IDLE_AGE_NANOS);
                pass_events(&device, IDLE_EVENTS);
                let rest = settled(&|idle| idle == 0);
                assert_eq!(rest, 0, "{name}: the pool at rest");
                // Regions taken again each slow frame, past the idle age with a few events between,
                // are taken from the idle regions: none is made again over ten frames.
                let frame = || {
                    let two: Vec<_> = (0..2)
                        .map(|_| ok(name, indirect.executed(core, &shapes, parts)).0)
                        .collect();
                    drop(two);
                };
                frame();
                let made = counters.metrics().consumer_allocations;
                for _ in 0..10 {
                    clock.advance(300_000_000);
                    pass_events(&device, 8);
                    frame();
                }
                assert_eq!(
                    counters.metrics().consumer_allocations,
                    made,
                    "{name}: regions made again over ten slow frames"
                );
                drop(clock);
                println!(
                    "{name}: {regions} regions of {parts} parts held past {IDLE_BYTES} bytes \
                     went back, {kept} bytes kept idle; {remade} made again past the bound; idle \
                     bytes 0 {} ms after the last went back",
                    since.elapsed().as_millis()
                );
            }
            let mut buffers = Buffers::new(&device);
            let kernel = kernel(name, &device, &indexed, "icb_indexed_16");
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &kernel, &commands, (&s, &s.xy, 0), N);
            let regions = || {
                let g = counters.gauges();
                (
                    g.preprocess_used_bytes + g.preprocess_idle_bytes,
                    g.indirect_command_buffers,
                )
            };
            let mut at = Vec::new();
            // The idle clock held over the executions: no region reaches the idle age between
            // them, however late this thread runs.
            let clock = device.core().pool.hold_idle_clock();
            for iteration in 1..=200 {
                drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, 0..N))
                });
                if iteration == 100 || iteration == 200 {
                    at.push(regions());
                }
            }
            drop(clock);
            assert_eq!(
                at[0], at[1],
                "{name}: the regions' bytes and the buffers, flat"
            );
            drop((commands, state, kernel, s, buffers));
            drop(device);
            let g = counters.gauges();
            assert_eq!(
                (
                    g.indirect_command_buffers,
                    g.preprocess_used_bytes,
                    g.preprocess_idle_bytes
                ),
                (0, 0, 0),
                "{name}: at the device's drop"
            );
            println!(
                "{name}: 200 executions flat between the 100th and the 200th; zero at the drop"
            );
        });
    }
}
