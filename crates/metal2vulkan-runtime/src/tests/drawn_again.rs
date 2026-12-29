//! A draw recorded through what the last one left (`RenderCommandEncoder::draw_again`): it asks
//! nothing the last draw answered, so everything that may change an answer has it asked again.
//!
//! The unit's claim, on every device: whatever is called between draws, an encoder records the
//! commands it records with every draw asking all a draw asks (`RenderCommandEncoder::draw`), the
//! same ones in the same order, with the same arguments, and its command buffer counts and keeps
//! the same. The calls are pseudo-random ones of every kind an encoder has that a draw may look at:
//! bindings of plain and of odd textures, of the pass's own target, of buffers and bytes, whole
//! states, each dynamic state, declarations, memory barriers, visibility modes, executions of an
//! indirect command buffer, draws of every topology, none and refused ones, in passes with a
//! stencil attachment and without; draws of no instance, behind an empty scissor, and of a state
//! that rasterizes nothing; passes that render into a texture over a buffer in an image of its own
//! while they read the buffer, one behind another; passes that read their own depths and stencils,
//! and their colour, at every level and slice of the textures they attach one of, under depth and
//! stencil states that write them and that do not; and, between draws, textures made and dropped on
//! the device that alias one another or lie over a buffer in an image of their own, bound and not.
//! The states write memory, read through a pointer, spill their arguments out of the push range,
//! and fetch or sample the pass's own colour, some of them writing none. Each of what has a draw
//! ask again (`RenderCommandEncoder::unsettle`) is left out in turn, and some encoder then records
//! other commands. Every call an encoder has is among them, but for those
//! `the_calls_between_draws_are_every_call_an_encoder_has` names, each with why.
//!
//! No step binds a texture of `Memoryless` storage, a read of which fails the command buffer, and no
//! pass is multisampled or renders into two planes. What such passes alone ask is settled as they
//! begin, or asked by each draw that reads an attachment, behind which the next draw asks all.
//!
//! A command names its bytes by their place in a Vulkan buffer that blocks of the device share, so two
//! recordings are alike where what each makes lies in the same place. So a recording holds every block
//! it takes to its end, and the next begins once the pool has them all back ([`Scene::given_back`]),
//! which may be well behind the command buffer's completion.
//!
//! A program's own draws are held to the same by a build under `--cfg m2v_draws_checked`
//! (`crate::render_encoder::checked`).

use crate::buffer::{BufferObject as _, DeviceCopy};
use crate::device::lock;
use crate::floor::DriverBug;
use crate::recorded_calls::{during, during_unrecorded, note, of_devices_made_in};
use crate::render_encoder::Unsettles;
use crate::tests::command::on_device::{each_device_in_both_forms, ran, within};
use crate::tests::copy_over::on_device::{self as copies, copied_at};
use crate::tests::draw::on_device::{floats, pass, state, Buffers, SIDE};
use crate::tests::patch::on_device::{self as patch, patch_buffers};
use crate::tests::small_draws::on_device::{
    functions, light, placement, small_descriptor, spaced, Kinds, Random, LIGHT, PLACEMENT, STEP,
};
use crate::texture::TextureObject as _;
use crate::{
    BarrierScope, Block, Buffer, ClearColor, CommandQueue, CullMode, DepthClipMode,
    DepthStencilDescriptor, DepthStencilState, Device, Error, Fence, FunctionDescriptor, HeapRange,
    IndexBuffer, IndexClass, IndexType, IndirectCommandBuffer, IndirectCommandBufferDescriptor,
    IndirectCommandType, Library, LoadAction, MemoryClass, PatchIndexBuffers, PixelFormat,
    PrimitiveRestart, PrimitiveType, ProvokingVertexMode, RenderCommandEncoder,
    RenderPassDescriptor, RenderPipelineState, Resource, ResourceUsage, ScissorRect, StageSource,
    StencilOperation, StorageMode, StoreAction, Texture, TextureDescriptor, TextureType,
    TextureUsage, TriangleFillMode, Viewport, VisibilityResultMode, Winding,
};
use metal2vulkan::metal::{
    ColorWriteMask, CompareFunction, PrimitiveTopologyClass, TessellationControlPointIndexType,
    TessellationFactorStepFunction,
};
use metal2vulkan::pipeline::VertexBufferLayoutDescriptor;
use metal2vulkan_devtools::{engine_dir, llvm_assemble_text};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// The calls and draws of an encoder, and the encoders.
const STEPS: u32 = 400;
/// The steps of an encoder of one call: two draws, then the call, and draws last.
const SCRIPTED: u32 = 20;
const ENCODERS: u64 = 16;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
/// The line between an encoder's steps and its end.
const END: &str = "the end";
/// The texture indices of what the steps make and drop.
const MADE: u32 = 6000;
/// The first texture index of what a pass attaches one level and slice of, and their count.
const PARTS: u32 = 6100;
const PART_INDICES: u32 = 24;

/// Fragment functions whose draws ask more than the small one's: one writes a word, one reads one
/// through a pointer a buffer holds, and one adds to the colour the pass holds.
const FRAGMENTS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.Held = type { ptr addrspace(1) }

define <4 x float> @writing_fragment(<4 x float> %position, ptr addrspace(1) noundef "air-buffer-no-alias" %out) {
  store i32 7, ptr addrspace(1) %out, align 4
  ret <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>
}

define <4 x float> @reaching_fragment(<4 x float> %position, ptr addrspace(2) %held) {
  %at = getelementptr inbounds %struct.Held, ptr addrspace(2) %held, i64 0, i32 0
  %p = load ptr addrspace(1), ptr addrspace(2) %at, align 8
  %word = load i32, ptr addrspace(1) %p, align 4
  %red = uitofp i32 %word to float
  %color = insertelement <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>, float %red, i64 0
  ret <4 x float> %color
}

define <4 x float> @fetching_fragment(<4 x float> %position, <4 x float> %own) {
  %color = fadd <4 x float> %own, <float 0.0, float 0.0, float 0.25, float 0.0>
  ret <4 x float> %color
}

!air.fragment = !{!0, !8, !13, !16}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @writing_fragment, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
!8 = !{ptr @reaching_fragment, !1, !9}
!9 = !{!4, !10}
!10 = !{i32 1, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !11, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Held", !"air.arg_name", !"held"}
!11 = !{i32 0, i32 8, i32 0, !"uint", !"p", !"air.indirect_argument", !12}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!13 = !{ptr @fetching_fragment, !1, !14}
!14 = !{!4, !15}
!15 = !{i32 1, !"air.render_target", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"own"}
!16 = !{ptr @spilled_fragment, !1, !17}
"#;

/// The buffers of `spilled_fragment`, from index 3 to the last: their addresses alone fill more than
/// the widest push window.
const SPILLED: usize = 28;

/// [`FRAGMENTS`], and `spilled_fragment`, which reads a word of each of [`SPILLED`] buffers.
fn fragments() -> Library {
    let (mut arguments, mut sum, mut places, mut names) =
        (String::new(), String::new(), String::new(), String::new());
    for at in 0..SPILLED {
        let (next, node) = (at + 1, 18 + at);
        arguments += &format!(", ptr addrspace(1) noundef \"air-buffer-no-alias\" %b{at}");
        sum += &format!(
            "  %v{at} = load i32, ptr addrspace(1) %b{at}, align 4\n  \
             %s{next} = add i32 %s{at}, %v{at}\n"
        );
        names += &format!(", !{node}");
        places += &format!(
            "!{node} = !{{i32 {next}, !\"air.buffer\", !\"air.location_index\", i32 {}, i32 1, \
             !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, \
             !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", \
             !\"air.arg_name\", !\"b{at}\"}}\n",
            3 + at
        );
    }
    let text = format!(
        "{FRAGMENTS}!17 = !{{!4{names}}}\n{places}\
         define <4 x float> @spilled_fragment(<4 x float> %position{arguments}) {{\n  \
         %s0 = add i32 0, 0\n{sum}  \
         %red = uitofp i32 %s{SPILLED} to float\n  \
         %color = insertelement <4 x float> <float 0.0, float 0.5, float 0.0, float 1.0>, \
         float %red, i64 0\n  \
         ret <4 x float> %color\n}}\n"
    );
    Library::from_air(&llvm_assemble_text(&text)).expect("the library")
}

/// A state's place in [`Scene::states`].
const SMALL: usize = 0;
const BLENDED: usize = 1;
const WRITES: usize = 2;
const NO_FRAGMENT: usize = 3;
/// One that rasterizes nothing.
const HIDES: usize = 4;
/// One whose first vertex stream's stride is its bind's.
const STRIDES: usize = 5;
const REACHES: usize = 6;
const SPILLS: usize = 7;
const FETCHES: usize = 8;
const FETCHES_ALONE: usize = 9;
const SAMPLES_ALONE: usize = 10;
const POINTS: usize = 11;
const WORDED: usize = 12;
/// Ones that read a depth, or a stencil, at their own pixel, and one whose vertex function reads a
/// depth.
const READS_DEPTH: usize = 13;
const READS_STENCIL: usize = 14;
const READS_DEPTH_EARLY: usize = 15;
/// Ones that draw patches: as they are, through 16-bit control-point indices, and with a set of
/// factors for each instance, which the encoder's scale multiplies.
const PATCHES: usize = 16;
const PATCHES_INDEXED: usize = 17;
const PATCHES_SCALED: usize = 18;
const STATES: usize = 19;

/// The calls that are each between the draws of encoders of their own, twice.
const SCRIPTS: [usize; 29] = [
    34,
    36,
    42,
    44,
    46,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    AHEAD,
    DROPPED,
    59,
    60,
    61,
    62,
    63,
    64,
    INTO,
    DEEP,
    LEVELS,
    SETS,
    PLACED,
    PATCHED,
    READ,
    READ + 1,
    READ + 2,
];
/// The one of a buffer whose bytes a texture over it holds, rendered before the encoder.
const AHEAD: usize = 57;
/// The one behind which no texture over a buffer lives, as one did when the encoder began.
const DROPPED: usize = 58;
/// The one of a pass that renders into a texture over a buffer, by draws that read the buffer.
const INTO: usize = 65;
/// The random calls that reach such a buffer, or change what [`STRIDES`] fetches.
const UNDER: usize = 66;
/// The ones that read the depths and stencils the pass attaches a level and slice of, and its
/// colour, and one of a part of either bound alone.
const DEEP: usize = 80;
const LEVELS: usize = 81;
const PART: usize = 82;
/// The one of each call that no other names ([`Scene::set`]).
const SETS: usize = 83;
/// The one of draws whose indices lie elsewhere than the last draw's.
const PLACED: usize = 84;
/// The one of draws of patches, and the ones of patches whose factors, patch indices or
/// control-point indices lie under a texture that holds their bytes.
const PATCHED: usize = 85;
const READ: usize = 86;
const READS: usize = READ + 2;

/// What the steps bind, set and draw.
struct Scene {
    device: Device,
    queue: CommandQueue,
    /// Two buffers of the vertex function's blocks and two of the fragment function's.
    blocks: [[Buffer; 2]; 2],
    streams: [[Buffer; 3]; 2],
    /// Two in one Vulkan buffer and one in another: 16-bit indices, then 32-bit ones, at each of
    /// [`PLACES`].
    indices: [Buffer; 3],
    /// An indexed indirect draw's arguments, a plain one's, an indexed one's whose first index is
    /// its second, and one's of two patches.
    arguments: Buffer,
    /// What the writing state writes, and what the steps declare.
    words: Buffer,
    /// The control points, tints and factors of two patches.
    patches: (Buffer, Buffer, Buffer),
    /// A Shared buffer alone in its block.
    alone: Buffer,
    /// A texture buffer of a format every device but one that reads it holds as words.
    worded: Texture,
    counts: Buffer,
    kinds: Kinds,
    color: Texture,
    /// Of `kinds`, the render target made without shader reads.
    unread: Texture,
    /// A depth and stencil texture, and one of depth alone, each a pass's attachment by its first
    /// level and slice.
    depths: [Parts; 2],
    /// The stencils of the first.
    stencils: [Texture; PARTS_OF],
    /// A colour texture attached so, by the passes that do not render into another.
    colors: Parts,
    /// The address of `words`, which the state that reads through a pointer loads.
    held: Buffer,
    /// The small state; blended; one that writes memory; one with no fragment function; one that
    /// reads through a pointer; one whose arguments spill out of the push range; one that fetches
    /// the pass's colour, and writes it or none; and the small one that writes none: for each of
    /// the passes.
    states: [[RenderPipelineState; STATES]; 2],
    /// Ones that write no depth and no stencil, the depth, the stencil, and both.
    tests: [DepthStencilState; 4],
    fence: Fence,
    /// Commands that draw nothing, where the device takes them: some with the encoder's buffers,
    /// and some with their own, behind which the encoder's are bound again.
    commands: Option<[IndirectCommandBuffer; 2]>,
    /// The executions of each recorded.
    executed: [AtomicU32; 2],
    /// The blocks the steps of the recording took, and the device copies in those that a Managed
    /// buffer holds: held to the recording's end, which waits for the pool to have them back.
    taken: Mutex<(Vec<Block>, Vec<Arc<DeviceCopy>>)>,
    /// Whether another thread holds the buffer a recording's steps made for a while after its end.
    late: AtomicBool,
}

/// What a step made on the device and a later one drops.
#[derive(Default)]
struct Made {
    aliased: Option<Aliased>,
    /// The second texture placed behind a draw that read the first.
    later: Option<Aliased>,
    /// Two such sets whose textures a shader may write, one for each of two command buffers.
    written: Option<[Aliased; 2]>,
    over: Option<(Texture, Buffer, Block)>,
    /// What the recording's passes render into, where that is such a texture: held to its end.
    into: Option<Into>,
}

/// Where three indices of 0 to 2 begin in each of [`Scene::indices`], and their type.
const PLACES: [(IndexType, u64); 7] = [
    (IndexType::UInt16, 0),
    (IndexType::UInt16, 2),
    (IndexType::UInt16, 6),
    (IndexType::UInt16, 16),
    (IndexType::UInt32, 32),
    (IndexType::UInt32, 36),
    (IndexType::UInt32, 44),
];
/// Places that are no whole number of indices, which a draw refuses.
const REFUSED: [(IndexType, u64); 2] = [(IndexType::UInt16, 3), (IndexType::UInt32, 34)];

/// The views of [`Parts`].
const PARTS_OF: usize = 4;

/// A texture of two levels and two slices, of which passes attach the first of each, and views of
/// its first slice's first level, of that slice's second level, of the second slice's first, and of
/// the first slice whole.
struct Parts {
    texture: Texture,
    views: [Texture; PARTS_OF],
}

impl Parts {
    /// One of `format`, whose views begin at texture index `index`.
    fn new(device: &Device, format: PixelFormat, index: u32) -> Result<Parts, Error> {
        let mut d = TextureDescriptor::new(TextureType::Type2DArray, format, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        (d.mipmap_level_count, d.array_length) = (2, 2);
        let texture = device.new_texture(&d, Some(index))?;
        let views = Parts::views(&texture, format, index + 1)?;
        Ok(Parts { texture, views })
    }

    /// The views of `texture` as `format`, at `index` and the next.
    fn views(
        texture: &Texture,
        format: PixelFormat,
        index: u32,
    ) -> Result<[Texture; PARTS_OF], Error> {
        let view = |at: u32, levels, slice: u32| {
            let slices = slice..slice + 1;
            texture.new_texture_view(
                format,
                TextureType::Type2D,
                levels,
                slices,
                Some(index + at),
            )
        };
        Ok([
            view(0, 0..1, 0)?,
            view(1, 1..2, 0)?,
            view(2, 0..1, 1)?,
            view(3, 0..2, 0)?,
        ])
    }
}

/// A texture over a buffer in an image of its own that passes render into, another over the same
/// bytes, one there in place where the device's linear image holds them, and the buffer with its
/// block.
struct Into {
    target: Texture,
    second: Texture,
    placed: Texture,
    buffer: Buffer,
    _block: Block,
}

impl Made {
    /// Drops all but what the passes render into.
    fn drop_made(&mut self) {
        let into = self.into.take();
        *self = Made {
            into,
            ..Made::default()
        };
    }

    /// Whether the commands numbered `segment` or later used each resource made in a heap.
    fn used_since(&self, segment: u64) -> Vec<bool> {
        (self.aliased.iter())
            .chain(&self.later)
            .chain(self.written.iter().flatten())
            .flat_map(|made| {
                let [first, second] = &made.textures;
                let buffer = made.buffer.object().placement();
                [
                    first.object().placement(),
                    second.object().placement(),
                    buffer,
                ]
            })
            .map(|place| place.is_some_and(|place| place.used_since(segment)))
            .collect()
    }

    /// Notes what `encoder` keeps so far of its uses of them: since its segment began, and since the
    /// last barrier that reaches every command.
    fn noted(&self, encoder: &mut RenderCommandEncoder) {
        let (numbers, marks) = encoder.aliases_for_test();
        note(|| {
            format!(
                "{marks} {:?}",
                numbers.map(|number| self.used_since(number))
            )
        });
    }
}

/// Two textures over one another in a heap, a buffer over both, and the heap's block.
struct Aliased {
    textures: [Texture; 2],
    buffer: Buffer,
    block: Block,
}

/// What [`Scene::aliased`] places, which a shader may write where `written`.
fn heap_texture(written: bool) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
    d.usage = match written {
        true => TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        false => TextureUsage::SHADER_READ,
    };
    d.storage_mode = StorageMode::Private;
    d
}

/// The first `len` bytes of `block`, as a heap.
fn whole(block: &Block, len: u64) -> HeapRange {
    HeapRange {
        block: block.id,
        offset: 0,
        len,
    }
}

impl Scene {
    fn new(name: &str, device: Device) -> Scene {
        let ok = |error: Error| -> ! { panic!("{name}: {error}") };
        let mut buffers = Buffers::sized(&device, 1 << 20);
        let (mut kinds, color) = Kinds::new(name, &device, &mut buffers);
        // A texture over a buffer in an image of its own has every draw of the device look at what
        // it reaches: the steps make one and drop it.
        (kinds.textures).retain(|(_, texture, _)| texture.copied_over().is_none());
        let alone = |(kind, ..): &&(&str, Texture, _)| *kind == "a render target alone";
        let unread = kinds
            .textures
            .iter()
            .find(alone)
            .expect("the kind")
            .1
            .clone();
        (device.grant_indices(IndexClass::Texture, MADE, 13)).unwrap_or_else(|e| ok(e));
        let formats = [PixelFormat::Depth32FloatStencil8, PixelFormat::Depth32Float];
        (device.grant_indices(IndexClass::Texture, PARTS, PART_INDICES)).unwrap_or_else(|e| ok(e));
        let depths = [0, 1].map(|at| {
            Parts::new(&device, formats[at], PARTS + 8 * at as u32).unwrap_or_else(|e| ok(e))
        });
        let stencils = Parts::views(&depths[0].texture, PixelFormat::X32Stencil8, PARTS + 20);
        let stencils = stencils.unwrap_or_else(|e| ok(e));
        let colors = Parts::new(&device, PixelFormat::RGBA8Unorm, PARTS + 14);
        let colors = colors.unwrap_or_else(|e| ok(e));
        let library = functions();
        let more = fragments();
        let of = |name| {
            let function = more.function(name).expect("the function");
            Some(StageSource::Function(FunctionDescriptor::new(function)))
        };
        let engine =
            crate::tests::draw::on_device::library(&engine_dir().join("tb_word_formats.ll"));
        let attached =
            crate::tests::draw::on_device::library(&engine_dir().join("attached_depth_reads.ll"));
        let tessellation = patch::libraries();
        let attached = |entry| {
            let function = attached.function(entry).expect("the function");
            StageSource::Function(FunctionDescriptor::new(function))
        };
        let made = |which, format: PixelFormat| {
            let mut d = small_descriptor(&library, which == 1);
            d.depth_format = Some(format);
            d.stencil_format = (format == formats[0]).then_some(format);
            d.support_indirect_command_buffers = which == SMALL;
            match which {
                WRITES => d.fragment = of("writing_fragment"),
                NO_FRAGMENT => d.fragment = None,
                HIDES => (d.fragment, d.rasterization_enabled) = (None, false),
                STRIDES => {
                    let vertex = d.vertex_descriptor.as_mut().expect("the vertex descriptor");
                    vertex
                        .layouts
                        .insert(0, VertexBufferLayoutDescriptor::new(None));
                }
                REACHES => d.fragment = of("reaching_fragment"),
                SPILLS => d.fragment = of("spilled_fragment"),
                FETCHES | FETCHES_ALONE => d.fragment = of("fetching_fragment"),
                POINTS => d.input_primitive_topology = PrimitiveTopologyClass::Point,
                WORDED => {
                    let function = engine.function("tb_word_fragment").expect("the function");
                    let function = FunctionDescriptor::new(function);
                    d.fragment = Some(StageSource::Function(function));
                }
                READS_DEPTH => d.fragment = Some(attached("adr_depth")),
                READS_STENCIL => d.fragment = Some(attached("adr_stencil")),
                READS_DEPTH_EARLY => {
                    d.vertex = attached("adr_depth_vertex");
                    d.vertex_descriptor = None;
                    d.fragment = Some(attached("adr_flat"));
                }
                PATCHES | PATCHES_INDEXED | PATCHES_SCALED => {
                    let (depth, stencil) = (d.depth_format, d.stencil_format);
                    d = patch::patches(&tessellation);
                    (d.depth_format, d.stencil_format) = (depth, stencil);
                    let tessellation = patch::tessellation(&mut d);
                    match which {
                        PATCHES_INDEXED => {
                            tessellation.control_point_index_type =
                                TessellationControlPointIndexType::UInt16;
                        }
                        PATCHES_SCALED => {
                            tessellation.factor_step_function =
                                TessellationFactorStepFunction::PerInstance;
                            tessellation.factor_scale_enabled = true;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            if let (FETCHES_ALONE | SAMPLES_ALONE, Some(color)) =
                (which, &mut d.color_attachments[0])
            {
                color.write_mask = ColorWriteMask::NONE;
            }
            state(name, &device, &d)
        };
        let states: [[RenderPipelineState; STATES]; 2] =
            formats.map(|format| std::array::from_fn(|which| made(which, format)));
        for state in &states {
            let blocks = state[SPILLS].inner.compiled.draws.blocks;
            assert!(
                blocks.iter().any(Option::is_some),
                "{name}: a state whose arguments spill"
            );
        }
        let tests = [0, 1, 2, 3].map(|which| {
            let mut d = DepthStencilDescriptor::default();
            if which > 0 {
                d.depth_compare_function = CompareFunction::LessEqual;
                d.depth_write_enabled = which != 2;
            }
            if which > 1 {
                for face in [&mut d.front_face_stencil, &mut d.back_face_stencil] {
                    face.stencil_compare_function = CompareFunction::GreaterEqual;
                    face.depth_stencil_pass_operation = StencilOperation::Replace;
                }
            }
            device.new_depth_stencil_state(&d)
        });
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::DRAW;
        d.max_vertex_buffer_bind_count = 4;
        d.max_fragment_buffer_bind_count = 1;
        let commands = [true, false].map(|inherits| {
            (d.inherit_pipeline_state, d.inherit_buffers) = (true, inherits);
            device.new_indirect_command_buffer(&d, 2).ok()
        });
        let commands = match commands {
            [Some(inheriting), Some(own)] => Some([inheriting, own]),
            _ => None,
        };
        let whole = [
            [-1.0, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ];
        let streams = [
            floats(&whole.concat()),
            floats(&[0.0, 0.0, 1.0].repeat(3)),
            floats(&[0.0, 0.0, 2.0, 0.0, 0.0, 2.0]),
        ];
        let pixels = spaced((0..SIDE * SIDE).map(placement));
        let lights = spaced((0..SIDE * SIDE).map(|at| light(at as u8)));
        let words = |words: &[u32]| {
            words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let mut indices: Vec<u8> = (0..12u16).flat_map(|i| (i % 3).to_le_bytes()).collect();
        indices.resize(32, 0);
        indices.extend((0..9u32).flat_map(|i| (i % 3).to_le_bytes()));
        let queue = device.new_command_queue(4).unwrap_or_else(|e| ok(e));
        let len = indices.len() as u64;
        let private = (device.take_block(MemoryClass::Private, len)).unwrap_or_else(|e| ok(e));
        let private = (device.new_buffer(private.id, 0, len, Some(0))).unwrap_or_else(|e| ok(e));
        let indices = [0, 1].map(|_| buffers.of(&device, &indices));
        let command_buffer = queue.command_buffer().unwrap_or_else(|e| ok(e));
        let mut blit = (command_buffer.blit_command_encoder()).unwrap_or_else(|e| ok(e));
        (blit.copy_from_buffer_to_buffer(&indices[0], 0, &private, 0, len))
            .unwrap_or_else(|e| ok(e));
        blit.end_encoding();
        ran(name, &command_buffer);
        let [first, second] = indices;
        let indices = [first, second, private];
        let vulkan = (indices.each_ref()).map(|buffer| {
            let place = buffer.argument_place(0, 4);
            place.unwrap_or_else(|e| ok(e)).0
        });
        assert!(
            vulkan[0] == vulkan[1] && vulkan[1] != vulkan[2],
            "{name}: index buffers in two Vulkan buffers"
        );
        let patches = patch_buffers(&device, &mut buffers);
        let mut of = |bytes: &[u8]| buffers.of(&device, bytes);
        let written = of(&[0; 256]);
        let mut d =
            TextureDescriptor::new(TextureType::TextureBuffer, PixelFormat::RGB9E5Float, 5, 1);
        d.usage = TextureUsage::SHADER_READ;
        let worded = of(&[0; 256]).new_texture(&d, Some(MADE + 5), 0, 256);
        Scene {
            held: of(&written.gpu_address().to_le_bytes()),
            blocks: [&pixels, &lights].map(|bytes| [(); 2].map(|()| of(bytes))),
            streams: [(); 2].map(|()| streams.each_ref().map(|bytes| of(bytes))),
            indices,
            arguments: of(&words(&[
                3, 1, 0, 0, 0, 3, 1, 0, 0, 3, 1, 1, 0, 0, 2, 1, 0, 0,
            ])),
            patches,
            words: written,
            alone: Buffers::sized(&device, 4).of(&device, &[0; 4]),
            worded: worded.unwrap_or_else(|e| ok(e)),
            counts: of(&vec![0; 8 * STEPS as usize]),
            queue,
            fence: device.new_fence(),
            kinds,
            color,
            unread,
            depths,
            stencils,
            colors,
            states,
            tests,
            commands,
            executed: Default::default(),
            taken: Mutex::default(),
            late: AtomicBool::new(false),
            device,
        }
    }

    /// The pass of `form` over the scene's own colour, or, where `parts`, over a level and slice
    /// of a texture of several.
    fn pass(&self, form: usize, parts: bool) -> RenderPassDescriptor {
        let depth = &self.depths[form].texture;
        let color = if parts {
            &self.colors.texture
        } else {
            &self.color
        };
        let mut d = pass(color, (form == 0).then_some(depth));
        d.depth_attachment.texture = Some(depth.clone());
        d.depth_attachment.load_action = LoadAction::Clear;
        if form == 0 {
            d.stencil_attachment.load_action = LoadAction::Clear;
        }
        d.visibility_result_buffer = Some(self.counts.clone());
        d
    }

    /// The commands of the encoder of `seed`'s steps, or of the call `script` between draws of one
    /// kind, every draw asking all where `ask`, with the
    /// draws recorded through what the last one left. With `left`, that thing leaves the encoder
    /// settled, and nothing runs: the driver records none of the commands.
    fn encode(
        &self,
        name: &str,
        seed: u64,
        (ask, left): (bool, Option<Unsettles>),
        script: Option<usize>,
    ) -> (Vec<String>, u64) {
        let stands = &self.device.core().stands;
        stands.draws_ask.store(ask, Ordering::Relaxed);
        let place = left.map_or(0, |left| left as u32 + 1);
        stands.left_settled.store(place, Ordering::Relaxed);
        let command_buffer = self.queue.command_buffer().expect("a command buffer");
        let form = (seed >> 32) as usize & 1;
        // Half the encoders sample or fetch the pass's own colour, or declare it read: the draws
        // behind that ask more to the pass's end on some devices.
        let own = script.is_some() || seed >> 34 & 1 > 0;
        // Half of those, on a device that orders a pass's own reads by its pipelines' flag, as on a
        // driver that misses what a pipeline without the flag wrote.
        let missed = (own && seed >> 33 & 1 > 0).then_some(DriverBug::RasterOrderWrites);
        *lock(&stands.driver_bugs) = missed.into_iter().collect();
        let mut made = Made::default();
        let steps = || {
            let mut random = Random(seed);
            if let Some(54 | AHEAD | DROPPED | READ..=READS) = script {
                made.over = Some(self.over(name, form == 0));
            }
            if let (Some(AHEAD | READ..=READS), Some((texture, ..))) = (script, &made.over) {
                let mut d = pass(texture, None);
                d.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
                (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .end_encoding();
            }
            // A quarter of the random encoders are passes over a texture over a buffer, one behind
            // another.
            let into = script == Some(INTO) || script.is_none() && seed >> 32 & 3 == 0;
            // Half the others read the levels and slices of what they attach one of.
            let parts = match script {
                Some(script) => matches!(script, DEEP | LEVELS | SETS),
                None => !into && seed >> 35 & 1 > 0,
            };
            if into {
                made.into = Some(self.into(name));
            }
            let begin = |turn: usize, made: &Made| {
                let mut d = self.pass(form, parts);
                if parts {
                    // As below. Its depths and stencils are loaded, cleared or neither.
                    d.visibility_result_buffer = None;
                    let loads = [LoadAction::Load, LoadAction::Clear, LoadAction::DontCare];
                    d.depth_attachment.load_action = loads[(turn + form) % 3];
                    d.stencil_attachment.load_action = loads[(turn / 2 + form) % 3];
                }
                if let Some(into) = &made.into {
                    // The sums of a mode's queries, whose bytes the GPU has yet to write, go with
                    // the last pass alone.
                    d.visibility_result_buffer = None;
                    let c = &mut d.color_attachments[0];
                    match turn {
                        0 => c.texture = Some(into.target.clone()),
                        1 => c.texture = None,
                        _ => {}
                    }
                    if turn > 2 {
                        c.texture = Some(into.target.clone());
                        c.load_action = LoadAction::Load;
                    }
                }
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                self.bind(&mut encoder, &self.states[form])
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder
            };
            let mut encoder = begin(0, &made);
            for at in 0..script.map_or(STEPS, |_| SCRIPTED) {
                if (into || parts) && script.is_none() && random.below(24) == 0 {
                    encoder.end_encoding();
                    encoder = begin(random.below(6), &made);
                }
                let call = match script {
                    Some(_) => at % 3 == 2,
                    None => random.below(2) > 0,
                };
                if script.is_none() && random.below(8) == 0 {
                    made.drop_made();
                }
                let done = match call {
                    true => self.call(
                        &mut encoder,
                        (name, at, (form, own, parts), script),
                        &mut random,
                        &mut made,
                    ),
                    false if script.is_some() => encoder
                        .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .map(|()| "a draw"),
                    false => self.draw(&mut encoder, &mut random, left.is_none()),
                };
                note(|| match done {
                    Ok(what) => format!("step {at}: {what}"),
                    Err(error) => format!("step {at}: {error}"),
                });
                made.noted(&mut encoder);
                // Whether the segment's end reaches the host.
                let host = encoder.wrote_host_for_test();
                note(|| format!("the host's {host}"));
            }
            // The end's sums read counts the GPU has yet to write, whose bytes are any.
            note(|| END.into());
            encoder.end_encoding();
        };
        let mut calls = match left {
            None => during(&self.device, steps),
            Some(_) => during_unrecorded(&self.device, steps),
        };
        let end = calls.iter().position(|line| line == END);
        calls.truncate(end.expect("the end's note"));
        // What its uses of heap textures leave to the submission, and to a texture placed over them.
        let checks = command_buffer.alias_checks_for_test();
        let segment = command_buffer.segment_number_for_test();
        let marks = command_buffer.alias_marks_for_test();
        calls.push(format!("{checks:?} {marks} {:?}", made.used_since(segment)));
        calls.push(format!("{:?}", command_buffer.counts_for_test()));
        calls.push(format!("{:?}", command_buffer.overs_for_test()));
        let again = command_buffer.draws_again_for_test();
        if left.is_none() {
            ran(name, &command_buffer);
        }
        drop(command_buffer);
        self.given_back(name, made);
        (calls, again)
    }

    /// Drops what the steps made, and returns once the pool has back every block they took, so the
    /// next recording's lie where this one's did. The command buffer that used them gives them up
    /// behind its completion, on another thread, and the upload that zeroed one once it retired.
    fn given_back(&self, name: &str, made: Made) {
        let (blocks, copies) = std::mem::take(&mut *lock(&self.taken));
        let ids: Vec<_> = (blocks.iter().map(|block| block.id))
            .chain(copies.iter().map(|copy| copy.memory().id))
            .collect();
        let buffer = made.over.as_ref().map(|(_, buffer, _)| buffer.clone());
        drop((made, blocks, copies));
        // Where the recording was not committed, the fill of a Managed buffer's device copy goes with
        // the next submission, which keeps the copy's block till then: its consumer released the
        // block before the buffer. A command buffer with no command makes no submission.
        let command_buffer = self.queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(&self.counts, 0..4, 0)).expect("a fill");
        encoder.end_encoding();
        ran(name, &command_buffer);
        let pool = &self.device.core().pool;
        if let Some(buffer) = buffer.filter(|_| self.late.load(Ordering::Relaxed)) {
            let block = buffer.held().0.memory.id;
            assert!(!pool.holds(block), "{name}: a block of a buffer held");
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(50));
                drop(buffer);
            });
        }
        for id in ids {
            within("a block the steps took", || pool.holds(id));
        }
    }

    fn bind(
        &self,
        encoder: &mut RenderCommandEncoder,
        states: &[RenderPipelineState; STATES],
    ) -> Result<(), Error> {
        encoder.set_render_pipeline_state(&states[SMALL])?;
        self.streams(encoder, 0)?;
        encoder.set_vertex_buffer(Some(&self.blocks[0][0]), 0, PLACEMENT)?;
        encoder.set_fragment_buffer(Some(&self.blocks[1][0]), 0, LIGHT)?;
        encoder.set_fragment_buffer(Some(&self.words), 0, 1)?;
        encoder.set_fragment_buffer(Some(&self.held), 0, 2)?;
        encoder.set_fragment_buffer(Some(&self.blocks[0][0]), 0, 3)?;
        for slot in 0..2 {
            encoder.set_fragment_texture(Some(&self.kinds.textures[0].1), slot)?;
            encoder.set_fragment_sampler_state(Some(&self.kinds.samplers[0]), slot)?;
        }
        Ok(())
    }

    fn streams(&self, encoder: &mut RenderCommandEncoder, of: usize) -> Result<(), Error> {
        for (stream, buffer) in (0u32..).zip(&self.streams[of]) {
            encoder.set_vertex_buffer(Some(buffer), 0, stream)?;
        }
        Ok(())
    }

    /// One call of `encoder`, or one of another kind on the device, that a draw may look at.
    fn call(
        &self,
        encoder: &mut RenderCommandEncoder,
        (name, at, (form, own, parts), script): (&str, u32, (usize, bool, bool), Option<usize>),
        random: &mut Random,
        made: &mut Made,
    ) -> Result<&'static str, Error> {
        let e = encoder;
        let side = u64::from(SIDE);
        let turn = script.map_or_else(|| random.below(2), |_| at as usize / 3 % 2);
        let place = STEP * random.below(side * side) as u64;
        let unit = random.below(5) as f32 / 4.0;
        let viewport = |scale: f64, [znear, zfar]: [f64; 2]| Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: side as f64 * scale,
            height: side as f64 * scale,
            znear,
            zfar,
        };
        let rect = |cut: u64| ScissorRect {
            x: cut,
            y: 0,
            width: side - cut,
            height: side,
        };
        // Most calls move what a small draw moves alone, and the others bind plain textures again,
        // bind one of another kind, or are any, a third each.
        let what = match random.below(if parts { 12 } else { 8 }) {
            8 => DEEP,
            9 => [PART, LEVELS][random.below(2)],
            10 => 23,
            11 => SETS,
            0..=4 => random.below(9),
            5 => 11,
            6 => 10,
            _ => match 9 + random.below(60) {
                what @ 60.. => UNDER + (what - 60) % 6,
                what => what,
            },
        };
        Ok(match script.unwrap_or(what) {
            0 | 1 => {
                e.set_vertex_buffer_offset(place, PLACEMENT)?;
                "a vertex offset"
            }
            2 => {
                e.set_vertex_buffer(Some(&self.blocks[0][turn]), place, PLACEMENT)?;
                "a vertex buffer"
            }
            3 => {
                e.set_vertex_bytes(&placement(random.below(side * side) as u32), PLACEMENT)?;
                "vertex bytes"
            }
            4 => {
                e.set_fragment_buffer_offset(place, LIGHT)?;
                "a fragment offset"
            }
            5 => {
                e.set_fragment_buffer(Some(&self.blocks[1][turn]), place, LIGHT)?;
                "a fragment buffer"
            }
            6 => {
                e.set_fragment_bytes(&light(turn as u8), LIGHT)?;
                "fragment bytes"
            }
            7 => {
                let texture = &self.kinds.textures[random.below(Kinds::ORDINARY as u64)].1;
                e.set_fragment_texture(Some(texture), turn as u32)?;
                "a plain texture"
            }
            8 => {
                let sampler = &self.kinds.samplers[random.below(2)];
                e.set_fragment_sampler_state(Some(sampler), turn as u32)?;
                "a sampler state"
            }
            9 => match (&made.over, &made.aliased) {
                (Some((texture, buffer, _)), _) => {
                    e.set_fragment_texture(Some(texture), turn as u32)?;
                    let written = [buffer, &self.words][random.below(2)];
                    e.set_fragment_buffer(Some(written), 0, 1)?;
                    "a texture over a buffer in an image of its own, bound"
                }
                (None, Some(Aliased { textures, .. })) => {
                    e.set_fragment_texture(Some(&textures[turn]), turn as u32)?;
                    "a texture that another aliases, bound"
                }
                _ => {
                    e.set_fragment_buffer(Some(&self.words), 0, 1)?;
                    "the words"
                }
            },
            10 => {
                // The last are the pass's own target.
                let all = self.kinds.textures.len() - if own { 0 } else { Kinds::OWN };
                let all = all as u64;
                let (kind, texture, _) = &self.kinds.textures[random.below(all)];
                e.set_fragment_texture(Some(texture), turn as u32)?;
                if random.below(2) == 0 {
                    // It finds the texture's facts, and records nothing they ask.
                    e.draw_primitives(PrimitiveType::Triangle, 0, 0, 1, 0)?;
                }
                kind
            }
            11 | 12 => {
                e.set_fragment_texture(Some(&self.kinds.textures[turn].1), 0)?;
                e.set_fragment_texture(Some(&self.kinds.textures[1 - turn].1), 1)?;
                "plain textures at both slots"
            }
            13 => {
                e.set_fragment_texture(None, turn as u32)?;
                "no texture"
            }
            14 => {
                let sampler = Some(&self.kinds.samplers[turn]);
                e.set_fragment_sampler_state_with_lod_clamps(sampler, unit, 1.0, 0)?;
                "a sampler state's clamps"
            }
            15 => {
                self.streams(e, turn)?;
                "the streams"
            }
            16 | 17 | 43 => {
                let all = [FETCHES, POINTS][usize::from(own)];
                e.set_render_pipeline_state(&self.states[form][random.below(all as u64)])?;
                "a state"
            }
            44 | 45 if own => {
                // What a read of the pass's own colour owes, behind a draw that settles.
                let reads = [FETCHES, FETCHES_ALONE, SAMPLES_ALONE][random.below(3)];
                for state in [reads, NO_FRAGMENT, SMALL, reads, SMALL] {
                    let own = self.kinds.textures.len() - 1 - turn;
                    let sampled = [0, own].map(|at| &self.kinds.textures[at].1);
                    let sampled = sampled[usize::from(state == SAMPLES_ALONE)];
                    e.set_fragment_texture(Some(sampled), 0)?;
                    e.set_render_pipeline_state(&self.states[form][state])?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                // What sampled the colour comes before what writes it after a barrier.
                e.memory_barrier()?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                "a read of the pass's colour between draws"
            }
            46 => {
                // What changes push bytes alone: the block they name is written again.
                e.set_render_pipeline_state(&self.states[form][SPILLS])?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_alpha_test_reference_value(unit);
                e.set_viewports(&[viewport(1.0, [0.0, 1.0]); 2][..1 + turn])?;
                e.set_scissor_rects(&[rect(0); 2][..1 + turn])?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                "a state whose arguments spill"
            }
            18 => {
                let depths = [[0.0, 1.0], [0.0, 0.5], [0.25, 1.5]][random.below(3)];
                e.set_viewport(viewport([1.0, 0.5][turn], depths))?;
                "a viewport"
            }
            19 => {
                let one = viewport(1.0, [0.0, 1.0]);
                e.set_viewports(&[one, one][..1 + turn])?;
                e.set_scissor_rects(&[rect(0), rect(1)][..1 + turn])?;
                "viewports and scissors"
            }
            20 => {
                // One in five is empty.
                e.set_scissor_rect(rect([0, 1, 2, 0, side][random.below(5)]));
                "a scissor"
            }
            21 => {
                e.set_cull_mode([CullMode::None, CullMode::Back][turn]);
                "a cull mode"
            }
            22 => {
                e.set_front_facing_winding([Winding::Clockwise, Winding::CounterClockwise][turn]);
                "a winding"
            }
            23 | 24 => {
                e.set_depth_stencil_state(self.tests.get(random.below(5)))?;
                "tests"
            }
            25 => {
                e.set_stencil_reference_value(turn as u32);
                "a stencil reference"
            }
            26 => {
                e.set_blend_color(unit, 0.0, 0.0, 1.0);
                "a blend colour"
            }
            27 => {
                e.set_alpha_test_reference_value(unit);
                "an alpha reference"
            }
            28 => {
                e.set_line_width(1.0 + unit);
                "a line width"
            }
            29 => {
                let modes = [
                    ProvokingVertexMode::FirstVertex,
                    ProvokingVertexMode::LastVertex,
                ];
                e.set_provoking_vertex_mode(modes[turn])?;
                "a provoking vertex"
            }
            30 => {
                let modes = [
                    PrimitiveRestart::AllOnes,
                    PrimitiveRestart::AllOnesInLists,
                    PrimitiveRestart::Index(2),
                ];
                e.set_primitive_restart(modes[random.below(3)])?;
                "a restart"
            }
            31 => {
                e.set_depth_bias(unit, 0.0, 0.0);
                "a depth bias"
            }
            32 => {
                e.set_triangle_fill_mode([TriangleFillMode::Fill, TriangleFillMode::Lines][turn])?;
                "a fill mode"
            }
            33 => {
                e.set_depth_clip_mode([DepthClipMode::Clip, DepthClipMode::Clamp][turn])?;
                "a depth clip mode"
            }
            34 => {
                e.memory_barrier()?;
                if turn == 0 {
                    // What the draw between them writes is the second one's to order, whatever the
                    // first left, and the query of a mode that counts goes on in another.
                    let mode = VisibilityResultMode::Counting;
                    e.set_visibility_result_mode(mode, 8 * u64::from(at))?;
                    e.set_render_pipeline_state(&self.states[form][WRITES])?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    e.memory_barrier()?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                "a memory barrier"
            }
            35 => {
                let usage = [ResourceUsage::READ, ResourceUsage::WRITE][turn];
                e.use_resource(Resource::Buffer(&self.words), usage)?;
                "a declared buffer"
            }
            36 | 47..=49 => {
                // The last are the pass's own target.
                let all = self.kinds.textures.len() - if own { 0 } else { Kinds::OWN };
                let all = all as u64;
                // Two in three are the pass's own colour, or a render target alone.
                let of = match random.below(3) {
                    0 if own => &self.color,
                    1 => &self.unread,
                    _ => &self.kinds.textures[random.below(all)].1,
                };
                e.use_resource(Resource::Texture(of), ResourceUsage::READ)?;
                "a declared texture"
            }
            37 => {
                if let Some(aliased) = &made.aliased {
                    e.use_heap(aliased.block.id)?;
                }
                "a declared heap"
            }
            38 => {
                e.wait_for_fence(&self.fence)?;
                "a fence"
            }
            39 | 40 => {
                let modes = [
                    VisibilityResultMode::Disabled,
                    VisibilityResultMode::Boolean,
                    VisibilityResultMode::Counting,
                ];
                e.set_visibility_result_mode(modes[random.below(3)], 8 * u64::from(at))?;
                "a visibility mode"
            }
            41 => {
                made.aliased = match made.aliased.take() {
                    None => Some(self.aliased(MADE, false, |_| Ok(()))?),
                    Some(_) => None,
                };
                "textures that alias"
            }
            50 => {
                if made.aliased.is_none() {
                    made.aliased = Some(self.aliased(MADE, false, |_| Ok(()))?);
                }
                made.later = None;
                let later = self.aliased(MADE + 3, false, |first| {
                    e.set_render_pipeline_state(&self.states[form][SMALL])?;
                    e.set_fragment_texture(Some(first), turn as u32)?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                })?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                // A buffer over the textures, in place of one the last draw read.
                e.set_fragment_texture(Some(&self.kinds.textures[0].1), turn as u32)?;
                for buffer in [&later.buffer, &self.blocks[1][0]] {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    e.set_fragment_buffer(Some(buffer), 0, LIGHT)?;
                }
                // And a texture no other draw reads, in place of one the last draw read.
                let plain = Some(&self.kinds.textures[0].1);
                let other = made.aliased.as_ref().map(|aliased| &aliased.textures[1]);
                for texture in [other, plain] {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    e.set_fragment_texture(texture, turn as u32)?;
                }
                if turn == 0 {
                    // Draws that write the bytes, between draws that read them.
                    e.set_fragment_buffer(Some(&later.buffer), 0, 1)?;
                    for state in [WRITES, SMALL, WRITES] {
                        e.set_render_pipeline_state(&self.states[form][state])?;
                        e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                        e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    }
                }
                // Read by the state set behind draws of one that reads no texture.
                e.set_render_pipeline_state(&self.states[form][NO_FRAGMENT])?;
                e.set_fragment_texture(Some(&later.textures[1]), turn as u32)?;
                for state in [NO_FRAGMENT, NO_FRAGMENT, SMALL] {
                    e.set_render_pipeline_state(&self.states[form][state])?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                // One no draw read, declared behind a draw.
                if let Some(Aliased { textures, .. }) = &made.aliased {
                    e.use_resource(Resource::Texture(&textures[0]), ResourceUsage::READ)?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                made.later = Some(later);
                "a texture placed over one the last draw read"
            }
            51 if own => {
                // What reads through a pointer, before the pass's colour is declared and after.
                e.set_render_pipeline_state(&self.states[form][REACHES])?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.use_resource(Resource::Texture(&self.color), ResourceUsage::READ)?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                "a declared colour between draws that read through a pointer"
            }
            52 if own => {
                // What the colour's next reader copies of it: all that the draws since the last one
                // rendered, the third through a wider scissor than the first two.
                let plain = &self.kinds.textures[0].1;
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                e.set_scissor_rects(&[rect(side - 1)])?;
                e.set_viewports(&[viewport(1.0, [0.0, 1.0])])?;
                e.set_fragment_texture(Some(&self.color), 0)?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_fragment_texture(Some(plain), 0)?;
                for cut in [side - 1, 0] {
                    e.set_scissor_rect(rect(cut));
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                e.memory_barrier()?;
                e.set_fragment_texture(Some(&self.color), 0)?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_fragment_texture(Some(plain), 0)?;
                "a read of the pass's colour behind draws of a part each"
            }
            53 => {
                // A draw the pass refuses, between two it takes: a depth range no clamp maps.
                e.set_viewports(&[viewport(1.0, [0.0, 1.0])])?;
                e.set_scissor_rects(&[rect(0)])?;
                e.set_depth_clip_mode(DepthClipMode::Clamp)?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_viewport(viewport(1.0, [0.25, 1.5]))?;
                let refused = e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                e.set_viewport(viewport(1.0, [0.0, 1.0]))?;
                e.set_depth_clip_mode(DepthClipMode::Clip)?;
                refused?;
                "a depth range past the clamp's"
            }
            42 => {
                made.over = match made.over.take() {
                    None => Some(self.over(name, turn == 0)),
                    Some(_) => None,
                };
                for _ in 0..2 {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                "a texture over a buffer in an image of its own"
            }
            54 => {
                // Buffers declared written behind draws that settle, while a texture over one
                // holds its bytes in an image of its own, then while none lives.
                let over = made.over.take();
                let (texture, buffer, block) = over.unwrap_or_else(|| self.over(name, turn == 0));
                let plain = &self.kinds.textures[0].1;
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                for texture in [&texture, plain, plain] {
                    e.set_fragment_texture(Some(texture), 0)?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                e.use_resource(Resource::Buffer(&buffer), ResourceUsage::WRITE)?;
                for texture in [plain, &texture, plain] {
                    e.set_fragment_texture(Some(texture), 0)?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                // Then the texture is declared read.
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.use_resource(Resource::Texture(&texture), ResourceUsage::READ)?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                drop((texture, buffer, block));
                "a declared buffer under a texture that holds its bytes"
            }
            55 => {
                // Points one state rasterizes and another does not.
                for state in [SMALL, POINTS, SMALL] {
                    e.set_render_pipeline_state(&self.states[form][state])?;
                    e.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0)?;
                    e.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0)?;
                }
                "points of two states"
            }
            56 => {
                // The pipeline of another raster state, of a state that reads words.
                e.set_render_pipeline_state(&self.states[form][WORDED])?;
                e.set_fragment_texture(Some(&self.worded), 0)?;
                for mode in [
                    TriangleFillMode::Fill,
                    TriangleFillMode::Lines,
                    TriangleFillMode::Fill,
                ] {
                    e.set_triangle_fill_mode(mode)?;
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                e.set_triangle_fill_mode(TriangleFillMode::Fill)?;
                e.set_fragment_texture(Some(&self.kinds.textures[0].1), 0)?;
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                "a texture buffer held as words"
            }
            AHEAD => {
                let indexed = |e: &mut RenderCommandEncoder, buffer| {
                    let (offset, index_type) = (0, IndexType::UInt16);
                    let indices = IndexBuffer {
                        buffer,
                        offset,
                        index_type,
                    };
                    e.draw_indexed_primitives(PrimitiveType::Triangle, 3, indices, 1, 0, 0)
                };
                indexed(e, &self.indices[0])?;
                if let Some((_, buffer, _)) = &made.over {
                    match form {
                        0 => indexed(e, buffer)?,
                        // Declared read alone, by draws that name the bytes nowhere.
                        _ => e.use_resource(Resource::Buffer(buffer), ResourceUsage::READ)?,
                    }
                }
                "indices, or a declaration, of a buffer whose bytes a texture over it holds"
            }
            59 => {
                // Stencil tests, which a pass with no stencil attachment refuses to draw under.
                e.set_depth_stencil_state(Some(&self.tests[2]))?;
                let drawn = e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                e.set_depth_stencil_state(None)?;
                drawn?;
                "a draw under stencil tests"
            }
            60 => {
                // Draws that write a buffer over a texture, once the pass wrote another texture,
                // and between them another command buffer that writes the one under the buffer.
                if made.written.is_none() {
                    let sets = [MADE + 6, MADE + 8].map(|at| self.aliased(at, true, |_| Ok(())));
                    let [ours, theirs] = sets;
                    made.written = Some([ours?, theirs?]);
                }
                let Some([ours, theirs]) = &made.written else {
                    return Ok("nothing");
                };
                e.use_resource(Resource::Texture(&ours.textures[0]), ResourceUsage::WRITE)?;
                e.set_render_pipeline_state(&self.states[form][WRITES])?;
                e.set_fragment_buffer(Some(&theirs.buffer), 0, 1)?;
                for _ in 0..2 {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                let other = self.queue.command_buffer()?;
                let mut o = other.render_command_encoder(&self.pass(form, false))?;
                self.bind(&mut o, &self.states[form])?;
                let under = Resource::Texture(&theirs.textures[0]);
                o.use_resource(under, ResourceUsage::WRITE)?;
                o.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                o.end_encoding();
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_fragment_buffer(Some(&self.words), 0, 1)?;
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                "a write another command buffer encoded under a buffer the draws write"
            }
            61 => {
                // An index buffer over textures, which each draw names in its call alone.
                if made.aliased.is_none() {
                    let aliased = self.aliased(MADE, false, |_| Ok(()))?;
                    let zeros = self.queue.command_buffer()?;
                    let mut blit = zeros.blit_command_encoder()?;
                    blit.fill_buffer(&aliased.buffer, 0..256, 0)?;
                    blit.end_encoding();
                    zeros.commit()?;
                    made.aliased = Some(aliased);
                }
                if let Some(Aliased { buffer, .. }) = &made.aliased {
                    let indices = IndexBuffer {
                        buffer,
                        offset: 0,
                        index_type: IndexType::UInt16,
                    };
                    e.draw_indexed_primitives(PrimitiveType::Triangle, 3, indices, 1, 0, 0)?;
                }
                "a draw of indices that lie over textures"
            }
            62 => {
                if made.aliased.is_none() {
                    made.aliased = Some(self.aliased(MADE, false, |_| Ok(()))?);
                }
                let Some(Aliased {
                    textures,
                    buffer,
                    block,
                }) = &made.aliased
                else {
                    return Ok("nothing");
                };
                let draw = |e: &mut RenderCommandEncoder| {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    made.noted(e);
                    Ok::<(), Error>(())
                };
                draw(e)?;
                e.set_fragment_buffer(Some(buffer), 0, LIGHT)?;
                draw(e)?;
                e.memory_barrier()?;
                draw(e)?;
                draw(e)?;
                e.set_fragment_buffer(Some(&self.blocks[1][0]), 0, LIGHT)?;
                draw(e)?;
                e.use_resource(Resource::Texture(&textures[1]), ResourceUsage::READ)?;
                draw(e)?;
                assert!(e.heap_look_stands_for_test(), "{name}: a draw's look");
                e.use_heap(block.id)?;
                assert!(
                    !e.heap_look_stands_for_test(),
                    "{name}: a draw's look, behind a heap declared"
                );
                draw(e)?;
                "a buffer over textures bound, a barrier, and a texture there and their heap declared"
            }
            63 => {
                // Draws that read a heap's texture and write memory; no texture lies over another any
                // more, and a barrier ends the rendering; then one is placed over the texture read.
                made.drop_made();
                let Aliased {
                    textures: [first, second],
                    buffer,
                    block,
                } = self.aliased(MADE, false, |_| Ok(()))?;
                e.set_render_pipeline_state(&self.states[form][WRITES])?;
                e.use_resource(Resource::Texture(&first), ResourceUsage::READ)?;
                for _ in 0..2 {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                drop((second, buffer));
                assert!(
                    script.is_none() || !self.device.core().heap_ids.any_linked(),
                    "{name}: a texture over another lives"
                );
                e.memory_barrier()?;
                for _ in 0..2 {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                }
                made.aliased = Some(self.overlaid(MADE + 1, false, first, block)?);
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                "a texture placed over one read behind a barrier"
            }
            64 => {
                // A draw that writes the colour one before it sampled, with a buffer over textures
                // bound: its barrier goes behind its look at them.
                if made.aliased.is_none() {
                    made.aliased = Some(self.aliased(MADE, false, |_| Ok(()))?);
                }
                let Some(Aliased { buffer, .. }) = &made.aliased else {
                    return Ok("nothing");
                };
                e.set_fragment_buffer(Some(buffer), 0, LIGHT)?;
                e.set_fragment_texture(Some(&self.color), 0)?;
                e.set_render_pipeline_state(&self.states[form][SAMPLES_ALONE])?;
                e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                e.set_fragment_texture(Some(&self.kinds.textures[0].1), 0)?;
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                for _ in 0..2 {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                    made.noted(e);
                }
                e.set_fragment_buffer(Some(&self.blocks[1][0]), 0, LIGHT)?;
                "a colour written behind a draw that sampled it, over a heap's buffer"
            }
            INTO => {
                // Draws that owe the buffer the target's bytes, or a texture over it, and draws
                // that do not.
                let Some(Into {
                    second,
                    placed,
                    buffer,
                    ..
                }) = &made.into
                else {
                    return Ok("nothing");
                };
                let draws = |e: &mut RenderCommandEncoder| {
                    (0..3).try_for_each(|_| e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                };
                let state = |which: usize| &self.states[form][which];
                draws(e)?;
                e.set_vertex_buffer_offset(place, PLACEMENT)?;
                draws(e)?;
                e.set_vertex_buffer(Some(&self.blocks[0][1 - turn]), place, PLACEMENT)?;
                draws(e)?;
                e.set_fragment_buffer(Some(buffer), 0, LIGHT)?;
                draws(e)?;
                e.set_fragment_buffer(Some(&self.blocks[1][0]), 0, LIGHT)?;
                draws(e)?;
                for buffer in [&self.indices[0], buffer, &self.indices[0]] {
                    let indices = IndexBuffer {
                        buffer,
                        offset: 0,
                        index_type: IndexType::UInt16,
                    };
                    for _ in 0..2 {
                        e.draw_indexed_primitives(PrimitiveType::Triangle, 3, indices, 1, 0, 0)?;
                    }
                }
                // The first stream of the state that fetches its vertices lies there.
                e.set_render_pipeline_state(state(STRIDES))?;
                draws(e)?;
                e.set_vertex_buffer(Some(buffer), 0, 0)?;
                draws(e)?;
                self.streams(e, 0)?;
                e.set_render_pipeline_state(state(SMALL))?;
                draws(e)?;
                // Behind two draws that rasterize nothing and read the buffer.
                e.set_vertex_buffer(Some(buffer), 0, PLACEMENT)?;
                for which in [HIDES, SMALL] {
                    e.set_render_pipeline_state(state(which))?;
                    draws(e)?;
                    e.set_vertex_buffer(Some(&self.blocks[0][0]), 0, PLACEMENT)?;
                }
                // A read through an address, which owes the bytes behind a barrier alone.
                e.set_render_pipeline_state(state(REACHES))?;
                draws(e)?;
                e.memory_barrier()?;
                draws(e)?;
                // Writes of the bytes under the image.
                e.set_render_pipeline_state(state(WRITES))?;
                e.set_fragment_buffer(Some(buffer), 0, 1)?;
                draws(e)?;
                e.set_fragment_buffer(Some(&self.words), 0, 1)?;
                e.set_render_pipeline_state(state(SMALL))?;
                draws(e)?;
                for texture in [second, placed, &self.kinds.textures[0].1] {
                    e.set_fragment_texture(Some(texture), 0)?;
                    draws(e)?;
                    // Behind draws that sample alone, the target's bytes sampled through the other
                    // image, which stands as the target does, or in place, which owes them back.
                    for which in [SAMPLES_ALONE, SMALL] {
                        e.set_render_pipeline_state(state(which))?;
                        draws(e)?;
                    }
                }
                if at + 3 > SCRIPTED {
                    e.use_resource(Resource::Buffer(buffer), ResourceUsage::READ)?;
                    draws(e)?;
                }
                "draws into a texture over a buffer in an image of its own"
            }
            UNDER..DEEP => {
                // Of the buffer the passes render over, or the words where they render elsewhere.
                let into = made.into.as_ref();
                let buffer = into.map_or(&self.words, |into| &into.buffer);
                match script.unwrap_or(what) - UNDER {
                    0 => e.set_vertex_buffer(Some(buffer), 0, PLACEMENT)?,
                    1 => e.set_fragment_buffer(Some(buffer), 0, LIGHT)?,
                    2 => e.set_fragment_buffer(Some(buffer), 0, 1)?,
                    3 => {
                        let second = into.map(|into| &into.second);
                        e.set_fragment_texture(second, turn as u32)?;
                    }
                    4 => {
                        let usage = [ResourceUsage::READ, ResourceUsage::WRITE][turn];
                        e.use_resource(Resource::Buffer(buffer), usage)?;
                    }
                    _ => {
                        let stream = Some(&self.streams[turn][0]);
                        let stride = [16, 8, 0][random.below(3)];
                        e.set_vertex_buffer_with_attribute_stride(stream, 0, stride, 0)?;
                    }
                }
                "a buffer under the target, or a stride"
            }
            DROPPED => {
                made.over = None;
                e.use_resource(Resource::Buffer(&self.words), ResourceUsage::WRITE)?;
                "the texture over a buffer dropped, and a buffer declared"
            }
            DEEP => {
                // What reads the pass's depths or stencils, at the part attached or another, then
                // what does not, then what may write them, by the state of the tests alone.
                let plain = Some(&self.kinds.textures[0].1);
                let part = random.below(PARTS_OF as u64);
                let (state, texture) = match random.below(if form == 0 { 4 } else { 3 }) {
                    0 => (READS_DEPTH, &self.depths[form].views[part]),
                    1 => (READS_DEPTH_EARLY, &self.depths[form].views[part]),
                    2 => (SMALL, &self.depths[form].views[part]),
                    _ => (READS_STENCIL, &self.stencils[part]),
                };
                let stays = [None, self.tests.first()][turn];
                let writes = &self.tests[1 + random.below(if form == 0 { 3 } else { 1 })];
                let state = &self.states[form][state];
                let draw = |e: &mut RenderCommandEncoder| {
                    e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                };
                e.set_depth_stencil_state(stays)?;
                e.set_render_pipeline_state(state)?;
                e.set_vertex_texture(Some(texture), 0)?;
                e.set_fragment_texture(Some(texture), 0)?;
                let read = draw(e);
                // Set back whatever that answers: no other state reads a depth or a stencil so.
                e.set_render_pipeline_state(&self.states[form][SMALL])?;
                e.set_vertex_texture(None, 0)?;
                e.set_fragment_texture(plain, 0)?;
                read?;
                for _ in 0..random.below(3) {
                    draw(e)?;
                }
                e.set_depth_stencil_state(Some(writes))?;
                draw(e)?;
                e.set_depth_stencil_state(stays)?;
                draw(e)?;
                "a read of the pass's depths, then a write of them"
            }
            LEVELS if own => {
                // The same of the pass's colour, with a barrier between or none.
                let part = &self.colors.views[random.below(PARTS_OF as u64)];
                let which = [SMALL, SAMPLES_ALONE, FETCHES, FETCHES_ALONE][random.below(4)];
                for (state, texture) in [
                    (which, part),
                    (SMALL, &self.kinds.textures[0].1),
                    (SMALL, part),
                ] {
                    e.set_render_pipeline_state(&self.states[form][state])?;
                    e.set_fragment_texture(Some(texture), 0)?;
                    let drawn = (0..2)
                        .try_for_each(|_| e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    if turn == 0 {
                        e.memory_barrier()?;
                    }
                    drawn?;
                }
                e.set_fragment_texture(Some(&self.kinds.textures[0].1), 0)?;
                "a read of a level or slice of the pass's colour"
            }
            PART => {
                // Left bound: the draws behind sample it, whatever they are.
                let parts = match own && random.below(2) == 0 {
                    true => &self.colors,
                    false => &self.depths[form],
                };
                let part = &parts.views[random.below(PARTS_OF as u64)];
                e.set_fragment_texture(Some(part), turn as u32)?;
                "a level or slice of what the pass attaches"
            }
            PLACED => {
                // Each place behind each other's, in the same Vulkan buffer and in another, by a
                // direct draw and an indirect one.
                let mut refused = 0;
                for (index_type, offset) in PLACES.into_iter().chain(REFUSED) {
                    for buffer in &self.indices {
                        let indices = IndexBuffer {
                            buffer,
                            offset,
                            index_type,
                        };
                        let triangle = PrimitiveType::Triangle;
                        let direct = e.draw_indexed_primitives(triangle, 3, indices, 1, 0, 0);
                        let first = [0, 36][turn];
                        let arguments = &self.arguments;
                        let indirect =
                            e.draw_indexed_primitives_indirect(triangle, indices, arguments, first);
                        refused += u32::from(direct.is_err()) + u32::from(indirect.is_err());
                    }
                }
                assert_eq!(refused, 12, "{name}: draws whose indices begin within one");
                "indices at each place"
            }
            PATCHED => self.patched(e, (form, turn), made)?,
            READ..=READS => {
                // Behind a draw that settles, the first to read the bytes the image holds.
                self.patch_state(e, (form, PATCHES))?;
                let factors = &self.patches.2;
                let Some((_, held, _)) = &made.over else {
                    return Ok("nothing");
                };
                match script.unwrap_or(what) - READ {
                    0 => {
                        for (factors, offset) in [(factors, 8), (held, 0), (factors, 8)] {
                            e.set_tessellation_factor_buffer(Some(factors), offset, 0)?;
                            (0..2).try_for_each(|_| e.draw_patches(3, 0, 2, None, 1, 0))?;
                        }
                    }
                    1 => {
                        for indices in [None, Some((held, 0)), None] {
                            (0..2).try_for_each(|_| e.draw_patches(3, 0, 2, indices, 1, 0))?;
                        }
                    }
                    _ => {
                        self.patch_state(e, (form, PATCHES_INDEXED))?;
                        for buffer in [&self.indices[0], held, &self.indices[0]] {
                            let indices = PatchIndexBuffers {
                                patches: None,
                                control_points: (buffer, 0),
                            };
                            (0..2)
                                .try_for_each(|_| e.draw_indexed_patches(3, 0, 1, indices, 1, 0))?;
                        }
                    }
                }
                self.bind(e, &self.states[form])?;
                "patches that read a buffer whose bytes a texture over it holds"
            }
            SETS => {
                let all = match script {
                    Some(_) => 0..Scene::SETS,
                    None => {
                        let one = random.below(Scene::SETS as u64);
                        one..one + 1
                    }
                };
                for which in all {
                    let set = self.set(e, which, (turn, form));
                    if script.is_some() {
                        set.unwrap_or_else(|error| panic!("{name}: call {which}: {error}"));
                        for _ in 0..2 {
                            e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)?;
                        }
                    } else {
                        set?;
                    }
                }
                "what no other call sets"
            }
            _ => "nothing",
        })
    }

    /// Sets the state `which` of patches for a pass of `form`, and binds what they read.
    fn patch_state(
        &self,
        e: &mut RenderCommandEncoder,
        (form, which): (usize, usize),
    ) -> Result<(), Error> {
        let (points, tints, factors) = &self.patches;
        e.set_render_pipeline_state(&self.states[form][which])?;
        e.set_vertex_buffer(Some(points), 0, 0)?;
        e.set_vertex_buffer(Some(tints), 0, 1)?;
        e.set_tessellation_factor_scale(1.0);
        e.set_tessellation_factor_buffer(Some(factors), 8, 0)
    }

    /// Draws of patches, each behind another, between which what they read changes, and ones
    /// refused and of nothing. Binds what other draws read again.
    fn patched(
        &self,
        e: &mut RenderCommandEncoder,
        (form, turn): (usize, usize),
        made: &mut Made,
    ) -> Result<&'static str, Error> {
        type Drawn = Result<(), Error>;
        fn thrice(
            e: &mut RenderCommandEncoder,
            draw: impl Fn(&mut RenderCommandEncoder) -> Drawn,
        ) -> Drawn {
            (0..3).try_for_each(|_| draw(e))
        }
        // As a draw that asks all refuses it.
        let refused = |drawn: Drawn, what: &str| match drawn {
            Ok(()) => panic!("{what} is refused"),
            Err(error) => note(|| format!("{what}: {error}")),
        };
        let (points, tints, factors) = &self.patches;
        // Places of two patch indices, 0 and 1.
        let [first, second] = [32, 44].map(|offset| Some((&self.indices[0], offset)));
        let other = Some((&self.indices[1 + turn], 32));
        let plain = |e: &mut RenderCommandEncoder| e.draw_patches(3, 0, 2, None, 1, 0);

        self.patch_state(e, (form, PATCHES))?;
        thrice(e, plain)?;
        for indices in [first, second, other, None] {
            thrice(e, |e| e.draw_patches(3, 0, 2, indices, 1, 0))?;
            thrice(e, |e| {
                e.draw_patches_indirect(3, indices, &self.arguments, 56)
            })?;
        }
        let within = Some((&self.indices[0], 34));
        refused(
            e.draw_patches(3, 0, 2, within, 1, 0),
            "a patch index buffer's place within an index",
        );
        for (count, start, patches, instances) in
            [(4, 0, 2, 1), (3, 1, 1, 1), (3, 0, 0, 1), (3, 0, 2, 0)]
        {
            thrice(e, |e| {
                e.draw_patches(count, start, patches, None, instances, 0)
            })?;
        }
        // The factors, the buffers bound, and what a draw sets of the pass.
        for (offset, stride) in [(0, 0), (8, 0), (8, 8)] {
            e.set_tessellation_factor_buffer(Some(factors), offset, stride)?;
            thrice(e, plain)?;
        }
        for (buffer, offset) in [(points, 24), (tints, 0), (points, 0)] {
            e.set_vertex_buffer(Some(buffer), offset, 0)?;
            thrice(e, plain)?;
        }
        e.set_cull_mode([CullMode::None, CullMode::Back][turn]);
        plain(e)?;
        // No factors, and draws and states that are not of one kind.
        e.set_tessellation_factor_buffer(None, 0, 0)?;
        refused(plain(e), "a draw of patches with no factors");
        e.set_tessellation_factor_buffer(Some(factors), 8, 0)?;
        thrice(e, plain)?;
        let triangle =
            |e: &mut RenderCommandEncoder| e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
        refused(triangle(e), "a triangle of a state of patches");
        e.set_render_pipeline_state(&self.states[form][SMALL])?;
        refused(plain(e), "a patch of a state of triangles");
        thrice(e, triangle)?;
        e.set_render_pipeline_state(&self.states[form][PATCHES])?;
        refused(triangle(e), "a triangle behind triangles");
        thrice(e, plain)?;
        e.set_render_pipeline_state(&self.states[form][SMALL])?;
        refused(plain(e), "a patch behind patches");
        e.set_render_pipeline_state(&self.states[form][PATCHES])?;
        thrice(e, plain)?;
        e.set_render_pipeline_state(&self.states[form][SMALL])?;
        refused(
            e.draw_patches(3, 0, 2, within, 1, 0),
            "a patch of a state of triangles, its patch indices within one",
        );
        // Factors for each instance, and their scale.
        self.patch_state(e, (form, PATCHES_SCALED))?;
        thrice(e, plain)?;
        for scale in [0.0, 1.0, 2.0, -1.0, 1.0] {
            e.set_tessellation_factor_scale(scale);
            thrice(e, |e| e.draw_patches(3, 0, 1, None, 2, 0))?;
        }
        e.set_tessellation_factor_buffer(Some(factors), 8, 7)?;
        refused(plain(e), "factors an odd stride apart");
        // Control points through indices.
        self.patch_state(e, (form, PATCHES_INDEXED))?;
        refused(plain(e), "patches of no indices");
        for (patches, offset) in [(None, 0), (None, 6), (first, 6), (second, 0), (other, 0)] {
            let indices = PatchIndexBuffers {
                patches,
                control_points: (&self.indices[0], offset),
            };
            thrice(e, |e| e.draw_indexed_patches(3, 0, 1, indices, 1, 0))?;
            thrice(e, |e| {
                e.draw_indexed_patches_indirect(3, indices, &self.arguments, 56)
            })?;
        }
        let indices = PatchIndexBuffers {
            patches: None,
            control_points: (&self.indices[0], 1),
        };
        refused(
            e.draw_indexed_patches(3, 0, 1, indices, 1, 0),
            "a control-point index buffer's place within an index",
        );
        // Each buffer a draw of patches reads beside those bound, over textures that alias one
        // another: the draw is the first to name it, behind draws that do not.
        if made.aliased.is_none() {
            made.aliased = Some(self.aliased(MADE, false, |_| Ok(()))?);
        }
        if let Some(Aliased { block, .. }) = &made.aliased {
            let len = (self.device).heap_texture_size_and_align(&heap_texture(false))?;
            let heap = whole(block, len.size);
            let placed = |at, len| self.device.new_heap_buffer(heap, at, len);
            let buffers = [placed(256, 256)?, placed(512, 256)?, placed(768, 256)?];
            // Filled through a buffer of its own, so no command has used the three yet.
            let every = placed(256, 768)?;
            let zeros = self.queue.command_buffer()?;
            let mut blit = zeros.blit_command_encoder()?;
            blit.fill_buffer(&every, 0..768, 0)?;
            blit.end_encoding();
            zeros.commit()?;
            // What the command buffer keeps of them, and in all, behind each draw.
            let noted = |e: &mut RenderCommandEncoder| {
                let ([segment, _], marks) = e.aliases_for_test();
                let kept = e.buffers_kept_for_test();
                let used = buffers.each_ref().map(|buffer| {
                    let place = buffer.object().placement().expect("a buffer of a heap");
                    place.used_since(segment.max(1))
                });
                note(|| format!("{marks} {used:?} {kept}"));
                used
            };
            fn reads<'a>(
                which: usize,
                points: &'a Buffer,
                own: Option<&'a Buffer>,
            ) -> PatchIndexBuffers<'a> {
                let (patches, points) = match which {
                    0 => (None, own.unwrap_or(points)),
                    1 => (own, points),
                    _ => (None, points),
                };
                PatchIndexBuffers {
                    patches: patches.map(|own| (own, 0)),
                    control_points: (points, 0),
                }
            }
            for (which, own) in buffers.iter().enumerate() {
                let of = |own| reads(which, &self.indices[0], own);
                thrice(e, |e| e.draw_indexed_patches(3, 0, 1, of(None), 1, 0))?;
                assert!(!noted(e)[which], "a draw that does not name the buffer");
                if which == 2 {
                    e.set_tessellation_factor_buffer(Some(own), 0, 0)?;
                }
                e.draw_indexed_patches(3, 0, 1, of(Some(own)), 1, 0)?;
                assert!(noted(e)[which], "the draw that names the buffer");
            }
        }
        self.bind(e, &self.states[form])?;
        Ok("draws of patches")
    }

    /// The calls of [`set`](Self::set).
    const SETS: usize = 18;

    /// Call `which` of those no other step makes, or none of such a texture.
    fn set(
        &self,
        e: &mut RenderCommandEncoder,
        which: usize,
        (turn, form): (usize, usize),
    ) -> Result<(), Error> {
        let texture = [&self.kinds.textures[0].1, &self.depths[form].views[turn]][turn];
        let sampler = Some(&self.kinds.samplers[turn]);
        let (buffer, bytes) = (Some(&self.words), [0; 16]);
        // A slot no function names, but for a stream's.
        let slot = 9;
        match which {
            0 => e.set_color_store_action(StoreAction::Store, 0),
            1 => e.set_depth_store_action(StoreAction::Store),
            2 => e.set_stencil_store_action(StoreAction::Store),
            3 => {
                e.set_stencil_front_back_reference_value(turn as u32, 1 - turn as u32);
                Ok(())
            }
            4 => {
                let scopes = [BarrierScope::BUFFERS, BarrierScope::RENDER_TARGETS];
                e.memory_barrier_with_scope(scopes[turn])
            }
            5 => {
                let texture = Resource::Texture(&self.depths[form].texture);
                e.memory_barrier_with_resources(&[Resource::Buffer(&self.words), texture][turn..])
            }
            6 => {
                e.barrier_after_queue_stages();
                Ok(())
            }
            7 => e.update_fence(&self.fence),
            8 => e.set_vertex_texture(Some(texture), 0),
            9 => {
                e.set_vertex_sampler_state(sampler, 0)?;
                e.set_vertex_sampler_state_with_lod_clamps(sampler, 0.0, 1.0, 1)
            }
            10 => {
                e.set_vertex_buffer(Some(&self.streams[turn][0]), 0, 0)?;
                e.set_vertex_buffer_offset_with_attribute_stride(0, 16, 0)
            }
            11 => {
                let stream = [
                    -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
                ];
                e.set_vertex_bytes_with_attribute_stride(&floats(&stream), 16, 0)
            }
            12 => {
                e.set_tessellation_factor_scale(turn as f32);
                e.set_tessellation_factor_buffer(buffer, 0, 0)
            }
            13 => {
                e.set_vertex_visible_function_table(None, slot)?;
                e.set_fragment_visible_function_table(None, slot)
            }
            14 => {
                e.set_mesh_buffer(buffer, 0, slot)?;
                e.set_mesh_buffer_offset(16, slot)?;
                e.set_mesh_bytes(&bytes, slot)?;
                e.set_mesh_texture(Some(texture), slot)?;
                e.set_mesh_sampler_state(sampler, slot)?;
                e.set_mesh_sampler_state_with_lod_clamps(sampler, 0.0, 1.0, slot)
            }
            // These ask more of every draw to the pass's end, so they come last.
            16 => {
                let of = Resource::Texture(&self.depths[form].views[turn]);
                e.use_resource(of, ResourceUsage::READ)
            }
            17 => {
                let mut kinds = self.kinds.textures.iter();
                let alias = kinds.find(|(kind, ..)| *kind == "a storage alias");
                let of = Resource::Texture(&alias.expect("the kind").1);
                e.use_resource(of, ResourceUsage::WRITE)
            }
            _ => {
                e.set_object_buffer(buffer, 0, slot)?;
                e.set_object_buffer_offset(16, slot)?;
                e.set_object_bytes(&bytes, slot)?;
                e.set_object_texture(Some(texture), slot)?;
                e.set_object_sampler_state(sampler, slot)?;
                e.set_object_sampler_state_with_lod_clamps(sampler, 0.0, 1.0, slot)?;
                e.set_object_threadgroup_memory_length(16 << turn, slot)
            }
        }
    }

    /// A texture in an image of its own over a buffer, a Managed one where `managed` and the device
    /// has such, with the buffer and its block.
    fn over(&self, name: &str, managed: bool) -> (Texture, Buffer, Block) {
        let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
        let managed = managed && !self.device.has_unified_memory();
        let (block, buffer, texture) = copied_at(name, &self.device, (usage, managed), MADE + 2);
        let mut taken = lock(&self.taken);
        taken.0.push(block.clone());
        taken.1.extend(buffer.held().1.cloned());
        drop(taken);
        (texture, buffer, block)
    }

    /// What passes of the size of the others render into, over a Shared buffer.
    fn into(&self, name: &str) -> Into {
        let ok = |error: Error| -> ! { panic!("{name}: {error}") };
        let block = (self.device.take_block(MemoryClass::Shared, 1)).unwrap_or_else(|e| ok(e));
        lock(&self.taken).0.push(block.clone());
        let len = copies::LEN;
        let buffer = (self.device.new_buffer(block.id, 0, len, Some(0))).unwrap_or_else(|e| ok(e));
        let over = |index, pitch| {
            let format = PixelFormat::RGBA8Unorm;
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            (buffer.new_texture(&d, Some(MADE + index), 0, pitch)).unwrap_or_else(|e| ok(e))
        };
        let copied = |index| {
            let texture = over(index, copies::pitch(&self.device));
            assert!(
                texture.copied_over().is_some(),
                "{name}: an image of its own"
            );
            texture
        };
        Into {
            target: copied(10),
            second: copied(11),
            placed: over(12, copies::own_pitch(&self.device)),
            buffer: buffer.clone(),
            _block: block,
        }
    }

    /// [`Aliased`], its textures at `index` and the next, `between` run between their makes.
    fn aliased(
        &self,
        index: u32,
        written: bool,
        between: impl FnOnce(&Texture) -> Result<(), Error>,
    ) -> Result<Aliased, Error> {
        let d = heap_texture(written);
        let len = self.device.heap_texture_size_and_align(&d)?.size;
        let block = self.device.take_block(MemoryClass::Private, len)?;
        lock(&self.taken).0.push(block.clone());
        let first = (self.device).new_heap_texture(&d, Some(index), whole(&block, len), 0)?;
        between(&first)?;
        self.overlaid(index + 1, written, first, block)
    }

    /// [`Aliased`] of the texture `first`, alone in `block`, the second at `index`.
    fn overlaid(
        &self,
        index: u32,
        written: bool,
        first: Texture,
        block: Block,
    ) -> Result<Aliased, Error> {
        let d = heap_texture(written);
        let heap = whole(&block, self.device.heap_texture_size_and_align(&d)?.size);
        let second = (self.device).new_heap_texture(&d, Some(index), heap, 0)?;
        Ok(Aliased {
            textures: [first, second],
            buffer: self.device.new_heap_buffer(heap, 0, 256)?,
            block,
        })
    }

    /// One draw of `encoder`, or, where `runs`, an execution, whose commands go to the driver.
    fn draw(
        &self,
        encoder: &mut RenderCommandEncoder,
        random: &mut Random,
        runs: bool,
    ) -> Result<&'static str, Error> {
        let triangle = PrimitiveType::Triangle;
        // Half the draws' indices lie where the most do, and some where a draw refuses them.
        let places = [&PLACES[..], &REFUSED].concat();
        let place = places.get(random.below(2 * places.len() as u64));
        let (index_type, offset) = *place.unwrap_or(&PLACES[0]);
        let indices = IndexBuffer {
            buffer: &self.indices[random.below(3)],
            offset,
            index_type,
        };
        let base = random.below(2) as u32;
        Ok(match random.below(24) {
            0..=14 => {
                encoder.draw_indexed_primitives(triangle, 3, indices, 1, 0, base)?;
                "an indexed draw"
            }
            15 | 16 => {
                encoder.draw_primitives(triangle, 0, 3, 1 + base, base)?;
                "a draw"
            }
            17 => {
                let arguments = &self.arguments;
                let first = [0, 36][random.below(2)];
                encoder.draw_indexed_primitives_indirect(triangle, indices, arguments, first)?;
                "an indexed indirect draw"
            }
            18 => {
                encoder.draw_primitives_indirect(triangle, &self.arguments, 20)?;
                "an indirect draw"
            }
            19 => {
                let strip = PrimitiveType::TriangleStrip;
                encoder.draw_indexed_primitives(strip, 3, indices, 1, 0, 0)?;
                "a strip"
            }
            20 => {
                encoder.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0)?;
                "points"
            }
            21 => {
                encoder.draw_primitives(PrimitiveType::Line, 0, 2, 1, 0)?;
                "a line"
            }
            22 => {
                encoder.draw_primitives(triangle, 0, 3 * base, 1 - base, 0)?;
                "a draw of nothing"
            }
            _ => {
                if let Some(commands) = self.commands.as_ref().filter(|_| runs) {
                    let which = base as usize;
                    encoder.execute_commands_in_buffer(&commands[which], 0..2)?;
                    self.executed[which].fetch_add(1, Ordering::Relaxed);
                }
                "an execution"
            }
        })
    }
}

/// The encoders compared: each one's number, seed and script. The random ones come first.
fn encoders() -> impl Iterator<Item = (u64, u64, Option<usize>)> {
    (0..ENCODERS + 2 * SCRIPTS.len() as u64).map(|encoder| {
        let script = (encoder.checked_sub(ENCODERS)).map(|at| SCRIPTS[at as usize / 2]);
        (encoder, SEED ^ encoder << 32, script)
    })
}

#[test]
fn every_device_records_a_draw_after_another_as_one_that_asks_everything() {
    of_devices_made_in(|| {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, device);
            let (mut commands, mut again) = (0, 0);
            for (encoder, seed, script) in encoders() {
                // The first makes what a first use makes: pipelines, views, the blocks of the ring.
                let [_, (asked, none), (drawn, some)] =
                    [true, true, false].map(|ask| scene.encode(name, seed, (ask, None), script));
                assert_eq!(none, 0, "{name}: draws that ask everything");
                assert!(
                    script != Some(PATCHED) || some > 200,
                    "{name}: {some} short draws of patches alone"
                );
                let differs =
                    (0..asked.len().max(drawn.len())).find(|&at| asked.get(at) != drawn.get(at));
                if let Some(at) = differs {
                    let before = asked[at.saturating_sub(24)..at].join("\n");
                    panic!(
                        "{name}: encoder {encoder}, {script:?}, line {at}\n{before}\nasked: {:?}\ndrawn: {:?}",
                        asked.get(at),
                        drawn.get(at)
                    );
                }
                commands += drawn.len();
                again += some;
            }
            println!(
                "{name}: {commands} lines of {ENCODERS} encoders and the scripted ones alike, {again} \
                 draws recorded through what the last one left"
            );
            assert!(again > 10 * ENCODERS, "{name}: {again} short draws alone");
            let executed = scene
                .executed
                .each_ref()
                .map(|of| of.load(Ordering::Relaxed));
            println!("{name}: {executed:?} executions, with the encoder's buffers and their own");
            assert!(
                scene.commands.is_none() || !executed.contains(&0),
                "{name}: {executed:?}"
            );
            // Nor would the encoders be alike with either of what has a draw ask again left out.
            for left in [Unsettles::Draw, Unsettles::Interrupt] {
                let differs = encoders().any(|(_, seed, script)| {
                    let [(asked, _), (drawn, _)] = [true, false]
                        .map(|ask| scene.encode(name, seed, (ask, Some(left)), script));
                    asked != drawn
                });
                assert!(differs, "{name}: {left:?} left out, and no encoder tells");
            }
        });
    });
}

/// The steps make every call an encoder has, but for these: a call an encoder gains is made between
/// draws too, or stands here with why it leaves the next draw nothing to ask.
#[test]
fn the_calls_between_draws_are_every_call_an_encoder_has() {
    // These record through `RenderCommandEncoder::draw`, as an execution does, which has the draw
    // behind them ask all.
    let draws = [
        "draw_mesh_threadgroups",
        "draw_mesh_threadgroups_indirect",
        "draw_mesh_threads",
        "execute_commands_in_buffer_with_range",
    ];
    // The one makes an encoder of its own, whose first draw asks all, and the other reads alone.
    let others = ["continue_in", "pass_kept_whole"];
    let steps = include_str!("drawn_again.rs");
    let sources = [
        include_str!("../render_encoder.rs"),
        include_str!("../render_encoder/mesh_commands.rs"),
        include_str!("../render_encoder/pass_cut.rs"),
    ];
    let mut calls = 0;
    for source in sources {
        for of_encoder in source.split("\nimpl RenderCommandEncoder {\n").skip(1) {
            let body = of_encoder.split("\n}").next().expect("the block's end");
            for call in body.split("\n    pub fn ").skip(1) {
                let name = call.split(['(', '<']).next().expect("a name");
                calls += 1;
                let made = steps.contains(&format!(".{name}("));
                let left = draws.contains(&name) || others.contains(&name);
                assert!(
                    made != left,
                    "{name}: made between draws {made}, left out {left}"
                );
            }
        }
    }
    assert!(calls > 60, "{calls} calls found");
}

/// A buffer put at a slot its draws write counts as written ([`CommandBuffer::wrote_block`]) behind
/// the next draw, and not before: that draw takes no other's facts for it.
///
/// [`CommandBuffer::wrote_block`]: crate::CommandBuffer::wrote_block
#[test]
fn every_device_counts_a_buffer_put_at_a_slot_drawn_to_as_written() {
    of_devices_made_in(|| {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, device);
            let triangle = |encoder: &mut RenderCommandEncoder| {
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
            };
            for (form, states) in scene.states.iter().enumerate() {
                let calls = |encoder: &mut RenderCommandEncoder, draws: bool| {
                    scene.bind(encoder, states)?;
                    encoder.set_render_pipeline_state(&states[WRITES])?;
                    triangle(encoder)?;
                    triangle(encoder)?;
                    encoder.set_fragment_buffer(Some(&scene.alone), 0, 1)?;
                    match draws {
                        true => triangle(encoder),
                        false => Ok(()),
                    }
                };
                let written = [false, true].map(|draws| {
                    let command_buffer = scene.queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer
                        .render_command_encoder(&scene.pass(form, false)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                    calls(&mut encoder, draws).unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                    let written = command_buffer.wrote_block(scene.alone.held().0.memory.id);
                    ran(name, &command_buffer);
                    written
                });
                assert_eq!(written, [false, true], "{name}: form {form}");
            }
        });
    });
}

/// Two recordings of the same calls are alike whether the memory the first one's steps took comes
/// back at once or while the next would have begun.
#[test]
fn every_device_records_alike_however_late_the_last_recording_s_memory_comes_back() {
    of_devices_made_in(|| {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, device);
            for form in 0..2 {
                let recorded = |late| {
                    scene.late.store(late, Ordering::Relaxed);
                    let (lines, _) = scene.encode(name, form << 32, (false, None), Some(AHEAD));
                    lines
                };
                // The first makes what a first use makes.
                recorded(false);
                for late in [false, true] {
                    let [first, second] = [recorded(late), recorded(false)];
                    let differs =
                        (first.iter().zip(&second)).find(|(first, second)| first != second);
                    assert_eq!(differs, None, "{name}: form {form}, late {late}");
                    assert_eq!(
                        first.len(),
                        second.len(),
                        "{name}: form {form}, late {late}"
                    );
                }
            }
            println!("{name}: alike, the memory back at once and late");
        });
    });
}

/// A draw behind another asks no more where a texture with a swizzle is bound, nor where a texture
/// that asks more of a draw is at a slot that the state does not name; at one it names, it does.
#[test]
fn every_device_draws_again_past_a_swizzle_and_a_texture_no_function_reads() {
    of_devices_made_in(|| {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, device);
            let of = |kind| {
                let mut kinds = scene.kinds.textures.iter();
                &kinds.find(|held| held.0 == kind).expect("the kind").1
            };
            let ok = |done: Result<(), Error>| done.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Where the device makes no image with the alias's storage usage (`texture::plan`), the
            // texture has no alias and asks no more of a draw than an ordinary one.
            let alias = of("a storage alias").alias().is_some();
            // The texture bound at a slot, with another state, and the draws it leaves short.
            for (kind, slot, short) in [
                ("white", 0, 2),
                ("a swizzle", 0, 2),
                ("a swizzle a shader may write", 0, 2),
                ("a storage alias", 2, 2),
                ("a storage alias", 0, 2 - u64::from(alias)),
            ] {
                let command_buffer = scene.queue.command_buffer().expect("a command buffer");
                let mut e = (command_buffer.render_command_encoder(&scene.pass(1, false)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(scene.bind(&mut e, &scene.states[1]));
                for _ in 0..2 {
                    ok(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                ok(e.set_fragment_texture(Some(of(kind)), slot));
                ok(e.set_render_pipeline_state(&scene.states[1][BLENDED]));
                ok(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                e.end_encoding();
                let again = command_buffer.draws_again_for_test();
                ran(name, &command_buffer);
                assert_eq!(again, short, "{name}: {kind} at slot {slot}: short draws");
            }
        });
    });
}
