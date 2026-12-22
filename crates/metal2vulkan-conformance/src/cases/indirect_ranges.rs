//! What an execution of an indirect command buffer over a range **the GPU wrote** draws
//! (`executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`).
//!
//! The range is read when the execution runs, not when it is encoded, so each row writes it on the
//! GPU in the execution's own command buffer, over a stale range the host wrote first that would
//! draw every command: a side that read the range before the GPU wrote it draws all eight. The
//! commands are the one shape both sides build ([`EncodedRange`]): triangle draws that inherit the
//! pipeline state and bind their own buffers, encoded by an owned fixture's kernel through the
//! buffer's `gpuResourceID` where no row below says otherwise. Command `i` draws rows `2i` and
//! `2i + 1` of an 8 by 16 `RGBA32Uint` target, so the target names exactly which commands drew:
//!
//! - indexed draws (`MTLIndirectCommandTypeDrawIndexed`) of `icb_merged_indexed`'s
//!   `icb_indexed_16`, each texel its mark, the provoking vertex's `vid`, its `iid` and its tint;
//! - plain draws (`MTLIndirectCommandTypeDraw`) of `icb_merged_draws`'s `icb_merged_triangles`,
//!   each command six vertices from vertex `6i`, one instance for an even command and two drawn
//!   over each other for an odd one, from base instance `i`, each texel its mark, the provoking
//!   vertex's `vid`, its `iid` and the base instance;
//! - patch draws (`MTLIndirectCommandTypeDrawPatches`) of `icb_merged_patches`, each command one
//!   quad patch of one control point from patch `i`, with no patch index buffer, its factors a
//!   record of level 1, one instance for an even command and two drawn over each other for an odd
//!   one, from base instance `i`, the patch a rectangle over the command's rows, each texel its
//!   mark, the patch index, its `iid` and the base instance;
//! - indexed patch draws (`MTLIndirectCommandTypeDrawIndexedPatches`) of `icb_merged_ipatches`,
//!   each command one quad patch of four control points from patch `i`, read through a
//!   `PerPatchControlPoint` layout under the `UInt16` control-point index type: the points are
//!   stored out of order and the indices name each corner, so a patch drawn over its rectangle
//!   read its indices; with no patch index buffer, its factors a record of level 1, instances and
//!   base instances as the patch draws', each texel its mark, the patch index, its `iid` and the
//!   base instance.
//!
//! | Row | The draws | The range, and what writes it |
//! |---|---|---|
//! | [`AT_ZERO`] | indexed | commands 0 to 2, a blit's copy before the pass |
//! | [`PAST_ZERO`] | indexed | commands 5 and 6, a blit's copy before the pass |
//! | [`DRAWN`] | indexed | commands 2 to 5, an earlier draw of the same pass, behind a memory barrier |
//! | [`PLAIN`] | plain | commands 1 to 5, a blit's copy before the pass |
//! | [`PATCHES`] | patches | commands 1 to 5, a blit's copy before the pass |
//! | [`INDEXED_PATCHES`] | indexed patches | commands 1 to 5, a blit's copy before the pass |
//!
//! Nine rows execute commands the GPU copied after the kernel encoded them, each over the range a
//! blit writes, which holds the commands copied and, where they lie beside the copies, one the copy
//! left alone, so a copy that landed elsewhere, or carried other state than the command's own,
//! draws other rows or other words:
//!
//! | Row | The draws | The copies |
//! |---|---|---|
//! | [`BLIT_COPIES`], [`BLIT_COPIES_PLAIN`], [`BLIT_COPIES_INDEXED_PATCHES`] | indexed, plain, indexed patches | `copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:` of commands 1 to 5 to a second buffer's 2 to 6; the range runs its 3 to 5 |
//! | [`BLIT_COPIES_WITHIN`] | indexed | the same call of commands 0 to 2 to the buffer's own 5 to 7; the range runs 4 to 7 |
//! | [`BLIT_COPIES_UP`], [`BLIT_COPIES_DOWN`] | indexed | the same call of six commands onto commands it reads, from 0 to 1 and from 2 to 0, each command copied as it stood before the copy; the range runs all eight |
//! | [`KERNEL_COPIES`], [`KERNEL_COPIES_PLAIN`] | indexed, plain | `COPIER`'s kernel (`render_command::copy_command`) of four commands to a second buffer, in another order; the range runs commands of the second buffer copied and not |
//! | [`VERTEX_COPIES`] | indexed | the same copies by `COPIER`'s vertex function |
//!
//! Three more rows make copies whose commands are counted down from each buffer's last, which the
//! function finds by `command_buffer::size()`, so a size other than the buffer's eight commands
//! copies other commands, or none ([`SIZED_COPIER`]):
//!
//! | Row | The draws | The copies |
//! |---|---|---|
//! | [`KERNEL_SIZES`] | indexed | by a kernel that reads the command buffers through a `device` argument buffer |
//! | [`KERNEL_SIZES_CONSTANT`] | indexed | by a kernel that reads them through a `constant` one |
//! | [`VERTEX_SIZES`] | indexed | by a vertex function that reads them as the first |
//!
//! Four rows execute commands that inherit the encoder's buffers (`inheritBuffers`), each over the
//! commands 1 to 5 a blit's range names. The encoder binds one mark and one tint, neither the
//! first of its buffer, so every command draws with the same two words, and the texel's vertex
//! and base instance say which command drew it:
//!
//! | Row | The draws | What the commands bind |
//! |---|---|---|
//! | [`INHERIT`] | plain draws of `icb_inherited_draws`, whose vertex function reads its position through a vertex descriptor | nothing, under bind counts of 0 |
//! | [`INHERIT_INDEXED`] | the same functions' indexed draws | nothing, under bind counts of 0 |
//! | [`INHERIT_OVER_OWN`] | indexed | buffers of their own, which the execution reads none of |
//! | [`INHERIT_INDEXED_PATCHES`] | indexed patches | buffers of their own, which the execution reads none of |
//!
//! Six rows execute commands the CPU encoded (`indirectRenderCommandAtIndex:`) before the command
//! buffer was made, the same draws the kernels encode:
//!
//! | Row | The draws | What encodes them |
//! |---|---|---|
//! | [`CPU`], [`CPU_PLAIN`], [`CPU_PATCHES`], [`CPU_INDEXED_PATCHES`] | indexed, plain, patches, indexed patches | the CPU alone; the range runs commands 1 to 5 |
//! | [`CPU_RESETS`] | indexed | the CPU, which then resets command 2 (`reset`) and commands 4 to 6 (`resetWithRange:`) and encodes command 5 again; the range runs all eight |
//! | [`CPU_BUFFERS`] | indexed draws of `icb_inherited_draws` | the CPU the buffers, and the kernel, in the command buffer, the draws, so each command holds what both wrote |
//!
//! Every row is bounded by construction: eight commands of two triangles each (an odd plain or
//! patch command's two instances, four; a quad patch of level 1 is two triangles), one target of
//! 8 by 16, one kernel thread a command, and no function holds a loop.

use super::indirect_commands::{fixture_inputs, shaders_of};
use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, EncodedRange, Failure, Input, MetalSource, RangeWrite};
use crate::case::{CommandCopier, CommandCopies, Handle, HostCall, InheritedBuffer};
use crate::case::{Side, TARGET_TEXEL};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::indirect_commands::RenderCommandStep;
use crate::recording::ShaderRef;
use crate::render::VertexStride;
use crate::render::{TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan::metal::{
    IndexType, IndirectCommandType, PixelFormat, PrimitiveType, TessellationControlPointIndexType,
    VertexFormat, VertexStepFunction,
};

/// The owned fixture whose rasterization-disabled vertex function writes
/// `params[0] * (vid + 1) + params[1]` to `out[vid]` (instance 0): the earlier draw that writes
/// [`DRAWN`]'s range.
const WRITER: &str = "icb_render_replay_template";

/// The commands the buffer holds.
const COMMANDS: u32 = 8;

/// The target's extent: each command's two rows.
const SIZE: [u32; 2] = [8, 2 * COMMANDS];

/// The offset of the range in its buffer: past a first range-sized word pair, so a side that
/// read the range at offset 0 reads the filler.
const OFFSET: u64 = 8;

/// The words the range buffer holds before the GPU writes the range: a filler pair, then a stale
/// range of every command.
const STALE: [u32; 4] = [0xeeee_eeee, 0xeeee_eeee, 0, COMMANDS];

/// Each command's mark and tint: `MARK + i` and `TINT + i`.
const MARK: u32 = 0x100;
const TINT: u32 = 0x200;

/// The rows.
pub const AT_ZERO: &str = "indirect-range-gpu-written-at-zero";
pub const PAST_ZERO: &str = "indirect-range-gpu-written-past-zero";
pub const DRAWN: &str = "indirect-range-written-by-an-earlier-draw";
pub const PLAIN: &str = "indirect-range-gpu-written-plain-draws";
pub const PATCHES: &str = "indirect-range-gpu-written-patch-draws";
pub const INDEXED_PATCHES: &str = "indirect-range-gpu-written-indexed-patch-draws";

/// The rows that execute copied commands.
pub const BLIT_COPIES: &str = "indirect-commands-copied-by-a-blit";
pub const BLIT_COPIES_PLAIN: &str = "indirect-commands-copied-by-a-blit-plain-draws";
pub const BLIT_COPIES_INDEXED_PATCHES: &str =
    "indirect-commands-copied-by-a-blit-indexed-patch-draws";
pub const BLIT_COPIES_WITHIN: &str = "indirect-commands-copied-by-a-blit-within-a-buffer";
pub const BLIT_COPIES_UP: &str = "indirect-commands-copied-by-a-blit-up-over-their-source";
pub const BLIT_COPIES_DOWN: &str = "indirect-commands-copied-by-a-blit-down-over-their-source";
pub const KERNEL_COPIES: &str = "indirect-commands-copied-by-a-kernel";
pub const KERNEL_COPIES_PLAIN: &str = "indirect-commands-copied-by-a-kernel-plain-draws";
pub const VERTEX_COPIES: &str = "indirect-commands-copied-by-a-vertex-function";

/// The rows whose commands inherit the encoder's buffers.
pub const INHERIT: &str = "indirect-commands-inherit-buffers";
pub const INHERIT_INDEXED: &str = "indirect-commands-inherit-buffers-indexed-draws";
pub const INHERIT_OVER_OWN: &str = "indirect-commands-inherit-buffers-over-their-own";
pub const INHERIT_INDEXED_PATCHES: &str = "indirect-commands-inherit-buffers-indexed-patch-draws";

/// The rows whose commands the CPU encodes.
pub const CPU: &str = "indirect-commands-encoded-by-the-cpu";
pub const CPU_PLAIN: &str = "indirect-commands-encoded-by-the-cpu-plain-draws";
pub const CPU_PATCHES: &str = "indirect-commands-encoded-by-the-cpu-patch-draws";
pub const CPU_INDEXED_PATCHES: &str = "indirect-commands-encoded-by-the-cpu-indexed-patch-draws";
pub const CPU_RESETS: &str = "indirect-commands-encoded-by-the-cpu-reset-and-encoded-again";
pub const CPU_BUFFERS: &str = "indirect-commands-encoded-by-the-cpu-and-a-kernel";

/// What encodes a row's commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    /// The fixture's kernel alone.
    Kernel,
    /// The CPU alone.
    Cpu,
    /// The CPU alone, which then resets command 2, resets commands 4 to 6 and encodes command 5
    /// again.
    CpuThenResets,
    /// The CPU each command's buffers, then the kernel each command's draw.
    CpuBuffers,
}

/// The command whose mark the encoder binds for commands that inherit its buffers, and the one
/// whose tint.
const INHERITED: [u32; 2] = [3, 5];

/// The owned fixture whose shaders copy commands.
const COPIER: &str = "icb_command_copies";

pub const KERNEL_SIZES: &str = "indirect-commands-copied-by-a-kernel-from-the-size";
pub const KERNEL_SIZES_CONSTANT: &str =
    "indirect-commands-copied-by-a-kernel-from-the-size-constant-arguments";
pub const VERTEX_SIZES: &str = "indirect-commands-copied-by-a-vertex-function-from-the-size";

/// The owned fixture whose shaders copy commands counted down from each buffer's last.
const SIZED_COPIER: &str = "icb_command_buffer_size";

/// The fixture that holds `function`, a shader that copies commands.
fn copier_of(function: &str) -> &'static str {
    match function {
        "icb_copies_render" | "icb_copies_render_vertex" => COPIER,
        _ => SIZED_COPIER,
    }
}

/// The copies the fixture's shaders make: each the destination's command, then the source's.
const COPIES: [[u32; 2]; 4] = [[4, 0], [1, 6], [2, 3], [6, 1]];

/// How a row's commands are copied before their execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Copied {
    /// A blit's copy of `count` commands from `first`, to `to` and up of the buffer itself
    /// (`within`) or of a second one.
    Blit {
        within: bool,
        first: u32,
        count: u32,
        to: u32,
    },
    /// [`COPIES`] into a second buffer, by the named function of [`COPIER`] or of
    /// [`SIZED_COPIER`], which counts each copy's commands down from the buffers' last.
    Kernel(&'static str),
    Vertex(&'static str),
}

/// Vertex buffer 2 steps per vertex, 8 bytes a vertex: the inherited draws' positions, at
/// [`CORNER`]'s attribute.
const POSITIONS: [VertexBufferLayout; 1] = [VertexBufferLayout {
    index: 2,
    stride: VertexStride::Bytes(8),
    step: VertexStepFunction::PerVertex,
    rate: 1,
}];

/// The indexed patches' control point: a `float2` at attribute 0 of vertex buffer 2.
const CORNER: [VertexAttribute; 1] = [VertexAttribute::new(0, VertexFormat::Float2, 0, 2)];

/// Vertex buffer 2 steps per patch control point, 8 bytes a point.
const CORNERS: [VertexBufferLayout; 1] = [VertexBufferLayout {
    index: 2,
    stride: VertexStride::Bytes(8),
    step: VertexStepFunction::PerPatchControlPoint,
    rate: 1,
}];

/// Where the indexed patches store corner `j` of a patch among its four points: the indices
/// put them back in order (point `4i + PLACES[j]` is corner `j` of patch `i`).
const PLACES: [u32; 4] = [2, 0, 3, 1];

/// The draws a row's commands make.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Draws {
    /// `icb_merged_indexed`'s indexed draws of 16-bit indices.
    Indexed,
    /// `icb_merged_draws`'s plain draws.
    Plain,
    /// `icb_merged_patches`'s patch draws.
    Patches,
    /// `icb_merged_ipatches`'s indexed patch draws of 16-bit control-point indices.
    IndexedPatches,
    /// `icb_inherited_draws`'s plain draws, whose commands bind nothing.
    Inherited,
    /// `icb_inherited_draws`'s indexed draws of 16-bit indices, whose commands bind nothing.
    InheritedIndexed,
}

impl Draws {
    /// The owned fixture whose kernel encodes the commands and whose functions they draw with.
    fn fixture(self) -> &'static str {
        match self {
            Draws::Indexed => "icb_merged_indexed",
            Draws::Plain => "icb_merged_draws",
            Draws::Patches => "icb_merged_patches",
            Draws::IndexedPatches => "icb_merged_ipatches",
            Draws::Inherited | Draws::InheritedIndexed => "icb_inherited_draws",
        }
    }

    /// The kernel that encodes command `tid`, and the state's vertex and fragment functions.
    fn functions(self) -> [&'static str; 3] {
        match self {
            Draws::Indexed => [
                "icb_indexed_16",
                "icb_indexed_vertex",
                "icb_indexed_fragment",
            ],
            Draws::Plain => [
                "icb_merged_triangles",
                "icb_merged_vertex",
                "icb_merged_fragment",
            ],
            Draws::Patches => [
                "icb_merged_patches",
                "icb_merged_patch_vertex",
                "icb_merged_patch_fragment",
            ],
            Draws::IndexedPatches => [
                "icb_merged_ipatches",
                "icb_merged_ipatch_vertex",
                "icb_merged_ipatch_fragment",
            ],
            Draws::Inherited => [
                "icb_inherited_plain",
                "icb_inherited_vertex",
                "icb_inherited_fragment",
            ],
            Draws::InheritedIndexed => [
                "icb_inherited_indexed",
                "icb_inherited_vertex",
                "icb_inherited_fragment",
            ],
        }
    }

    /// The buffer's `commandTypes`.
    fn command_types(self) -> IndirectCommandType {
        match self {
            Draws::Indexed | Draws::InheritedIndexed => IndirectCommandType::DRAW_INDEXED,
            Draws::Plain | Draws::Inherited => IndirectCommandType::DRAW,
            Draws::Patches => IndirectCommandType::DRAW_PATCHES,
            Draws::IndexedPatches => IndirectCommandType::DRAW_INDEXED_PATCHES,
        }
    }

    /// `maxVertexBufferBindCount` and `maxFragmentBufferBindCount`: the vertex function's three
    /// buffers, and the indexed fragment function's tint.
    fn bind_counts(self) -> [u32; 2] {
        match self {
            Draws::Indexed => [3, 1],
            Draws::Plain | Draws::Patches | Draws::IndexedPatches => [3, 0],
            Draws::Inherited | Draws::InheritedIndexed => [0, 0],
        }
    }

    /// The buffers the encoder binds for commands that inherit them, of the kernel's `buffers`:
    /// the mark of command `INHERITED[0]`, the frame, the positions, and, where the fragment
    /// function reads one, the tint of command `INHERITED[1]`.
    fn inherited(self, buffers: &[Handle]) -> Vec<InheritedBuffer> {
        let [mark, tint] = INHERITED.map(|command| 4 * u64::from(command));
        let bound = |fragment, at: usize, offset, index| InheritedBuffer {
            fragment,
            buffer: buffers[at],
            offset,
            index,
        };
        let mut inherited = vec![
            bound(false, 1, mark, 0),
            bound(false, 2, 0, 1),
            bound(false, 3, 0, 2),
        ];
        if let Draws::Indexed | Draws::Inherited | Draws::InheritedIndexed = self {
            inherited.push(bound(true, 4, tint, 0));
        }
        inherited
    }

    /// The calls that encode command `i` on the CPU, of the kernel's `buffers`: the buffers the
    /// kernel's thread `i` binds and, where `draws`, its draw.
    fn host_steps(self, buffers: &[Handle], i: u32, draws: bool) -> Vec<RenderCommandStep> {
        let vertex = |at: usize, offset, index| RenderCommandStep::VertexBuffer {
            buffer: buffers[at],
            offset,
            index,
        };
        let own = 4 * u64::from(i);
        let mut steps = vec![vertex(1, own, 0), vertex(2, 0, 1), vertex(3, 0, 2)];
        if let Draws::Indexed | Draws::Inherited | Draws::InheritedIndexed = self {
            steps.push(RenderCommandStep::FragmentBuffer {
                buffer: buffers[4],
                offset: own,
                index: 0,
            });
        }
        let draw = match self {
            Draws::Indexed | Draws::InheritedIndexed => RenderCommandStep::DrawIndexed {
                primitive: PrimitiveType::Triangle,
                count: 6,
                index_type: IndexType::UInt16,
                indices: buffers[5],
                offset: 12 * u64::from(i % 2),
                instances: 1,
                base_vertex: 4 * i as i32,
                base_instance: i,
            },
            Draws::Plain | Draws::Inherited => RenderCommandStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 6 * i,
                count: 6,
                instances: 1 + i % 2,
                base_instance: i,
            },
            Draws::Patches => RenderCommandStep::DrawPatches {
                control_points: 1,
                first: i,
                count: 1,
                patch_indices: None,
                patch_index_offset: 0,
                instances: 1 + i % 2,
                base_instance: i,
                factors: buffers[4],
                factor_offset: 0,
                factor_instance_stride: 0,
            },
            Draws::IndexedPatches => RenderCommandStep::DrawIndexedPatches {
                control_points: 4,
                first: i,
                count: 1,
                patch_indices: None,
                patch_index_offset: 0,
                control_point_indices: buffers[4],
                control_point_index_offset: 0,
                instances: 1 + i % 2,
                base_instance: i,
                factors: buffers[5],
                factor_offset: 0,
                factor_instance_stride: 0,
            },
        };
        steps.extend(draws.then_some(draw));
        steps
    }

    /// The kernel's buffers 1 and up, by name, and how many of them, from the second, the
    /// commands read through their bindings.
    ///
    /// Indexed: each command's draw (first index, index count, instances, base vertex, base
    /// instance), the marks, the frame (the target's extent and no instance step), the pixel
    /// corners of each command's quad, the tints, and two copies of a quad's six 16-bit indices,
    /// command `i` drawing from copy `i % 2`. Plain: each command's draw (vertex start, vertex
    /// count, instances, base instance), the marks, the frame, and the pixel positions of each
    /// command's six vertices, two triangles over its rows. Patches: each command's draw (patch
    /// start, patch count, instances, base instance), the marks, the frame, the pixel corners of
    /// each patch's rectangle (top left, bottom right), and the factors: a quad factor record of
    /// `half` 1.0 (four edges and two inside factors) for each patch position. Indexed patches:
    /// the patch draws, the marks, the frame, each patch's four corners in pixels stored at their
    /// [`PLACES`], the 16-bit control-point indices that name them in order, and the factors.
    fn kernel_buffers(self) -> Vec<(&'static str, Vec<u8>)> {
        let marks: Vec<u32> = (0..COMMANDS).map(|i| MARK + i).collect();
        let frame = floats(&[SIZE[0] as f32, SIZE[1] as f32, 0.0, 0.0]);
        let rows = |i: u32| ((2 * i) as f32, (2 * i + 2) as f32);
        match self {
            Draws::Indexed | Draws::InheritedIndexed => {
                let draws: Vec<u32> = (0..COMMANDS)
                    .flat_map(|i| [6 * (i % 2), 6, 1, 4 * i, i])
                    .collect();
                let xy: Vec<f32> = (0..COMMANDS)
                    .flat_map(|i| {
                        let (top, bottom) = rows(i);
                        [0.0, top, 8.0, top, 0.0, bottom, 8.0, bottom]
                    })
                    .collect();
                let tints: Vec<u32> = (0..COMMANDS).map(|i| TINT + i).collect();
                let indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
                    .repeat(2)
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect();
                vec![
                    ("buffer:draws", words(&draws)),
                    ("buffer:marks", words(&marks)),
                    ("buffer:frame", frame),
                    ("buffer:xy", floats(&xy)),
                    ("buffer:tints", words(&tints)),
                    ("buffer:indices", indices),
                ]
            }
            Draws::Plain | Draws::Inherited => {
                let draws: Vec<u32> = (0..COMMANDS)
                    .flat_map(|i| [6 * i, 6, 1 + i % 2, i])
                    .collect();
                let xy: Vec<f32> = (0..COMMANDS)
                    .flat_map(|i| {
                        let (top, bottom) = rows(i);
                        [
                            0.0, top, 8.0, top, 0.0, bottom, 0.0, bottom, 8.0, top, 8.0, bottom,
                        ]
                    })
                    .collect();
                let mut buffers = vec![
                    ("buffer:draws", words(&draws)),
                    ("buffer:marks", words(&marks)),
                    ("buffer:frame", frame),
                    ("buffer:xy", floats(&xy)),
                ];
                if self == Draws::Inherited {
                    let tints: Vec<u32> = (0..COMMANDS).map(|i| TINT + i).collect();
                    buffers.push(("buffer:tints", words(&tints)));
                }
                buffers
            }
            Draws::Patches => {
                let draws: Vec<u32> = (0..COMMANDS).flat_map(|i| [i, 1, 1 + i % 2, i]).collect();
                let xy: Vec<f32> = (0..COMMANDS)
                    .flat_map(|i| {
                        let (top, bottom) = rows(i);
                        [0.0, top, 8.0, bottom]
                    })
                    .collect();
                // `half` 1.0 is 0x3c00.
                let factors: Vec<u8> = [0x3c00u16; 6]
                    .repeat(COMMANDS as usize)
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect();
                vec![
                    ("buffer:draws", words(&draws)),
                    ("buffer:marks", words(&marks)),
                    ("buffer:frame", frame),
                    ("buffer:xy", floats(&xy)),
                    ("buffer:factors", factors),
                ]
            }
            Draws::IndexedPatches => {
                let draws: Vec<u32> = (0..COMMANDS).flat_map(|i| [i, 1, 1 + i % 2, i]).collect();
                let mut corners = vec![0f32; 8 * COMMANDS as usize];
                let mut points = Vec::new();
                for i in 0..COMMANDS {
                    let (top, bottom) = rows(i);
                    let corner = [[0.0, top], [8.0, top], [0.0, bottom], [8.0, bottom]];
                    for (j, xy) in corner.into_iter().enumerate() {
                        let at = 4 * i + PLACES[j];
                        corners[2 * at as usize..][..2].copy_from_slice(&xy);
                        points.extend((at as u16).to_le_bytes());
                    }
                }
                // `half` 1.0 is 0x3c00.
                let factors: Vec<u8> = [0x3c00u16; 6]
                    .repeat(COMMANDS as usize)
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect();
                vec![
                    ("buffer:draws", words(&draws)),
                    ("buffer:marks", words(&marks)),
                    ("buffer:frame", frame),
                    ("buffer:corners", floats(&corners)),
                    ("buffer:points", points),
                    ("buffer:factors", factors),
                ]
            }
        }
    }

    /// The execution's line among the inputs.
    fn execution(self) -> &'static str {
        match self {
            Draws::Indexed => "DrawIndexed, inherited state, 3 vertex and 1 fragment buffers",
            Draws::Plain => "Draw, inherited state, 3 vertex and 0 fragment buffers",
            Draws::Patches => "DrawPatches, inherited state, 3 vertex and 0 fragment buffers",
            Draws::IndexedPatches => {
                "DrawIndexedPatches, inherited state, 3 vertex and 0 fragment buffers, control \
                 points a float2 at attribute 0 of buffer 2 stepped per patch control point at 8 \
                 bytes, UInt16 control-point indices"
            }
            Draws::Inherited => "Draw, inherited state, no buffers",
            Draws::InheritedIndexed => "DrawIndexed, inherited state, no buffers",
        }
    }

    /// The pipeline's vertex descriptor and tessellation state: the indexed patches' control
    /// points and index type; Metal's defaults for the rest.
    fn control_points(self) -> (Option<VertexLayout<'static>>, Option<TessellationState>) {
        match self {
            Draws::IndexedPatches => (
                Some(VertexLayout::new(&CORNER, &CORNERS)),
                Some(
                    TessellationState::new().indexed_by(TessellationControlPointIndexType::UInt16),
                ),
            ),
            Draws::Inherited | Draws::InheritedIndexed => {
                (Some(VertexLayout::new(&CORNER, &POSITIONS)), None)
            }
            Draws::Indexed | Draws::Plain | Draws::Patches => (None, None),
        }
    }
}

/// One row: its name, its draws, the range the GPU writes (location, length), and what writes it.
pub struct GpuRange {
    name: &'static str,
    draws: Draws,
    range: [u32; 2],
    drawn: bool,
    copied: Option<Copied>,
    /// Whether the commands inherit the encoder's buffers.
    inherits: bool,
    /// What encodes the commands.
    by: By,
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl GpuRange {
    /// The bytes of the buffer the range is written from: a blit's source holds the range itself;
    /// the writer's `params` the pair whose two vertices write the location and the length,
    /// `params[0] * (vid + 1) + params[1]` in wrapping 32-bit arithmetic.
    fn source(&self) -> Vec<u8> {
        let [location, length] = self.range;
        match self.drawn {
            false => words(&[location, length]),
            true => words(&[
                length.wrapping_sub(location),
                (2 * location).wrapping_sub(length),
            ]),
        }
    }

    /// Whether a kernel encodes any of the commands.
    fn kernel(&self) -> bool {
        matches!(self.by, By::Kernel | By::CpuBuffers)
    }

    /// `maxVertexBufferBindCount` and `maxFragmentBufferBindCount`: the draws' own, or, where the
    /// CPU binds the buffers of a kernel that binds none, those it binds.
    fn bind_counts(&self) -> [u32; 2] {
        match self.by {
            By::CpuBuffers => [3, 1],
            By::Kernel | By::Cpu | By::CpuThenResets => self.draws.bind_counts(),
        }
    }

    /// What the CPU encodes, of the kernel's `buffers`.
    fn host(&self, buffers: &[Handle]) -> Vec<HostCall> {
        let command = |i| HostCall::Command {
            command: i,
            steps: (self.draws).host_steps(buffers, i, self.by != By::CpuBuffers),
        };
        let mut calls: Vec<HostCall> = match self.by {
            By::Kernel => return Vec::new(),
            By::Cpu | By::CpuThenResets | By::CpuBuffers => (0..COMMANDS).map(command).collect(),
        };
        if self.by == By::CpuThenResets {
            calls.push(HostCall::Command {
                command: 2,
                steps: vec![RenderCommandStep::Reset],
            });
            calls.push(HostCall::Reset { first: 4, count: 3 });
            calls.push(command(5));
        }
        calls
    }

    fn source_name(&self) -> &'static str {
        match self.drawn {
            false => "buffer:copied-range",
            true => "buffer:writer-params",
        }
    }
}

/// The layout the target is read under: every texel of level 0, four 32-bit words each, so a
/// diff names the row (the command) and the word.
fn target_layout() -> ByteLayout {
    let row_pitch = SIZE[0] * TARGET_TEXEL;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIZE[0], SIZE[1], 1],
        },
        element: Element::U32,
        row_offset: 0,
        row_elements: row_pitch / 4,
        row_pitch,
        rows: SIZE[1],
        image_pitch: row_pitch * SIZE[1],
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The library of `fixture`, made on the side.
fn library(
    side: &mut dyn Side,
    sites: &mut Sites,
    fixture: &'static str,
    at: &str,
) -> Result<Handle, Abort> {
    let held = Fixture::new(fixture);
    let loaded = held.loaded().map_err(|why| Abort {
        at: at.to_owned(),
        failure: Failure::named("FixtureNotRead", why),
    })?;
    made(sites, at, side.library(&loaded.source()))
}

impl Case for GpuRange {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // No value is loosened. The plain draws' vertex function writes `[[point_size]]`, so their
        // render state carries the static note `device-point-size` on a device whose largest point
        // is below Metal's, whatever primitive it draws; that notice is declared. The indexed
        // draws' vertex function writes none. The patch draws' tessellating pipeline announces the
        // tessellation notices every row that draws a patch declares
        // (`tessellation_sweeps::tessellation_notices`), as do the indexed patch draws': none
        // moves a texel of a quad patch of level 1, whose two triangles cover its rectangle in
        // any order and winding.
        match self.draws {
            Draws::Indexed | Draws::Inherited | Draws::InheritedIndexed => Vec::new(),
            Draws::Plain => vec![crate::replay::notice_allowance(
                Degradation::DevicePointSize.code(),
            )],
            Draws::Patches | Draws::IndexedPatches => {
                super::tessellation_sweeps::tessellation_notices()
            }
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        let kernel = usize::from(!self.kernel());
        for &entry in &self.draws.functions()[kernel..] {
            shaders.extend(shaders_of(self.draws.fixture(), entry)?);
        }
        if self.drawn {
            shaders.extend(shaders_of(WRITER, WRITER)?);
        }
        if let Some(Copied::Kernel(entry) | Copied::Vertex(entry)) = self.copied {
            shaders.extend(shaders_of(copier_of(entry), entry)?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs(self.draws.fixture())?;
        if self.drawn {
            for mut input in fixture_inputs(WRITER)? {
                input.name = format!("writer-{}", input.name);
                inputs.push(input);
            }
        }
        for (name, bytes) in self.draws.kernel_buffers() {
            inputs.push(Input::bytes(name, &bytes));
        }
        inputs.push(Input::bytes("buffer:range", &words(&STALE)));
        inputs.push(Input::bytes(self.source_name(), &self.source()));
        inputs.push(Input::bytes(
            "execution",
            format!(
                "{COMMANDS} commands of {}; the range at offset {OFFSET}; {}; target RGBA32Uint \
                 {}x{} cleared to 0",
                self.draws.execution(),
                match self.drawn {
                    false => "copied by a blit before the pass",
                    true => "written by two points of the writer, then a barrier of buffers",
                },
                SIZE[0],
                SIZE[1]
            )
            .as_bytes(),
        ));
        if self.inherits {
            let bound = self.draws.inherited(&[0, 1, 2, 3, 4].map(Handle));
            inputs.push(Input::bytes("inherited", format!("{bound:?}").as_bytes()));
        }
        if self.by != By::Kernel {
            let calls = self.host(&[0, 1, 2, 3, 4, 5].map(Handle));
            let calls = format!("{:?}, {calls:?}", self.bind_counts());
            inputs.push(Input::bytes("host-calls", calls.as_bytes()));
        }
        if let Some(copied) = self.copied {
            if let Copied::Kernel(entry) | Copied::Vertex(entry) = copied {
                for mut input in fixture_inputs(copier_of(entry))? {
                    input.name = format!("copier-{}", input.name);
                    inputs.push(input);
                }
                inputs.push(Input::bytes("buffer:copies", &words(&COPIES.concat())));
            }
            inputs.push(Input::bytes("copies", format!("{copied:?}").as_bytes()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library_handle = library(side, sites, self.draws.fixture(), "library")?;
        let writer = match self.drawn {
            true => Some(library(side, sites, WRITER, "writer-library")?),
            false => None,
        };
        let mut buffers = Vec::new();
        for (name, bytes) in self.draws.kernel_buffers() {
            buffers.push(made(sites, name, side.buffer(&bytes))?);
        }
        let range = made(sites, "buffer:range", side.buffer(&words(&STALE)))?;
        let source = made(sites, self.source_name(), side.buffer(&self.source()))?;
        let written = match writer {
            Some(library) => RangeWrite::Drawn {
                library,
                function: WRITER,
                params: source,
            },
            None => RangeWrite::Copied { from: source },
        };
        let copied = match self.copied {
            None => None,
            Some(Copied::Blit {
                within,
                first,
                count,
                to,
            }) => Some(CommandCopies {
                within,
                by: CommandCopier::Blit { first, count, to },
            }),
            Some(Copied::Kernel(function) | Copied::Vertex(function)) => {
                let library = library(side, sites, copier_of(function), "copier-library")?;
                let bytes = words(&COPIES.concat());
                let copies = made(sites, "buffer:copies", side.buffer(&bytes))?;
                let count = COPIES.len() as u32;
                Some(CommandCopies {
                    within: false,
                    by: match self.copied {
                        Some(Copied::Vertex(_)) => CommandCopier::Vertex {
                            library,
                            function,
                            copies,
                            count,
                        },
                        _ => CommandCopier::Kernel {
                            library,
                            function,
                            copies,
                            count,
                        },
                    },
                })
            }
        };
        // The commands read every buffer after the draws through their bindings; the draws only
        // the kernel reads.
        let [kernel, vertex, fragment] = self.draws.functions();
        let (vertex_layout, tessellation) = self.draws.control_points();
        let inherited = self.inherits.then(|| self.draws.inherited(&buffers));
        let host = self.host(&buffers);
        let run = EncodedRange {
            library: library_handle,
            host: &host,
            kernel: self.kernel().then_some(kernel),
            buffers: &buffers,
            commands: COMMANDS,
            command_types: self.draws.command_types(),
            bind_counts: self.bind_counts(),
            inherited: inherited.as_deref(),
            vertex,
            fragment,
            format: PixelFormat::RGBA32Uint,
            vertex_layout,
            tessellation,
            size: SIZE,
            row_pitch: SIZE[0] * TARGET_TEXEL,
            used: &buffers[1..],
            range,
            offset: OFFSET,
            written,
            copied,
        };
        let filled = call(sites, "execution", side.encoded_range(&run), |filled| {
            filled.status.clone()
        })?;
        sites.push(Node::leaf(
            "target-texels",
            Observed::bytes(filled.bytes, target_layout()),
        ));
        Ok(())
    }
}

/// The family's rows, in the order the report lists them.
pub fn boxed() -> Vec<Box<dyn Case>> {
    let ranges = [
        (AT_ZERO, Draws::Indexed, [0, 3], false),
        (PAST_ZERO, Draws::Indexed, [5, 2], false),
        (DRAWN, Draws::Indexed, [2, 4], true),
        (PLAIN, Draws::Plain, [1, 5], false),
        (PATCHES, Draws::Patches, [1, 5], false),
        (INDEXED_PATCHES, Draws::IndexedPatches, [1, 5], false),
    ];
    let into_another = Copied::Blit {
        within: false,
        first: 1,
        count: 5,
        to: 2,
    };
    let within = Copied::Blit {
        within: true,
        first: 0,
        count: 3,
        to: 5,
    };
    // Six commands from `first` to `to` of the same buffer, onto commands the copy reads.
    let over = |first, to| Copied::Blit {
        within: true,
        first,
        count: 6,
        to,
    };
    let kernel = Copied::Kernel("icb_copies_render");
    let vertex = Copied::Vertex("icb_copies_render_vertex");
    let copies = [
        (BLIT_COPIES, Draws::Indexed, [3, 3], into_another),
        (BLIT_COPIES_PLAIN, Draws::Plain, [3, 3], into_another),
        (
            BLIT_COPIES_INDEXED_PATCHES,
            Draws::IndexedPatches,
            [3, 3],
            into_another,
        ),
        (BLIT_COPIES_WITHIN, Draws::Indexed, [4, 4], within),
        (BLIT_COPIES_UP, Draws::Indexed, [0, 8], over(0, 1)),
        (BLIT_COPIES_DOWN, Draws::Indexed, [0, 8], over(2, 0)),
        (KERNEL_COPIES, Draws::Indexed, [1, 5], kernel),
        (KERNEL_COPIES_PLAIN, Draws::Plain, [1, 5], kernel),
        (VERTEX_COPIES, Draws::Indexed, [1, 5], vertex),
        (
            KERNEL_SIZES,
            Draws::Indexed,
            [1, 5],
            Copied::Kernel("icb_sized_copies"),
        ),
        (
            KERNEL_SIZES_CONSTANT,
            Draws::Indexed,
            [1, 5],
            Copied::Kernel("icb_sized_copies_constant"),
        ),
        (
            VERTEX_SIZES,
            Draws::Indexed,
            [1, 5],
            Copied::Vertex("icb_sized_copies_vertex"),
        ),
    ];
    let ranges = (ranges.into_iter()).map(|(name, draws, range, drawn)| GpuRange {
        name,
        draws,
        range,
        drawn,
        copied: None,
        inherits: false,
        by: By::Kernel,
    });
    let inherited = [
        (INHERIT, Draws::Inherited),
        (INHERIT_INDEXED, Draws::InheritedIndexed),
        (INHERIT_OVER_OWN, Draws::Indexed),
        (INHERIT_INDEXED_PATCHES, Draws::IndexedPatches),
    ];
    let inherited = (inherited.into_iter()).map(|(name, draws)| GpuRange {
        name,
        draws,
        range: [1, 5],
        drawn: false,
        copied: None,
        inherits: true,
        by: By::Kernel,
    });
    let encoded = [
        (CPU, Draws::Indexed, [1, 5], By::Cpu),
        (CPU_PLAIN, Draws::Plain, [1, 5], By::Cpu),
        (CPU_PATCHES, Draws::Patches, [1, 5], By::Cpu),
        (CPU_INDEXED_PATCHES, Draws::IndexedPatches, [1, 5], By::Cpu),
        (CPU_RESETS, Draws::Indexed, [0, 8], By::CpuThenResets),
        (CPU_BUFFERS, Draws::InheritedIndexed, [1, 5], By::CpuBuffers),
    ];
    let encoded = (encoded.into_iter()).map(|(name, draws, range, by)| GpuRange {
        name,
        draws,
        range,
        drawn: false,
        copied: None,
        inherits: false,
        by,
    });
    let copies = (copies.into_iter()).map(|(name, draws, range, copied)| GpuRange {
        name,
        draws,
        range,
        drawn: false,
        copied: Some(copied),
        inherits: false,
        by: By::Kernel,
    });
    (ranges.chain(copies).chain(inherited).chain(encoded))
        .map(|row| Box::new(row) as Box<dyn Case>)
        .collect()
}
