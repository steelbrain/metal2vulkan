//! Tile functions: a kernel compiled for a tile render pipeline
//! (`LoweringInputs::tile_attachments`, `Device::compile_tile_pipeline`).
//!
//! **What Metal gives** (measured on Apple silicon). `dispatchThreadsPerTile:` runs one threadgroup
//! of the given size per tile of the render pass's render area, the tile's index its
//! `threadgroup_position_in_grid`, so the dispatch's builtins are a compute dispatch's over a grid
//! of `ceil(area / tile)` threadgroups; `get_imageblock_width`/`_height` are the tile's size, and
//! `[[render_target_array_index]]` is 0 in a pass that is not layered. The implicit imageblock is
//! the tile's pixels of every color attachment, an explicit imageblock and the
//! `[[threadgroup(n)]]` arguments are tile memory the render pass keeps across its draws and tile
//! dispatches (MSL §4.4). The threads of a tile's threadgroup are laid out as a fragment pass's:
//! `thread_index_in_threadgroup` runs over 2x2 quads, and a simdgroup is a `b x 32/b` block of
//! positions, `b = min(width, 8)`, in columns of the threadgroup at most 16 wide
//! (`lower::dispatch`, measured for the threadgroups a consumer is to run alone, up to 32x32).
//!
//! **What is lowered.** A tile function that reaches none of its tile's memory is a kernel over
//! that grid. One that reaches its tile's threadgroup memory, a cell of its imageblock, or a color
//! attachment is `Unsupported{TileShading, NotImplemented}`, and so is a fragment function's tile
//! memory (`local::use_arena`). A kernel that reaches the implicit imageblock without tile inputs
//! is `NeedsInput(TileAttachments)`. A tile function that declares threadgroup variables is
//! `InvalidDescriptor(TileThreadgroupVariable)`, as Metal refuses its pipeline.

use crate::error::{Error, Feature, RuntimeInput, Unsupported};
use crate::lower::select::SelectCx;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::sym::Stage;

/// The refusal of a function that reaches its tile's memory (the module docs).
pub(super) fn not_implemented() -> Error {
    Unsupported::not_implemented(Feature::TileShading).into()
}

/// The refusal of a kernel that reaches the implicit imageblock without tile inputs.
pub(crate) fn needs_tile() -> Error {
    Error::NeedsInput(RuntimeInput::TileAttachments)
}

/// Whether the function compiles as a tile function: a kernel with tile inputs.
pub(crate) fn is_tile(cx: &SelectCx<'_>) -> bool {
    cx.stage == Stage::Kernel && cx.inputs.tile_attachments.is_some()
}

/// The refusal of a tile function that declares threadgroup variables (`local::use_arena`,
/// [`finish`]), as Metal refuses its pipeline: its threadgroup memory is its tile's, its
/// `[[threadgroup(n)]]` arguments alone. A fragment function's is too, and Metal's compiler refuses
/// its threadgroup variables.
pub(crate) fn threadgroup_variable() -> Error {
    Error::InvalidDescriptor(crate::error::DescriptorError::TileThreadgroupVariable)
}

/// Complete a tile function's plan once its body is selected: refuse the threadgroup variables
/// it reaches, as Metal refuses its pipeline (the specialized entry holds only what it reaches),
/// then its fact.
pub fn finish(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    if !is_tile(cx) {
        return Ok(());
    }
    if cx.memory.has_static_threadgroup_objects() {
        return Err(threadgroup_variable());
    }
    cx.facts.insert(RuntimeFact::TileFunction);
    Ok(())
}
