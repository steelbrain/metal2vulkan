//! A mesh draw's grid: what `drawMeshThreadgroups` and `drawMeshThreads` give a mesh render
//! pipeline state's stages (`crate::render`'s mesh states), checked against Metal's maxima and the
//! device's.
//!
//! Each draw writes three group counts into the parameter ring, Metal's
//! `MTLDispatchThreadgroupsIndirectArguments` layout, and pushes their address
//! (`PushField::GroupCountsAddress`): with an object function they are its object grid, which its
//! folded threadgroups read, and without one they are the mesh grid the state's launcher reads
//! (`metal2vulkan`'s `link::mesh::Launcher`) and emits where Metal draws it. Each stage's
//! `DispatchRegion` carries Metal's threadgroup size `L` of the draw, as the translator packs it
//! (`region_bytes`), and the object stage's carries Metal's threads per grid and the partial flag
//! of a `drawMeshThreads` (`nonuniform_region_bytes`); a `drawMeshThreadgroups` states no grid, so
//! the object function's is its counts times `L`. A mesh function's grid is always whole
//! threadgroups.
//!
//! An object grid within the device's task limits (`maxTaskWorkGroupCount` along each axis,
//! `maxTaskWorkGroupTotalCount` in all) is one `vkCmdDrawMeshTasksEXT` of its counts. One past
//! them runs in pieces: one `vkCmdDrawMeshTasksIndirectEXT` of as many equal records as it takes,
//! each a piece of the most workgroups the limits allow, which the folded object function numbers
//! by `DrawIndex`, a workgroup past Metal's last threadgroup returning before its body. A
//! state without an object function draws one task workgroup, its launcher's.
//!
//! An indirect draw (`drawMeshThreadgroupsWithIndirectBuffer`) pushes its arguments' address as
//! the counts' address: the launcher reads the GPU's counts there and emits the mesh grid where
//! Metal draws it, as for a direct draw. With an object function it is refused at the draw
//! (`DrawKind::IndirectObjectGrid`): an object grid past the task limits runs in pieces whose
//! number only its counts decide. Nothing here reads a GPU word, and no draw splits its pass.

use crate::error::{DrawKind, Error, Gap, Limit, Refusal};
use crate::render::MeshThreads;
use crate::ring::CHUNK;
use metal2vulkan::pipeline::{nonuniform_region_bytes, region_bytes, Stage};

/// The bytes of one record of `vkCmdDrawMeshTasksIndirectEXT`
/// (`VkDrawMeshTasksIndirectCommandEXT`: three group counts), its records' stride.
pub(crate) const RECORD: u32 = 12;

/// The most piece records one draw writes: those one ring chunk holds.
const MOST_PIECES: u64 = CHUNK / RECORD as u64;

/// A mesh draw's grid as Metal's call states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshGrid {
    /// `drawMeshThreadgroups`: threadgroups per grid.
    Threadgroups([u32; 3]),
    /// `drawMeshThreads`: threads per grid.
    Threads([u32; 3]),
    /// `drawMeshThreadgroupsWithIndirectBuffer`: threadgroups per grid the GPU reads at the
    /// draw's arguments, which the draw pushes as the counts' address.
    Indirect,
}

/// The task workgroups a mesh draw launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Launch {
    /// One `vkCmdDrawMeshTasksEXT` of these counts.
    Direct([u32; 3]),
    /// `pieces` records of `piece` in one `vkCmdDrawMeshTasksIndirectEXT`.
    Pieces { piece: [u32; 3], pieces: u32 },
}

/// What a mesh draw records: the group counts it writes (an indirect draw's, the GPU's, it does
/// not), each stage's region (the object's, then the mesh's; the object's unused without an
/// object function), the task workgroups it launches, and whether it draws nothing (a grid with an
/// empty axis, which only the host's counts can be).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshCall {
    pub(crate) counts: [u32; 3],
    pub(crate) regions: [[u8; 32]; 2],
    pub(crate) launch: Launch,
    pub(crate) empty: bool,
}

impl MeshCall {
    /// The draw of `grid`, with `object` threads per object threadgroup and `mesh` threads per
    /// mesh threadgroup, of a state whose threadgroups are `threads`: each threadgroup checked
    /// ([`checked`]; an object threadgroup only where the state has an object function, whose
    /// size Metal reads only there), then its counts, regions and launch.
    ///
    /// Err: as [`checked`]; [`Limit::ObjectThreadgroups`] for an object grid past what one draw
    /// launches; [`Gap::Draw`] of [`DrawKind::IndirectObjectGrid`] for an indirect draw of a state
    /// with an object function.
    pub(crate) fn of(
        threads: &MeshThreads,
        grid: MeshGrid,
        object: [u32; 3],
        mesh: [u32; 3],
    ) -> Result<MeshCall, Error> {
        if threads.object.is_some() {
            checked(threads, Stage::Object, object)?;
        }
        checked(threads, Stage::Mesh, mesh)?;
        // Each axis of a checked threadgroup is 1 to 1024, which the regions pack.
        let refused = |size, max| Error::Refused(Refusal::ThreadgroupSize { size, max });
        let mesh_region =
            region_bytes([0; 3], [0; 3], mesh).ok_or_else(|| refused(mesh, threads.mesh))?;
        let (counts, object_region) = match (threads.object, grid) {
            // Without an object function the counts are the mesh grid: a draw of threads rounds
            // it down to whole threadgroups (Metal's measured answer).
            (None, MeshGrid::Threadgroups(groups)) => (groups, [0; 32]),
            (None, MeshGrid::Threads(t)) => ([0, 1, 2].map(|axis| t[axis] / mesh[axis]), [0; 32]),
            // An indirect draw's counts are the GPU's, at its arguments: none is written.
            (None, MeshGrid::Indirect) => ([1; 3], [0; 32]),
            // A draw of threadgroups states no grid: the object function's is its counts times
            // `L`.
            (Some(max), MeshGrid::Threadgroups(groups)) => {
                let region = region_bytes([0; 3], [0; 3], object);
                (groups, region.ok_or_else(|| refused(object, max))?)
            }
            // An object grid the GPU reads is refused at the draw: past the task limits it runs in
            // pieces whose number only its counts decide.
            (Some(_), MeshGrid::Indirect) => {
                return Err(Error::Unsupported(Gap::Draw {
                    kind: DrawKind::IndirectObjectGrid,
                }));
            }
            // A draw of threads launches the object threadgroups they fill, rounded up, the last
            // along an axis running only the threads left.
            (Some(max), MeshGrid::Threads(t)) => {
                let groups = [0, 1, 2].map(|axis| t[axis].div_ceil(object[axis]));
                let ragged = (0..3).any(|axis| t[axis] % object[axis] != 0);
                let region = match ragged {
                    true => nonuniform_region_bytes([0; 3], t, object),
                    false => region_bytes([0; 3], t, object),
                };
                (groups, region.ok_or_else(|| refused(object, max))?)
            }
        };
        let empty = counts.contains(&0);
        let launch = match (threads.object, empty) {
            (Some(_), false) => launch(counts, threads.task_grid)?,
            _ => Launch::Direct([1, 1, 1]),
        };
        Ok(MeshCall {
            counts,
            regions: [object_region, mesh_region],
            launch,
            empty,
        })
    }
}

/// A draw's threadgroup of `size` for `stage` of a state whose threadgroups are `threads`.
///
/// Err: [`Refusal::ThreadgroupSize`] for a threadgroup of no threads or past Metal's maximum for
/// the stage; [`Limit::MeshThreadgroupThreads`] for one within it and past the state's on this
/// device, naming the Vulkan limit that holds it.
pub(crate) fn checked(threads: &MeshThreads, stage: Stage, size: [u32; 3]) -> Result<(), Error> {
    let at = usize::from(stage == Stage::Mesh);
    let max = match stage {
        Stage::Object => threads.object.unwrap_or(0),
        _ => threads.mesh,
    };
    let total = size.iter().map(|&axis| u64::from(axis)).product::<u64>();
    if total == 0 || total > u64::from(threads.metal[at]) {
        return Err(Error::Refused(Refusal::ThreadgroupSize { size, max }));
    }
    if total > u64::from(max) {
        let (limit, device) = threads.caps[at];
        return Err(Error::Limit(Limit::MeshThreadgroupThreads {
            stage,
            size,
            max,
            limit,
            device,
        }));
    }
    Ok(())
}

/// The launch of an object grid of `groups` (no axis empty) on a device whose task grid is
/// `(count, total)` (`maxTaskWorkGroupCount`, `maxTaskWorkGroupTotalCount`): the counts
/// themselves where they lie within the limits, else pieces of the most workgroups the limits
/// allow, filled `x` first: one piece launched directly, more through their records.
///
/// Err: [`Limit::ObjectThreadgroups`] where the pieces are more than [`MOST_PIECES`].
pub(crate) fn launch(groups: [u32; 3], (count, total): ([u32; 3], u32)) -> Result<Launch, Error> {
    let all = groups.iter().map(|&axis| u64::from(axis)).product::<u64>();
    if (0..3).all(|axis| groups[axis] <= count[axis]) && all <= u64::from(total) {
        return Ok(Launch::Direct(groups));
    }
    // Each axis of a piece takes what is left of the grid, within its own limit and the total
    // left by the axes before it; every limit is at least 1 (Vulkan's minimums are far above).
    let (mut piece, mut held, mut room) = ([1u32; 3], 1u64, u64::from(total.max(1)));
    for axis in 0..3 {
        let side = (all.div_ceil(held))
            .min(u64::from(count[axis].max(1)))
            .min(room)
            .max(1);
        // Within `count[axis]`, a `u32`.
        piece[axis] = side as u32;
        held *= side;
        room /= side;
    }
    let pieces = all.div_ceil(held);
    if pieces == 1 {
        return Ok(Launch::Direct(piece));
    }
    if pieces > MOST_PIECES {
        return Err(Error::Limit(Limit::ObjectThreadgroups {
            groups,
            max: MOST_PIECES * held,
        }));
    }
    Ok(Launch::Pieces {
        piece,
        // At most `MOST_PIECES`.
        pieces: pieces as u32,
    })
}

/// The records of a launch in pieces: `pieces` copies of `piece`, [`RECORD`] bytes each.
pub(crate) fn records(piece: [u32; 3], pieces: u32) -> Vec<u8> {
    let one: Vec<u8> = piece.iter().flat_map(|axis| axis.to_le_bytes()).collect();
    one.repeat(pieces as usize)
}

/// The group counts' bytes, as the object function or the launcher reads them.
pub(crate) fn count_bytes(counts: [u32; 3]) -> [u8; 12] {
    let mut out = [0; 12];
    for (at, axis) in out.chunks_exact_mut(4).zip(counts) {
        at.copy_from_slice(&axis.to_le_bytes());
    }
    out
}
