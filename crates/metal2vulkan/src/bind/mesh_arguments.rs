//! What Metal draws of a mesh grid. The object function's lowering holds the mesh grid an object
//! threadgroup sets to it (`lower::mesh`): past these limits it launches nothing.
//!
//! Measured by our probe on an M3 Max (macOS 27.0.1), direct and indirect draws alike, with and
//! without API validation, which stops none of them: a grid with an axis past
//! [`METAL_MESH_GRID_AXIS`] (65,535) draws nothing; so does one of exactly 2^20 threadgroups (1024
//! by 1024, 128 by 128 by 64, 4096 by 256) and every one measured of 2^21 or more. Grids of up to
//! [`METAL_MESH_GRID_TOTAL`] (1,048,575, Apple's limit for the family) draw whole. Past that Metal
//! is erratic (17 by 61,681 and 65,535 by 24 drew, 1025 by 1025 and 33 by 32,768 did not); nothing
//! is Metal's answer at 2^20 and above 2^21. The mesh grid an object threadgroup sets follows the
//! same rule (65,536 along `x` or `y`, 1024 by 1024 and 2048 by 1024 launch nothing from it; 1023
//! by 1025 and 65,535 by 16 launch whole).

/// The most mesh threadgroups along an axis of a grid Metal draws without an object function
/// (the module docs).
pub const METAL_MESH_GRID_AXIS: u32 = 65_535;

/// The most mesh threadgroups of a grid Metal draws whole without an object function (the module
/// docs).
pub const METAL_MESH_GRID_TOTAL: u32 = 1_048_575;

/// Maximum native pieces retained for one object draw. Its command records fit
/// one parameter-ring chunk; a larger fold returns a typed runtime limit.
pub const MAX_OBJECT_DRAWS: u32 = 256;

/// Native pieces of an object grid, without changing its logical Metal indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldedObjectGrid {
    /// Original group counts, packed local size, reported threads and partial flag.
    pub record: [u8; 32],
    /// Native workgroup counts of each piece, bounded by the queried task limits.
    pub dispatch: [u32; 3],
    /// Number of pieces; zero for an empty grid or a fold past the command budget.
    pub draws: u32,
    /// The nonempty grid exceeds the queried limits times the retained pieces.
    pub past: bool,
}

/// Fold `groups` of an object draw into native pieces. `reported` is Metal's
/// grid in threads (wrapped for a threadgroup draw, exact for `drawMeshThreads`),
/// and `nonuniform` marks a partial object grid. Each native piece's linear
/// index plus `DrawIndex` maps back to the original three-dimensional grid.
/// Returns `None` when the local size cannot be represented in a region record.
pub fn fold_object_grid(
    groups: [u32; 3],
    reported: [u32; 3],
    local: [u32; 3],
    nonuniform: bool,
    limits: &crate::device::MeshLimits,
) -> Option<FoldedObjectGrid> {
    let mut record = crate::lower::dispatch::region_bytes(groups, reported, local)?;
    if nonuniform {
        record[28..].copy_from_slice(&crate::lower::dispatch::NONUNIFORM.to_le_bytes());
    }
    let empty_record = crate::lower::dispatch::region_bytes([0; 3], [0; 3], local)?;
    let none = |past| FoldedObjectGrid {
        record: empty_record,
        dispatch: [0; 3],
        draws: 0,
        past,
    };
    if groups.contains(&0) {
        return Some(none(false));
    }
    let axes = limits.max_task_work_group_count;
    let total = u64::from(limits.max_task_work_group_total_count);
    let n: u128 = groups.iter().map(|&n| u128::from(n)).product();
    if axes.contains(&0) || total == 0 || n > u128::from(total) * u128::from(MAX_OBJECT_DRAWS) {
        return Some(none(true));
    }
    let n = n as u64;
    let bound = n.min(u64::from(axes[0])).min(total).max(1);
    let x = n.div_ceil(n.div_ceil(bound));
    let y = n.div_ceil(x).min(u64::from(axes[1])).min(total / x).max(1);
    let xy = x * y;
    let z = n
        .div_ceil(xy)
        .min(u64::from(axes[2]))
        .min(total / xy)
        .max(1);
    let draws = n.div_ceil(xy * z);
    if draws > u64::from(MAX_OBJECT_DRAWS) {
        return Some(none(true));
    }
    Some(FoldedObjectGrid {
        record,
        dispatch: [x as u32, y as u32, z as u32],
        draws: draws as u32,
        past: false,
    })
}

/// Whether Metal draws nothing for a mesh-only grid: an axis above 65,535,
/// or a product above the family's 1,048,575 whole mesh threadgroups. Zero
/// counts also launch nothing, which the consumer may skip before this check.
pub fn mesh_grid_draws_nothing(groups: [u32; 3]) -> bool {
    groups.iter().any(|&n| n > METAL_MESH_GRID_AXIS)
        || groups.iter().map(|&n| u128::from(n)).product::<u128>()
            > u128::from(METAL_MESH_GRID_TOTAL)
}

/// The object groups Metal runs and its reported grid in threads. Threads per
/// grid wrap to 32 bits. A direct draw runs the groups those wrapped threads
/// fill, rounded up; an indirect draw runs all supplied groups. Returns `None`
/// for a zero local size. Partial `drawMeshThreads` uses its original grid.
pub fn metal_object_grid(
    groups: [u32; 3],
    local: [u32; 3],
    direct: bool,
) -> Option<([u32; 3], [u32; 3])> {
    if local.contains(&0) {
        return None;
    }
    let reported = std::array::from_fn(|i| groups[i].wrapping_mul(local[i]));
    let runs = if direct {
        std::array::from_fn(|i| reported[i].div_ceil(local[i]))
    } else {
        groups
    };
    Some((runs, reported))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mesh_grids_and_wrapped_object_grids_keep_metals_distinct_rules() {
        assert!(!mesh_grid_draws_nothing([65535, 16, 1]));
        assert!(mesh_grid_draws_nothing([65536, 1, 1]));
        assert!(mesh_grid_draws_nothing([1024, 1024, 1]));
        assert!(mesh_grid_draws_nothing([u32::MAX; 3]));
        assert_eq!(
            metal_object_grid([4_194_304, 1, 1], [1024, 1, 1], true),
            Some(([0, 1, 1], [0, 1, 1]))
        );
        assert_eq!(
            metal_object_grid([4_294_970, 1, 1], [1000, 1, 1], true),
            Some(([3, 1, 1], [2704, 1, 1]))
        );
        assert_eq!(
            metal_object_grid([4_294_970, 1, 1], [1000, 1, 1], false),
            Some(([4_294_970, 1, 1], [2704, 1, 1]))
        );
    }

    #[test]
    fn folded_object_pieces_cover_each_logical_group_once_with_native_bounds() {
        let mut l = crate::device::MeshLimits::default();
        for (axes, total) in [([4, 3, 2], 20), ([1, 1, 8], 8), ([65535; 3], 4194304)] {
            l.max_task_work_group_count = axes;
            l.max_task_work_group_total_count = total;
            for groups in [
                [0, 100, 1],
                [9, 5, 3],
                [65536, 1, 1],
                [8, 7, 5],
                [u32::MAX; 3],
            ] {
                let f = fold_object_grid(groups, groups, [1; 3], false, &l).unwrap();
                if f.past {
                    assert_eq!(f.draws, 0);
                    continue;
                }
                let n: u128 = groups.iter().map(|&n| u128::from(n)).product();
                if n == 0 {
                    assert_eq!(f.draws, 0);
                    continue;
                }
                assert!(f.dispatch.iter().zip(axes).all(|(&n, max)| n <= max));
                let piece: u128 = f.dispatch.iter().map(|&n| u128::from(n)).product();
                assert!(piece <= u128::from(total));
                assert!(piece * u128::from(f.draws) >= n);
                assert!(piece * u128::from(f.draws - 1) < n);
                // Independent decoding of a logical index, at every piece edge.
                for d in 0..f.draws {
                    for at in [u128::from(d) * piece, (u128::from(d) + 1) * piece - 1] {
                        if at >= n {
                            continue;
                        }
                        let x = at % u128::from(groups[0]);
                        let row = at / u128::from(groups[0]);
                        let y = row % u128::from(groups[1]);
                        let z = row / u128::from(groups[1]);
                        assert!(
                            x < u128::from(groups[0])
                                && y < u128::from(groups[1])
                                && z < u128::from(groups[2])
                        );
                        assert_eq!(
                            (z * u128::from(groups[1]) + y) * u128::from(groups[0]) + x,
                            at
                        );
                    }
                }
            }
        }
    }
}
