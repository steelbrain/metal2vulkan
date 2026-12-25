//! A mesh draw's grid (`crate::mesh_draw`), with no device: each threadgroup checked against
//! Metal's maximum and the state's on the device, the group counts and regions each call gives,
//! and an object grid's launch, whole within the task limits and in pieces past them, on the
//! committed profiles' task grids.

use crate::error::{Error, Limit, Refusal, WorkGroupLimit};
use crate::mesh_draw::{launch, records, Launch, MeshCall, MeshGrid, RECORD};
use crate::render::MeshThreads;
use metal2vulkan::pipeline::{nonuniform_region_bytes, region_bytes, Stage};

/// The task grid of the Radeon 780M and RDNA2 profiles: 65,535 workgroups along each axis,
/// 4,194,304 in all.
const RADV: ([u32; 3], u32) = ([65_535; 3], 4_194_304);

/// The task grid of the RTX 50 profiles: 4,194,304 along `x`, 65,535 along `y` and `z`.
const NVIDIA: ([u32; 3], u32) = ([4_194_304, 65_535, 65_535], 4_194_304);

/// A threadgroup of 2^64 + 4 threads.
const PAST_64_BITS: [u32; 3] = [769_546, 494_770, 48_448_661];

/// The refusal of a call's result, where it is one.
fn refused<T>(result: Result<T, Error>) -> Option<Refusal> {
    match result {
        Err(Error::Refused(refusal)) => Some(refusal),
        _ => None,
    }
}

/// The limit of a call's result, where it is one.
fn limited<T>(result: Result<T, Error>) -> Option<Limit> {
    match result {
        Err(Error::Limit(limit)) => Some(limit),
        _ => None,
    }
}

/// A state of Metal's maxima `metal` (the object's, 0 without an object function, then the
/// mesh's), on a device whose stages hold `held` threads (each the lesser of its invocations and
/// its width), on the 780M's task grid.
fn threads(metal: [u32; 2], held: [u32; 2]) -> MeshThreads {
    MeshThreads {
        topology: metal2vulkan::vk::PrimitiveTopology::TRIANGLE_LIST,
        object: (metal[0] > 0).then(|| metal[0].min(held[0])),
        mesh: metal[1].min(held[1]),
        workgroups: [metal[0].min(held[0]), metal[1].min(held[1])],
        grid: 1 << 20,
        required: [[0; 3]; 2],
        metal,
        caps: [
            (WorkGroupLimit::Invocations, held[0]),
            (WorkGroupLimit::Invocations, held[1]),
        ],
        task_grid: RADV,
        layers: None,
    }
}

/// A threadgroup of no threads or past Metal's maximum is Metal's refusal; one within it and past
/// the device's is the device's limit, naming the Vulkan limit and both numbers; the object size
/// is read only where the state has an object function.
#[test]
fn a_mesh_threadgroup_past_metal_s_maximum_or_the_device_s_is_refused_by_its_owner() {
    // An NVIDIA-sized device (128 task and mesh invocations) under Metal's 1024.
    let state = threads([1024, 1024], [128, 128]);
    let draw = |object, mesh| MeshCall::of(&state, MeshGrid::Threadgroups([1; 3]), object, mesh);
    assert!(draw([128, 1, 1], [4, 32, 1]).is_ok());
    for (object, mesh, stage, size) in [
        ([0, 1, 1], [1; 3], Stage::Object, [0, 1, 1]),
        ([1; 3], [1025, 1, 1], Stage::Mesh, [1025, 1, 1]),
        ([32, 32, 2], [1; 3], Stage::Object, [32, 32, 2]),
        // 2^64 + 4 threads.
        ([1; 3], PAST_64_BITS, Stage::Mesh, PAST_64_BITS),
    ] {
        let max = 128;
        assert_eq!(
            refused(draw(object, mesh)),
            Some(Refusal::ThreadgroupSize { size, max }),
            "{stage:?} {size:?}"
        );
    }
    for (object, mesh, stage, size) in [
        ([129, 1, 1], [1; 3], Stage::Object, [129, 1, 1]),
        ([1; 3], [16, 16, 1], Stage::Mesh, [16, 16, 1]),
    ] {
        let limit = Limit::MeshThreadgroupThreads {
            stage,
            size,
            max: 128,
            limit: WorkGroupLimit::Invocations,
            device: 128,
        };
        assert_eq!(limited(draw(object, mesh)), Some(limit), "{stage:?}");
    }
    assert_eq!(
        WorkGroupLimit::Invocations.vulkan_name(Stage::Object),
        "maxTaskWorkGroupInvocations"
    );
    assert_eq!(
        WorkGroupLimit::Width.vulkan_name(Stage::Mesh),
        "maxMeshWorkGroupSize[0]"
    );
    // Without an object function the object size is not Metal's to read.
    let alone = threads([0, 1024], [128, 128]);
    let drawn = MeshCall::of(&alone, MeshGrid::Threadgroups([1; 3]), [0; 3], [32, 1, 1]);
    assert!(drawn.is_ok(), "{drawn:?}");
}

/// Each call's counts, regions and launch: the launcher's one workgroup and a draw of threads
/// rounding the mesh grid down without an object function; with one, the object grid launched
/// whole, a draw of threads rounding it up with the partial flag where a threadgroup is partial,
/// and stating no grid for a draw of threadgroups; an empty axis draws nothing; an indirect draw
/// writes no counts.
#[test]
fn a_mesh_draw_gives_metal_s_counts_and_regions() {
    let alone = threads([0, 1024], [1024, 1024]);
    let object = threads([1024, 1024], [1024, 1024]);
    let mesh_region = region_bytes([0; 3], [0; 3], [4, 2, 1]).expect("a region");
    let call = |state, grid, lo| MeshCall::of(state, grid, lo, [4, 2, 1]).expect("a mesh call");
    let rows = [
        (
            call(&alone, MeshGrid::Threadgroups([3, 2, 1]), [0; 3]),
            ([3, 2, 1], [0; 32], Launch::Direct([1; 3]), false),
        ),
        (
            call(&alone, MeshGrid::Threads([10, 3, 1]), [0; 3]),
            ([2, 1, 1], [0; 32], Launch::Direct([1; 3]), false),
        ),
        (
            call(&alone, MeshGrid::Threads([3, 1, 1]), [0; 3]),
            ([0, 0, 1], [0; 32], Launch::Direct([1; 3]), true),
        ),
        (
            call(&object, MeshGrid::Threadgroups([3, 1, 1]), [4, 1, 1]),
            (
                [3, 1, 1],
                region_bytes([0; 3], [0; 3], [4, 1, 1]).expect("a region"),
                Launch::Direct([3, 1, 1]),
                false,
            ),
        ),
        (
            call(&object, MeshGrid::Threads([8, 2, 1]), [4, 1, 1]),
            (
                [2, 2, 1],
                region_bytes([0; 3], [8, 2, 1], [4, 1, 1]).expect("a region"),
                Launch::Direct([2, 2, 1]),
                false,
            ),
        ),
        (
            call(&object, MeshGrid::Threads([5, 3, 1]), [4, 2, 1]),
            (
                [2, 2, 1],
                nonuniform_region_bytes([0; 3], [5, 3, 1], [4, 2, 1]).expect("a region"),
                Launch::Direct([2, 2, 1]),
                false,
            ),
        ),
        (
            call(&object, MeshGrid::Threadgroups([2, 0, 1]), [4, 1, 1]),
            (
                [2, 0, 1],
                region_bytes([0; 3], [0; 3], [4, 1, 1]).expect("a region"),
                Launch::Direct([1; 3]),
                true,
            ),
        ),
    ];
    // An indirect draw writes no counts: the launcher's one workgroup.
    let indirect = [(
        call(&alone, MeshGrid::Indirect, [0; 3]),
        ([1; 3], [0; 32], Launch::Direct([1; 3]), false),
    )];
    for (at, (got, (counts, object_region, launched, empty))) in
        rows.into_iter().chain(indirect).enumerate()
    {
        assert_eq!(got.counts, counts, "row {at}");
        assert_eq!(got.regions, [object_region, mesh_region], "row {at}");
        assert_eq!(got.launch, launched, "row {at}");
        assert_eq!(got.empty, empty, "row {at}");
    }
}

/// An object grid within the task limits launches its counts; past them it runs in pieces of the
/// most workgroups the limits hold, enough of them to cover it, one piece directly; past what one
/// ring chunk of records holds it is the runtime's limit.
#[test]
fn an_object_grid_past_the_task_limits_runs_in_pieces() {
    assert_eq!(
        launch([65_535, 64, 1], RADV).ok(),
        Some(Launch::Direct([65_535, 64, 1]))
    );
    assert_eq!(
        launch([65_536, 1, 1], NVIDIA).ok(),
        Some(Launch::Direct([65_536, 1, 1]))
    );
    // One axis past its count, the total within: one piece.
    assert_eq!(
        launch([65_536, 1, 1], RADV).ok(),
        Some(Launch::Direct([65_535, 2, 1]))
    );
    assert_eq!(
        launch([1, 70_000, 1], RADV).ok(),
        Some(Launch::Direct([65_535, 2, 1]))
    );
    // Past the total: pieces of 65,535 by 64 (4,194,240 workgroups).
    let grid = [10_000_000, 1, 1];
    assert_eq!(
        launch(grid, RADV).ok(),
        Some(Launch::Pieces {
            piece: [65_535, 64, 1],
            pieces: 3,
        })
    );
    assert_eq!(
        launch(grid, NVIDIA).ok(),
        Some(Launch::Pieces {
            piece: [4_194_304, 1, 1],
            pieces: 3,
        })
    );
    // Every piece covers what it must: the pieces' workgroups hold the grid's, and one fewer
    // would not.
    for grid in [[100_000, 100_000, 1], [65_536, 65_536, 2], [u32::MAX, 3, 1]] {
        let all: u64 = grid.iter().map(|&axis| u64::from(axis)).product();
        for task in [RADV, NVIDIA] {
            match launch(grid, task) {
                Ok(Launch::Pieces { piece, pieces }) => {
                    let held: u64 = piece.iter().map(|&axis| u64::from(axis)).product();
                    assert!(held <= u64::from(task.1), "{grid:?}: {piece:?}");
                    assert!((0..3).all(|axis| piece[axis] <= task.0[axis]), "{piece:?}");
                    assert!(held * u64::from(pieces) >= all, "{grid:?}");
                    assert!(held * u64::from(pieces - 1) < all, "{grid:?}");
                }
                other => panic!("{grid:?}: {other:?}"),
            }
        }
    }
    // More pieces than a ring chunk's records: 65,536 cubed is past them.
    let grid = [65_536; 3];
    let max = (crate::ring::CHUNK / u64::from(RECORD)) * 4_194_240;
    assert_eq!(
        limited(launch(grid, RADV)),
        Some(Limit::ObjectThreadgroups { groups: grid, max })
    );
    // Counts whose product passes 64 bits: 2^64 and 2^64 + 4.
    for grid in [[1 << 22, 1 << 21, 1 << 21], PAST_64_BITS] {
        assert_eq!(
            limited(launch(grid, RADV)),
            Some(Limit::ObjectThreadgroups { groups: grid, max }),
            "{grid:?}"
        );
    }
    let bytes = records([65_535, 64, 1], 3);
    assert_eq!(bytes.len(), 3 * RECORD as usize);
    assert_eq!(bytes[12..16], 65_535u32.to_le_bytes());
    assert_eq!(bytes[16..20], 64u32.to_le_bytes());
}

/// An indirect draw of a state with an object function launches its arguments, whose counts the
/// host does not know: its regions are a draw of threadgroups', and it is never empty.
#[test]
fn an_indirect_draw_of_an_object_function_launches_its_arguments() {
    let object = threads([1024, 1024], [1024, 1024]);
    let drawn = MeshCall::of(&object, MeshGrid::Indirect, [4, 1, 1], [4, 2, 1]).expect("a call");
    let direct = MeshCall::of(
        &object,
        MeshGrid::Threadgroups([7, 1, 1]),
        [4, 1, 1],
        [4, 2, 1],
    )
    .expect("a call");
    assert_eq!(drawn.regions, direct.regions);
    assert_eq!((drawn.launch, drawn.empty), (Launch::Arguments, false));
}
