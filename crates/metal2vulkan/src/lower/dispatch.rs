//! `lower::dispatch`: kernel local size, dispatch builtins, and regions.
//!
//! **Local size.** The local size is never a translation input. It is the specialization constants
//! `sx, sy, sz` (`SpecKey::LocalSize`, default 1), which are also Metal's `threads_per_threadgroup`
//! for the region being dispatched. In the tiers without flattening (`NoSubgroup`, `Emulated`,
//! `Linear`, `PartialFragment`) the Vulkan workgroup size is their `WorkgroupSize` composite
//! ([`LocalSizeForm::Spec`]); in the flattened tiers (`Direct`, `Cluster32`) it is `(sn, 1, 1)`
//! with `sn = sx·sy·sz` a specialization constant the consumer writes (`SpecKey::FlatLocalSize`,
//! [`LocalSizeForm::Flat`]), so no `OpSpecConstantOp` is placed in `WorkgroupSize` and no
//! `maintenance4` is needed. An object function's constants are keys of its own
//! (`SpecKey::ObjectLocalSize`, `ObjectFlatLocalSize` and `ObjectMultiRegion`,
//! [`DispatchPlan::keys`]): link gives a key one id over the pipeline, and a mesh render pipeline's
//! object and mesh threadgroups take separate sizes.
//!
//! **Deep threadgroups.** A kernel of the `Spec` form declares `SpecKey::DeepThreadgroup`
//! ([`DispatchPlan::deep`]), under which its `WorkgroupSize` is `(sn, 1, 1)`, `sn = sx·sy·sz`, and
//! its position in the threadgroup `LocalInvocationIndex`
//! unflattened over `(sx, sy, sz)`: Metal allows 1024 threads along `z`, where a device's
//! `maxComputeWorkGroupSize[2]` may hold 64, and a threadgroup of at most 1024 threads in one row
//! fits every device the profile serves. The linear index keeps its value, `x` fastest either
//! way, and so does every builtin derived from it, the workgroup's and the grid's. The runtime
//! sets it for a threadgroup deeper than [`DEEP_THREADGROUP`] alone, so a pipeline of any other
//! size specializes it away. Such a kernel's `WorkgroupSize` parts are the plain specialization
//! constants `SpecKey::WorkgroupSize`, which the runtime writes with every other key the
//! threadgroup decides from [`threadgroup_constants`]: no `WorkgroupSize` part of any form is an
//! `OpSpecConstantOp`
//! (`ModuleBuilder::workgroup_size`), so the size a driver reads from the composite's parts as
//! declared is the one the body computes with.
//!
//! **Builtins** ([`KernelBuiltin`]). Every Metal kernel builtin derives from a handful of Vulkan
//! ones and the linear local index `lin`:
//!
//! - `lin` is `LocalInvocationIndex`, or, flattened, `SubgroupId · S + SubgroupLocalInvocationId`
//!   with `S` the subgroup size the pipeline pins, a constant (the `SubgroupSize` builtin only
//!   where the stage pins none), so every Metal identity (`tid = sg · 32 + lane`) holds whatever
//!   order the driver gives subgroups;
//! - the position in the threadgroup is `LocalInvocationId`, or, flattened, `lin` unflattened over
//!   `(sx, sy, sz)`;
//! - the simdgroup builtins are `lin & 31`, `lin >> 5`, 32, and `⌈N / 32⌉` with `N = sx·sy·sz`, and
//!   the compute quad builtins `lin & 3`, `lin >> 2`, and `⌈N / 4⌉` (Metal compute quads are four
//!   consecutive linear threads), in every tier;
//! - the grid builtins come from `WorkgroupId`, `NumWorkgroups`, and the region push field (below).
//!
//! **Tile functions**. Metal's tile dispatch lays its threads out as a fragment pass does, measured
//! on an Apple M3 Max for every threadgroup of 1 to 32 threads a side, in 16x16, 32x16 and 32x32
//! tiles alike: the threadgroup is `⌈width / 2⌉` by `⌈height / 2⌉` 2x2 quads, which simdgroups
//! take eight at a time in Metal's quad order (columns 8 quads wide, within a column its rows of 2
//! quads, within a row its blocks 4 quads wide, within a block its quads row-major), each quad's
//! four threads its lanes in row-major order, where a thread past an odd side leaves its lane
//! empty; and `thread_index_in_threadgroup` runs over the threadgroup's quads in row-major order
//! across its whole width, so for a 16-wide threadgroup it is not `sg · 32 + lane`. A tile function
//! therefore takes `lin` as Metal's `sg · 32 + lane` (its simd builtins and operations are
//! unchanged) and derives its position from it by that order (`KernelDecl::tile_pos`), and its
//! thread and quadgroup indices from the position (`KernelDecl::tile_index`). A consumer is to run
//! a tile function only over threadgroups whose lanes it fills, both sides even, or the single
//! thread.
//!
//! **Regions**. A kernel that reads a grid builtin (`thread_position_in_grid`,
//! `threadgroup_position_in_grid`, `threads_per_grid`, `threadgroups_per_grid`, and the
//! `dispatch_*` nominal sizes) declares the boolean `SpecKey::MultiRegion` and the push field
//! `PushField::DispatchRegion`, two `uvec4`:
//!
//! - `region[0].xyz`: the region's first threadgroup position in the Metal grid;
//! - `region[0].w`: Metal's nominal threads per threadgroup `L`, packed as
//!   `(Lx − 1) | (Ly − 1) << 10 | (Lz − 1) << 20` (each axis is at most 1024 in Metal);
//! - `region[1].xyz`: Metal's `threads_per_grid`; `region[1].w` is 0, or [`NONUNIFORM`] for a
//!   partial object threadgroup's draw or a kernel's ragged grid on its partial-threadgroups
//!   variant (below).
//!
//! With `base = region[0].xyz`, `threadgroup_position_in_grid = base + WorkgroupId` and
//! `thread_position_in_grid = (base + WorkgroupId) · L + position in threadgroup` (an edge axis has
//! one group). `threadgroups_per_grid` is `⌈threads_per_grid / L⌉` where the region states its grid
//! and `NumWorkgroups` where it does not; the packing of `L` never yields a zero divisor.
//!
//! Every dispatch states its region, and the region's grid selects the grid builtins' form: a
//! dispatch the host knows (`dispatchThreads`, `dispatchThreadgroups`, and each piece of a split of
//! either) states Metal's `threads_per_grid` in `region[1].xyz`, so the pieces of a split read
//! Metal's whole grid; an indirect dispatch states `region[1].xyz = 0` and takes the single-region
//! form, its grid `NumWorkgroups · L`, which needs its workgroup size to be Metal's threadgroup
//! size. So one pipeline runs every dispatch of a threadgroup size. The base is `region[0].xyz` on
//! every dispatch (0 for one that is not split and for an indirect one), and `MultiRegion` says
//! only whether `L` is the region's nominal size (1, a region whose threadgroup size is not its
//! pipeline's, as the consumer's edge regions are) or the pipeline's `(sx, sy, sz)` (0, the
//! default): a dispatch at its pipeline's size computes its positions from that size and the base
//! alone, and the driver folds the region's decode away when it specializes.
//!
//! **Threadgroups at the stated maximum** ([`DispatchPlan::at_max`]). An object or mesh function
//! runs every draw of its pipeline on one `VkPipeline`, made at the pipeline's creation: its
//! workgroup is the pipeline's stated maximum `(sx, sy, sz)` (a flat `M` threads), and Metal's
//! threadgroup of each draw, `L` threads per axis whose product is at most `M` (Metal holds a draw to the
//! pipeline's maximum), is the region's nominal size, whatever `MultiRegion` says. The threads a
//! threadgroup runs are `L`, or a partial object threadgroup's (below); `threads_per_threadgroup`,
//! the simdgroup and quadgroup counts and the position in the threadgroup (`lin` unflattened over
//! them) answer them, and the grid builtins take `L` where a kernel takes `(sx, sy, sz)`. An
//! invocation whose `lin` is at or past their product is not one of Metal's threads: it returns
//! before the body, or walks the body predicated where the body holds a workgroup barrier, as a
//! partial threadgroup's do. An object or mesh entry's wrapper (`lower::mesh`) still runs on every
//! invocation, so its barriers and its `OpEmitMeshTasksEXT` or `OpSetMeshOutputsEXT` stay in the
//! workgroup's uniform control flow. A mesh function's region states no grid and no flag: Metal
//! rounds a mesh grid down to whole threadgroups, so a mesh threadgroup is never partial
//! (`MTLRenderCommandEncoder.h`, SDK 27.0: "For mesh shaders, threadsPerGrid is rounded down to
//! the neareset multiple of threadsPerMeshThreadgroup (in each dimension)"; the conformance case
//! `mesh-grid-draws`, recorded on the M3 Max, rows `grid-threads-10x3-by-4x2` and
//! `grid-threads-3x1-by-4`).
//!
//! **Partial object threadgroups** ([`DispatchPlan::partial_groups`]). Metal's `drawMeshThreads`
//! with an object function launches the object threadgroups its threads fill, rounded up, the
//! last along an axis running only the threads left, as `dispatchThreads` runs a kernel's
//! (measured on an M3 Max, macOS 27.0.1: 6 threads in threadgroups of 4 run a threadgroup of 4
//! and one of 2, whose `threads_per_threadgroup` is 2). A draw is one dispatch of a local size,
//! so the consumer draws the threadgroups at the whole size `L` with `MultiRegion` 1, Metal's
//! threads as `region[1].xyz`, and `region[1].w` [`NONUNIFORM`]. Where that flag is set, an
//! object function whose body holds no workgroup barrier answers its threadgroup's threads,
//! `min(L, threads_per_grid − position · L)` per axis, as `threads_per_threadgroup` and in its
//! simdgroup and quadgroup counts, and its position in the threadgroup as `lin` unflattened over
//! them (Metal's numbering of the smaller threadgroup); an invocation whose `lin` is at or past
//! their product returns before the body ([`emit_entry`]), so the body runs Metal's threads
//! alone. Without the flag every answer is the uniform one. A body that holds a workgroup barrier
//! is walked predicated instead (`simd::divergent`'s partial object threadgroups): such an
//! invocation is not live from entry ([`KernelDecl::live`] is the walk's first `live`), so it
//! reaches each barrier and runs nothing else of the body, where a returned one would leave the
//! others at a barrier it never reaches, which Vulkan leaves undefined.
//!
//! **Partial threadgroups of a kernel** (`LoweringInputs::partial_threadgroups`). A kernel's
//! `dispatchThreads` whose grid is not a whole number of threadgroups runs the same way on the
//! kernel's partial-threadgroups variant: the consumer dispatches the threadgroups its threads
//! fill, rounded up, at the call's size `L`, per chunk of group counts, each region `MultiRegion` 1
//! with `region[1].w` [`NONUNIFORM`], and the kernel's last threadgroup along an axis answers
//! Metal's partial threadgroup as an object function's does (measured on an M3 Max, macOS 27.0.1,
//! as for the split it replaces: `threads_per_threadgroup` is the threads left), its invocations
//! past them returning before the body or walking it predicated. Its simdgroups are `lin`'s, so the
//! last one of a partial threadgroup is Metal's partial simdgroup: its lanes past the threads are
//! inactive, and every lane read ballots its live lanes (`simd::partly_live`). One variant of
//! the call's threadgroup size runs every ragged grid, where the split runs an edge region of each
//! remainder, a `VkPipeline` of its own. A whole grid, and a threadgroup dispatch, run on the
//! variant's plan as the same regions unflagged: every invocation is live, and
//! `threads_per_threadgroup` is the call's.
//!
//! **Grid tiles** ([`DispatchPlan::grid_edge`], `RuntimeFact::GridTiles`). A kernel that does not
//! observe its threadgroup partition reads only `thread_position_in_grid` and `threads_per_grid`,
//! so neither Metal's threadgroups nor their partial edges reach it: only the set of positions
//! does. Its partial-threadgroups variant runs its grid in tiles. Under `MultiRegion` 1 its
//! workgroup of
//! [`GRID_TILE_THREADS`] is one tile, whose power-of-two sides the region's nominal size gives
//! ([`grid_tile`] picks them from the grid's extents): the invocation's position is the tile's
//! origin `(base + WorkgroupId) << s` plus `LocalInvocationIndex` masked and shifted by the sides,
//! `s` the bits of `L − 1` per axis, all of them uniform values, so nothing divides. Where the
//! region is flagged [`NONUNIFORM`], which a runtime sets for a grid its workgroups do not divide,
//! an invocation whose position is past the region's grid on some axis returns before the body:
//! it compares its position with the grid's last thread (`region[1].xyz − 1`, wrapping), and
//! that test and the position it decodes sit inside one branch on the flag, a uniform value.
//! An unflagged region (a grid the workgroups divide, an indirect dispatch) branches past
//! them, and the body derives its position only where it reads it. Under
//! `MultiRegion` 0 it runs at its pipeline's size, its position `(base + WorkgroupId) · (sx, sy,
//! sz)` plus its position in the workgroup: an indirect dispatch, whose region's grid 0 wraps to
//! `u32::MAX`, so every invocation is live, or a direct one in workgroups of a size its runtime
//! picks, whose invocations past the grid return before the body as a tile's do. Every profile
//! (`Device::from_queries`) answers Metal's partial threadgroup as above.
//!
//! **Folded groups**. An object function runs its draw's group counts in pieces within the task
//! stage's limits (`bind::mesh_arguments`), each a grid `(nx, ny, nz)` of Vulkan workgroups:
//! workgroup `(wx, wy, wz)` of piece `DrawIndex` is Metal's threadgroup number `((wz · ny + wy) ·
//! nx + wx) + DrawIndex · nx · ny · nz`, counted over Metal's group counts `x` fastest, in 64 bits
//! ([`KernelDecl::folded`]); a workgroup past the last returns before the body as a whole
//! ([`emit_entry`]). It reads its draw's group counts at `GroupCountsAddress` (Metal's
//! `MTLDispatchThreadgroupsIndirectArguments`) and the rest of its region from its own
//! `DispatchRegion` (`access::object_region`): its threadgroup and thread positions in the grid
//! come from its count, its threadgroups per grid are the counts, and its threads per grid the
//! counts times `L`, wrapping as Metal's do, or the region's grid where its draw states one (a draw
//! of threads). So the counts need nothing beside them.
//!
//! **Rounds** ([`wrap_entry`]). A kernel whose private arena lives in device memory
//! (`memory::plan::ArenaLayout::device`) needs a slot of it for every invocation that may run at
//! once, and an indirect dispatch's threadgroups are counted by the GPU alone, so the consumer
//! can size no arena for them. It dispatches `D` by 1 by 1 workgroups instead, as many as the arena it
//! took holds, and names the counts' address (`PushField::GroupCountsAddress`): workgroup `w` runs
//! Metal's threadgroups `w`, `w + D`, `w + 2D` and on below their number, in rounds of the
//! entry's wrapper around the body, each on the slots its invocations have for the whole dispatch.
//! The body reads its threadgroup's position and the counts where another kernel reads
//! `WorkgroupId` and `NumWorkgroups`, in variables the wrapper writes. What a new threadgroup finds
//! as Metal starts it, a round after the first finds so too: its threadgroup memory zeroed again and
//! its thread-local variables at their initializers. Any other dispatch's workgroups are Metal's
//! threadgroups, one round each. `SpecKey::CountedGroups` says which of the two a pipeline runs:
//! where it is false the rounds start, step and end at constants, 0 by 1 to 1, so a driver compiles
//! the body with no loop around it, which a heavy body's registers and compile time depend on.
//!
//! **Facts.** A flattened kernel depends on `LocalSizeConstraint{multiple}` (the tier's subgroup
//! size), and a kernel's partial-threadgroups variant that runs its grid in tiles on `GridTiles`.
//! The threadgroup's size is its specialization constants, and a grid it reads its
//! `PushField::DispatchRegion`. A threadgroup-memory length is a `SpecKey::TgLength`
//! specialization ([`threadgroup_length`]), which the arena lowering declares through this module.
//!
//! Its hooks into `select` and `lower::emit`: the kernel's dispatch plan, made once the subgroup
//! tier is known ([`plan_kernel`]); dispatch builtin parameters ([`select_param`], and
//! [`emit_entry`], which derives each one the body reads once in the function's first block); and
//! the workgroup size, specialization constants, and builtin variables ([`declare`]).

use crate::air::abi::{Builtin, ParamBinding, ParamRole};
use crate::air::ir::{ArgIdx, Value};
use crate::device::subgroup::{self, SimdClass, Tier};
use crate::error::{Error, Feature, LowerFamily, Unsupported};
use crate::lower::arith::{self, Form};
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::sym::{Axis, DispatchKeys, PushField, SpecKey};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{ConstId, DemoteTy, FuncId, GlobalId, ScalarTy, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, ConvOp, ExecMode, GlslOp, IoDir, MemAccess, StorageClass, Type, UnOp,
};

/// The builder's error for a value the declarations do not hold.
fn dangling_value() -> crate::spirv::error::BuildError {
    crate::spirv::error::BuildError::Dangling(crate::spirv::error::Dangling::Value(SValue::new(
        u32::MAX,
    )))
}

fn not_lowered() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Dispatch)).into()
}

/// A Metal kernel builtin the dispatch family derives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelBuiltin {
    ThreadPositionInGrid,
    ThreadPositionInThreadgroup,
    ThreadgroupPositionInGrid,
    ThreadsPerThreadgroup,
    ThreadsPerGrid,
    ThreadgroupsPerGrid,
    ThreadIndexInThreadgroup,
    ThreadIndexInSimdgroup,
    SimdgroupIndexInThreadgroup,
    ThreadsPerSimdgroup,
    SimdgroupsPerThreadgroup,
    ThreadIndexInQuadgroup,
    QuadgroupIndexInThreadgroup,
    QuadgroupsPerThreadgroup,
    DispatchThreadsPerThreadgroup,
    DispatchSimdgroupsPerThreadgroup,
    DispatchQuadgroupsPerThreadgroup,
    /// A tile function's `[[render_target_array_index]]`: 0, the pass being one that is not layered
    /// (a layered pass of a tile function is the consumer's to refuse).
    RenderTargetArrayIndex,
}

impl KernelBuiltin {
    /// Every builtin of a compute kernel (a tile function also reads `RenderTargetArrayIndex`).
    pub const ALL: [KernelBuiltin; 17] = [
        KernelBuiltin::ThreadPositionInGrid,
        KernelBuiltin::ThreadPositionInThreadgroup,
        KernelBuiltin::ThreadgroupPositionInGrid,
        KernelBuiltin::ThreadsPerThreadgroup,
        KernelBuiltin::ThreadsPerGrid,
        KernelBuiltin::ThreadgroupsPerGrid,
        KernelBuiltin::ThreadIndexInThreadgroup,
        KernelBuiltin::ThreadIndexInSimdgroup,
        KernelBuiltin::SimdgroupIndexInThreadgroup,
        KernelBuiltin::ThreadsPerSimdgroup,
        KernelBuiltin::SimdgroupsPerThreadgroup,
        KernelBuiltin::ThreadIndexInQuadgroup,
        KernelBuiltin::QuadgroupIndexInThreadgroup,
        KernelBuiltin::QuadgroupsPerThreadgroup,
        KernelBuiltin::DispatchThreadsPerThreadgroup,
        KernelBuiltin::DispatchSimdgroupsPerThreadgroup,
        KernelBuiltin::DispatchQuadgroupsPerThreadgroup,
    ];

    /// The kernel builtin of ABI builtin `b`. The stage-in region's `[[grid_origin]]` and
    /// `[[grid_size]]` are `lower::stage_io`'s, and the render target array index is a tile
    /// function's (refused in any other kernel by [`plan_kernel`]); any other render-stage builtin
    /// is not a kernel's.
    pub fn of(b: &Builtin) -> Result<KernelBuiltin, Error> {
        use KernelBuiltin as K;
        Ok(match b {
            Builtin::ThreadPositionInGrid => K::ThreadPositionInGrid,
            Builtin::ThreadPositionInThreadgroup => K::ThreadPositionInThreadgroup,
            Builtin::ThreadgroupPositionInGrid => K::ThreadgroupPositionInGrid,
            Builtin::ThreadsPerThreadgroup => K::ThreadsPerThreadgroup,
            Builtin::ThreadsPerGrid => K::ThreadsPerGrid,
            Builtin::ThreadgroupsPerGrid => K::ThreadgroupsPerGrid,
            Builtin::ThreadIndexInThreadgroup => K::ThreadIndexInThreadgroup,
            Builtin::ThreadIndexInSimdgroup => K::ThreadIndexInSimdgroup,
            Builtin::SimdgroupIndexInThreadgroup => K::SimdgroupIndexInThreadgroup,
            Builtin::ThreadsPerSimdgroup => K::ThreadsPerSimdgroup,
            Builtin::SimdgroupsPerThreadgroup => K::SimdgroupsPerThreadgroup,
            Builtin::ThreadIndexInQuadgroup => K::ThreadIndexInQuadgroup,
            Builtin::QuadgroupIndexInThreadgroup => K::QuadgroupIndexInThreadgroup,
            Builtin::QuadgroupsPerThreadgroup => K::QuadgroupsPerThreadgroup,
            Builtin::DispatchThreadsPerThreadgroup => K::DispatchThreadsPerThreadgroup,
            Builtin::DispatchSimdgroupsPerThreadgroup => K::DispatchSimdgroupsPerThreadgroup,
            Builtin::DispatchQuadgroupsPerThreadgroup => K::DispatchQuadgroupsPerThreadgroup,
            // A kernel reads the layer it works on only as a tile function.
            Builtin::RenderTargetArrayIndex => K::RenderTargetArrayIndex,
            _ => return Err(not_lowered()),
        })
    }

    fn bit(self) -> u32 {
        1 << (self as u32)
    }

    /// Whether the builtin is a 3-component vector (`uint3`; a `uint` parameter reads `x`).
    pub fn is_vector(self) -> bool {
        use KernelBuiltin as K;
        matches!(
            self,
            K::ThreadPositionInGrid
                | K::ThreadPositionInThreadgroup
                | K::ThreadgroupPositionInGrid
                | K::ThreadsPerThreadgroup
                | K::ThreadsPerGrid
                | K::ThreadgroupsPerGrid
                | K::DispatchThreadsPerThreadgroup
        )
    }

    /// Whether the grid alone bounds the builtin's value, which then may not fit a `ushort`; any
    /// other's does.
    fn grid_sized(self) -> bool {
        use KernelBuiltin as K;
        matches!(
            self,
            K::ThreadPositionInGrid
                | K::ThreadgroupPositionInGrid
                | K::ThreadsPerGrid
                | K::ThreadgroupsPerGrid
        )
    }

    /// Whether the builtin depends on the region of a multi-region dispatch.
    pub fn reads_grid(self) -> bool {
        use KernelBuiltin as K;
        matches!(
            self,
            K::ThreadPositionInGrid
                | K::ThreadgroupPositionInGrid
                | K::ThreadsPerGrid
                | K::ThreadgroupsPerGrid
                | K::DispatchThreadsPerThreadgroup
                | K::DispatchSimdgroupsPerThreadgroup
                | K::DispatchQuadgroupsPerThreadgroup
        )
    }

    /// Whether the builtin answers Metal's threadgroup size, which a tile function compiled under
    /// `threadgroupSizeMatchesTileSize` takes from the tile: the region's nominal size there, where
    /// any other kernel answers its own threadgroup.
    pub fn follows_tile(self) -> bool {
        use KernelBuiltin as K;
        matches!(
            self,
            K::ThreadsPerThreadgroup | K::SimdgroupsPerThreadgroup | K::QuadgroupsPerThreadgroup
        )
    }

    /// Whether the builtin's answer depends on the tile pipeline's
    /// `threadgroupSizeMatchesTileSize` (`RuntimeFact::TileThreadgroup`): one of
    /// [`Self::follows_tile`], a `dispatch_` size, the position in the grid, the threads per grid,
    /// or the thread or quadgroup index in the threadgroup.
    fn tile_sized_answer(self) -> bool {
        use KernelBuiltin as K;
        self.follows_tile()
            || matches!(
                self,
                K::DispatchThreadsPerThreadgroup
                    | K::DispatchSimdgroupsPerThreadgroup
                    | K::DispatchQuadgroupsPerThreadgroup
                    | K::ThreadPositionInGrid
                    | K::ThreadsPerGrid
                    | K::ThreadIndexInThreadgroup
                    | K::ThreadIndexInQuadgroup
                    | K::QuadgroupIndexInThreadgroup
            )
    }

    /// Whether using the builtin makes the function's simd class `LaneArithmetic`.
    pub fn lane_arithmetic(self) -> bool {
        use KernelBuiltin as K;
        matches!(
            self,
            K::ThreadIndexInSimdgroup
                | K::SimdgroupIndexInThreadgroup
                | K::SimdgroupsPerThreadgroup
                | K::ThreadsPerSimdgroup
        )
    }
}

/// A set of [`KernelBuiltin`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BuiltinSet(u32);

impl BuiltinSet {
    /// The set of `bs`.
    #[cfg(test)]
    pub fn of(bs: &[KernelBuiltin]) -> BuiltinSet {
        let mut s = BuiltinSet::default();
        for b in bs {
            s.insert(*b);
        }
        s
    }

    pub fn insert(&mut self, b: KernelBuiltin) {
        self.0 |= b.bit();
    }

    pub fn contains(self, b: KernelBuiltin) -> bool {
        self.0 & b.bit() != 0
    }

    /// Whether any builtin of the set satisfies `f`.
    pub fn any(self, f: impl Fn(KernelBuiltin) -> bool) -> bool {
        KernelBuiltin::ALL
            .iter()
            .any(|b| self.contains(*b) && f(*b))
    }
}

/// The lanes of a builtin's `u32`/`uvec3` value its parameter takes, as the 32-bit integers an
/// integer parameter of any width up to 32 bits is held in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Projection {
    /// The value, or `x` of a vector builtin.
    Scalar,
    /// The first `len` (2 or 3) components of a vector builtin.
    Vector { len: u8 },
}

impl Projection {
    /// The projection of builtin `b` onto lowered representation `lowered`, if one exists.
    pub fn of(b: KernelBuiltin, lowered: &DemoteTy) -> Option<Projection> {
        match lowered {
            DemoteTy::Vector { .. } if !b.is_vector() => None,
            _ => Projection::of_uvec3(lowered),
        }
    }

    /// The projection of a `uvec3` value (or its `x` for a scalar) onto lowered representation
    /// `lowered`, if one exists: 32-bit integers of 1 to 3 lanes.
    pub fn of_uvec3(lowered: &DemoteTy) -> Option<Projection> {
        const WORD: ScalarTy = ScalarTy::Int { bits: 32 };
        match *lowered {
            DemoteTy::Scalar(WORD) => Some(Projection::Scalar),
            DemoteTy::Vector {
                elem: WORD,
                len: len @ (2 | 3),
            } => Some(Projection::Vector { len }),
            _ => None,
        }
    }
}

/// One used builtin parameter of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedParam {
    /// The LLVM parameter index.
    pub param: u32,
    pub builtin: KernelBuiltin,
    pub projection: Projection,
    /// The form of its AIR type.
    pub form: Form,
}

/// How a kernel's Vulkan workgroup size is expressed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalSizeForm {
    /// `WorkgroupSize = (sx, sy, sz)`, each a `SpecKey::LocalSize` specialization constant.
    Spec,
    /// `WorkgroupSize = (sn, 1, 1)`, `sn = sx·sy·sz` the `SpecKey::FlatLocalSize` constant: the
    /// flattened Direct and Cluster32 tiers.
    Flat,
}

/// The dispatch plan of a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchPlan {
    pub local_size: LocalSizeForm,
    /// The builtins the kernel reads.
    pub builtins: BuiltinSet,
    /// Whether the kernel reads a grid builtin, so it declares `MultiRegion` and reads the
    /// `DispatchRegion` push field under it.
    pub multi_region: bool,
    /// Every used builtin parameter, by parameter index.
    pub params: Vec<PlannedParam>,
    /// The kernel is a tile function: its threads take Metal's tile-dispatch layout.
    pub tile: bool,
    /// The tile function's threadgroup is the tile
    /// (`LoweringInputs::threadgroup_size_matches_tile_size`): the builtins
    /// [`KernelBuiltin::follows_tile`] read the region's nominal size, and its thread index is
    /// `simdgroup · 32 + lane`.
    pub tile_sized: bool,
    /// The specialization keys of its threadgroup size and grid form: an object function's own, the
    /// kernel's for every other stage.
    pub keys: DispatchKeys,
    /// An object function: its draw's pieces each run `nx · ny · nz` of Metal's threadgroups, so
    /// its threadgroup's number adds `DrawIndex · nx · ny · nz` ([`KernelDecl::folded`]).
    pub folded_groups: bool,
    /// An object function, or a kernel under `LoweringInputs::partial_threadgroups`
    /// (`lower::mesh::plan_partial_groups`): where its region says so ([`NONUNIFORM`]), its
    /// threadgroup runs only the threads Metal's partial threadgroup has (the module docs). It
    /// declares `MultiRegion` and reads the region whatever builtins it reads.
    pub partial_groups: bool,
    /// Of `partial_groups`, a kernel that does not observe its threadgroup partition: under
    /// `MultiRegion` 1 its
    /// workgroup is one tile of the grid whose power-of-two sides the region's nominal size gives
    /// ([`grid_tile`]), and an invocation past the region's grid returns before the body, whatever
    /// the region's flags; under `MultiRegion` 0 it runs at its pipeline's size (the module docs'
    /// grid tiles).
    pub grid_edge: bool,
    /// The subgroup size the pipeline pins in a flattened tier
    /// (`SubgroupRequirement::size`): `lin` multiplies the subgroup index by it as a constant and
    /// never reads `SubgroupSize`. `None` outside the flattened tiers and where the stage pins no
    /// size, where `lin` reads the builtin.
    pub pinned_subgroup_size: Option<u32>,
    /// A kernel of the [`LocalSizeForm::Spec`] form: it declares `SpecKey::DeepThreadgroup`, under
    /// which its threadgroup runs as one row (the module docs).
    pub deep: bool,
    /// A kernel whose private arena lives in device memory (`memory::plan::ArenaLayout::device`):
    /// each invocation reaches its slot by its index in its dispatch ([`KernelDecl::arena_slot`]).
    pub private_arena: bool,
    /// An object or mesh function: its workgroup is its pipeline's stated maximum `(sx, sy, sz)`,
    /// made once at the pipeline's creation, and Metal's threadgroup of each draw is always the
    /// region's nominal size `L` within it (the module docs' threadgroups at the stated maximum).
    pub at_max: bool,
    /// The most threads a kernel's threadgroup has on the device
    /// (`maxComputeWorkGroupInvocations`), within which the pipeline's `sx · sy · sz` stays; `None`
    /// for a tile, object or mesh function, whose threads the region or its tile lays out.
    pub threads: Option<u32>,
}

/// The dispatch family's module-scope objects: the kernel's, when the plan has one.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    pub kernel: Option<KernelDecl>,
}

/// The builtin and projection of builtin parameter `b`, or its refusal: a builtin outside the
/// kernel set, or a parameter type whose lowered representation no projection produces.
fn plan_param(cx: &SelectCx<'_>, b: &ParamBinding) -> Result<PlannedParam, Error> {
    let ParamRole::Builtin(bi) = &b.role else {
        return Err(cx.invariant("a non-builtin parameter routed to dispatch"));
    };
    let builtin = KernelBuiltin::of(bi)?;
    if builtin == KernelBuiltin::RenderTargetArrayIndex && !crate::lower::access::tile::is_tile(cx)
    {
        return Err(crate::lower::access::tile::needs_tile());
    }
    let v = Value::Arg(ArgIdx::new(b.param));
    let ty = cx
        .value_ty(v)
        .ok_or_else(|| cx.invariant("a builtin parameter without a type"))?;
    let lowered = cx.lowered_repr(v, ty)?;
    let projection = Projection::of(builtin, &lowered).ok_or_else(not_lowered)?;
    Ok(PlannedParam {
        param: b.param,
        builtin,
        projection,
        form: arith::legal::form_on(cx.entry, cx.profile, ty)?,
    })
}

/// Whether the function is a tile function whose threadgroup is the tile
/// (`LoweringInputs::threadgroup_size_matches_tile_size`).
fn tile_sized(cx: &SelectCx<'_>) -> bool {
    crate::lower::access::tile::is_tile(cx) && cx.inputs.threadgroup_size_matches_tile_size
}

/// Whether builtin `b` reads the `DispatchRegion` push field under `MultiRegion`: a grid builtin,
/// or, in a tile function whose threadgroup is the tile, one that answers the threadgroup's size.
fn reads_region(b: KernelBuiltin, tile_sized: bool) -> bool {
    b.reads_grid() || (tile_sized && b.follows_tile())
}

/// Whether a kernel's partial-threadgroups variant runs its grid in tiles
/// ([`DispatchPlan::grid_edge`]): a kernel that does not observe its threadgroup partition
/// (`pipeline::compile::partition`, decided from its AIR), whose regions state their base on
/// every dispatch (the module docs).
fn grid_edge(cx: &SelectCx<'_>) -> bool {
    cx.stage == crate::pipeline::sym::Stage::Kernel
        && !crate::pipeline::compile::partition::observes(cx.entry)
}

/// Plan the kernel's dispatch under subgroup tier `tier`: the local-size form (flattened in the
/// Direct and Cluster32 tiers), the builtins it reads, and its facts.
pub fn plan_kernel(cx: &mut SelectCx<'_>, tier: Tier) -> Result<DispatchPlan, Error> {
    let local_size = match tier {
        Tier::Direct | Tier::Cluster32 => LocalSizeForm::Flat,
        _ => LocalSizeForm::Spec,
    };
    let mut builtins = BuiltinSet::default();
    let mut params = Vec::new();
    for b in &cx.entry.ep.params {
        if !matches!(b.role, ParamRole::Builtin(_)) || !cx.used.contains(&b.param) {
            continue;
        }
        // The stage-in region's builtins are `lower::stage_io`'s, and so is a mesh function's
        // amplification.
        if matches!(
            b.role,
            ParamRole::Builtin(
                Builtin::StageInGridOrigin
                    | Builtin::StageInGridSize
                    | Builtin::AmplificationId
                    | Builtin::AmplificationCount
            )
        ) {
            continue;
        }
        let p = plan_param(cx, b)?;
        builtins.insert(p.builtin);
        params.push(p);
    }
    // A `[[stage_in]]` attribute stepping by thread position reads it at entry.
    if cx.families.stage_io.reads_grid_position {
        builtins.insert(KernelBuiltin::ThreadPositionInGrid);
    }
    // A slice write every invocation shares reads its thread's index (`texture::cooperative`).
    if !cx.families.texture.cooperative.is_empty() {
        builtins.insert(KernelBuiltin::ThreadIndexInThreadgroup);
    }
    // An object or mesh function's wrapper reads its thread and its threadgroup's threads.
    if crate::lower::mesh::wraps(&cx.families.mesh) {
        for b in crate::lower::mesh::BUILTINS {
            builtins.insert(b);
        }
    }
    let tile_sized = tile_sized(cx);
    // A partial object threadgroup's threads come from the region.
    let partial_groups = cx.families.mesh.partial_groups;
    let multi_region = builtins.any(|b| reads_region(b, tile_sized)) || partial_groups;
    // The answers of the builtins its own parameters read follow the pipeline's flag.
    if crate::lower::access::tile::is_tile(cx)
        && params.iter().any(|p| p.builtin.tile_sized_answer())
    {
        cx.facts.insert(RuntimeFact::TileThreadgroup { tile_sized });
    }
    let folded_groups = cx.stage == crate::pipeline::sym::Stage::Object;
    let mut pinned_subgroup_size = None;
    if local_size == LocalSizeForm::Flat {
        let req = if cx.families.simd.quad_free {
            subgroup::quad_requirement(cx.stage, &cx.profile.fields().subgroup)
        } else {
            subgroup::requirement(tier, cx.stage, &cx.profile.fields().subgroup)
        };
        pinned_subgroup_size = req.size;
        cx.facts.insert(RuntimeFact::LocalSizeConstraint {
            multiple: req.local_size_multiple,
        });
    }
    let grid_edge = partial_groups && grid_edge(cx);
    if grid_edge {
        cx.facts.insert(RuntimeFact::GridTiles);
    }
    let deep = local_size == LocalSizeForm::Spec && cx.stage == crate::pipeline::sym::Stage::Kernel;
    Ok(DispatchPlan {
        local_size,
        builtins,
        multi_region,
        params,
        tile: crate::lower::access::tile::is_tile(cx),
        tile_sized,
        keys: SpecKey::dispatch_keys(cx.stage),
        folded_groups,
        partial_groups,
        grid_edge,
        pinned_subgroup_size,
        deep,
        private_arena: cx.memory.priv_arena.device,
        at_max: matches!(
            cx.stage,
            crate::pipeline::sym::Stage::Object | crate::pipeline::sym::Stage::Mesh
        ),
        threads: (cx.stage == crate::pipeline::sym::Stage::Kernel
            && !crate::lower::access::tile::is_tile(cx))
        .then(|| cx.profile.limits().max_compute_work_group_invocations),
    })
}

/// Plan a used dispatch builtin parameter of a kernel: a builtin the family derives, of a type
/// whose lowered representation a projection produces. A grid builtin adds the `DispatchRegion`
/// push field, and a simd-lane builtin raises the simd class to `LaneArithmetic`.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    let p = plan_param(cx, b)?;
    if reads_region(p.builtin, tile_sized(cx)) {
        cx.push.insert(PushField::DispatchRegion);
    }
    if p.builtin.lane_arithmetic() && cx.simd == SimdClass::None {
        cx.simd = SimdClass::LaneArithmetic;
    }
    Ok(())
}

/// Return from the function where `runs` fails.
fn return_unless(fb: &mut FunctionBuilder<'_>, runs: SValue) -> BResult<()> {
    let past = fb.unary(UnOp::LogicalNot, runs)?;
    let leave: ArmFn<'_, ()> = Box::new(|fb, _| {
        fb.ret(None)?;
        Ok(ArmEnd::Exits)
    });
    fb.if_(&mut (), past, leave, None)?;
    Ok(())
}

/// The work before the body, in the function's first block: derive each dispatch builtin parameter
/// the body reads ([`DispatchPlan::params`]) once and hold it for every block, which that block
/// dominates. Where the body first uses a parameter never moves its derivation, so a use that
/// canonicalization deletes cannot change how often the others derive it; a parameter the body does
/// not read is not derived.
pub fn emit_entry(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let Some(plan) = cx.plan.dispatch.as_ref() else {
        return Ok(());
    };
    // The private arena's slot, in the first block, which every access of the arena reads.
    if plan.private_arena {
        cx.arena_slot(fb)?;
    }
    // An object function's workgroup past Metal's last threadgroup returns before the body, as a
    // whole: the test reads only workgroup-uniform values.
    if plan.folded_groups {
        let decl: &crate::lower::emit::Declared = cx.decl;
        let Some(decl) = decl.families.dispatch.kernel.as_ref() else {
            return Err(cx.fail("folded groups without the function's declarations"));
        };
        let (_, inside) =
            decl.folded(fb, &mut |fb| cx.push_field(fb, PushField::DispatchRegion))?;
        return_unless(fb, inside)?;
    }
    // An invocation past a partial threadgroup's threads, or past the grid on a grid edge, returns
    // before the body, or, where the body is walked predicated for its barriers, walks it never
    // live.
    if plan.partial_groups {
        let decl: &crate::lower::emit::Declared = cx.decl;
        let Some(decl) = decl.families.dispatch.kernel.as_ref() else {
            return Err(cx.fail("partial threadgroups without the kernel's declarations"));
        };
        let mut region =
            |fb: &mut FunctionBuilder<'_>| cx.push_field(fb, PushField::DispatchRegion);
        if plan.grid_edge {
            // A grid tile's invocation past the grid returns (under either `MultiRegion`) where
            // its region is flagged ragged: only inside that uniform branch does it decode its
            // position and compare it with the region's last thread. An unflagged region (a
            // grid the workgroups divide, an indirect dispatch's, which states no grid) runs no
            // test, and the body derives its position where it reads it.
            let ragged = decl.region_ragged(fb, &mut region)?;
            let test: ArmFn<'_, ()> = Box::new(|fb, _| {
                let pos = decl.edge_position(fb, &mut region)?;
                let last = decl.edge_last(fb, &mut region)?;
                let below = fb.binary(BinOp::ULessThanEqual, pos, last)?;
                let inside = fb.unary(UnOp::All, below)?;
                return_unless(fb, inside)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            fb.if_(&mut (), ragged, test, None)?;
        } else if let Some((live, threads)) = decl.live(fb, &mut region)? {
            let walked = cx
                .plan
                .families
                .simd
                .predication
                .as_ref()
                .is_some_and(|p| p.partial_groups);
            if walked {
                cx.entry_live = Some(live);
                cx.entry_threads = Some(threads);
            } else {
                return_unless(fb, live)?;
            }
        }
    }
    let entry = cx.entry;
    for p in &plan.params {
        let binding = entry.ep.params.iter().find(|b| b.param == p.param);
        let (Some(b), Some(v)) = (binding, cx.plan.values.id(Value::Arg(ArgIdx::new(p.param))))
        else {
            return Err(cx.fail(format!("dispatch parameter {} is out of range", p.param)));
        };
        let x = param_value(cx, fb, b)?;
        cx.hold(v, x);
    }
    Ok(())
}

/// The variable a wrapper writes a `uvec3` of the body's to ([`wrap_entry`]).
fn var_of_the_wrapper(mb: &mut ModuleBuilder, uvec3: TypeId) -> BResult<GlobalId> {
    mb.plain_global(StorageClass::Private, uvec3, None)
}

/// The most threadgroups an indirect dispatch runs in rounds: `u32`'s, less the most workgroups
/// a dispatch has along an axis (Vulkan asks 65,535 of a device, and a consumer launches no
/// more), so a round's step never wraps. Each threadgroup's threads keep more than 16 KiB, so no
/// device runs as many before it calls the dispatch hung.
const MOST_GROUPS: u64 = 0xFFFF_0000;

/// The entry-wrapper hook of a kernel that runs in rounds (the module docs): `body` between
/// writing the threadgroup it runs to its variables, once for each of the workgroup's rounds. Any
/// other function's body is its entry.
pub fn wrap_entry(cx: &mut EmitCx<'_>, mb: &mut ModuleBuilder, body: FuncId) -> BResult<FuncId> {
    let decl: &crate::lower::emit::Declared = cx.decl;
    let Some(kernel) = decl.families.dispatch.kernel.as_ref() else {
        return Ok(body);
    };
    let (Some((launched, counted)), Some(at), Some(groups)) =
        (kernel.launched, kernel.workgroup_id, kernel.num_workgroups)
    else {
        return Ok(body);
    };
    let uvec3 = kernel.uvec3;
    let void = mb.ty(Type::Void)?;
    let mut fb = mb.function(void)?;
    let address = cx.push_field(&mut fb, PushField::GroupCountsAddress)?;
    let counted = fb.module().const_value(counted)?;
    let workgroup = kernel.load(&mut fb, Some(launched[0]))?;
    let workgroups = kernel.load(&mut fb, Some(launched[1]))?;
    let read: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let counts = crate::lower::access::group_counts(fb, address)?;
        Ok(ArmEnd::FallThrough(vec![
            fb.composite_construct(uvec3, &counts)?
        ]))
    });
    let own: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![workgroups])));
    let counts = fb.if_(&mut (), counted, read, Some(own))?;
    let counts = *counts.0.first().ok_or_else(dangling_value)?;
    let held = fb.module().global_value(groups)?;
    fb.store(held, counts, MemAccess::default())?;
    // The rounds: from the workgroup's index by the dispatch's workgroups to Metal's threadgroups,
    // or, in a pipeline of dispatches the consumer counts, the one round of its own.
    let [zero, one] = [fb.u32_value(0)?, fb.u32_value(1)?];
    let [cx_, cy, cz] = [0, 1, 2].map(|axis| fb.composite_extract(counts, &[axis]));
    let (width, height, depth) = (cx_?, cy?, cz?);
    let u64_ = fb.uint_ty(64)?;
    let mut total = fb.convert(ConvOp::UConvert, width, u64_)?;
    for side in [height, depth] {
        let side = fb.convert(ConvOp::UConvert, side, u64_)?;
        total = fb.binary(BinOp::IMul, total, side)?;
    }
    let most = fb.u64_value(MOST_GROUPS)?;
    let past = fb.binary(BinOp::UGreaterThan, total, most)?;
    let total = fb.select(past, most, total)?;
    let u32_ = fb.uint_ty(32)?;
    let total = fb.convert(ConvOp::UConvert, total, u32_)?;
    let index = fb.composite_extract(workgroup, &[0])?;
    let step = fb.composite_extract(workgroups, &[0])?;
    let first = fb.select(counted, index, zero)?;
    let step = fb.select(counted, step, one)?;
    let limit = fb.select(counted, total, one)?;
    fb.strided(cx, (first, step), limit, move |fb, cx, round| {
        let later = fb.binary(BinOp::INotEqual, round, first)?;
        let again: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
            crate::lower::access::local::start_again(cx, fb)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(cx, later, again, None)?;
        // Metal's threadgroup `round` of the counts, along x, then y, then z: no count is 0
        // where a round runs.
        let x = fb.binary(BinOp::UMod, round, width)?;
        let rows = fb.binary(BinOp::UDiv, round, width)?;
        let y = fb.binary(BinOp::UMod, rows, height)?;
        let z = fb.binary(BinOp::UDiv, rows, height)?;
        let place = fb.composite_construct(uvec3, &[x, y, z])?;
        let place = fb.select(counted, place, workgroup)?;
        let held = fb.module().global_value(at)?;
        fb.store(held, place, MemAccess::default())?;
        fb.call(body, &[])?;
        Ok(())
    })?;
    fb.ret(None)?;
    fb.finish()
}

/// The value of dispatch builtin parameter `b` in its lowered representation, derived in the open
/// block ([`emit_entry`] derives each in the function's first block).
fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<SValue> {
    let (plan, decl): (&Plan, &crate::lower::emit::Declared) = (cx.plan, cx.decl);
    let planned = plan
        .dispatch
        .as_ref()
        .and_then(|d| d.params.iter().find(|p| p.param == b.param))
        .copied();
    let decl = decl.families.dispatch.kernel.as_ref();
    let (Some(p), Some(decl)) = (planned, decl) else {
        return Err(cx.fail(format!("parameter {} has no dispatch value", b.param)));
    };
    let raw = decl.value(fb, p.builtin, &mut |fb| {
        cx.push_field(fb, PushField::DispatchRegion)
    })?;
    match project(fb, raw, p.projection)? {
        // A narrower parameter holds the value's low bits; every other builtin's value fits it.
        Some(x) if p.builtin.grid_sized() => arith::ops::mask(fb, p.form, x),
        Some(x) => Ok(x),
        None => Err(cx.fail(format!("parameter {} has no projection", b.param))),
    }
}

/// The kernel's thread position in the grid (a `uvec3`), derived in the open block: what a
/// `[[stage_in]]` attribute stepping by thread position reads, which [`plan_kernel`] declares the
/// builtins of.
pub fn grid_position(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let decl: &crate::lower::emit::Declared = cx.decl;
    let Some(decl) = decl.families.dispatch.kernel.as_ref() else {
        return Err(cx.fail("a grid position outside a kernel"));
    };
    decl.value(fb, KernelBuiltin::ThreadPositionInGrid, &mut |fb| {
        cx.push_field(fb, PushField::DispatchRegion)
    })
}

/// The lanes of a builtin's `u32`/`uvec3` value `v` that `p` takes, or `None` where `v` does not
/// have them.
pub fn project(fb: &mut FunctionBuilder<'_>, v: SValue, p: Projection) -> BResult<Option<SValue>> {
    let ty = fb.value_ty(v)?;
    let vector = matches!(fb.module().types().get(ty)?, Type::Vector { .. });
    Ok(match p {
        Projection::Scalar if vector => Some(fb.composite_extract(v, &[0])?),
        Projection::Scalar => Some(v),
        Projection::Vector { len } if vector && len < 3 => {
            let lanes: Vec<u32> = (0..u32::from(len)).collect();
            Some(fb.vector_shuffle(v, v, &lanes)?)
        }
        Projection::Vector { .. } if vector => Some(v),
        Projection::Vector { .. } => None,
    })
}

/// The kernel's specialization constants and the Vulkan builtin variables its builtins read.
#[derive(Clone, Debug)]
pub struct KernelDecl {
    pub form: LocalSizeForm,
    /// A tile function's thread layout ([`KernelDecl::tile_pos`]).
    tile: bool,
    /// The tile function's threadgroup is the tile ([`DispatchPlan::tile_sized`]).
    tile_sized: bool,
    /// An object function's `DrawIndex`, its draw's piece, with which it folds Metal's group counts
    /// into its draw ([`DispatchPlan::folded_groups`], [`KernelDecl::folded`]).
    draw_index: Option<GlobalId>,
    uvec3: TypeId,
    /// `sx, sy, sz`.
    size: [ConstId; 3],
    /// The `WorkgroupSize` composite.
    workgroup: ConstId,
    /// `SpecKey::DeepThreadgroup`, where the plan declares it ([`DispatchPlan::deep`]).
    deep: Option<ConstId>,
    /// The `MultiRegion` specialization constant, when the kernel reads a grid builtin. A kernel
    /// tells a region of a dispatch the host knows (`dispatchThreads`, `dispatchThreadgroups`, or
    /// a split of either, whose region the `DispatchRegion` push field states) from a whole
    /// dispatch whose grid the GPU holds (an indirect one) by the region's grid: `region[1].xyz`
    /// is Metal's `threads_per_grid` for every dispatch the host knows, and all 0 for an indirect
    /// one, so one pipeline runs both. The base is the region's on every dispatch, and the
    /// constant says only whether `L` is the region's nominal size.
    multi_region: Option<ConstId>,
    local_id: Option<GlobalId>,
    local_index: Option<GlobalId>,
    /// The position of the threadgroup the body runs in its dispatch, and the dispatch's
    /// threadgroups: `WorkgroupId` and `NumWorkgroups`, or in a kernel that runs in rounds the
    /// variables its wrapper writes them to ([`wrap_entry`]).
    workgroup_id: Option<GlobalId>,
    num_workgroups: Option<GlobalId>,
    /// `WorkgroupId` and `NumWorkgroups` of a kernel that runs in rounds, and its
    /// `SpecKey::CountedGroups`.
    launched: Option<([GlobalId; 2], ConstId)>,
    subgroup_id: Option<GlobalId>,
    /// `SubgroupSize`, declared only where the stage pins no size ([`Self::pinned_subgroup_size`]).
    subgroup_size: Option<GlobalId>,
    subgroup_local: Option<GlobalId>,
    /// The subgroup size the pipeline pins ([`DispatchPlan::pinned_subgroup_size`]).
    pinned_subgroup_size: Option<u32>,
    /// A function whose threadgroup may be partial ([`DispatchPlan::partial_groups`]).
    partial_groups: bool,
    /// Its threadgroups run whole, its invocations past the grid return
    /// ([`DispatchPlan::grid_edge`]).
    grid_edge: bool,
    /// Metal's threadgroup is the region's `L` within a workgroup of the stated maximum
    /// ([`DispatchPlan::at_max`]).
    at_max: bool,
}

/// Declare the kernel's workgroup size (module scope, before the entry is declared), its
/// specialization constants, and its builtin variables. A non-kernel plan declares nothing.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    _modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let Some(dp) = &plan.dispatch else {
        return Ok(Declared::default());
    };
    Ok(Declared {
        kernel: Some(KernelDecl::declare(mb, dp)?),
    })
}

/// Declare the specialization constant of threadgroup argument `index`'s length
/// (`SpecKey::TgLength`, a `u32` byte length with default `default`): the length of a threadgroup
/// argument is set by `setThreadgroupMemoryLength` and reaches the module by specialization. The
/// arena lowering sizes the argument's array from it.
pub fn threadgroup_length(mb: &mut ModuleBuilder, index: u32, default: u32) -> BResult<ConstId> {
    let u32_ = mb.uint_ty(32)?;
    mb.spec(
        SpecKey::TgLength(index),
        u32_,
        ConstBits(u64::from(default)),
    )
}

/// What the kernel's builtins read.
struct Needs {
    lin: bool,
    local_pos: bool,
    workgroup_id: bool,
    num_workgroups: bool,
}

impl Needs {
    fn of(dp: &DispatchPlan) -> Needs {
        use KernelBuiltin as K;
        let has = |b| dp.builtins.contains(b);
        // A grid edge tests every invocation's position in the grid, whatever builtins it reads.
        let local_pos =
            has(K::ThreadPositionInThreadgroup) || has(K::ThreadPositionInGrid) || dp.grid_edge;
        // A partial object threadgroup counts its threads from its position and its own `lin`.
        let partial = dp.partial_groups;
        // An object function counts its threadgroup from its workgroup's position and the
        // dispatch's size, whatever builtins it reads.
        let folded = dp.folded_groups;
        // A tile function derives its position from `lin` in every tier.
        let lin = [
            K::ThreadIndexInThreadgroup,
            K::ThreadIndexInSimdgroup,
            K::SimdgroupIndexInThreadgroup,
            K::ThreadIndexInQuadgroup,
            K::QuadgroupIndexInThreadgroup,
        ]
        .into_iter()
        .any(has)
            || (local_pos && (dp.local_size == LocalSizeForm::Flat || dp.tile))
            || partial;
        // A private arena in device memory counts its slot from the workgroup's position.
        let arena = dp.private_arena;
        Needs {
            lin,
            local_pos,
            workgroup_id: folded
                || partial
                || arena
                || has(K::ThreadPositionInGrid)
                || has(K::ThreadgroupPositionInGrid),
            num_workgroups: folded
                || arena
                || has(K::ThreadsPerGrid)
                || has(K::ThreadgroupsPerGrid),
        }
    }
}

/// The nominal local size packing of `region[0].w`: 10 bits per axis, each `L − 1`.
pub const NOMINAL_AXIS_BITS: u32 = 10;

/// `region[1].w`'s flag of a draw or dispatch whose last threadgroup along an axis runs only the
/// threads left (`drawMeshThreads` with an object function, or a kernel's ragged
/// `dispatchThreads` on its partial-threadgroups variant, the module docs): a function of
/// `DispatchPlan::partial_groups` answers that threadgroup's threads.
pub const NONUNIFORM: u32 = 1;

/// Pack Metal's nominal threads per threadgroup `l` into `region[0].w` (each axis 1..=1024).
pub fn pack_nominal(l: [u32; 3]) -> Option<u32> {
    let mut out = 0u32;
    for (i, n) in l.into_iter().enumerate() {
        if n == 0 || n > 1 << NOMINAL_AXIS_BITS {
            return None;
        }
        out |= (n - 1) << (NOMINAL_AXIS_BITS * i as u32);
    }
    Some(out)
}

/// The threads of a grid tile ([`grid_tile`]): the workgroup of a kernel's grid tiles
/// (`RuntimeFact::GridTiles`).
pub const GRID_TILE_THREADS: u32 = 256;

/// The deepest threadgroup a kernel runs as its own workgroup on `Device::from_queries`' profile:
/// one deeper runs as one row (`SpecKey::DeepThreadgroup`). The least `maxComputeWorkGroupSize[2]`
/// of the devices that profile serves (Vulkan's own minimum).
pub const DEEP_THREADGROUP: u32 = 64;

/// Every specialization constant a kernel's threadgroup of `size` decides, as `(key, value)`:
/// its `LocalSize` on each axis, its `FlatLocalSize` (`x·y·z`), its `DeepThreadgroup` (1 where it
/// is deeper than [`DEEP_THREADGROUP`], which then runs as one row of its threads) and the
/// `WorkgroupSize` part on each axis of the Vulkan workgroup it runs as, `[x·y·z, 1, 1]` where it
/// is deep, else `size`. A runtime writes each of these keys a kernel's stage declares from this
/// call, and none by hand: a kernel that declares `DeepThreadgroup` takes its workgroup from the
/// `WorkgroupSize` parts alone, plain specialization constants, so one given its `LocalSize`
/// without them would run at their defaults. An object function's threadgroup has keys of its own
/// (`SpecKey::ObjectLocalSize`), which this does not answer.
pub fn threadgroup_constants(size: [u32; 3]) -> [(SpecKey, u64); 8] {
    let [x, y, z] = size;
    let threads = x.saturating_mul(y).saturating_mul(z);
    let deep = z > DEEP_THREADGROUP;
    let [wx, wy, wz] = match deep {
        true => [threads, 1, 1],
        false => size,
    };
    [
        (SpecKey::LocalSize(Axis::X), u64::from(x)),
        (SpecKey::LocalSize(Axis::Y), u64::from(y)),
        (SpecKey::LocalSize(Axis::Z), u64::from(z)),
        (SpecKey::FlatLocalSize, u64::from(threads)),
        (SpecKey::DeepThreadgroup, u64::from(deep)),
        (SpecKey::WorkgroupSize(Axis::X), u64::from(wx)),
        (SpecKey::WorkgroupSize(Axis::Y), u64::from(wy)),
        (SpecKey::WorkgroupSize(Axis::Z), u64::from(wz)),
    ]
}

/// The tile a kernel's grid tiles (`RuntimeFact::GridTiles`) cover a grid of `threads` with: sides
/// `2^a, 2^b, 2^c` with `a + b + c = 8`, so that one workgroup of [`GRID_TILE_THREADS`] is one
/// tile, dispatched as `⌈threads / tile⌉` workgroups per axis. Of every such tile it is the first
/// in one total order: the fewest threads launched, `∏ ⌈threads_i / side_i⌉ · side_i`; then the
/// fewest tiles partly past the grid; then the shallowest (`z` side 1 first); then, where the grid
/// has two rows or more, the height nearest 2 (`|b - 1|` smallest); then the widest. A pure
/// function of the grid's extents.
///
/// A side that divides its axis's extent launches nothing past it, so where the powers of two
/// that divide the extents reach 256 between them, the tile is the first of those that divide the
/// grid. A grid that one tile holds takes the first tile that holds it, each such tile being one
/// workgroup partly past the grid. A grid of one row takes the widest tile: any other covers no more
/// of the row. Any other grid tries the 45 tiles in the order, passing over the depths that cannot
/// launch as few. A zero extent is divided by every power of two; such a grid runs nothing.
pub fn grid_tile(threads: [u32; 3]) -> [u32; 3] {
    if threads[1..] == [1, 1] {
        return [GRID_TILE_THREADS, 1, 1];
    }
    let rows = threads[1] >= 2;
    // The height nearest 2 of `lo..=hi` where the grid has rows, else the lowest (the widest).
    let height = |lo: u32, hi: u32| if rows { 1.clamp(lo, hi) } else { lo };
    let [x, y, z] = threads.map(|n| n.trailing_zeros().min(BITS));
    if x + y + z >= BITS {
        let c = BITS.saturating_sub(x + y);
        let b = height(BITS - c - x.min(BITS - c), y.min(BITS - c));
        return [1 << (BITS - c - b), 1 << b, 1 << c];
    }
    let [x, y, z] = threads.map(|n| u32::BITS - n.saturating_sub(1).leading_zeros());
    if x + y + z <= BITS {
        let b = height(y, BITS - z - x);
        return [1 << (BITS - z - b), 1 << b, 1 << z];
    }
    // A tile count is at most the product of the extents' powers of two, so nearly every grid's
    // fits in one word.
    let best = match x + y + z < u64::BITS {
        true => fewest_launched(threads, rows, u64::MAX),
        false => fewest_launched(threads, rows, u128::MAX),
    };
    best.map(|k| 1 << k)
}

/// The base-2 logarithm of [`GRID_TILE_THREADS`]: what the logarithms of a tile's sides add up to.
const BITS: u32 = GRID_TILE_THREADS.trailing_zeros();

/// The logarithms of the sides of [`grid_tile`]'s tile for a grid of `threads`, `rows` where it has
/// two rows or more: the first of every tile in the order, its count taken in `N`, whose largest
/// value is `most` and which holds every tile's count. The tiles `2^c` deep launch at least
/// `⌈z / 2^c⌉ · ⌈x·y / 2^(8 - c)⌉` tiles, so the depth that may launch the fewest is tried first and
/// one whose bound exceeds the fewest yet is passed over.
fn fewest_launched<N>(threads: [u32; 3], rows: bool, most: N) -> [u32; 3]
where
    N: Copy + Ord + From<u64> + std::ops::Mul<Output = N> + std::ops::Sub<Output = N>,
{
    let [x, y, z] = threads.map(u64::from);
    // The tiles of side `2^k` an extent of `n` takes, and those of them it fills.
    let counts = |n: u64, k: u32| ((n + (1 << k) - 1) >> k, n >> k);
    // Each depth's bound, the first of the least ahead of the rest.
    let bounds: [(N, u32); BITS as usize + 1] = std::array::from_fn(|c| {
        let c = c as u32;
        let least = N::from(counts(z, c).0) * N::from(counts(x * y, BITS - c).0);
        (least, c)
    });
    let first = bounds.into_iter().min();
    let (mut best, mut fewest) = ([0; 3], (most, most, u32::MAX));
    let others = bounds.into_iter().filter(|&bound| Some(bound) != first);
    for (bound, c) in first.into_iter().chain(others) {
        if bound > fewest.0 {
            continue;
        }
        let (rest, (tz, wz)) = (BITS - c, counts(z, c));
        // Heights 1, 0, 2, 3, ... where the grid has rows (nearest 2 first, the wider of two
        // as near), else 0, 1, 2, ... (the widest first).
        for step in 0..=rest {
            let b = match step {
                0 | 1 if rows && rest > 0 => 1 - step,
                _ => step,
            };
            let ((tx, wx), (ty, wy)) = (counts(x, rest - b), counts(y, b));
            let tiles = N::from(tx * ty) * N::from(tz);
            if tiles > fewest.0 {
                continue;
            }
            let partly = tiles - N::from(wx * wy) * N::from(wz);
            if (tiles, partly, c) < fewest {
                (best, fewest) = ([rest - b, b, c], (tiles, partly, c));
            }
        }
    }
    best
}

/// The `DispatchRegion` push field's bytes (two `uvec4`) for a region whose first threadgroup is
/// `base`, of a Metal grid of `threads` threads with nominal threadgroup size `l`.
pub fn region_bytes(base: [u32; 3], threads: [u32; 3], l: [u32; 3]) -> Option<[u8; 32]> {
    let nominal = pack_nominal(l)?;
    let words = [
        base[0], base[1], base[2], nominal, threads[0], threads[1], threads[2], 0,
    ];
    let mut out = [0u8; 32];
    for (chunk, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
    Some(out)
}

/// [`region_bytes`] of a region flagged [`NONUNIFORM`]: its threadgroups the ones `threads` fill
/// at nominal size `l` from `base`, the last along an axis running only the threads left.
pub fn nonuniform_region_bytes(base: [u32; 3], threads: [u32; 3], l: [u32; 3]) -> Option<[u8; 32]> {
    let mut out = region_bytes(base, threads, l)?;
    out[28..].copy_from_slice(&NONUNIFORM.to_le_bytes());
    Some(out)
}

/// How many threads a threadgroup of `axes` holds, or threadgroups a grid of them: `u64::MAX`
/// where three 32-bit axes multiply past 64 bits, which is past every limit.
#[inline]
pub fn total_count([x, y, z]: [u32; 3]) -> u64 {
    // Two 32-bit axes never pass 64 bits.
    (u64::from(x) * u64::from(y)).saturating_mul(u64::from(z))
}

/// A source of the `DispatchRegion` push field's value (`array<uvec4, 2>`).
pub type RegionFn<'a> = dyn FnMut(&mut FunctionBuilder<'_>) -> BResult<SValue> + 'a;

impl KernelDecl {
    /// Metal's threads per threadgroup, `sx, sy, sz`.
    pub(crate) fn threadgroup(&self) -> [ConstId; 3] {
        self.size
    }

    /// Declare the kernel's specialization constants (`sx, sy, sz`, and `sn` or `MultiRegion`
    /// when the plan needs them), its `WorkgroupSize`, and the Vulkan builtins its builtins read.
    /// The constants' defaults are a local size of 1 and one region; the planner writes the real
    /// values.
    pub fn declare(mb: &mut ModuleBuilder, dp: &DispatchPlan) -> BResult<KernelDecl> {
        let u32_ = mb.uint_ty(32)?;
        let uvec3 = mb.ty(Type::Vector { elem: u32_, len: 3 })?;
        let keys = dp.keys;
        let [sx, sy, sz] = keys.local.map(|k| mb.spec(k, u32_, ConstBits(1)));
        let size = [sx?, sy?, sz?];
        let mut deep = None;
        let workgroup = match dp.local_size {
            LocalSizeForm::Spec if dp.deep => {
                let b = mb.ty(Type::Bool)?;
                let one_row = mb.spec(SpecKey::DeepThreadgroup, b, ConstBits(0))?;
                // The workgroup's sides, which the runtime writes from `threadgroup_constants`
                // beside `sx, sy, sz` and `one_row`: plain constants, at the threadgroup's
                // defaults.
                let [x, y, z] = [Axis::X, Axis::Y, Axis::Z]
                    .map(|axis| mb.spec(SpecKey::WorkgroupSize(axis), u32_, ConstBits(1)));
                deep = Some(one_row);
                mb.workgroup_size(x?, y?, z?)?
            }
            LocalSizeForm::Spec => mb.workgroup_size(size[0], size[1], size[2])?,
            LocalSizeForm::Flat => {
                let sn = mb.spec(keys.flat, u32_, ConstBits(1))?;
                let one = mb.scalar_const(u32_, 1)?;
                mb.workgroup_size(sn, one, one)?
            }
        };
        let multi_region = match dp.multi_region {
            false => None,
            true => {
                let b = mb.ty(Type::Bool)?;
                Some(mb.spec(keys.multi_region, b, ConstBits(0))?)
            }
        };
        let needs = Needs::of(dp);
        let flat = dp.local_size == LocalSizeForm::Flat;
        // A grid tile counts by `LocalInvocationIndex` in either form, and a deep
        // threadgroup's position is unflattened from it.
        let index = (needs.lin && (!flat || dp.grid_edge))
            || (needs.local_pos && deep.is_some())
            || dp.private_arena;
        let subgroups = needs.lin && flat && !dp.grid_edge;
        use crate::spv::BuiltIn as B;
        let mut var = |on: bool, b: crate::spv::BuiltIn, ty: TypeId| -> BResult<Option<GlobalId>> {
            if on {
                mb.builtin(b, IoDir::Input, ty).map(Some)
            } else {
                Ok(None)
            }
        };
        let (workgroup_id, num_workgroups) = (
            var(needs.workgroup_id, B::WorkgroupId, uvec3)?,
            var(needs.num_workgroups, B::NumWorkgroups, uvec3)?,
        );
        let draw_index = var(dp.folded_groups, B::DrawIndex, u32_)?;
        // A private arena's kernel needs both ([`Needs::of`]).
        let (launched, workgroup_id, num_workgroups) = match (workgroup_id, num_workgroups) {
            (Some(at), Some(groups)) if dp.private_arena => {
                let b = mb.ty(Type::Bool)?;
                let counted = mb.spec(SpecKey::CountedGroups, b, ConstBits(0))?;
                let mut held = || var_of_the_wrapper(mb, uvec3);
                (Some(([at, groups], counted)), Some(held()?), Some(held()?))
            }
            (at, groups) => (None, at, groups),
        };
        let mut var = |on: bool, b: crate::spv::BuiltIn, ty: TypeId| -> BResult<Option<GlobalId>> {
            if on {
                mb.builtin(b, IoDir::Input, ty).map(Some)
            } else {
                Ok(None)
            }
        };
        Ok(KernelDecl {
            form: dp.local_size,
            tile: dp.tile,
            tile_sized: dp.tile_sized,
            draw_index,
            uvec3,
            size,
            workgroup,
            deep,
            multi_region,
            local_id: var(
                needs.local_pos && !flat && !dp.tile,
                B::LocalInvocationId,
                uvec3,
            )?,
            local_index: var(index, B::LocalInvocationIndex, u32_)?,
            workgroup_id,
            num_workgroups,
            launched,
            subgroup_id: var(subgroups, B::SubgroupId, u32_)?,
            subgroup_size: var(
                subgroups && dp.pinned_subgroup_size.is_none(),
                B::SubgroupSize,
                u32_,
            )?,
            subgroup_local: var(subgroups, B::SubgroupLocalInvocationId, u32_)?,
            pinned_subgroup_size: dp.pinned_subgroup_size,
            partial_groups: dp.partial_groups,
            grid_edge: dp.grid_edge,
            at_max: dp.at_max,
        })
    }

    /// The invocation's index in its workgroup and the workgroup's invocations, of a kernel
    /// that runs in rounds.
    pub(crate) fn invocation(&self, fb: &mut FunctionBuilder<'_>) -> BResult<(SValue, SValue)> {
        let index = self.load(fb, self.local_index)?;
        let size = fb.module().const_value(self.workgroup)?;
        Ok((index, Self::volume(fb, size)?))
    }

    /// The device address (a `u64`) of the invocation's slot of `slot_bytes` in the private
    /// arena at `arena` (`PushField::PrivateArenaAddress`): `arena + i · slot_bytes` for its index
    /// in its dispatch `i = ((wz · ny + wy) · nx + wx) · n + LocalInvocationIndex`, `n` the
    /// workgroup's invocations. The runtime keeps a dispatch's invocations under 2^32, so `i` is
    /// counted in 32 bits.
    pub(crate) fn arena_slot(
        &self,
        fb: &mut FunctionBuilder<'_>,
        arena: SValue,
        slot_bytes: u32,
    ) -> BResult<SValue> {
        let (at, groups) = match self.launched {
            Some(([at, groups], _)) => (Some(at), Some(groups)),
            None => (self.workgroup_id, self.num_workgroups),
        };
        let wg = self.load(fb, at)?;
        let groups = self.load(fb, groups)?;
        let index = self.load(fb, self.local_index)?;
        let size = fb.module().const_value(self.workgroup)?;
        let n = Self::volume(fb, size)?;
        let [wx, wy, wz] = [0, 1, 2].map(|i| fb.composite_extract(wg, &[i]));
        let [nx, ny] = [0, 1].map(|i| fb.composite_extract(groups, &[i]));
        let group = fb.binary(BinOp::IMul, wz?, ny?)?;
        let group = fb.binary(BinOp::IAdd, group, wy?)?;
        let group = fb.binary(BinOp::IMul, group, nx?)?;
        let group = fb.binary(BinOp::IAdd, group, wx?)?;
        let first = fb.binary(BinOp::IMul, group, n)?;
        let at = fb.binary(BinOp::IAdd, first, index)?;
        let u64_ = fb.uint_ty(64)?;
        let at = fb.convert(ConvOp::UConvert, at, u64_)?;
        let bytes = fb.scalar_value(u64_, u64::from(slot_bytes))?;
        let offset = fb.binary(BinOp::IMul, at, bytes)?;
        fb.binary(BinOp::IAdd, arena, offset)
    }

    fn load(&self, fb: &mut FunctionBuilder<'_>, g: Option<GlobalId>) -> BResult<SValue> {
        let Some(g) = g else {
            return Err(dangling_value());
        };
        let p = fb.module().global_value(g)?;
        fb.load(p, MemAccess::default())
    }

    fn splat(&self, fb: &mut FunctionBuilder<'_>, n: u32) -> BResult<SValue> {
        let x = fb.u32_value(n)?;
        fb.composite_construct(self.uvec3, &[x, x, x])
    }

    /// `(sx, sy, sz)`.
    fn size3(&self, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
        let [x, y, z] = self.size;
        let parts = [
            fb.module().const_value(x)?,
            fb.module().const_value(y)?,
            fb.module().const_value(z)?,
        ];
        fb.composite_construct(self.uvec3, &parts)
    }

    /// `x · y · z` of a `uvec3`.
    fn volume(fb: &mut FunctionBuilder<'_>, v: SValue) -> BResult<SValue> {
        let x = fb.composite_extract(v, &[0])?;
        let y = fb.composite_extract(v, &[1])?;
        let z = fb.composite_extract(v, &[2])?;
        let xy = fb.binary(BinOp::IMul, x, y)?;
        fb.binary(BinOp::IMul, xy, z)
    }

    /// `⌈n / d⌉` for `d > 0`, without overflow.
    fn ceil_div(&self, fb: &mut FunctionBuilder<'_>, n: SValue, d: SValue) -> BResult<SValue> {
        let vector = fb.value_ty(n)? == self.uvec3;
        let q = fb.binary(BinOp::UDiv, n, d)?;
        let r = fb.binary(BinOp::UMod, n, d)?;
        let (zero, one) = if vector {
            (self.splat(fb, 0)?, self.splat(fb, 1)?)
        } else {
            (fb.u32_value(0)?, fb.u32_value(1)?)
        };
        let partial = fb.binary(BinOp::INotEqual, r, zero)?;
        let extra = fb.select(partial, one, zero)?;
        fb.binary(BinOp::IAdd, q, extra)
    }

    /// The linear local index `lin`; a grid tile's is `LocalInvocationIndex` in either form (its
    /// kernel reads no simdgroup).
    fn lin(&self, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
        if self.grid_edge {
            return self.load(fb, self.local_index);
        }
        match self.form {
            LocalSizeForm::Spec => self.load(fb, self.local_index),
            LocalSizeForm::Flat => {
                let sg = self.load(fb, self.subgroup_id)?;
                // The size the pipeline pins, a constant: where a size is pinned the module never
                // reads `SubgroupSize`.
                let size = match self.pinned_subgroup_size {
                    Some(size) => fb.u32_value(size)?,
                    None => self.load(fb, self.subgroup_size)?,
                };
                let lane = self.load(fb, self.subgroup_local)?;
                let base = fb.binary(BinOp::IMul, sg, size)?;
                fb.binary(BinOp::IAdd, base, lane)
            }
        }
    }

    /// The position in the threadgroup: a tile function's layout of `lin` ([`Self::tile_pos`]),
    /// `LocalInvocationId`, or `lin` unflattened over `(sx, sy, sz)`; in a partial object
    /// threadgroup, `lin` unflattened over the threads it runs ([`Self::partial_threads`]).
    fn local_pos(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        if self.tile {
            let lin = self.lin(fb)?;
            return self.tile_pos(fb, lin);
        }
        let uniform = match self.form {
            LocalSizeForm::Spec => {
                let id = self.load(fb, self.local_id)?;
                match self.deep {
                    // A deep threadgroup's row, unflattened as the flattened tiers' is; any
                    // other's own position, which the driver keeps alone when it specializes.
                    Some(deep) => {
                        let index = self.load(fb, self.local_index)?;
                        let sx = fb.module().const_value(self.size[0])?;
                        let sy = fb.module().const_value(self.size[1])?;
                        let at = self.position(fb, index, [sx, sy])?;
                        let deep = fb.module().const_value(deep)?;
                        fb.select(deep, at, id)?
                    }
                    None => id,
                }
            }
            LocalSizeForm::Flat => {
                let lin = self.lin(fb)?;
                let sx = fb.module().const_value(self.size[0])?;
                let sy = fb.module().const_value(self.size[1])?;
                self.position(fb, lin, [sx, sy])?
            }
        };
        let Some((partial, threads)) = self.partial_threads(fb, region)? else {
            return Ok(uniform);
        };
        let lin = self.lin(fb)?;
        let at = self.unflatten(fb, lin, threads)?;
        fb.select(partial, at, uniform)
    }

    /// `lin` unflattened over a threadgroup of `size` threads, `x` fastest; an axis of no thread
    /// divides as one of 1, so no value is undefined.
    fn unflatten(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lin: SValue,
        size: SValue,
    ) -> BResult<SValue> {
        let one = fb.u32_value(1)?;
        let axis = |fb: &mut FunctionBuilder<'_>, i: u32| -> BResult<SValue> {
            let n = fb.composite_extract(size, &[i])?;
            fb.glsl(GlslOp::UMax, &[n, one])
        };
        let (sx, sy) = (axis(fb, 0)?, axis(fb, 1)?);
        self.position(fb, lin, [sx, sy])
    }

    /// The position of thread `at` of a threadgroup of `sx` by `sy` threads in each layer, `x`
    /// fastest.
    fn position(
        &self,
        fb: &mut FunctionBuilder<'_>,
        at: SValue,
        [sx, sy]: [SValue; 2],
    ) -> BResult<SValue> {
        let x = fb.binary(BinOp::UMod, at, sx)?;
        let row = fb.binary(BinOp::UDiv, at, sx)?;
        let y = fb.binary(BinOp::UMod, row, sy)?;
        let z = fb.binary(BinOp::UDiv, row, sy)?;
        fb.composite_construct(self.uvec3, &[x, y, z])
    }

    /// Whether the region says the draw's threadgroups may be partial ([`NONUNIFORM`] under
    /// `MultiRegion`), and the threads this threadgroup runs: `min(L, threads_per_grid − position ·
    /// L)` per axis where it does (0 past the grid), `(sx, sy, sz)` where it does not. `None` but
    /// for a function of [`DispatchPlan::partial_groups`] whose threadgroups run whole
    /// ([`DispatchPlan::grid_edge`]).
    fn partial_threads(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<Option<(SValue, SValue)>> {
        let (true, false, Some(_)) = (self.partial_groups, self.grid_edge, self.multi_region)
        else {
            return Ok(None);
        };
        let mr = self.selected(fb, region)?;
        let r = region(fb)?;
        let r1 = fb.composite_extract(r, &[1])?;
        let flagged = Self::nonuniform(fb, r1)?;
        let no = Self::flag(fb, false)?;
        let partial = fb.select(mr, flagged, no)?;
        // The threadgroup's position and `L`: an object function's from its count, every other's
        // from its region.
        let (group, l) = if self.draw_index.is_some() {
            (self.folded(fb, region)?.0, self.nominal(fb, region)?)
        } else {
            let (base, l) = self.region(fb, region)?;
            (self.group_pos(fb, base)?, l)
        };
        let threads = fb.vector_shuffle(r1, r1, &[0, 1, 2])?;
        let first = fb.binary(BinOp::IMul, group, l)?;
        let inside = fb.binary(BinOp::ULessThan, first, threads)?;
        let left = fb.binary(BinOp::ISub, threads, first)?;
        let none = self.splat(fb, 0)?;
        let left = fb.select(inside, left, none)?;
        let runs = fb.glsl(GlslOp::UMin, &[left, l])?;
        // At the stated maximum an unflagged threadgroup runs `L` of the workgroup's invocations,
        // and every threadgroup answers the threads it runs.
        if self.at_max {
            let threads = fb.select(partial, runs, l)?;
            return Ok(Some((Self::flag(fb, true)?, threads)));
        }
        let s = self.size3(fb)?;
        Ok(Some((partial, fb.select(partial, runs, s)?)))
    }

    /// Metal's threadgroup size: the region's nominal `L` at the stated maximum
    /// ([`DispatchPlan::at_max`]), else `(sx, sy, sz)`.
    fn nominal(&self, fb: &mut FunctionBuilder<'_>, region: &mut RegionFn<'_>) -> BResult<SValue> {
        match self.at_max {
            true => Ok(self.region(fb, region)?.1),
            false => self.size3(fb),
        }
    }

    /// Whether the invocation is one of its threadgroup's threads: `lin` below the threads a
    /// partial threadgroup runs ([`Self::partial_threads`]), every invocation elsewhere; and
    /// those threads, `N` where the threadgroup is whole. `None` where
    /// [`Self::partial_threads`] is.
    pub fn live(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<Option<(SValue, SValue)>> {
        let Some((partial, threads)) = self.partial_threads(fb, region)? else {
            return Ok(None);
        };
        let n = Self::volume(fb, threads)?;
        let lin = self.lin(fb)?;
        let below = fb.binary(BinOp::ULessThan, lin, n)?;
        let yes = Self::flag(fb, true)?;
        Ok(Some((fb.select(partial, below, yes)?, n)))
    }

    /// Of [`DispatchPlan::grid_edge`], the invocation's position in the grid (a `uvec3`). Under
    /// `MultiRegion` 1 its workgroup is one tile of the grid whose sides the region's nominal size
    /// `L` gives, each a power of two whose product is the workgroup's threads: with `m = L − 1`
    /// and `s` the bits set in `m` per axis, the position is `((base + WorkgroupId) << s) + (lin &
    /// m.x, (lin >> s.x) & m.y, lin >> (s.x + s.y))`, masks and shifts by uniform values, where
    /// `lin` is `LocalInvocationIndex`. Under `MultiRegion` 0 it is the uniform one at the
    /// pipeline's size, `(base + WorkgroupId) · (sx, sy, sz)` plus the position in the workgroup,
    /// which the driver keeps alone when it specializes either.
    pub fn edge_position(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        let Some(sized) = self.multi_region else {
            return Err(dangling_value());
        };
        let r = region(fb)?;
        let r0 = fb.composite_extract(r, &[0])?;
        let base = fb.vector_shuffle(r0, r0, &[0, 1, 2])?;
        let packed = fb.composite_extract(r0, &[3])?;
        let axis = fb.u32_value((1 << NOMINAL_AXIS_BITS) - 1)?;
        let mask_x = fb.binary(BinOp::BitwiseAnd, packed, axis)?;
        let mut above = [mask_x; 2];
        for (i, mask) in (1..).zip(&mut above) {
            let sh = fb.u32_value(NOMINAL_AXIS_BITS * i)?;
            let bits = fb.binary(BinOp::ShiftRightLogical, packed, sh)?;
            *mask = fb.binary(BinOp::BitwiseAnd, bits, axis)?;
        }
        let [mask_y, mask_z] = above;
        let m = fb.composite_construct(self.uvec3, &[mask_x, mask_y, mask_z])?;
        let s = fb.unary(UnOp::BitCount, m)?;
        let sx = fb.composite_extract(s, &[0])?;
        let sy = fb.composite_extract(s, &[1])?;
        let lin = self.lin(fb)?;
        let x = fb.binary(BinOp::BitwiseAnd, lin, mask_x)?;
        let row = fb.binary(BinOp::ShiftRightLogical, lin, sx)?;
        let y = fb.binary(BinOp::BitwiseAnd, row, mask_y)?;
        let z = fb.binary(BinOp::ShiftRightLogical, row, sy)?;
        let local = fb.composite_construct(self.uvec3, &[x, y, z])?;
        let group = self.group_pos(fb, Some(base))?;
        let first = fb.binary(BinOp::ShiftLeftLogical, group, s)?;
        let tiled = fb.binary(BinOp::IAdd, first, local)?;
        let size = self.size3(fb)?;
        let first = fb.binary(BinOp::IMul, group, size)?;
        let at = self.local_pos(fb, region)?;
        let uniform = fb.binary(BinOp::IAdd, first, at)?;
        let sized = fb.module().const_value(sized)?;
        fb.select(sized, tiled, uniform)
    }

    /// Of [`DispatchPlan::grid_edge`], whether the region is flagged [`NONUNIFORM`]: a runtime
    /// flags the regions of a grid its workgroups do not divide (a workgroup-uniform `bool`).
    pub fn region_ragged(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        let Some(_) = self.multi_region else {
            return Err(dangling_value());
        };
        let r = region(fb)?;
        let r1 = fb.composite_extract(r, &[1])?;
        Self::nonuniform(fb, r1)
    }

    /// Whether region word 1, `r1`, is flagged [`NONUNIFORM`] (a `bool`).
    fn nonuniform(fb: &mut FunctionBuilder<'_>, r1: SValue) -> BResult<SValue> {
        let flags = fb.composite_extract(r1, &[3])?;
        let bit = fb.u32_value(NONUNIFORM)?;
        let flag = fb.binary(BinOp::BitwiseAnd, flags, bit)?;
        let zero = fb.u32_value(0)?;
        fb.binary(BinOp::INotEqual, flag, zero)
    }

    /// Of [`DispatchPlan::grid_edge`], the position of the grid's last thread: the region's grid
    /// `region[1].xyz` less one on each axis, wrapping, so an indirect dispatch's region, whose
    /// grid is 0, gives `u32::MAX` on each axis, which every position is within (a
    /// workgroup-uniform `uvec3`).
    pub fn edge_last(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        let Some(_) = self.multi_region else {
            return Err(dangling_value());
        };
        let r = region(fb)?;
        let r1 = fb.composite_extract(r, &[1])?;
        let grid = fb.vector_shuffle(r1, r1, &[0, 1, 2])?;
        let one = fb.u32_value(1)?;
        let ones = fb.composite_construct(self.uvec3, &[one, one, one])?;
        fb.binary(BinOp::ISub, grid, ones)
    }

    /// A `bool` constant.
    fn flag(fb: &mut FunctionBuilder<'_>, v: bool) -> BResult<SValue> {
        let ty = fb.module().ty(Type::Bool)?;
        fb.scalar_value(ty, u64::from(v))
    }

    /// A tile function's position of the thread whose `sg · 32 + lane` is `lin`, in a threadgroup
    /// `sx` by `sy` of `qw = ⌈sx / 2⌉` by `qh = ⌈sy / 2⌉` 2x2 quads: lane `lin mod 4` is thread
    /// `lin mod 4` (row-major) of the threadgroup's quad `k = lin / 4` in Metal's quad order. That
    /// order runs over columns 8 quads wide (the last narrower), within a column over its rows of
    /// 2 quads (the last 1 where `qh` is odd), within such a row over its blocks 4 quads wide (the
    /// last narrower), and within a block over its quads row-major: so a full column is `8 · qh`
    /// quads, its row `2 · cw` for a column `cw` wide, and its block `4 · rh` for a row `rh` high.
    /// Every divisor is at least 1 for any local size, so the shapes the consumer refuses never
    /// divide by zero.
    fn tile_pos(&self, fb: &mut FunctionBuilder<'_>, lin: SValue) -> BResult<SValue> {
        let bin = |fb: &mut FunctionBuilder<'_>, op, a, n: u32| -> BResult<SValue> {
            let n = fb.u32_value(n)?;
            fb.binary(op, a, n)
        };
        let at_most = |fb: &mut FunctionBuilder<'_>, a, n: u32| -> BResult<SValue> {
            let n = fb.u32_value(n)?;
            let below = fb.binary(BinOp::ULessThan, a, n)?;
            fb.select(below, a, n)
        };
        let at_least_one = |fb: &mut FunctionBuilder<'_>, a| -> BResult<SValue> {
            let zero = fb.u32_value(0)?;
            let one = fb.u32_value(1)?;
            let none = fb.binary(BinOp::IEqual, a, zero)?;
            fb.select(none, one, a)
        };
        // `n - taken`, at most `most` and at least 1: the extent left of a column, row or block.
        let left = |fb: &mut FunctionBuilder<'_>, n, taken, most: u32| -> BResult<SValue> {
            let below = fb.binary(BinOp::ULessThan, taken, n)?;
            let rest = fb.binary(BinOp::ISub, n, taken)?;
            let zero = fb.u32_value(0)?;
            let rest = fb.select(below, rest, zero)?;
            let rest = at_most(fb, rest, most)?;
            at_least_one(fb, rest)
        };
        let sx = fb.module().const_value(self.size[0])?;
        let sy = fb.module().const_value(self.size[1])?;
        let wide = bin(fb, BinOp::IAdd, sx, 1)?;
        let qw = bin(fb, BinOp::ShiftRightLogical, wide, 1)?;
        let tall = bin(fb, BinOp::IAdd, sy, 1)?;
        let qh = bin(fb, BinOp::ShiftRightLogical, tall, 1)?;
        let k = bin(fb, BinOp::ShiftRightLogical, lin, 2)?;
        let rx = bin(fb, BinOp::BitwiseAnd, lin, 1)?;
        let ry = bin(fb, BinOp::ShiftRightLogical, lin, 1)?;
        let ry = bin(fb, BinOp::BitwiseAnd, ry, 1)?;
        // The column: `8 · qh` quads each but the last.
        let column_quads = bin(fb, BinOp::ShiftLeftLogical, qh, 3)?;
        let column_quads = at_least_one(fb, column_quads)?;
        let c = fb.binary(BinOp::UDiv, k, column_quads)?;
        let kc = fb.binary(BinOp::UMod, k, column_quads)?;
        let c0 = bin(fb, BinOp::ShiftLeftLogical, c, 3)?;
        let cw = left(fb, qw, c0, 8)?;
        // The column's row of quads: `2 · cw` quads each but the last.
        let row_quads = bin(fb, BinOp::ShiftLeftLogical, cw, 1)?;
        let r = fb.binary(BinOp::UDiv, kc, row_quads)?;
        let kr = fb.binary(BinOp::UMod, kc, row_quads)?;
        let r0 = bin(fb, BinOp::ShiftLeftLogical, r, 1)?;
        let rh = left(fb, qh, r0, 2)?;
        // The row's block: `4 · rh` quads each but the last.
        let block_quads = bin(fb, BinOp::ShiftLeftLogical, rh, 2)?;
        let b = fb.binary(BinOp::UDiv, kr, block_quads)?;
        let kb = fb.binary(BinOp::UMod, kr, block_quads)?;
        let b0 = bin(fb, BinOp::ShiftLeftLogical, b, 2)?;
        let bw = left(fb, cw, b0, 4)?;
        let in_x = fb.binary(BinOp::UMod, kb, bw)?;
        let in_y = fb.binary(BinOp::UDiv, kb, bw)?;
        let qx = fb.binary(BinOp::IAdd, c0, b0)?;
        let qx = fb.binary(BinOp::IAdd, qx, in_x)?;
        let qy = fb.binary(BinOp::IAdd, r0, in_y)?;
        let x = bin(fb, BinOp::ShiftLeftLogical, qx, 1)?;
        let x = fb.binary(BinOp::IAdd, x, rx)?;
        let y = bin(fb, BinOp::ShiftLeftLogical, qy, 1)?;
        let y = fb.binary(BinOp::IAdd, y, ry)?;
        let z = fb.u32_value(0)?;
        fb.composite_construct(self.uvec3, &[x, y, z])
    }

    /// A tile function's `thread_index_in_threadgroup` of the thread at position `pos`: its 2x2
    /// quad's index in row-major order over the threadgroup's `⌈sx / 2⌉` quads a row, times four,
    /// plus its place in the quad (row-major).
    fn tile_index(&self, fb: &mut FunctionBuilder<'_>, pos: SValue) -> BResult<SValue> {
        let bin = |fb: &mut FunctionBuilder<'_>, op, a, n: u32| -> BResult<SValue> {
            let n = fb.u32_value(n)?;
            fb.binary(op, a, n)
        };
        let x = fb.composite_extract(pos, &[0])?;
        let y = fb.composite_extract(pos, &[1])?;
        let sx = fb.module().const_value(self.size[0])?;
        let wide = bin(fb, BinOp::IAdd, sx, 1)?;
        let quads = bin(fb, BinOp::ShiftRightLogical, wide, 1)?;
        let qy = bin(fb, BinOp::ShiftRightLogical, y, 1)?;
        let qx = bin(fb, BinOp::ShiftRightLogical, x, 1)?;
        let row = fb.binary(BinOp::IMul, qy, quads)?;
        let quad = fb.binary(BinOp::IAdd, row, qx)?;
        let base = bin(fb, BinOp::ShiftLeftLogical, quad, 2)?;
        let ry = bin(fb, BinOp::BitwiseAnd, y, 1)?;
        let ry2 = bin(fb, BinOp::ShiftLeftLogical, ry, 1)?;
        let rx = bin(fb, BinOp::BitwiseAnd, x, 1)?;
        let within = fb.binary(BinOp::IAdd, ry2, rx)?;
        fb.binary(BinOp::IAdd, base, within)
    }

    /// `thread_index_in_threadgroup`: `lin`, or a tile function's index of its position
    /// ([`Self::tile_index`]), but `lin` where its threadgroup is the tile.
    fn thread_index(&self, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
        let lin = self.lin(fb)?;
        if !self.tile || self.tile_sized {
            return Ok(lin);
        }
        let pos = self.tile_pos(fb, lin)?;
        self.tile_index(fb, pos)
    }

    /// The region base and Metal's nominal threadgroup size `L` under `MultiRegion`, or `(0, (sx,
    /// sy, sz))` when the kernel reads no grid builtin. The base is the region's whatever
    /// `MultiRegion` says, and `L` the region's nominal size only under it,
    /// so a pipeline specialized at 0 reads the base alone.
    fn region(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<(Option<SValue>, SValue)> {
        let s = self.size3(fb)?;
        let Some(sized) = self.multi_region else {
            return Ok((None, s));
        };
        let r = region(fb)?;
        let r0 = fb.composite_extract(r, &[0])?;
        let base = fb.vector_shuffle(r0, r0, &[0, 1, 2])?;
        let packed = fb.composite_extract(r0, &[3])?;
        let mask = fb.u32_value((1 << NOMINAL_AXIS_BITS) - 1)?;
        let one = fb.u32_value(1)?;
        let mut axes = Vec::with_capacity(3);
        for i in 0..3u32 {
            let sh = fb.u32_value(NOMINAL_AXIS_BITS * i)?;
            let shifted = fb.binary(BinOp::ShiftRightLogical, packed, sh)?;
            let bits = fb.binary(BinOp::BitwiseAnd, shifted, mask)?;
            axes.push(fb.binary(BinOp::IAdd, bits, one)?);
        }
        let nominal = fb.composite_construct(self.uvec3, &axes)?;
        // At the stated maximum Metal's threadgroup is always the region's.
        if self.at_max {
            return Ok((Some(base), nominal));
        }
        let sized = fb.module().const_value(sized)?;
        let l = fb.select(sized, nominal, s)?;
        Ok((Some(base), l))
    }

    /// `threads_per_grid` under `MultiRegion`: `region[1].xyz`.
    fn region_threads(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<Option<(SValue, SValue)>> {
        let Some(_) = self.multi_region else {
            return Ok(None);
        };
        let mr = self.selected(fb, region)?;
        let r = region(fb)?;
        let r1 = fb.composite_extract(r, &[1])?;
        Ok(Some((mr, fb.vector_shuffle(r1, r1, &[0, 1, 2])?)))
    }

    /// Whether the dispatch is a region (a `bool`): whether the region's grid `region[1].xyz` is
    /// not all 0.
    fn selected(&self, fb: &mut FunctionBuilder<'_>, region: &mut RegionFn<'_>) -> BResult<SValue> {
        let r = region(fb)?;
        let r1 = fb.composite_extract(r, &[1])?;
        let [x, y, z] = [0, 1, 2].map(|i| fb.composite_extract(r1, &[i]));
        let xy = fb.binary(BinOp::BitwiseOr, x?, y?)?;
        let any = fb.binary(BinOp::BitwiseOr, xy, z?)?;
        let zero = fb.u32_value(0)?;
        fb.binary(BinOp::INotEqual, any, zero)
    }

    /// An object function's threadgroup position in the Metal grid (a `uvec3`) and whether its
    /// workgroup is one of Metal's threadgroups: the workgroup's index `(wz · ny + wy) · nx + wx +
    /// DrawIndex · nx · ny · nz` over the draw, whose pieces each run `nx · ny · nz`, counted over
    /// Metal's group counts `x` fastest, all in 64 bits. The counts are read at
    /// `GroupCountsAddress` into `region[0].xyz`, which no object function reads as a base
    /// (`access::object_region`), since its threads per grid are Metal's, wrapped to 32 bits. Every
    /// value it reads is the workgroup's, so the whole workgroup is inside or past. Inside the grid
    /// each axis's position is below its count, so it fits its `u32`; past it the position is
    /// unused. A count of zero runs no workgroup (the draw's counts are zero), so no running
    /// invocation divides by it.
    fn folded(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<(SValue, SValue)> {
        let u64_ = fb.uint_ty(64)?;
        let wide = |fb: &mut FunctionBuilder<'_>, v: SValue, axis: u32| -> BResult<SValue> {
            let x = fb.composite_extract(v, &[axis])?;
            fb.convert(ConvOp::UConvert, x, u64_)
        };
        let wg = self.load(fb, self.workgroup_id)?;
        let dispatched = self.load(fb, self.num_workgroups)?;
        let [wx, wy, wz] = [wide(fb, wg, 0)?, wide(fb, wg, 1)?, wide(fb, wg, 2)?];
        let [nx, ny] = [wide(fb, dispatched, 0)?, wide(fb, dispatched, 1)?];
        let index = fb.binary(BinOp::IMul, wz, ny)?;
        let index = fb.binary(BinOp::IAdd, index, wy)?;
        let index = fb.binary(BinOp::IMul, index, nx)?;
        let index = fb.binary(BinOp::IAdd, index, wx)?;
        let piece = self.load(fb, self.draw_index)?;
        let piece = fb.convert(ConvOp::UConvert, piece, u64_)?;
        let nz = wide(fb, dispatched, 2)?;
        let size = fb.binary(BinOp::IMul, nx, ny)?;
        let size = fb.binary(BinOp::IMul, size, nz)?;
        let first = fb.binary(BinOp::IMul, piece, size)?;
        let index = fb.binary(BinOp::IAdd, index, first)?;
        let counts = self.object_counts(fb, region)?;
        let [cx, cy, cz] = [
            wide(fb, counts, 0)?,
            wide(fb, counts, 1)?,
            wide(fb, counts, 2)?,
        ];
        let x = fb.binary(BinOp::UMod, index, cx)?;
        let row = fb.binary(BinOp::UDiv, index, cx)?;
        let y = fb.binary(BinOp::UMod, row, cy)?;
        let z = fb.binary(BinOp::UDiv, row, cy)?;
        let inside = fb.binary(BinOp::ULessThan, z, cz)?;
        let u32_ = fb.uint_ty(32)?;
        let mut axes = [x, y, z];
        for a in &mut axes {
            *a = fb.convert(ConvOp::UConvert, *a, u32_)?;
        }
        let pos = fb.composite_construct(self.uvec3, &axes)?;
        Ok((pos, inside))
    }

    /// An object function's group counts: its region's first `xyz`
    /// (`access::object_region`, which reads them at the draw's `GroupCountsAddress`).
    fn object_counts(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        let r = region(fb)?;
        let first = fb.composite_extract(r, &[0])?;
        fb.vector_shuffle(first, first, &[0, 1, 2])
    }

    /// The threadgroup position in the Metal grid: `base + WorkgroupId`.
    fn group_pos(&self, fb: &mut FunctionBuilder<'_>, base: Option<SValue>) -> BResult<SValue> {
        let wg = self.load(fb, self.workgroup_id)?;
        match base {
            Some(b) => fb.binary(BinOp::IAdd, b, wg),
            None => Ok(wg),
        }
    }

    /// Metal's threads per threadgroup: the region's nominal size where the tile function's
    /// threadgroup is the tile (which the consumer's regions set to the tile), the threads a
    /// partial object threadgroup runs ([`Self::partial_threads`]), else the threadgroup that runs.
    fn threadgroup_size(
        &self,
        fb: &mut FunctionBuilder<'_>,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        if self.tile_sized {
            return Ok(self.region(fb, region)?.1);
        }
        match self.partial_threads(fb, region)? {
            Some((_, threads)) => Ok(threads),
            None => self.size3(fb),
        }
    }

    /// The threads the threadgroup runs, `(sx, sy, sz)`, whatever threadgroup Metal answers: a
    /// tile function's staging covers its tile with them (`lower::access::tile`), and an object or
    /// mesh entry's wrapper strides its slots over them (`lower::mesh`).
    pub fn running_threads(&self, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
        self.size3(fb)
    }

    /// The value of builtin `b` as a `u32` or `uvec3` ([`KernelBuiltin::is_vector`]). `region`
    /// produces the `DispatchRegion` push field's value; it is called only when the kernel reads
    /// a grid builtin.
    pub fn value(
        &self,
        fb: &mut FunctionBuilder<'_>,
        b: KernelBuiltin,
        region: &mut RegionFn<'_>,
    ) -> BResult<SValue> {
        use KernelBuiltin as K;
        let bin = |fb: &mut FunctionBuilder<'_>, op, a, n: u32| -> BResult<SValue> {
            let n = fb.u32_value(n)?;
            fb.binary(op, a, n)
        };
        // An object function's: its threadgroup's position unfolded from its workgroup's.
        if self.draw_index.is_some() {
            match b {
                K::ThreadgroupPositionInGrid => return Ok(self.folded(fb, region)?.0),
                K::ThreadPositionInGrid => {
                    let g = self.folded(fb, region)?.0;
                    let s = self.nominal(fb, region)?;
                    let first = fb.binary(BinOp::IMul, g, s)?;
                    let pos = self.local_pos(fb, region)?;
                    return fb.binary(BinOp::IAdd, first, pos);
                }
                // Its grid is its draw's group counts (`region[0].xyz`, read at their address), and
                // its threads per grid the counts times `L`, wrapping as Metal's do, or the
                // region's grid where its draw states one (a draw of threads).
                K::ThreadgroupsPerGrid => return self.object_counts(fb, region),
                K::ThreadsPerGrid => {
                    let counts = self.object_counts(fb, region)?;
                    let l = self.nominal(fb, region)?;
                    let whole = fb.binary(BinOp::IMul, counts, l)?;
                    return match self.region_threads(fb, region)? {
                        Some((mr, t)) => fb.select(mr, t, whole),
                        None => Ok(whole),
                    };
                }
                _ => {}
            }
        }
        match b {
            K::ThreadIndexInThreadgroup => self.thread_index(fb),
            K::ThreadIndexInSimdgroup => {
                let lin = self.lin(fb)?;
                bin(fb, BinOp::BitwiseAnd, lin, 31)
            }
            K::SimdgroupIndexInThreadgroup => {
                let lin = self.lin(fb)?;
                bin(fb, BinOp::ShiftRightLogical, lin, 5)
            }
            // A quadgroup is four consecutive thread indices, in a tile function too.
            K::ThreadIndexInQuadgroup => {
                let index = self.thread_index(fb)?;
                bin(fb, BinOp::BitwiseAnd, index, 3)
            }
            K::QuadgroupIndexInThreadgroup => {
                let index = self.thread_index(fb)?;
                bin(fb, BinOp::ShiftRightLogical, index, 2)
            }
            // The simdgroup width is always 32.
            K::ThreadsPerSimdgroup => fb.u32_value(32),
            // A tile function's pass is not layered.
            K::RenderTargetArrayIndex => fb.u32_value(0),
            K::SimdgroupsPerThreadgroup | K::QuadgroupsPerThreadgroup => {
                let s = self.threadgroup_size(fb, region)?;
                let n = Self::volume(fb, s)?;
                let w = if b == K::SimdgroupsPerThreadgroup {
                    32
                } else {
                    4
                };
                let w = fb.u32_value(w)?;
                self.ceil_div(fb, n, w)
            }
            K::ThreadsPerThreadgroup => self.threadgroup_size(fb, region),
            K::ThreadPositionInThreadgroup => self.local_pos(fb, region),
            K::ThreadgroupPositionInGrid => {
                let (base, _) = self.region(fb, region)?;
                self.group_pos(fb, base)
            }
            K::ThreadPositionInGrid if self.grid_edge => self.edge_position(fb, region),
            K::ThreadPositionInGrid => {
                let (base, l) = self.region(fb, region)?;
                let g = self.group_pos(fb, base)?;
                let first = fb.binary(BinOp::IMul, g, l)?;
                let pos = self.local_pos(fb, region)?;
                fb.binary(BinOp::IAdd, first, pos)
            }
            K::DispatchThreadsPerThreadgroup => Ok(self.region(fb, region)?.1),
            K::DispatchSimdgroupsPerThreadgroup | K::DispatchQuadgroupsPerThreadgroup => {
                let (_, l) = self.region(fb, region)?;
                let n = Self::volume(fb, l)?;
                let w = if b == K::DispatchSimdgroupsPerThreadgroup {
                    32
                } else {
                    4
                };
                let w = fb.u32_value(w)?;
                self.ceil_div(fb, n, w)
            }
            K::ThreadsPerGrid => {
                let groups = self.load(fb, self.num_workgroups)?;
                let s = self.nominal(fb, region)?;
                let single = fb.binary(BinOp::IMul, groups, s)?;
                match self.region_threads(fb, region)? {
                    Some((mr, t)) => fb.select(mr, t, single),
                    None => Ok(single),
                }
            }
            K::ThreadgroupsPerGrid => {
                let groups = self.load(fb, self.num_workgroups)?;
                match self.region_threads(fb, region)? {
                    Some((mr, t)) => {
                        let (_, l) = self.region(fb, region)?;
                        let multi = self.ceil_div(fb, t, l)?;
                        fb.select(mr, multi, groups)
                    }
                    None => Ok(groups),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
