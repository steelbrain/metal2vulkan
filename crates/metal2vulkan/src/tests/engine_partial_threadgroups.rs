//! A kernel's partial-threadgroups variant (`LoweringInputs::partial_threadgroups`): it is
//! refused with another form of the kernel's (a flat grid, folded groups, or a replay's bindings),
//! and made with emulated simdgroups. No GPU is used.
//!
//! `llvm-as` assembles the kernels; a missing tool skips visibly.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::Budget;
use crate::device::{Device, DeviceDescription};
use crate::error::{Error, Feature, Unsupported};
use crate::library::Library;
use crate::pipeline::testing::{llvm_assemble, typed_module_with, AssembleError};
use crate::pipeline::{
    ComputePipeline, ComputePipelineDescriptor, FunctionDescriptor, LoweringInputs, StageSource,
};
use crate::spirv::ir::TypedModule;

/// `text` assembled by `llvm-as`, or `None` (printed as skipped) where the tool is missing.
fn assemble_text(name: &str, text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-binder-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}\n{text}"),
    }
}

/// The device of the committed profile `stem`, its description changed by `tweak`.
fn device(stem: &str, tweak: impl FnOnce(&mut DeviceDescription)) -> Device {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    tweak(&mut desc);
    Device::from_queries(desc).expect("device")
}

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// `neighbour`: `a[t] = 3t + 1; threadgroup barrier; out[pos] = n << 24 | a[(t + 1) mod n] << 12 |
/// simd_sum(t)`, `t` the thread's `thread_index_in_threadgroup` and `n` its threadgroup's
/// `threads_per_threadgroup`; without `simd`, the sum's word is 0.
pub(super) fn neighbour(simd: bool) -> String {
    let (sum, declare) = match simd {
        true => (
            "  %s = call i32 @air.simd_sum.u.i32(i32 %t)\n",
            "declare i32 @air.simd_sum.u.i32(i32) #0\n",
        ),
        false => ("  %s = add i32 0, 0\n", ""),
    };
    format!(
        "{HEADER}@a = internal unnamed_addr addrspace(3) global [64 x i32] undef, align 4\n\n\
define void @neighbour(ptr addrspace(1) noundef %out, i32 noundef %pos, i32 noundef %t, i32 noundef %n) {{\n\
entry:\n\
  %tz = zext i32 %t to i64\n\
  %pa = getelementptr inbounds [64 x i32], ptr addrspace(3) @a, i64 0, i64 %tz\n\
  %v0 = mul i32 %t, 3\n\
  %v1 = add i32 %v0, 1\n\
  store i32 %v1, ptr addrspace(3) %pa, align 4\n\
  tail call void @air.wg.barrier(i32 2, i32 1) #0\n\
  %t1 = add i32 %t, 1\n\
  %u = urem i32 %t1, %n\n\
  %uz = zext i32 %u to i64\n\
  %pu = getelementptr inbounds [64 x i32], ptr addrspace(3) @a, i64 0, i64 %uz\n\
  %got = load i32, ptr addrspace(3) %pu, align 4\n\
{sum}\
  %hi = shl i32 %n, 24\n\
  %mid = shl i32 %got, 12\n\
  %hm = or i32 %hi, %mid\n\
  %w = or i32 %hm, %s\n\
  %pz = zext i32 %pos to i64\n\
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %pz\n\
  store i32 %w, ptr addrspace(1) %po, align 4\n\
  ret void\n\
}}\n\n\
declare void @air.wg.barrier(i32, i32) #0\n\
{declare}\n\
attributes #0 = {{ convergent mustprogress nounwind willreturn }}\n\n\
!air.kernel = !{{!0}}\n!air.version = !{{!7}}\n!air.language_version = !{{!8}}\n\
!0 = !{{ptr @neighbour, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4, !5, !6}}\n\
!3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}\n\
!4 = !{{i32 1, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"pos\"}}\n\
!5 = !{{i32 2, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
!6 = !{{i32 3, !\"air.threads_per_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"n\"}}\n\
!7 = !{{i32 2, i32 8, i32 0}}\n!8 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    )
}

/// The compute pipeline of `entry` in `bc` on `dev` under `inputs`, and the typed module the
/// interpreter runs.
fn pipeline(
    dev: &Device,
    bc: &[u8],
    entry: &str,
    inputs: &LoweringInputs,
) -> Result<(ComputePipeline, TypedModule), Error> {
    let lib = Library::from_air(bc).expect("library");
    let f = FunctionDescriptor::new(lib.function(entry).expect("function"));
    let compiled = dev.compile_function(&f, inputs, &Budget::standard())?;
    let d = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
    let pipe = dev.compile_compute_pipeline(&d, &Budget::standard())?;
    let (_, m) = typed_module_with(bc, entry, dev.profile(), inputs)?;
    Ok((pipe, m))
}

/// The cause a refusal names: its text between the feature and the needs (`Unsupported`'s
/// `Display`), `None` where it names none.
fn cause(u: &Unsupported) -> Option<String> {
    let text = u.to_string();
    let (_, rest) = text.split_once(": ")?;
    let (cause, _) = rest.split_once(';')?;
    Some(cause.to_owned())
}

/// Each kernel structure the variant does not take is refused naming it, on every committed
/// profile that lowers the plain kernel: an imageblock slice write every invocation shares
/// (`engine_imageblock`'s `shared_slice` under its origin guard, `SharedSliceWrite`), compute
/// derivatives (`engine_dispatch`'s `store_const` with a `dfdx`, `ComputeDerivatives`) and a tile
/// function (`store_const` compiled under a tile attachment, `TileFunction`).
#[test]
fn each_structure_the_variant_does_not_take_names_its_cause() {
    use super::engine_dispatch::{store_const_with, DFDX, DFDX_DECL};
    use super::engine_imageblock::{shared_slice_kernel, ORIGIN_GUARD};
    use crate::metal::PixelFormat;
    use crate::spirv::testing::committed_profiles;
    use std::collections::BTreeMap;
    let Some(slice) = assemble_text("shared_slice", &shared_slice_kernel("", ORIGIN_GUARD)) else {
        return;
    };
    let Some(derivatives) = store_const_with("ptg-dfdx", &[DFDX], &[DFDX_DECL]) else {
        return;
    };
    let Some(tile) = store_const_with("ptg-tile", &[], &[]) else {
        return;
    };
    let mut tile_inputs = LoweringInputs::new();
    tile_inputs.tile_attachments = Some(BTreeMap::from([(0, PixelFormat::RGBA8Unorm)]));
    let kernels = [
        (
            slice,
            "shared_slice",
            LoweringInputs::new(),
            "SharedSliceWrite",
        ),
        (
            derivatives,
            "store_const",
            LoweringInputs::new(),
            "ComputeDerivatives",
        ),
        (tile, "store_const", tile_inputs, "TileFunction"),
    ];
    for (bc, entry, plain, want) in &kernels {
        let mut checked = 0;
        for (stem, p) in committed_profiles().expect("profiles") {
            if typed_module_with(bc, entry, &p, plain).is_err() {
                continue;
            }
            let mut inputs = plain.clone();
            inputs.partial_threadgroups = true;
            match typed_module_with(bc, entry, &p, &inputs) {
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, Feature::PartialThreadgroups, "{want} on {stem}");
                    assert_eq!(cause(&u).as_deref(), Some(*want), "{want} on {stem}: {u}");
                }
                other => panic!("{want} on {stem}: {:?}", other.map(|_| ())),
            }
            checked += 1;
        }
        assert!(checked > 0, "{want}: no profile lowers the plain kernel");
    }
}

/// The variant takes an imageblock slice write every invocation shares (`engine_imageblock`'s
/// `shared_slice` under its origin guard: 4x4 threadgroups and a 4x4 imageblock, each thread
/// storing `(x, y, 7, 9)` in its cell before the barrier, the slice written at its threadgroup's
/// origin). Over a grid of 6x7 threads, whose 2x2 threadgroups are partial in x, in y and in the
/// corner, each cell of one of Metal's threads lands its `(x, y, 7, 9)` and every other cell of the
/// slice lands zero, as the M3 Max recorded (the probe `imageblock_slice_past_the_grid`): the
/// invocations past Metal's threads, which would store a nonzero cell too, store nothing (the
/// predicated walk), and their cells hold the threadgroup's zeroed imageblock memory. On every
/// committed profile that lowers the plain kernel, in both scheduling orders.
#[test]
fn a_partial_threadgroup_s_shared_slice_holds_zero_past_its_threads() {
    use super::engine_imageblock::{fl, poisoned, shared_slice_kernel, texel, ORIGIN_GUARD};
    use crate::lower::dispatch::nonuniform_region_bytes;
    use crate::metal::PixelFormat;
    use crate::pipeline::interface::PushLoc;
    use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Stage};
    use crate::spirv::interp::{run_with_images, Buffer, Config, Order, Resources};
    use crate::spirv::testing::committed_profiles;
    use crate::tests::identity_harness;
    use std::collections::BTreeMap;
    const L: u32 = 4;
    const GRID: [u32; 2] = [6, 7];
    let Some(bc) = assemble_text("shared_slice", &shared_slice_kernel("", ORIGIN_GUARD)) else {
        return;
    };
    let groups = GRID.map(|g| g.div_ceil(L));
    let extent = groups.map(|g| g * L);
    let region = nonuniform_region_bytes([0; 3], [GRID[0], GRID[1], 1], [L, L, 1]).expect("packs");
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if typed_module_with(&bc, "shared_slice", &p, &LoweringInputs::new()).is_err() {
            continue;
        }
        let mut inputs = LoweringInputs::new();
        inputs.partial_threadgroups = true;
        let (plan, m) = typed_module_with(&bc, "shared_slice", &p, &inputs)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        for f in &plan.push.fields {
            match (f.field, f.loc) {
                (PushField::DispatchRegion, PushLoc::Push { offset }) => {
                    let o = offset as usize;
                    push[o..o + 32].copy_from_slice(&region);
                }
                (field, _) if identity_harness::fills(field) => {}
                other => panic!("{stem}: unexpected push field {other:?}"),
            }
        }
        let mut spec = BTreeMap::from(crate::pipeline::threadgroup_constants([L, L, 1]));
        spec.insert(SpecKey::ImageblockWidth, u64::from(L));
        spec.insert(SpecKey::ImageblockHeight, u64::from(L));
        let log = Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; 16],
        };
        let res = Resources {
            buffers: vec![log],
            push,
            spec,
        };
        let placed = identity_harness::place(&plan, &[poisoned(0, extent, 1)]);
        let res = placed.bind(&m, res, |_| {
            identity_harness::word(PixelFormat::RGBA32Float)
        });
        for order in [Order::Forward, Order::Reverse] {
            let cfg = Config {
                workgroups: [groups[0], groups[1], 1],
                order,
                ..Config::default()
            };
            let (_, imgs) = run_with_images(&m, &cfg, res.clone(), placed.images.clone())
                .unwrap_or_else(|e| panic!("{stem} {order:?}: {e}"));
            let img = &placed.unplace(imgs)[0];
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    // Metal's threads are the grid's; a cell's thread is at its position in the
                    // threadgroup.
                    let want = match x < GRID[0] && y < GRID[1] {
                        true => [fl((x % L) as f32), fl((y % L) as f32), fl(7.0), fl(9.0)],
                        false => [0; 4],
                    };
                    assert_eq!(texel(img, 0, x, y), want, "{stem} {order:?} ({x}, {y})");
                }
            }
        }
        checked += 1;
    }
    assert!(checked > 0, "no profile lowers the plain kernel");
}

/// The variant is refused with another form of the kernel's: a flat grid, folded groups, or a
/// replay's bindings, naming its cause, `OtherForm`. With emulated simdgroups it is made, its exchanges walked
/// (`engine_identity`'s `an_emulated_partial_threadgroup_exchanges_among_metal_s_threads`).
#[test]
fn partial_threadgroups_are_refused_with_another_form() {
    let Some(bc) = assemble_text("neighbour_forms", &neighbour(false)) else {
        return;
    };
    let dev = device("moltenvk-m3", |_| {});
    let forms: [fn(&mut LoweringInputs); 3] = [
        |i| i.flat_grid = true,
        |i| i.folded_groups = true,
        |i| i.replay_bindings = true,
    ];
    for (n, form) in forms.into_iter().enumerate() {
        let mut inputs = LoweringInputs::new();
        inputs.partial_threadgroups = true;
        form(&mut inputs);
        match pipeline(&dev, &bc, "neighbour", &inputs) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::PartialThreadgroups, "form {n}");
                assert_eq!(cause(&u).as_deref(), Some("OtherForm"), "form {n}: {u}");
            }
            other => panic!("form {n}: {:?}", other.map(|_| ())),
        }
    }
}

/// `scan`: an inclusive scan of the threadgroup's threads over a declared array of `words` words:
/// thread `t` stores `t + 1` at word `t`, then for each stride `s` of 1, 2, 4 and on below
/// `threads_per_threadgroup`, past a barrier adds word `t - s` where `t >= s`, and past another
/// stores its sum. The loop holds the barriers, so the variant's predicated walk votes in it.
fn scan(words: u32) -> String {
    format!(
        "{HEADER}@tg = internal addrspace(3) global [{words} x i32] undef, align 4\n\n\
define void @scan(ptr addrspace(1) noundef %out, i32 noundef %t, i32 noundef %g, i32 noundef %n) {{\n\
entry:\n\
  %pt = getelementptr inbounds i32, ptr addrspace(3) @tg, i32 %t\n\
  %v0 = add i32 %t, 1\n\
  store i32 %v0, ptr addrspace(3) %pt, align 4\n\
  br label %head\n\
head:\n\
  %s = phi i32 [ 1, %entry ], [ %s2, %body ]\n\
  %acc = phi i32 [ %v0, %entry ], [ %acc2, %body ]\n\
  %more = icmp ult i32 %s, %n\n\
  br i1 %more, label %body, label %done\n\
body:\n\
  tail call void @air.wg.barrier(i32 2, i32 1) #0\n\
  %has = icmp uge i32 %t, %s\n\
  %back = sub i32 %t, %s\n\
  %at = select i1 %has, i32 %back, i32 %t\n\
  %pa = getelementptr inbounds i32, ptr addrspace(3) @tg, i32 %at\n\
  %x = load i32, ptr addrspace(3) %pa, align 4\n\
  %add = select i1 %has, i32 %x, i32 0\n\
  %acc2 = add i32 %acc, %add\n\
  tail call void @air.wg.barrier(i32 2, i32 1) #0\n\
  store i32 %acc2, ptr addrspace(3) %pt, align 4\n\
  %s2 = shl i32 %s, 1\n\
  br label %head\n\
done:\n\
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %g\n\
  store i32 %acc, ptr addrspace(1) %o, align 4\n\
  ret void\n\
}}\n\n\
declare void @air.wg.barrier(i32, i32) #0\n\n\
attributes #0 = {{ convergent mustprogress nounwind willreturn }}\n\n\
!air.kernel = !{{!0}}\n!air.version = !{{!7}}\n!air.language_version = !{{!8}}\n\
!0 = !{{ptr @scan, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4, !5, !6}}\n\
!3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}\n\
!4 = !{{i32 1, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
!5 = !{{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"g\"}}\n\
!6 = !{{i32 3, !\"air.threads_per_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"n\"}}\n\
!7 = !{{i32 2, i32 8, i32 0}}\n!8 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    )
}

/// The variant of a kernel whose barriers in a loop take the vote word beside its threadgroup
/// memory is refused where the two pass the device's `maxComputeSharedMemorySize` (32,768 bytes
/// on the MoltenVK M3 profile), naming that limit and the bytes, Metal's own 32 KiB and the word,
/// and its cause, `VoteWord`; with 16 bytes less memory it is made.
#[test]
fn a_vote_word_past_the_shared_memory_limit_refuses_the_variant_naming_the_limit() {
    use crate::device::VkLimit;
    use crate::error::{Capability, Needs};
    let dev = device("moltenvk-m3", |_| {});
    let mut inputs = LoweringInputs::new();
    inputs.partial_threadgroups = true;
    let Some(full) = assemble_text("scan_full", &scan(8192)) else {
        return;
    };
    match pipeline(&dev, &full, "scan", &inputs) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::PartialThreadgroups);
            let limit = Capability::Limit {
                limit: VkLimit::MaxComputeSharedMemorySize,
                required: 32_772,
                available: 32_768,
            };
            assert_eq!(u.needs, Needs::AnyOf(vec![vec![limit]]));
            assert_eq!(cause(&u).as_deref(), Some("VoteWord"), "{u}");
        }
        other => panic!("32,768 bytes: {:?}", other.map(|_| ())),
    }
    let Some(less) = assemble_text("scan_less", &scan(8188)) else {
        return;
    };
    if let Err(error) = pipeline(&dev, &less, "scan", &inputs) {
        panic!("32,752 bytes: {error:?}");
    }
}
