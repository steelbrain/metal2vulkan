//! A kernel's partial-threadgroups variant (`LoweringInputs::partial_threadgroups`), made
//! with emulated simdgroups and over an imageblock slice write every invocation shares. No GPU is
//! used.

use crate::device::{Device, DeviceDescription};
use crate::error::{Error, Feature, Unsupported};
use crate::pipeline::testing::{description, llvm_assemble_text, typed_module_with, HEADER};
use crate::pipeline::LoweringInputs;

/// The device of the committed profile `stem`, its description changed by `tweak`.
fn device(stem: &str, tweak: impl FnOnce(&mut DeviceDescription)) -> Device {
    let mut desc = description(stem).expect("description");
    tweak(&mut desc);
    Device::from_queries(desc).expect("device")
}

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

/// The cause a refusal names: its text between the feature and the needs (`Unsupported`'s
/// `Display`), `None` where it names none.
fn cause(u: &Unsupported) -> Option<String> {
    let text = u.to_string();
    let (_, rest) = text.split_once(": ")?;
    let (cause, _) = rest.split_once(';')?;
    Some(cause.to_owned())
}

/// A tile function (`store_const` compiled under a tile attachment), which the variant does not
/// take, is refused naming that cause (`TileFunction`), on every committed profile that lowers the
/// plain kernel.
#[test]
fn a_tile_function_the_variant_does_not_take_names_its_cause() {
    use super::engine_dispatch::store_const_with;
    use crate::metal::PixelFormat;
    use crate::spirv::testing::committed_profiles;
    use std::collections::BTreeMap;
    let tile = store_const_with(&[], &[]);
    let mut tile_inputs = LoweringInputs::new();
    tile_inputs.tile_attachments = Some(BTreeMap::from([(0, PixelFormat::RGBA8Unorm)]));
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if typed_module_with(&tile, "store_const", &p, &tile_inputs).is_err() {
            continue;
        }
        let mut inputs = tile_inputs.clone();
        inputs.partial_threadgroups = true;
        match typed_module_with(&tile, "store_const", &p, &inputs) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::PartialThreadgroups, "{stem}");
                assert_eq!(cause(&u).as_deref(), Some("TileFunction"), "{stem}: {u}");
            }
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
        checked += 1;
    }
    assert!(checked > 0, "no profile lowers the plain kernel");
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
    use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Stage};
    use crate::spirv::interp::{run_with_images, Buffer, Config, Order, Resources};
    use crate::spirv::testing::committed_profiles;
    use crate::tests::identity_harness;
    use std::collections::BTreeMap;
    const L: u32 = 4;
    const GRID: [u32; 2] = [6, 7];
    let bc = llvm_assemble_text(&shared_slice_kernel("", ORIGIN_GUARD));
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
        let push = super::identity_harness::push_block(&plan, |field| match field {
            PushField::DispatchRegion => Some(region.to_vec()),
            _ => None,
        });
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

/// The variant of a kernel whose barriers in a loop vote is made whatever its threadgroup memory:
/// where Metal's own 32 KiB leaves a device of 32,768 bytes (the MoltenVK M3 profile) no room for
/// the vote's word, the walk borrows the arena's first word, and the consumer counts none; with
/// 16 bytes less memory it takes a word of its own beside the arena
/// (`RuntimeFact::PredicationVote`), and none again where Metal reports a smaller array as the
/// whole 32 KiB. Each runs a grid of 100 threads in threadgroups of 64, whose second holds 36, and
/// answers the program's sums, which read the arena's first word past each vote.
#[test]
fn a_walk_votes_in_the_arena_where_the_shared_memory_holds_no_word_beside_it() {
    use crate::lower::dispatch::nonuniform_region_bytes;
    use crate::pipeline::facts::RuntimeFact;
    use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
    use crate::spirv::interp::{run, Buffer, Config, Order, Resources};
    use std::collections::BTreeMap;
    const L: u32 = 64;
    const GRID: u32 = 100;
    let dev = device("moltenvk-m3", |_| {});
    let mut inputs = LoweringInputs::new();
    inputs.partial_threadgroups = true;
    let region = nonuniform_region_bytes([0; 3], [GRID, 1, 1], [L, 1, 1]).expect("packs");
    let sum = |t: u32| (t + 1) * (t + 2) / 2;
    let want: Vec<u8> = (0..GRID).flat_map(|g| sum(g % L).to_le_bytes()).collect();
    for (words, own) in [(8192, false), (8188, true), (8189, false)] {
        let bc = llvm_assemble_text(&scan(words));
        let (plan, m) = typed_module_with(&bc, "scan", dev.profile(), &inputs)
            .unwrap_or_else(|error| panic!("{words} words: {error}"));
        let vote = plan.facts.contains(&RuntimeFact::PredicationVote);
        assert_eq!(vote, own, "{words} words: a vote word of its own");
        let out = Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; 4 * GRID as usize],
        };
        let res = Resources {
            buffers: vec![out],
            push: super::identity_harness::push_block(&plan, |field| match field {
                PushField::DispatchRegion => Some(region.to_vec()),
                _ => None,
            }),
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([L, 1, 1])),
        };
        let res = super::identity_harness::bind_plan(&plan, res, &BTreeMap::new());
        for order in [Order::Forward, Order::Reverse] {
            let config = Config {
                workgroups: [GRID.div_ceil(L), 1, 1],
                order,
                ..Config::default()
            };
            let ran = run(&m, &config, res.clone())
                .unwrap_or_else(|error| panic!("{words} words {order:?}: {error}"));
            assert_eq!(ran.buffers[0], want, "{words} words {order:?}");
        }
    }
}
