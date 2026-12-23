//! Textures that are rows of their buffers (`LoweringInputs::texture_rows`, `lower::texture::rows`),
//! with the owned fixtures `rows/rows` and `rows/rows_through`:
//!
//! - **Which slots may be rows** (`TextureSlot::rows`), from structure and under any input: a
//!   plain 2D slot read, written or size-queried (`rows_copy`, `rows_read_write`,
//!   `rows_sampled_read`, `rows_size`, `rows_oob_*`) is, where the profile holds the set-1
//!   texel-buffer arrays its rows reach ([`held`]); a slot sampled, gathered, compared, updated by
//!   an atomic, written at a level, read through a sampler, or of another shape never is (the
//!   `rows_never_*` kernels). Which functions write a texture through a handle in a way only its
//!   image serves (`StageInterface::handle_image_writes`): `rows_heap_array_write` does,
//!   `rows_heap_copy` and the slot kernels do not.
//! - **Without the input** a module holds nothing of the rows: no `SpecKey::TextureRows`, no
//!   `PushField::TextureRows` or `PushField::RowsTable`. The golden table (`tests::golden_hashes`)
//!   holds every other public fixture's module to its committed hash, the plain module as it was.
//!   With the input, a function none of whose accesses may be rows compiles to the same words.
//! - **With the input** each such access lowers on every committed profile that holds its arrays
//!   and passes L3: its slot pushes its `TextureRows`, a handle's access pushes the table's
//!   `RowsTable`, and the stage declares its `TextureRows` constant, false by default.
//! - **On the CPU interpreter**, with the constant true and a pitch pushed, a read answers texel
//!   `(x, y)` from element `y * pitch + x` of the texel buffer, and Metal's out-of-bounds texel
//!   (zero, alpha 1 for a format without alpha, from the resource ID's word) past the width, the
//!   height or, for a sampled read, level 0, though the element lies in the view; a write past
//!   them leaves the view's elements as they were; a width or height query answers the pushed
//!   number at level 0 and Metal's `max(1, e >> l)` at level `l`. That is the image's answer for
//!   the same read on every profile (`tests::engine_texture_oob`). With the constant false, or a
//!   pitch of 0, the access is the image's.
//!
//! `llvm-as` assembles the fixtures (`xcrun metal-as` is not needed); without it the tests skip
//! visibly.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::device::profile::DeviceProfile;
use crate::error::Error;
use crate::library::FunctionArtifact;
use crate::lower::select::{LowerInputs, Plan};
use crate::lower::texture::{identity_class, ImageDecl, TexelClass};
use crate::metal::PixelFormat;
use crate::pipeline::interface::{PushLoc, SlotInterface};
use crate::pipeline::lower_inputs::StorageImageClass;
use crate::pipeline::sym::{
    HandleClass, PushField, ResourceKind, ResourceSlot, SlotClass, SlotRef, SpecKey, Stage,
};
use crate::pipeline::testing::{
    compile_with, fixtures_dir, link_and_validate, link_standalone, llvm_assemble,
    typed_module_with, AssembleError,
};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Order, Resources};
use crate::spirv::ir::{Dim, ImageUsage, TypedModule};
use crate::spirv::testing::committed_profiles;
use crate::tests::identity_harness;

/// The fixture's bitcode: `rows/<name>.ll`.
fn bitcode(name: &str) -> Option<Vec<u8>> {
    let path = fixtures_dir().join("rows").join(format!("{name}.ll"));
    match llvm_assemble(&path) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{}: {e:?}", path.display()),
    }
}

/// The lowering inputs with `texture_rows` as given.
fn inputs(rows: bool) -> LowerInputs {
    let mut inputs = LowerInputs::new();
    inputs.texture_rows = rows;
    inputs
}

/// Entry `entry` compiled for `p` under `rows`, or `None` where the profile refuses it (a storage
/// texture without a format, an argument buffer's textures): what the rows change is only where
/// the function compiles at all.
fn compiled(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    rows: bool,
) -> Option<Arc<FunctionArtifact>> {
    match compile_with(bc, entry, p, &inputs(rows)) {
        Ok(a) => Some(a),
        Err(Error::Unsupported(_) | Error::NeedsInput(_)) => None,
        Err(e) => panic!("{entry}: {e}"),
    }
}

/// Texture slot `index` of a kernel.
fn texture(index: u32) -> SlotRef {
    SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Texture,
        index,
    }
}

/// Each texture slot of `a`'s interface and whether it may be rows.
fn rows_slots(a: &FunctionArtifact) -> BTreeMap<u32, bool> {
    (a.interface.slots.iter())
        .filter_map(|(s, i)| match i {
            SlotInterface::Texture(t) => Some((s.index, t.rows)),
            _ => None,
        })
        .collect()
}

/// Whether `p` holds the set-1 texel-buffer arrays a slot's rows reach: the storage one
/// (`storage`), read (`read`) and written (`write`) without a format, or the uniform one, each of
/// run-time length, partially bound and updated after bind.
fn held(p: &DeviceProfile, storage: bool, (read, write): (bool, bool)) -> bool {
    let d = p.descriptors();
    let typed = match storage {
        true => d.update_after_bind_storage_texel_buffer && p.accesses_without_format(read, write),
        false => d.update_after_bind_uniform_texel_buffer,
    };
    d.runtime_descriptor_array && d.partially_bound && typed
}

/// The kernels whose slots may be rows: each slot, whether it is a storage slot, and whether the
/// kernel reads and writes it.
const ROWS: &[(&str, &[(u32, bool, (bool, bool))])] = &[
    (
        "rows_copy",
        &[(0, false, (true, false)), (1, true, (false, true))],
    ),
    ("rows_read_write", &[(0, true, (true, true))]),
    ("rows_sampled_read", &[(0, false, (true, false))]),
    ("rows_size", &[(0, false, (false, false))]),
    ("rows_oob_read", &[(0, false, (true, false))]),
    ("rows_oob_sampled_read", &[(0, false, (true, false))]),
    ("rows_oob_write", &[(0, true, (false, true))]),
    ("rows_oob_size", &[(0, false, (false, false))]),
];

/// The kernels whose slots never may be: each samples, gathers, compares, updates by an atomic,
/// writes at a level, or is of another shape than a plain 2D texture.
const NEVER: &[&str] = &[
    "rows_never_sample",
    "rows_never_gather",
    "rows_never_compare",
    "rows_never_atomic",
    "rows_never_level",
    "rows_never_dynamic_level",
    "rows_never_shapes",
];

/// The kernels that reach their textures through an argument buffer, and whether each writes one
/// in a way only its image serves.
const HEAP: &[(&str, bool)] = &[("rows_heap_copy", false), ("rows_heap_array_write", true)];

/// A plain 2D slot read, written or size-queried may be rows on every committed profile that holds
/// its arrays, and on no other; the answer is the same under the input. A function that reaches
/// no texture through a handle writes none there.
#[test]
fn plain_2d_reads_writes_and_sizes_may_be_rows() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    for &(entry, slots) in ROWS {
        let mut compiled_on = 0;
        for (stem, p) in committed_profiles().expect("profiles") {
            for rows in [false, true] {
                let Some(a) = compiled(&bc, entry, &p, rows) else {
                    continue;
                };
                let got = rows_slots(&a);
                for &(index, storage, uses) in slots {
                    assert_eq!(
                        got.get(&index),
                        Some(&held(&p, storage, uses)),
                        "{stem}: {entry}: slot {index} (input {rows})"
                    );
                }
                assert!(!a.interface.handle_image_writes, "{stem}: {entry}");
                compiled_on += 1;
            }
        }
        assert!(compiled_on > 0, "{entry} compiled on no committed profile");
        eprintln!("{entry}: {compiled_on} compiles checked");
    }
}

/// The never list: a slot sampled, gathered, compared, updated by an atomic, written at a level
/// (constant or not), read through a sampler, or of a 1D, 2D array, 3D, cube, multisampled or
/// depth shape keeps its image on every committed profile, under the input too.
#[test]
fn the_never_list_keeps_its_slots_images() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    let through = bitcode("rows_through");
    let mut entries: Vec<(&[u8], &str)> = NEVER.iter().map(|e| (bc.as_slice(), *e)).collect();
    if let Some(t) = &through {
        entries.push((t.as_slice(), "rows_never_through"));
    }
    for (bc, entry) in entries {
        let mut compiled_on = 0;
        for (stem, p) in committed_profiles().expect("profiles") {
            for rows in [false, true] {
                let Some(a) = compiled(bc, entry, &p, rows) else {
                    continue;
                };
                let got = rows_slots(&a);
                assert!(!got.is_empty(), "{stem}: {entry}: no texture slot");
                assert!(
                    got.values().all(|r| !r),
                    "{stem}: {entry} (input {rows}): {got:?}"
                );
                compiled_on += 1;
            }
        }
        assert!(compiled_on > 0, "{entry} compiled on no committed profile");
        eprintln!("{entry}: {compiled_on} compiles checked");
    }
}

/// `rows_heap_array_write` writes a 2D array texture through its handle, which only its image
/// serves: the function's `handle_image_writes` says so, and under the input its plain 2D read
/// through a handle stays the image's (no `RowsTable`). `rows_heap_copy` writes only a plain 2D
/// texture through its handle: it says not, and under the input pushes the table's address where
/// the profile holds an array its accesses reach.
#[test]
fn handle_image_writes_is_proven_from_structure() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    for &(entry, writes) in HEAP {
        let mut compiled_on = 0;
        for (stem, p) in committed_profiles().expect("profiles") {
            for rows in [false, true] {
                let Some(a) = compiled(&bc, entry, &p, rows) else {
                    continue;
                };
                assert_eq!(a.interface.handle_image_writes, writes, "{stem}: {entry}");
                let table = pushes(&a, PushField::RowsTable);
                // The read's group is sampled, the write's storage: either access takes its rows
                // where the profile holds its array, indexed `NonUniform`.
                let d = p.descriptors();
                let read = d.non_uniform_uniform_texel_buffer && held(&p, false, (true, false));
                let write = d.non_uniform_storage_texel_buffer && held(&p, true, (false, true));
                assert_eq!(
                    table,
                    rows && !writes && (read || write),
                    "{stem}: {entry} (input {rows})"
                );
                compiled_on += 1;
            }
        }
        assert!(compiled_on > 0, "{entry} compiled on no committed profile");
        eprintln!("{entry}: {compiled_on} compiles checked");
    }
}

/// Whether `a` places push field `field`.
fn pushes(a: &FunctionArtifact, field: PushField) -> bool {
    a.interface.push.fields.iter().any(|f| f.field == field)
}

/// Whether `a` declares the stage's `TextureRows` constant, and its default.
fn rows_constant(a: &FunctionArtifact) -> Option<u64> {
    let key = SpecKey::TextureRows {
        stage: Stage::Kernel,
    };
    a.interface
        .spec
        .iter()
        .find(|s| s.key == key)
        .map(|s| s.default)
}

/// Whether `a` holds anything of the rows: their constant, a slot's numbers or the table.
fn has_rows(a: &FunctionArtifact) -> bool {
    rows_constant(a).is_some()
        || pushes(a, PushField::RowsTable)
        || (a.interface.push.fields.iter()).any(|f| matches!(f.field, PushField::TextureRows(_)))
}

/// Without the input no module holds anything of the rows. With it, a function none of whose
/// accesses may be rows compiles to the same words as without it, on every committed profile.
#[test]
fn without_rows_the_module_is_the_plain_one() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    let all = (ROWS.iter().map(|(e, _)| *e))
        .chain(NEVER.iter().copied())
        .chain(HEAP.iter().map(|(e, _)| *e));
    let mut same = 0;
    for entry in all {
        for (stem, p) in committed_profiles().expect("profiles") {
            let Some(plain) = compiled(&bc, entry, &p, false) else {
                continue;
            };
            assert!(!has_rows(&plain), "{stem}: {entry}: {:?}", plain.interface);
            let Some(rows) = compiled(&bc, entry, &p, true) else {
                panic!("{stem}: {entry}: refused under the input alone");
            };
            if has_rows(&rows) {
                continue;
            }
            let (_, a) = link_standalone(&plain, &p).expect("link");
            let (_, b) = link_standalone(&rows, &p).expect("link");
            assert!(a == b, "{stem}: {entry}: the input changed the words");
            same += 1;
        }
    }
    assert!(same > 0, "no function without rows compiled");
    eprintln!("{same} compiles without rows the same under the input");
}

/// Under the input each access that may be rows lowers on every committed profile and passes L3:
/// each slot that may be rows pushes its `TextureRows`, the stage declares its `TextureRows`
/// constant, false by default, and `rows_heap_copy` reads the table at `RowsTable`.
#[test]
fn rows_lower_and_pass_l3_on_every_profile() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    let entries = (ROWS.iter().map(|(e, _)| *e)).chain(HEAP.iter().map(|(e, _)| *e));
    let mut lowered = 0;
    for entry in entries {
        for (stem, p) in committed_profiles().expect("profiles") {
            let Some(a) = compiled(&bc, entry, &p, true) else {
                continue;
            };
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
            for (index, rows) in rows_slots(&a) {
                assert_eq!(
                    pushes(&a, PushField::TextureRows(texture(index))),
                    rows,
                    "{stem}: {entry}: slot {index}"
                );
            }
            if has_rows(&a) {
                assert_eq!(rows_constant(&a), Some(0), "{stem}: {entry}");
                lowered += 1;
            }
        }
    }
    assert!(lowered > 0, "no access lowered as rows");
    eprintln!("{lowered} compiles with rows passed L3");
}

const TEXTURE: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// The rows' texture: 3 texels by 2 at a pitch of 5 texels, so texels `(3, y)` and `(4, y)` are
/// elements of the view outside it.
const ROWS_NUMBERS: [u32; 2] = [5, 3 | 2 << 16];

/// The view's elements: 2 rows of 5, element `k` `(k, 10k, 100k, 1000k)` as `float`s.
fn view_texels() -> Vec<[u32; 4]> {
    (0..10)
        .map(|k| [1.0f32, 10.0, 100.0, 1000.0].map(|s| (s * k as f32).to_bits()))
        .collect()
}

/// The set-1 texel-buffer array of `float` texels a rows access of `plan` reaches: the storage one
/// (`storage`) or the uniform one.
fn rows_array(plan: &Plan, storage: bool) -> ResourceSlot {
    let decl = ImageDecl {
        dim: Dim::Buffer,
        arrayed: false,
        multisampled: false,
        depth: false,
        usage: match storage {
            true => ImageUsage::Storage,
            false => ImageUsage::Sampled,
        },
        format: crate::spv::ImageFormat::Unknown,
        texel: TexelClass::Float,
        cube_as_array: false,
        class: StorageImageClass::Identity,
        level_views: None,
        extended: None,
        x_channel: false,
    };
    let class = identity_class(&decl).expect("a texel-buffer class");
    ResourceSlot {
        stage: plan.stage,
        kind: ResourceKind::Heap(HandleClass::Image(class)),
        index: 0,
    }
}

/// One run's state: the constant (`gate`), the slot's pushed numbers, and the format's missing
/// alpha (`alpha` 1 for a one-channel format, 0 for a four-channel one).
#[derive(Clone, Copy, Debug)]
struct State {
    gate: bool,
    numbers: [u32; 2],
    alpha: u32,
}

/// One thread per entry of `p`: `[[buffer(0)]]` holds `p`, `[[buffer(1)]]` `out` bytes, and the
/// texture is element 0 of its arrays under `state`.
fn resources(plan: &Plan, p: &[[u32; 4]], out: usize, state: State) -> Resources {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([1, 1, 1]));
    spec.insert(
        SpecKey::TextureRows {
            stage: Stage::Kernel,
        },
        u64::from(state.gate),
    );
    let rows: Vec<u8> = p.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let buffers = [rows, vec![0; out]]
        .into_iter()
        .enumerate()
        .map(|(i, bytes)| Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: i as u32,
            }),
            address: None,
            bytes,
        })
        .collect();
    let pf = match state.alpha {
        0 => PixelFormat::RGBA32Float,
        _ => PixelFormat::R32Float,
    };
    let ids = BTreeMap::from([(
        TEXTURE,
        identity_harness::resource_id(0, identity_harness::word(pf)),
    )]);
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let mut res = identity_harness::bind_plan(
        plan,
        Resources {
            buffers,
            push,
            spec,
        },
        &ids,
    );
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{f:?} past the push window");
        };
        let o = offset as usize;
        match f.field {
            PushField::TextureRows(TEXTURE) => {
                res.push[o..o + 4].copy_from_slice(&state.numbers[0].to_le_bytes());
                res.push[o + 4..o + 8].copy_from_slice(&state.numbers[1].to_le_bytes());
            }
            PushField::TextureLevels(TEXTURE) => {
                res.push[o..o + 4].copy_from_slice(&1u32.to_le_bytes());
            }
            field if identity_harness::fills(field) => {}
            PushField::DispatchRegion | PushField::TailWord | PushField::TextureLevelBase(_) => {}
            other => panic!("unexpected push field {other:?}"),
        }
    }
    res
}

/// The texture's image (3 by 2, one level, every texel `(7, 7, 7, 7)`) at its slot's element, and
/// its rows' view at the array a read (or a write, `storage`) reaches.
fn images(plan: &Plan, storage: bool) -> Vec<Image> {
    let slot = identity_harness::texture_slot(plan, 0);
    let mut image = Image::new(slot, [3, 2, 1], 1, 1, 1);
    image.texels.fill([7.0f32.to_bits(); 4]);
    let image = identity_harness::texture(plan, 0, 0, image);
    let mut view = Image::new(rows_array(plan, storage), [10, 1, 1], 1, 1, 1);
    view.texels = view_texels();
    vec![image, view.at_element(0)]
}

/// Run `m` over `p` under `state` in both scheduling orders, which must agree: the output words
/// and the images after.
fn run(
    (plan, m): (&Plan, &TypedModule),
    p: &[[u32; 4]],
    out: usize,
    (state, storage): (State, bool),
    stem: &str,
) -> (Vec<u32>, Vec<Image>) {
    let mut runs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [p.len() as u32, 1, 1],
            order,
            ..Config::default()
        };
        let res = resources(plan, p, out, state);
        let (o, imgs) = run_with_images(m, &cfg, res, images(plan, storage))
            .unwrap_or_else(|e| panic!("{stem}: {state:?}: {e:?}"));
        let (words, _) = o.buffers[1].as_chunks::<4>();
        let words: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
        runs.push((words, imgs));
    }
    assert!(runs[0] == runs[1], "{stem}: scheduling orders disagree");
    runs.swap_remove(0)
}

/// The module of `entry` under the input on `p`, where its slot may be rows there.
fn rows_module(bc: &[u8], entry: &str, p: &DeviceProfile) -> Option<(Plan, TypedModule)> {
    let (plan, m) = match typed_module_with(bc, entry, p, &inputs(true)) {
        Ok(pm) => pm,
        Err(Error::Unsupported(_) | Error::NeedsInput(_)) => return None,
        Err(e) => panic!("{entry}: {e}"),
    };
    plan.families.texture.slots[&0].rows.then_some((plan, m))
}

/// Metal's out-of-bounds texel of a `float` read of a format whose missing alpha is `alpha`.
fn oob(alpha: u32) -> [u32; 4] {
    [0, 0, 0, (alpha as f32).to_bits()]
}

/// Element `k` of the view.
fn element(k: usize) -> [u32; 4] {
    view_texels()[k]
}

/// A read at `(x, y)` (and level `l` for a sampled one) inside the rows answers element
/// `y * 5 + x`, and outside them, though the element lies in the view, Metal's out-of-bounds
/// texel with the format's alpha; under the constant false, or a pitch of 0, it reads the image.
#[test]
fn rows_reads_answer_their_elements_and_metals_texel_outside() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    const MAX: u32 = u32::MAX;
    // (x, y, level), and the element read inside, `None` outside.
    let rows: [([u32; 4], Option<usize>); 8] = [
        ([0, 0, 0, 0], Some(0)),
        ([2, 1, 0, 0], Some(7)),
        ([1, 1, 0, 0], Some(6)),
        ([3, 0, 0, 0], None),
        ([4, 1, 0, 0], None),
        ([0, 2, 0, 0], None),
        ([MAX, MAX, 0, 0], None),
        ([1, 0, 1, 0], None),
    ];
    let mut ran = 0;
    for entry in ["rows_oob_read", "rows_oob_sampled_read"] {
        let sampled = entry == "rows_oob_sampled_read";
        for (stem, p) in committed_profiles().expect("profiles") {
            let Some((plan, m)) = rows_module(&bc, entry, &p) else {
                continue;
            };
            let coords: Vec<[u32; 4]> = rows.iter().map(|(c, _)| *c).collect();
            for alpha in [0, 1] {
                let state = State {
                    gate: true,
                    numbers: ROWS_NUMBERS,
                    alpha,
                };
                let (out, _) = run((&plan, &m), &coords, 16 * rows.len(), (state, false), &stem);
                for (i, (c, inside)) in rows.iter().enumerate() {
                    // The `read` texture's level is 0 whatever `p[i].z` holds.
                    let inside = match (sampled, c[2]) {
                        (false, 1) => Some(c[1] as usize * 5 + c[0] as usize),
                        _ => *inside,
                    };
                    let want = inside.map_or(oob(alpha), element);
                    assert_eq!(
                        out[4 * i..4 * i + 4],
                        want,
                        "{stem}: {entry}: {c:?}, alpha {alpha}"
                    );
                }
            }
            // The image's: under the constant false, and under a pitch of 0, inside the texture.
            let inside: Vec<[u32; 4]> = (rows.iter())
                .filter(|(c, i)| i.is_some() && c[2] == 0)
                .map(|(c, _)| *c)
                .collect();
            for (gate, numbers) in [(false, ROWS_NUMBERS), (true, [0, 3 | 2 << 16])] {
                let state = State {
                    gate,
                    numbers,
                    alpha: 0,
                };
                let (out, _) = run(
                    (&plan, &m),
                    &inside,
                    16 * inside.len(),
                    (state, false),
                    &stem,
                );
                assert!(
                    out.iter().all(|w| *w == 7.0f32.to_bits()),
                    "{stem}: {entry}: {state:?}: {out:?}"
                );
            }
            ran += 1;
        }
    }
    assert!(ran > 0, "no profile ran a rows read");
    eprintln!("rows reads ran on {ran} profile kernels");
}

/// A write at `(x, y)` inside the rows writes element `y * 5 + x`; one outside them, though the
/// element lies in the view, leaves every element as it was.
#[test]
fn rows_writes_outside_are_dropped() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    let written = [1.0f32, 2.0, 3.0, 4.0].map(f32::to_bits);
    let coords = [
        [1, 1, 0, 0],
        [3, 0, 0, 0],
        [4, 1, 0, 0],
        [0, 2, 0, 0],
        [5, 0, 0, 0],
    ];
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = rows_module(&bc, "rows_oob_write", &p) else {
            continue;
        };
        let state = State {
            gate: true,
            numbers: ROWS_NUMBERS,
            alpha: 0,
        };
        let (_, imgs) = run((&plan, &m), &coords, 0, (state, true), &stem);
        let view = &imgs[1];
        let mut want = view_texels();
        want[6] = written;
        assert_eq!(view.texels, want, "{stem}");
        ran += 1;
    }
    assert!(ran > 0, "no profile ran a rows write");
    eprintln!("rows writes ran on {ran} profiles");
}

/// A width and height query answers the pushed numbers at level 0 and `max(1, e >> l)` at level
/// `l`, as Metal's query of the image does.
#[test]
fn rows_sizes_answer_the_pushed_extent() {
    let Some(bc) = bitcode("rows") else {
        return;
    };
    // A 300 by 70 texture: levels 0, 1, 2, 7 and 9.
    let numbers = [512, 300 | 70 << 16];
    let levels = [0, 1, 2, 7, 9];
    let coords: Vec<[u32; 4]> = levels.iter().map(|&l| [l, 0, 0, 0]).collect();
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = rows_module(&bc, "rows_oob_size", &p) else {
            continue;
        };
        let state = State {
            gate: true,
            numbers,
            alpha: 0,
        };
        let (out, _) = run(
            (&plan, &m),
            &coords,
            8 * levels.len(),
            (state, false),
            &stem,
        );
        for (i, l) in levels.iter().enumerate() {
            let want = [(300u32 >> l).max(1), (70u32 >> l).max(1)];
            assert_eq!(out[2 * i..2 * i + 2], want, "{stem}: level {l}");
        }
        ran += 1;
    }
    assert!(ran > 0, "no profile ran a rows size");
    eprintln!("rows sizes ran on {ran} profiles");
}

/// An imageblock slice written to a plain 2D texture is written to its image alone, so the slot is
/// never rows, on every committed profile and under the input too.
#[test]
fn a_slot_an_imageblock_slice_writes_keeps_its_image() {
    let text =
        super::engine_imageblock::shared_slice_kernel("", super::engine_imageblock::ORIGIN_GUARD);
    let bc = match crate::pipeline::testing::llvm_assemble_text(&text) {
        Ok(bc) => bc,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("{e:?}"),
    };
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for rows in [false, true] {
            let Some(a) = compiled(&bc, "shared_slice", &p, rows) else {
                continue;
            };
            assert_eq!(
                rows_slots(&a),
                BTreeMap::from([(0, false)]),
                "{stem} (input {rows})"
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no profile compiled the slice");
}
