//! The `[[stencil]]` output of a fragment function on a device without
//! `VK_EXT_shader_stencil_export` (`crate::stencil_values`): it writes its output to a colour of
//! the runtime's, whose values the runtime's own draws store behind it, counted in
//! `Metrics::stencil_bit_draws`. `tests::stencil_export` holds the shapes of a function that writes
//! the stencil or the depth alone, under states of one run.
//!
//! Without a device: the runs a draw takes under a depth-stencil state, and what each keeps of it,
//! or that its function cannot take them (`Runs`).
//!
//! Under a device cfg, on every device of the cfg's kind, where it lists the extension once more
//! through the view without it, and once through the view without the attachment feedback loop
//! either, whose passes begin with render pass objects (`crate::render_pass`), so lavapipe takes
//! every form (`each_form`):
//!
//! - two triangles of one draw over one half of an 8 x 8 target, beside a colour that blends and a
//!   word each fragment adds one to (`overlap_beside`): the stencil the last fragment's, the colour
//!   the sum of its fragments', the word their count, in two draws that share a store, and a third
//!   under a write mask of its own;
//! - three triangles of one draw or of three over each other, front-facing, back-facing and
//!   front-facing, under states whose faces do other things (`FACED`): the stencil, and the samples
//!   a visibility result counts, those of a model that takes the fragments in the draw's order;
//!   the states that leave a sample more than one value are refused without the extension
//!   (`DrawKind::StencilOutput`). And the same of a function that writes the stencil alone
//!   (`overlap_stencil`), which every state draws, those a triangle a draw;
//! - a function that writes the stencil alone beside eight colours, whose last gives its place to
//!   the outputs, and in a pass without an attachment: the stencil its outputs, each colour as the
//!   pass cleared it, a draw behind it counted;
//! - a function that discards, masks samples, writes its depth and runs once a sample
//!   (`dropped_stencil`), over 4 samples, under states that run its draw again: each sample's
//!   stencil and the samples counted, those of a model;
//! - a pass over both slices of an array, of one sample and of four, each sample's output its own
//!   beside a word it counts itself in (`placed_stencil`): each slice's samples store theirs, which
//!   visibility results of draws under `Equal` count behind it in the pass, by 16 draws of stores.
//!
//! `colored_vertex` (the runtime's examples) draws the geometry; the fragment functions are owned
//! AIR text ([`BESIDE`]).

use crate::depth_stencil::Tests;
use crate::stencil_values::{Runs, StencilRun};
use crate::tests::stencil_export::replacing;
use ash::vk;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, StencilOperation};

/// A face that writes the bits it replaces, one that writes 0 there, and one that writes nothing,
/// in the front's half of `PushField::StencilFaces`.
const REPLACES: u32 = 0x1ff;
const ZEROES: u32 = 0x100;
const NOTHING: u32 = 0;

/// Of a draw under `d` whose function runs once, the bits its store sets and each face's half word;
/// `None` where one value a sample does not give Metal's stencil.
fn kept(d: &DepthStencilDescriptor) -> Option<(u8, [u32; 2])> {
    let runs = Runs::of(&Tests::of(d), false)?;
    let [run] = runs.as_slice() else {
        panic!(
            "{} runs of a function that runs once",
            runs.as_slice().len()
        );
    };
    assert!(run.own && run.joins);
    // One that may run again takes the one run too.
    let again = Runs::of(&Tests::of(d), true).expect("a state one run takes");
    assert!(again.as_slice() == [*run]);
    Some((run.bits, halves(run)))
}

/// The front's and the back's half of what the faces of `run` write.
fn halves(run: &StencilRun) -> [u32; 2] {
    [run.faces & 0xffff, run.faces >> 16]
}

/// One value a sample says what a draw's fragments leave where both faces replace the same bits as
/// a fragment passes, or one does, and the other zeroes them or keeps them all.
#[test]
fn a_draw_that_leaves_one_value_a_sample_runs_once() {
    let once = |bits, front, back| Some((bits, [front, back]));
    let default = DepthStencilDescriptor::default();
    assert_eq!(kept(&default), once(0, NOTHING, NOTHING));
    let mut d = replacing(default);
    assert_eq!(kept(&d), once(0xff, REPLACES, REPLACES));
    // The low 8 bits of a write mask are the stencil's.
    d.front_face_stencil.write_mask = 0x1a5;
    d.back_face_stencil.write_mask = 0xa5;
    assert_eq!(kept(&d), once(0xa5, REPLACES, REPLACES));
    d.back_face_stencil.write_mask = 0x100;
    assert_eq!(kept(&d), once(0xa5, REPLACES, NOTHING));
    d.front_face_stencil.write_mask = 0;
    assert_eq!(kept(&d), once(0, NOTHING, NOTHING));

    // One face replaces, the other is Metal's default, or zeroes.
    let mut d = default;
    d.back_face_stencil.depth_stencil_pass_operation = StencilOperation::Replace;
    assert_eq!(kept(&d), once(0xff, NOTHING, REPLACES));
    d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
    assert_eq!(kept(&d), once(0xff, ZEROES, REPLACES));
    d.back_face_stencil.write_mask = 0x0f;
    assert_eq!(kept(&d), once(0x0f, ZEROES, REPLACES));
    d.back_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
    assert_eq!(kept(&d), once(0, NOTHING, NOTHING));

    // Operations no fragment reaches.
    let mut every = replacing(default);
    every.depth_write_enabled = true;
    for face in [&mut every.front_face_stencil, &mut every.back_face_stencil] {
        face.stencil_failure_operation = StencilOperation::Replace;
        face.depth_failure_operation = StencilOperation::Replace;
    }
    assert_eq!(kept(&every), once(0xff, REPLACES, REPLACES));
    let mut never = replacing(default);
    for face in [&mut never.front_face_stencil, &mut never.back_face_stencil] {
        face.stencil_compare_function = CompareFunction::Never;
    }
    assert_eq!(kept(&never), once(0, NOTHING, NOTHING));
    // Changes of the stencil by a draw that replaces nothing are the draw's own.
    let mut d = default;
    d.depth_compare_function = CompareFunction::Less;
    d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Invert;
    d.back_face_stencil.depth_failure_operation = StencilOperation::IncrementWrap;
    assert_eq!(kept(&d), once(0, NOTHING, NOTHING));
}

/// Any other state has no one value a sample, and neither has a compare the output decides.
#[test]
fn a_draw_that_leaves_several_values_a_sample_is_refused() {
    type Change = fn(&mut DepthStencilDescriptor);
    let changes: [(&str, Change); 7] = [
        ("the faces replace other bits", |d| {
            d.front_face_stencil.write_mask = 0x0f;
        }),
        ("a face zeroes some of the bits the other replaces", |d| {
            d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
            d.front_face_stencil.write_mask = 0x0f;
        }),
        ("a face inverts", |d| {
            d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Invert;
        }),
        ("a fragment behind the depth increments", |d| {
            d.depth_compare_function = CompareFunction::Less;
            d.front_face_stencil.depth_failure_operation = StencilOperation::IncrementClamp;
        }),
        ("a fragment behind the depth replaces", |d| {
            d.depth_compare_function = CompareFunction::Less;
            d.back_face_stencil.depth_failure_operation = StencilOperation::Replace;
        }),
        ("a fragment the stencil test fails replaces", |d| {
            d.front_face_stencil.stencil_compare_function = CompareFunction::Never;
            d.front_face_stencil.stencil_failure_operation = StencilOperation::Replace;
        }),
        ("the output decides the test", |d| {
            d.back_face_stencil.stencil_compare_function = CompareFunction::Equal;
        }),
    ];
    for (what, change) in changes {
        let mut d = replacing(DepthStencilDescriptor::default());
        change(&mut d);
        assert_eq!(kept(&d), None, "{what}");
    }
}

/// A run of a draw: the bits its store sets, each face's half word, and whether it is the draw's
/// own; one that is not has the compare of its depth test, `ALWAYS` where it tests none.
type Taken = (u8, [u32; 2], Option<vk::CompareOp>);

/// Of the draw's own run.
const OWN: Option<vk::CompareOp> = None;

/// A function that writes the stencil alone runs again for the fragments that fail and for each
/// other set of bits: behind the draw's own run, or, where they test against a depth the draw
/// writes, between one that changes the stencil and the draw's own, both with the values of those
/// that pass.
#[test]
fn a_draw_that_leaves_several_values_a_sample_takes_a_run_for_each() {
    use vk::CompareOp as Op;
    type Change = fn(&mut DepthStencilDescriptor);
    let none = [NOTHING, NOTHING];
    let states: [(&str, Change, &[Taken]); 7] = [
        (
            "the faces replace other bits",
            |d| d.front_face_stencil.write_mask = 0x0f,
            &[
                (0x0f, [REPLACES, REPLACES], OWN),
                (0xf0, [NOTHING, REPLACES], Some(Op::ALWAYS)),
            ],
        ),
        (
            "bits of each face its own, and bits of both, behind a depth",
            |d| {
                d.front_face_stencil.write_mask = 0x3c;
                d.back_face_stencil.write_mask = 0x0f;
                d.depth_compare_function = CompareFunction::Less;
            },
            &[
                (0x0c, [REPLACES, REPLACES], OWN),
                (0x30, [REPLACES, NOTHING], Some(Op::LESS)),
                (0x03, [NOTHING, REPLACES], Some(Op::LESS)),
            ],
        ),
        (
            "a face zeroes some of the bits the other replaces",
            |d| {
                d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
                d.front_face_stencil.write_mask = 0x0f;
            },
            &[
                (0x0f, [ZEROES, REPLACES], OWN),
                (0xf0, [NOTHING, REPLACES], Some(Op::ALWAYS)),
            ],
        ),
        (
            "a fragment behind the depth increments",
            |d| {
                d.depth_compare_function = CompareFunction::Less;
                d.depth_write_enabled = true;
                d.front_face_stencil.depth_failure_operation = StencilOperation::IncrementClamp;
            },
            &[(0xff, [REPLACES, REPLACES], OWN)],
        ),
        (
            "a fragment replaces wherever the depth is",
            |d| {
                d.depth_compare_function = CompareFunction::Less;
                d.depth_write_enabled = true;
                for face in [&mut d.front_face_stencil, &mut d.back_face_stencil] {
                    face.depth_failure_operation = StencilOperation::Replace;
                }
            },
            &[
                (0, none, OWN),
                (0xff, [REPLACES, REPLACES], Some(Op::ALWAYS)),
            ],
        ),
        (
            "a fragment replaces behind the depth alone, and the other face zeroes there",
            |d| {
                d.depth_compare_function = CompareFunction::LessEqual;
                for face in [&mut d.front_face_stencil, &mut d.back_face_stencil] {
                    face.depth_stencil_pass_operation = StencilOperation::Keep;
                }
                d.front_face_stencil.depth_failure_operation = StencilOperation::Zero;
                d.back_face_stencil.depth_failure_operation = StencilOperation::Replace;
            },
            &[
                (0, none, OWN),
                (0xff, [ZEROES, REPLACES], Some(Op::GREATER)),
            ],
        ),
        (
            "a fragment the stencil test fails replaces",
            |d| {
                d.front_face_stencil.stencil_compare_function = CompareFunction::Never;
                d.front_face_stencil.stencil_failure_operation = StencilOperation::Replace;
                d.front_face_stencil.write_mask = 0x0f;
            },
            &[
                (0xff, [NOTHING, REPLACES], OWN),
                (0x0f, [REPLACES, NOTHING], Some(Op::ALWAYS)),
            ],
        ),
    ];
    for (what, change, want) in states {
        let mut d = replacing(DepthStencilDescriptor::default());
        change(&mut d);
        let tests = Tests::of(&d);
        let runs = Runs::of(&tests, true).expect(what);
        let got: Vec<Taken> = (runs.as_slice().iter())
            .map(|run| {
                assert!(!run.joins, "{what}");
                let changes = !run.tests.writes().is_empty();
                assert!(
                    run.own || !changes,
                    "{what}: a run that is not the draw's own"
                );
                assert!(!run.own || run.tests.depth() == tests.depth(), "{what}");
                let compare = match run.tests.depth_test {
                    true => run.tests.depth_compare,
                    false => vk::CompareOp::ALWAYS,
                };
                (run.bits, halves(run), (!run.own).then_some(compare))
            })
            .collect();
        assert!(got == want, "{what}");
        assert_eq!(kept(&d), None, "{what}: of a function that runs once");
    }
    // A run for the fragments that fail tests against the depth from before the draw, so the draw
    // that writes the depth goes last, behind one that changes the stencil and takes the same
    // values.
    let mut d = replacing(DepthStencilDescriptor::default());
    d.depth_compare_function = CompareFunction::Less;
    d.depth_write_enabled = true;
    d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Invert;
    d.front_face_stencil.depth_failure_operation = StencilOperation::Replace;
    let runs = Runs::of(&Tests::of(&d), true).expect("a function that may run again");
    let [first, far, own] = runs.as_slice() else {
        panic!("{} runs", runs.as_slice().len());
    };
    assert!(first.tests.writes() == vk::ImageAspectFlags::STENCIL && !first.own);
    assert_eq!((first.bits, halves(first)), (0xff, [NOTHING, REPLACES]));
    assert!(first.tests.faces[0].pass == vk::StencilOp::INVERT);
    assert!(first.tests.faces[0].depth_fail == vk::StencilOp::ZERO);
    assert!(first.tests.faces[1].pass == vk::StencilOp::ZERO);
    assert!(far.tests.depth_compare == Op::GREATER_OR_EQUAL && !far.own);
    assert_eq!((far.bits, halves(far)), (0xff, [REPLACES, NOTHING]));
    assert!(own.tests.writes() == vk::ImageAspectFlags::DEPTH && own.own);
    assert_eq!((own.bits, halves(own)), (0xff, [NOTHING, REPLACES]));
    // A compare the output decides has no runs.
    let mut d = replacing(DepthStencilDescriptor::default());
    d.back_face_stencil.stencil_compare_function = CompareFunction::Equal;
    assert!(Runs::of(&Tests::of(&d), true).is_none());
}

/// A fragment of the model below: whether it faces the front, its depth, and its output.
#[derive(Clone, Copy, Debug)]
struct Fragment {
    front: bool,
    depth: u8,
    output: u8,
}

/// What `fragment` does to a sample's stencil and depth under `tests`, in Vulkan's order of tests
/// and with `reference` in place of its output's, and whether it passes them.
fn tested(tests: &Tests, fragment: &Fragment, reference: u8, sample: &mut (u8, u8)) -> bool {
    use vk::CompareOp as Op;
    let (stencil, depth) = *sample;
    let face = &tests.faces[usize::from(!fragment.front)];
    let near = !tests.depth_test
        || match tests.depth_compare {
            Op::NEVER => false,
            Op::LESS => fragment.depth < depth,
            Op::EQUAL => fragment.depth == depth,
            Op::LESS_OR_EQUAL => fragment.depth <= depth,
            Op::GREATER => fragment.depth > depth,
            Op::NOT_EQUAL => fragment.depth != depth,
            Op::GREATER_OR_EQUAL => fragment.depth >= depth,
            _ => true,
        };
    let kept = !tests.stencil || face.compare == Op::ALWAYS;
    assert!(kept || face.compare == Op::NEVER);
    if tests.stencil {
        let op = match (kept, near) {
            (false, _) => face.fail,
            (true, false) => face.depth_fail,
            (true, true) => face.pass,
        };
        let changed = match op {
            vk::StencilOp::KEEP => stencil,
            vk::StencilOp::ZERO => 0,
            vk::StencilOp::REPLACE => reference,
            vk::StencilOp::INVERT => !stencil,
            vk::StencilOp::INCREMENT_AND_WRAP => stencil.wrapping_add(1),
            op => panic!("{}", op.as_raw()),
        };
        let mask = face.write_mask as u8;
        sample.0 = stencil & !mask | changed & mask;
    }
    if kept && near && tests.depth_test && tests.depth_write {
        sample.1 = fragment.depth;
    }
    kept && near
}

/// Whether `PrecisionNote::StencilOutputOverlap` names `d`, as its catalogue row says: a face
/// replaces as a fragment fails the stencil or the depth test; the bits a `Replace` writes change
/// otherwise, but for a `Zero` as a fragment passes; or, under a depth test that writes, the faces
/// replace other bits, or one zeroes some of those the other replaces.
fn under_the_note(d: &DepthStencilDescriptor) -> bool {
    use StencilOperation::{Keep, Replace, Zero};
    let tests = d.depth_compare_function != CompareFunction::Always;
    let faces = [&d.front_face_stencil, &d.back_face_stencil].map(|face| {
        let never = face.stencil_compare_function == CompareFunction::Never;
        let (passes, fails) = match (never, tests) {
            (true, _) => (Keep, face.stencil_failure_operation),
            (false, true) => (
                face.depth_stencil_pass_operation,
                face.depth_failure_operation,
            ),
            (false, false) => (face.depth_stencil_pass_operation, Keep),
        };
        (passes, fails, face.write_mask as u8)
    });
    let replaced = (faces.iter())
        .filter(|(passes, fails, _)| [passes, fails].contains(&&Replace))
        .fold(0, |bits, (.., mask)| bits | mask);
    let changed = faces.iter().any(|&(passes, fails, mask)| {
        let otherwise = fails != Keep || ![Keep, Zero, Replace].contains(&passes);
        mask & replaced != 0 && otherwise
    });
    let apart = faces.iter().any(|&(passes, _, mask)| {
        matches!(passes, Zero | Replace) && ![0, replaced].contains(&(mask & replaced))
    });
    changed || apart && tests && d.depth_write_enabled
}

/// Every state of the operations `Keep`, `Zero`, `Replace`, `Invert` and `IncrementWrap`, of the
/// compares `Always` and `Never` and of three pairs of write masks, under no depth test, one that
/// writes and one that does not, over every three fragments of a face, a depth before or behind the
/// first one's and an output of their own, at one sample: the runs of a draw leave Metal's stencil
/// and depth, and count its samples, but where two fragments meet under the states
/// `PrecisionNote::StencilOutputOverlap` names. The runs of a function that runs once always do.
#[test]
fn a_draws_runs_leave_metals_stencil_but_where_the_note_says() {
    use StencilOperation::{IncrementWrap, Invert, Keep, Replace, Zero};
    const OUTPUTS: [u8; 3] = [0x35, 0x4a, 0x93];
    const BEFORE: (u8, u8) = (0x3c, 4);
    let ops = [Keep, Zero, Replace, Invert, IncrementWrap];
    // Three fragments, each of a face and a depth: before the first depth, behind that and before
    // the sample's, and behind the sample's.
    let fragments: Vec<[Fragment; 3]> = (0..216)
        .map(|code| {
            std::array::from_fn(|at| {
                let digit = code / [1, 6, 36][at] % 6;
                Fragment {
                    front: digit % 2 == 0,
                    depth: [1, 2, 7][digit / 2],
                    output: OUTPUTS[at],
                }
            })
        })
        .collect();
    let faces: Vec<(CompareFunction, StencilOperation, StencilOperation)> = (ops.into_iter())
        .flat_map(|pass| ops.map(|fail| (CompareFunction::Always, pass, fail)))
        .chain(ops.map(|fail| (CompareFunction::Never, Keep, fail)))
        .collect();
    let (mut states, mut once, mut kinds, mut met, mut others) = (0, 0, 0, 0, 0);
    for (front, back) in faces.iter().flat_map(|f| faces.iter().map(move |b| (f, b))) {
        for masks in [[0xff, 0xff], [0x0f, 0xf0], [0x3c, 0x0f]] {
            for depth in [None, Some(false), Some(true)] {
                let mut d = DepthStencilDescriptor::default();
                if let Some(writes) = depth {
                    d.depth_compare_function = CompareFunction::Less;
                    d.depth_write_enabled = writes;
                }
                let halves = [&mut d.front_face_stencil, &mut d.back_face_stencil];
                for ((face, of), mask) in halves.into_iter().zip([front, back]).zip(masks) {
                    face.stencil_compare_function = of.0;
                    face.depth_stencil_pass_operation = of.1;
                    face.stencil_failure_operation = of.2;
                    face.depth_failure_operation = of.2;
                    face.write_mask = mask;
                }
                let tests = Tests::of(&d);
                let runs = Runs::of(&tests, true).expect("Always and Never");
                let runs = runs.as_slice();
                assert_eq!(runs.iter().filter(|run| run.own).count(), 1);
                let exact = runs[0].joins;
                if let Some(run) = Runs::of(&tests, false) {
                    assert!(run.as_slice() == runs && exact, "{d:?}");
                    once += 1;
                }
                states += 1;
                let noted = under_the_note(&d);
                assert!(!(noted && exact), "{d:?}");
                kinds += usize::from(noted);
                for drawn in &fragments {
                    for alone in [1, 3] {
                        let drawn = &drawn[..alone];
                        let (mut metal, mut counted) = (BEFORE, 0);
                        for fragment in drawn {
                            let passed = tested(&tests, fragment, fragment.output, &mut metal);
                            counted += u32::from(passed);
                        }
                        let (mut ours, mut own) = (BEFORE, 0);
                        for run in runs {
                            let mut image = 0;
                            for fragment in drawn {
                                assert!((run.tests.faces.iter())
                                    .flat_map(|f| [f.fail, f.pass, f.depth_fail])
                                    .all(|op| op != vk::StencilOp::REPLACE));
                                if !tested(&run.tests, fragment, 0, &mut ours) {
                                    continue;
                                }
                                own += u32::from(run.own);
                                let half = run.faces >> if fragment.front { 0 } else { 16 };
                                if half & 0x100 != 0 {
                                    image = fragment.output & half as u8;
                                }
                            }
                            ours.0 |= image & run.bits;
                        }
                        let what = || format!("{d:?} over {drawn:?}: {runs:?}", runs = runs.len());
                        assert_eq!((ours.1, own), (metal.1, counted), "{}", what());
                        if !noted || alone == 1 {
                            assert_eq!(ours.0, metal.0, "{}", what());
                        } else {
                            met += 1;
                            others += usize::from(ours.0 != metal.0);
                        }
                    }
                }
            }
        }
    }
    println!(
        "{states} states: {once} of one run a function that writes a colour takes too; {kinds} under \
         the note, whose three fragments leave another stencil than Metal's {others} times of {met}"
    );
}

/// Two fragment functions of our own that add one to the word of buffer 0: `placed_stencil` returns
/// as its `[[stencil]]` four times its `[[render_target_array_index]]` and its `[[sample_id]]`,
/// times 16, and 9; `overlap_beside` its flat colour input's red channel, converted to `uint`, and
/// the input as its `[[color(0)]]`. And one that writes no memory, `dropped_stencil`: it discards
/// the last column of each four, masks the third's samples 1 and 3, returns as its `[[depth(any)]]`
/// 0.25 in the top four rows and 0.75 below them, and as its `[[stencil]]` its sample, row and
/// column.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
const BESIDE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ i32 }> @placed_stencil(<4 x float> %position, i32 %layer, i32 %sample, ptr addrspace(1) %count) {
  %before = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %count, i32 1, i32 0, i32 2, i1 true)
  %four = shl i32 %layer, 2
  %place = add i32 %four, %sample
  %high = shl i32 %place, 4
  %stencil = add i32 %high, 9
  %out = insertvalue <{ i32 }> undef, i32 %stencil, 0
  ret <{ i32 }> %out
}

define <{ <4 x float>, i32 }> @overlap_beside(<4 x float> %position, <4 x float> %color, ptr addrspace(1) %count) {
  %red = extractelement <4 x float> %color, i64 0
  %stencil = tail call i32 @air.convert.u.i32.f.f32(float %red)
  %before = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %count, i32 1, i32 0, i32 2, i1 true)
  %o0 = insertvalue <{ <4 x float>, i32 }> undef, <4 x float> %color, 0
  %out = insertvalue <{ <4 x float>, i32 }> %o0, i32 %stencil, 1
  ret <{ <4 x float>, i32 }> %out
}

define <{ float, i32, i32 }> @dropped_stencil(<4 x float> %position, i32 %sample) {
  %x = extractelement <4 x float> %position, i64 0
  %y = extractelement <4 x float> %position, i64 1
  %xi = tail call i32 @air.convert.u.i32.f.f32(float %x)
  %yi = tail call i32 @air.convert.u.i32.f.f32(float %y)
  %column = and i32 %xi, 3
  %last = icmp eq i32 %column, 3
  br i1 %last, label %drop, label %kept

drop:
  tail call void @air.discard_fragment()
  br label %kept

kept:
  %third = icmp eq i32 %column, 2
  %mask = select i1 %third, i32 5, i32 15
  %top = icmp ult i32 %yi, 4
  %depth = select i1 %top, float 2.500000e-01, float 7.500000e-01
  %row = shl i32 %yi, 3
  %texel = or i32 %row, %xi
  %high = shl i32 %sample, 6
  %stencil = or i32 %high, %texel
  %o0 = insertvalue <{ float, i32, i32 }> undef, float %depth, 0
  %o1 = insertvalue <{ float, i32, i32 }> %o0, i32 %stencil, 1
  %out = insertvalue <{ float, i32, i32 }> %o1, i32 %mask, 2
  ret <{ float, i32, i32 }> %out
}

declare void @air.discard_fragment()
declare i32 @air.convert.u.i32.f.f32(float)
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)

!air.fragment = !{!13, !22, !27}
!air.version = !{!20}
!air.language_version = !{!21}

!1 = !{!2}
!2 = !{!"air.stencil", !"air.arg_type_name", !"uint", !"air.arg_name", !"stencil"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!13 = !{ptr @overlap_beside, !14, !16}
!14 = !{!15, !2}
!15 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!16 = !{!4, !5, !17}
!17 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"atomic_uint", !"air.arg_name", !"count"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
!22 = !{ptr @placed_stencil, !1, !23}
!23 = !{!4, !24, !25, !26}
!26 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"atomic_uint", !"air.arg_name", !"count"}
!24 = !{i32 1, !"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!25 = !{i32 2, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}
!27 = !{ptr @dropped_stencil, !28, !31}
!28 = !{!29, !2, !30}
!29 = !{!"air.depth", !"air.depth_qualifier", !"air.any", !"air.arg_type_name", !"float", !"air.arg_name", !"depth"}
!30 = !{!"air.sample_mask", !"air.arg_type_name", !"uint", !"air.arg_name", !"mask"}
!31 = !{!32, !33}
!32 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!33 = !{i32 1, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}
"#;

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::{replacing, tested, Fragment, BESIDE};
    use crate::depth_stencil::Tests;
    use crate::tests::command::on_device::{
        each_device_and_without, each_device_with, ran, Without,
    };
    use crate::tests::draw::on_device::{bytes_of, examples, library, stage, Buffers, SIDE};
    use crate::tests::stencil_export::on_device::ours as stencils_alone;
    use crate::tests::stencil_export::on_device::{
        attachment, bit_draws, descriptor, exact, exports, floats_of, pass, read_back, vertices,
        BlitPlanes, CLEARED, CLEARED_DEPTH, FIRST, QUAD, REFERENCE, SECOND, TEXELS,
    };
    use crate::{
        BufferLayout, ClearColor, ColorAttachmentDescriptor, CompareFunction,
        DepthStencilDescriptor, Device, DeviceOptions, DrawKind, Error, Gap, Library, LoadAction,
        PixelFormat, PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor,
        StencilOperation, StorageMode, StoreAction, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage, VisibilityResultMode, Winding,
    };
    use ash::vk;
    use metal2vulkan::metal::{BlendFactor, PrimitiveTopologyClass};
    use metal2vulkan_devtools::{engine_dir, llvm_assemble_text};

    /// The library of [`BESIDE`].
    fn ours() -> Library {
        Library::from_air(&llvm_assemble_text(BESIDE)).expect("the library")
    }

    /// [`each_device_and_without`] the extension, then each device through the view without it and
    /// without the attachment feedback loop.
    fn each_form(mut body: impl FnMut(&str, &crate::Instance, Device)) {
        each_device_and_without(Without::StencilExport, &mut body);
        let neither = || DeviceOptions {
            without: &[
                ash::ext::shader_stencil_export::NAME,
                ash::ext::attachment_feedback_loop_layout::NAME,
            ],
            ..DeviceOptions::default()
        };
        each_device_with(neither, |name, instance, device| {
            assert!(!device.core().capabilities.feedback_loop, "{name}");
            body(
                &format!("{name}, without stencil export and the feedback loop"),
                instance,
                device,
            );
        });
    }

    /// `overlap_beside` over the whole target and its top half, in one draw of two triangles, then
    /// again in a draw of the same state, which shares the store, and last in one under a write
    /// mask of the low 4 bits, which has its own, behind the pass's rendering: the stencil of each
    /// pixel its last fragment's output, under the last draw's mask, the colour every fragment's
    /// added, and the word how many fragments ran.
    #[test]
    fn every_device_draws_once_a_function_that_writes_its_stencil_beside_a_colour() {
        let (examples, ours) = (examples(), ours());
        let mut d = descriptor(&examples, (&ours, "overlap_beside"), PixelFormat::Stencil8);
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float);
        color.blending_enabled = true;
        color.destination_rgb_blend_factor = BlendFactor::One;
        color.destination_alpha_blend_factor = BlendFactor::One;
        d.color_attachments[0] = Some(color);
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let state = (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = replacing(DepthStencilDescriptor::default());
            let mut low = whole;
            low.front_face_stencil.write_mask = 0xf;
            low.back_face_stencil.write_mask = 0xf;
            let [whole, low] = [whole, low].map(|d| device.new_depth_stencil_state(&d));
            let mut buffers = Buffers::new(&device);
            let positions = [
                -1.0, -1.0, 3.0, -1.0, -1.0, 3.0, -1.0, 0.0, 3.0, 0.0, -1.0, 4.0,
            ];
            let reds = [FIRST, FIRST, FIRST, SECOND, SECOND, SECOND].map(|s| s as f32);
            let [positions, colors] = vertices(&device, &mut buffers, &positions, &reds);
            let ran_count = buffers.of(&device, &[0; 4]);
            let stencil = attachment(&device, PixelFormat::Stencil8, 1, None);
            let target = crate::tests::draw::on_device::target(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let mut d = pass(&stencil);
            let c = &mut d.color_attachments[0];
            c.texture = Some(target.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            let metrics = || device.counters().metrics();
            let before = metrics();
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_buffer(Some(&ran_count), 0, 0));
            encoder.set_stencil_reference_value(REFERENCE);
            ok(encoder.set_depth_stencil_state(Some(&whole)));
            for vertices in [6, 6] {
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, vertices, 1, 0));
            }
            ok(encoder.set_depth_stencil_state(Some(&low)));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let [stencil_out, depth_out] =
                [1, 4].map(|n| buffers.of(&device, &vec![0xee; n * TEXELS]));
            let color_out = buffers.of(&device, &[0xee; 16 * TEXELS]);
            let mut blit = command_buffer
                .blit_command_encoder()
                .expect("a blit encoder");
            let place = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: 16 * u64::from(SIDE),
                bytes_per_image: 16 * u64::from(SIDE * SIDE),
            };
            let whole = [SIDE, SIDE, 1];
            ok(blit.copy_from_texture_to_buffer(&target, place, whole, &color_out, layout));
            blit.end_encoding();
            let planes = BlitPlanes::Stencil;
            read_back(
                name,
                &command_buffer,
                &stencil,
                planes,
                [&depth_out, &stencil_out],
            );
            let after = metrics();
            let top = |i: u32| i / SIDE < SIDE / 2;
            // The third draw's low bits over the pair's.
            let want: Vec<u8> = (0..SIDE * SIDE)
                .map(|i| match top(i) {
                    true => (SECOND & 0xf0 | FIRST & 0xf) as u8,
                    false => FIRST as u8,
                })
                .collect();
            exact(name, "the stencil", &bytes_of(&stencil_out), &want);
            let sums: Vec<f32> = (0..SIDE * SIDE)
                .flat_map(|i| {
                    let sum = 3 * FIRST + if top(i) { 2 * SECOND } else { 0 };
                    // The clear's alpha is 1, and the function adds none.
                    [sum as f32, 0.0, 0.0, 1.0]
                })
                .collect();
            exact(name, "the colour", &floats_of(&bytes_of(&color_out)), &sums);
            let count = u32::from_le_bytes(bytes_of(&ran_count).try_into().expect("a word"));
            // Three draws over the whole target, two of them over its top half once more. The
            // triangles meet no edge inside the target, so no helper runs, and one adds nothing.
            assert_eq!(count, 4 * SIDE * SIDE, "{name}: the fragments run");
            let stores = after.stencil_bit_draws - before.stencil_bit_draws;
            assert_eq!(stores, if export { 0 } else { 8 + 4 }, "{name}: bit draws");
            // Between the pair and the third draw alone: the last store goes behind the pass's end.
            let ended = after.rendering_interrupts - before.rendering_interrupts;
            assert_eq!(ended, u64::from(!export), "{name}: renderings ended early");
            println!(
                "{name}: the stencil, the colour and the count exact; {stores} draws of stores, \
                 {ended} renderings ended early"
            );
        });
    }

    /// A state of the test below: its name, what it changes of Metal's default one, whether its
    /// triangles are a draw each, and the draws of runs and stores without the extension.
    type Faced = (&'static str, fn(&mut DepthStencilDescriptor), bool, u64);

    /// States whose faces do other things to the stencil: first those that leave one value a sample
    /// ([`ONE_VALUE`] of them), then those a device without the extension refuses of a function
    /// that writes a colour or memory, and takes more runs for, of one that writes the stencil
    /// alone, a triangle a draw.
    const FACED: [Faced; 9] = {
        use StencilOperation::{Invert, Keep, Replace, Zero};
        fn passes(d: &mut DepthStencilDescriptor, ops: [StencilOperation; 2], masks: [u32; 2]) {
            d.front_face_stencil.depth_stencil_pass_operation = ops[0];
            d.back_face_stencil.depth_stencil_pass_operation = ops[1];
            d.front_face_stencil.write_mask = masks[0];
            d.back_face_stencil.write_mask = masks[1];
        }
        [
            (
                "the front alone",
                |d| passes(d, [Replace, Keep], [0xff; 2]),
                false,
                8,
            ),
            (
                "the back alone, in a draw a triangle",
                |d| passes(d, [Keep, Replace], [0xff, 0x35]),
                true,
                4,
            ),
            (
                "the front, and the back zeroes",
                |d| passes(d, [Replace, Zero], [0xff; 2]),
                false,
                8,
            ),
            (
                "the front's low bits, and the back zeroes all",
                |d| passes(d, [Replace, Zero], [0x0f, 0xff]),
                false,
                4,
            ),
            (
                "each face other bits",
                |d| passes(d, [Replace; 2], [0x0f, 0xf0]),
                true,
                27,
            ),
            (
                "the front, and the back zeroes some of its bits",
                |d| passes(d, [Replace, Zero], [0xff, 0x0f]),
                true,
                27,
            ),
            (
                "the back, and the front inverts",
                |d| passes(d, [Invert, Replace], [0xff, 0x55]),
                true,
                12,
            ),
            (
                "as one passes the depth test and as one fails it",
                |d| {
                    passes(d, [Replace; 2], [0xff; 2]);
                    d.depth_compare_function = CompareFunction::Less;
                    d.depth_write_enabled = true;
                    d.front_face_stencil.depth_failure_operation = Replace;
                    d.back_face_stencil.depth_failure_operation = Invert;
                },
                true,
                51,
            ),
            (
                "the front as the stencil test fails",
                |d| {
                    passes(d, [Invert, Replace], [0xff, 0xf0]);
                    d.front_face_stencil.stencil_compare_function = CompareFunction::Never;
                    d.front_face_stencil.stencil_failure_operation = Replace;
                },
                true,
                39,
            ),
        ]
    };

    /// How many of [`FACED`] leave one value a sample.
    const ONE_VALUE: usize = 4;

    /// The triangles of [`FACED`]'s draws, with the output of each: over the whole target, its top
    /// half and its left half, every edge between pixels, the second turned the other way. In clip
    /// space, y up, the first and the last go round counterclockwise.
    const TURNED: [([f32; 6], u32, bool); 3] = [
        ([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], FIRST, true),
        ([-1.0, 0.0, -1.0, 4.0, 3.0, 0.0], SECOND, false),
        ([0.0, -5.0, 0.0, 5.0, -9.0, 0.0], 0x193, true),
    ];

    /// What Metal's stencil test leaves at pixel `i` of the fragments of [`TURNED`] at depth 0, in
    /// their order, under `d`, and how many of them pass.
    fn modelled(d: &DepthStencilDescriptor, i: u32) -> (u8, u64) {
        let (x, y) = (i % SIDE, i / SIDE);
        let covers = [true, y < SIDE / 2, x < SIDE / 2];
        let (mut stencil, mut depth, mut passed) = (CLEARED, CLEARED_DEPTH, 0);
        for ((_, output, front), _) in (TURNED.iter().zip(covers)).filter(|&(_, covers)| covers) {
            let face = match front {
                true => &d.front_face_stencil,
                false => &d.back_face_stencil,
            };
            let near = d.depth_compare_function == CompareFunction::Always || 0.0 < depth;
            let op = match (face.stencil_compare_function, near) {
                (CompareFunction::Never, _) => face.stencil_failure_operation,
                (_, false) => face.depth_failure_operation,
                (_, true) => {
                    passed += 1;
                    if d.depth_write_enabled {
                        depth = 0.0;
                    }
                    face.depth_stencil_pass_operation
                }
            };
            let changed = match op {
                StencilOperation::Replace => *output,
                StencilOperation::Zero => 0,
                StencilOperation::Invert => !stencil,
                _ => stencil,
            };
            stencil = stencil & !face.write_mask | changed & face.write_mask;
        }
        (stencil as u8, passed)
    }

    /// The states of [`FACED`] over [`TURNED`] through `overlap_beside`, which writes a colour and
    /// memory too, and `overlap_stencil`, which writes the stencil alone: the stencil of each pixel
    /// and the count of the samples that pass are the model's. Without the extension the first's
    /// draws under the states past the first [`ONE_VALUE`] are refused.
    #[test]
    fn every_device_stores_what_each_face_replaces() {
        let (examples, ours, alone) = (examples(), ours(), stencils_alone());
        let format = PixelFormat::Depth32FloatStencil8;
        let functions = [(&ours, "overlap_beside"), (&alone, "overlap_stencil")].map(|function| {
            let mut d = descriptor(&examples, function, format);
            // Lavapipe blends every colour as colour 0 is in the rest of a command buffer that drew
            // without a colour, as a store does: beside one that a function leaves unwritten, the
            // next run's values are lost there.
            if function.1 == "overlap_beside" || !cfg!(m2v_cpu_icd) {
                d.color_attachments[0] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
            }
            (function.1, d)
        });
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let made = |d| {
                (device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let functions = (functions.each_ref())
                .map(|(function, d)| (*function, made(d), d.color_attachments[0].is_some()));
            // ANV counts a sample that passes once for each colour the fragment function writes
            // (`PrecisionNote::DeviceOcclusionCount`), and `overlap_beside` writes two where its
            // stencil goes to one: twice Metal's count, on a device whose exporter only this test
            // leaves out.
            let doubles = !export
                && crate::tests::budget::driver(&device) == vk::DriverId::INTEL_OPEN_SOURCE_MESA;
            let mut buffers = Buffers::new(&device);
            let positions: Vec<f32> = TURNED.iter().flat_map(|(at, ..)| *at).collect();
            let reds: Vec<f32> = (TURNED.iter())
                .flat_map(|&(_, output, _)| [output as f32; 3])
                .collect();
            let [positions, colors] = vertices(&device, &mut buffers, &positions, &reds);
            let words = buffers.of(&device, &[0; 4]);
            let queue = device.new_command_queue(4).expect("a queue");
            let rows = (functions.iter()).flat_map(|function| {
                (FACED.into_iter().enumerate()).map(move |row| (function, row))
            });
            for ((function, pipeline, colored), (at, (state, change, apart, stores))) in rows {
                let mut d = DepthStencilDescriptor::default();
                change(&mut d);
                let tests = device.new_depth_stencil_state(&d);
                let what = format!("{name}: {function}: {state}");
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                let stencil = attachment(&device, format, 1, None);
                let visibility = buffers.of(&device, &[0xaa; 8]);
                let mut into = pass(&stencil);
                into.visibility_result_buffer = Some(visibility.clone());
                if *colored {
                    let c = &mut into.color_attachments[0];
                    c.texture = Some(crate::tests::draw::on_device::target(
                        &device,
                        PixelFormat::RGBA32Float,
                        TextureUsage::RENDER_TARGET,
                    ));
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::Store;
                }
                let before = bit_draws(&device);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&into))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                ok(encoder.set_render_pipeline_state(pipeline));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_buffer(Some(&words), 0, 0));
                encoder.set_stencil_reference_value(REFERENCE);
                encoder.set_front_facing_winding(Winding::CounterClockwise);
                ok(encoder.set_depth_stencil_state(Some(&tests)));
                ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                let draws: &[(u32, u32)] = match apart {
                    true => &[(0, 3), (3, 3), (6, 3)],
                    false => &[(0, 9)],
                };
                let refuses = !export && *function == "overlap_beside" && at >= ONE_VALUE;
                for &(first, count) in draws {
                    let drawn =
                        encoder.draw_primitives(PrimitiveType::Triangle, first, count, 1, 0);
                    match (refuses, drawn) {
                        (false, drawn) => ok(drawn),
                        (
                            true,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::StencilOutput,
                            })),
                        ) => {}
                        (true, drawn) => panic!("{what}: not refused: {drawn:?}"),
                    }
                }
                encoder.end_encoding();
                let depth_out = buffers.of(&device, &[0xee; 4 * TEXELS]);
                let stencil_out = buffers.of(&device, &[0xee; TEXELS]);
                read_back(
                    &what,
                    &command_buffer,
                    &stencil,
                    BlitPlanes::Both,
                    [&depth_out, &stencil_out],
                );
                if refuses {
                    continue;
                }
                let model: Vec<_> = (0..SIDE * SIDE).map(|i| modelled(&d, i)).collect();
                let want: Vec<u8> = model.iter().map(|&(stencil, _)| stencil).collect();
                exact(&what, "the stencil", &bytes_of(&stencil_out), &want);
                let passed: u64 = model.iter().map(|&(_, passed)| passed).sum();
                let word: [u8; 8] = bytes_of(&visibility).try_into().expect("8 bytes");
                assert_eq!(
                    u64::from_le_bytes(word),
                    passed
                        * if doubles && *function == "overlap_beside" {
                            2
                        } else {
                            1
                        },
                    "{what}: the samples counted"
                );
                let drawn = bit_draws(&device) - before;
                assert_eq!(drawn, if export { 0 } else { stores }, "{what}: bit draws");
            }
            println!(
                "{name}: {} states a face its own, of two functions, exact",
                FACED.len()
            );
        });
    }

    /// `overlap_stencil`, which writes its stencil alone, where the pass leaves its values no
    /// colour of their own: beside eight colours, each cleared by the pass to its own and stored,
    /// or, the last, resolved, a draw behind it through a state without a fragment function
    /// counted; and in a pass without an attachment, which counts its samples.
    #[test]
    fn every_device_stores_a_stencil_alone_beside_eight_colors_and_draws_it_into_nothing() {
        use crate::tests::draw::on_device::{read, target};
        const SAMPLES: u32 = 4;
        let (examples, alone) = (examples(), stencils_alone());
        // Codes of the format, so that no device rounds a half-way value its own way.
        let red = |at: usize| at as u8 * 36;
        let clear = |at: usize| ClearColor::new(f64::from(red(at)) / 255.0, 1.0, 0.0, 1.0);
        let made = |device: &Device, d: &RenderPipelineDescriptor| {
            (device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{error}"))
        };
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let replace =
                device.new_depth_stencil_state(&replacing(DepthStencilDescriptor::default()));
            let mut equal = DepthStencilDescriptor::default();
            for face in [&mut equal.front_face_stencil, &mut equal.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::Equal;
            }
            let equal = device.new_depth_stencil_state(&equal);
            let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut buffers = Buffers::new(&device);
            let [positions, colors] = vertices(&device, &mut buffers, &QUAD, &[FIRST as f32; 4]);
            let queue = device.new_command_queue(4).expect("a queue");
            for samples in [1, SAMPLES] {
                let what = format!("{name}: {samples} samples");
                let mut d = descriptor(
                    &examples,
                    (&alone, "overlap_stencil"),
                    PixelFormat::Stencil8,
                );
                d.raster_sample_count = samples;
                d.color_attachments = std::array::from_fn(|_| {
                    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm))
                });
                let writes = made(&device, &d);
                d.fragment = None;
                let counts = made(&device, &d);
                let stencil = attachment(&device, PixelFormat::Stencil8, samples, None);
                let visibility = buffers.of(&device, &[0xaa; 8]);
                let mut into = pass(&stencil);
                into.visibility_result_buffer = Some(visibility.clone());
                // What each colour's texels are read from: itself, or what it resolves into.
                let outs: Vec<_> = (0..8)
                    .map(|at| {
                        let usage = TextureUsage::RENDER_TARGET;
                        let out = target(&device, PixelFormat::RGBA8Unorm, usage);
                        let c = &mut into.color_attachments[at];
                        c.load_action = LoadAction::Clear;
                        c.clear_color = clear(at);
                        c.store_action = StoreAction::Store;
                        c.texture = Some(out.clone());
                        if samples > 1 {
                            let format = PixelFormat::RGBA8Unorm;
                            c.texture = Some(attachment(&device, format, samples, None));
                            c.resolve_texture = Some(out.clone());
                            c.store_action = StoreAction::MultisampleResolve;
                        }
                        out
                    })
                    .collect();
                let before = bit_draws(&device);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&into))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_render_pipeline_state(&writes));
                ok(encoder.set_depth_stencil_state(Some(&replace)));
                ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
                ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                ok(encoder.set_render_pipeline_state(&counts));
                ok(encoder.set_depth_stencil_state(Some(&equal)));
                encoder.set_stencil_reference_value(FIRST);
                ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
                // The pass ends behind a draw whose values are still to store.
                ok(encoder.set_visibility_result_mode(VisibilityResultMode::Disabled, 0));
                ok(encoder.set_render_pipeline_state(&writes));
                ok(encoder.set_depth_stencil_state(Some(&replace)));
                ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let word: [u8; 8] = bytes_of(&visibility).try_into().expect("8 bytes");
                let held = u64::from(samples) * TEXELS as u64;
                assert_eq!(
                    u64::from_le_bytes(word),
                    held,
                    "{what}: the stencils stored"
                );
                for (at, out) in outs.iter().enumerate() {
                    let want = [red(at), 255, 0, 255].repeat(TEXELS);
                    exact(&what, &format!("colour {at}"), &read(out, 4), &want);
                }
                let stores = bit_draws(&device) - before;
                assert_eq!(stores, if export { 0 } else { 16 }, "{what}: bit draws");
            }

            // No attachment.
            let mut d = RenderPipelineDescriptor::new(stage(&examples, "colored_vertex"));
            d.fragment = Some(stage(&alone, "overlap_stencil"));
            let state = made(&device, &d);
            let visibility = buffers.of(&device, &[0xaa; 8]);
            let into = RenderPassDescriptor {
                visibility_result_buffer: Some(visibility.clone()),
                render_target_width: SIDE,
                render_target_height: SIDE,
                default_raster_sample_count: 1,
                ..RenderPassDescriptor::default()
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&into))
                .unwrap_or_else(|error| panic!("{name}: no attachment: {error}"));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
            ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let word: [u8; 8] = bytes_of(&visibility).try_into().expect("8 bytes");
            assert_eq!(
                u64::from_le_bytes(word),
                TEXELS as u64,
                "{name}: no attachment"
            );
            println!("{name}: a stencil alone beside eight colours, and in a pass of none, exact");
        });
    }

    /// `placed_stencil` in a pass over both slices of an array, an instance a slice: each sample of
    /// each slice stores its own output, and the function, which writes no colour, counts its runs in
    /// a buffer: one a sample. Behind that draw, in the same pass, a draw a slice and
    /// output, under `Equal` at the output, counts the samples of the slice that hold it: one a
    /// pixel of the output's own slice.
    #[test]
    fn every_device_stores_each_slices_samples_own_outputs() {
        const SLICES: u32 = 2;
        let (layered, ours) = (library(&engine_dir().join("rt6_layered.ll")), ours());
        let mut equal = DepthStencilDescriptor::default();
        for face in [&mut equal.front_face_stencil, &mut equal.back_face_stencil] {
            face.stencil_compare_function = CompareFunction::Equal;
        }
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let replace =
                device.new_depth_stencil_state(&replacing(DepthStencilDescriptor::default()));
            let equal = device.new_depth_stencil_state(&equal);
            for samples in [1, 4] {
                let what = format!("{name}: {samples} samples");
                let state = |fragment| {
                    let mut d =
                        RenderPipelineDescriptor::new(stage(&layered, "rt6_layered_vertex"));
                    d.fragment = fragment;
                    d.stencil_format = Some(PixelFormat::Stencil8);
                    d.raster_sample_count = samples;
                    d.input_primitive_topology = PrimitiveTopologyClass::Triangle;
                    (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                        .unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                let (writes, counts) = (state(Some(stage(&ours, "placed_stencil"))), state(None));
                let kind = match samples {
                    1 => TextureType::Type2DArray,
                    _ => TextureType::Type2DMultisampleArray,
                };
                let mut d = TextureDescriptor::new(kind, PixelFormat::Stencil8, SIDE, SIDE);
                d.array_length = SLICES;
                d.sample_count = samples;
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                let target = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                // Each slice's outputs, then the clear's stencil, which no sample keeps.
                let mut held: Vec<(u32, u32, u64)> = Vec::new();
                for slice in 0..SLICES {
                    let own = (0..SLICES).flat_map(|of| (0..samples).map(move |s| (of, s)));
                    held.extend(own.map(|(of, sample)| {
                        let texels = u64::from(of == slice) * TEXELS as u64;
                        (slice, (of * 4 + sample) * 16 + 9, texels)
                    }));
                    held.push((slice, CLEARED, 0));
                }
                let mut buffers = Buffers::new(&device);
                let runs = buffers.of(&device, &[0; 4]);
                let visibility = buffers.of(&device, &vec![0xaa; 8 * held.len()]);
                let mut d = pass(&target);
                d.render_target_array_length = SLICES;
                d.visibility_result_buffer = Some(visibility.clone());
                let before = bit_draws(&device);
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let ok = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{what}: {error}"));
                };
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let slices: Vec<u8> = (0..SLICES).flat_map(u32::to_le_bytes).collect();
                ok(encoder.set_vertex_bytes(&slices, 0));
                ok(encoder.set_fragment_buffer(Some(&runs), 0, 0));
                ok(encoder.set_render_pipeline_state(&writes));
                ok(encoder.set_depth_stencil_state(Some(&replace)));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, SLICES, 0));
                ok(encoder.set_render_pipeline_state(&counts));
                ok(encoder.set_depth_stencil_state(Some(&equal)));
                for (at, &(slice, reference, _)) in held.iter().enumerate() {
                    let mode = VisibilityResultMode::Counting;
                    ok(encoder.set_visibility_result_mode(mode, 8 * at as u64));
                    encoder.set_stencil_reference_value(reference);
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, slice));
                }
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let count = u32::from_le_bytes(bytes_of(&runs).try_into().expect("a word"));
                assert_eq!(count, SLICES * samples * SIDE * SIDE, "{what}: the runs");
                let bytes = bytes_of(&visibility);
                let words = bytes.as_chunks::<8>().0.iter().copied();
                let got: Vec<u64> = words.map(u64::from_le_bytes).collect();
                let want: Vec<u64> = held.iter().map(|&(.., texels)| texels).collect();
                assert_eq!(got, want, "{what}: the samples that hold each of {held:x?}");
                let stores = bit_draws(&device) - before;
                let expected = if export { 0 } else { 8 * u64::from(SLICES) };
                assert_eq!(stores, expected, "{what}: bit draws");
                println!(
                    "{what}: each of {SLICES} slices' samples its own output; {stores} bit draws"
                );
            }
        });
    }

    /// `dropped_stencil`, whose discards, sample masks, depths and samples are its own, over a
    /// target of 4 samples, under states a device without the extension runs the draw again for:
    /// each sample holds what a model of Metal's tests leaves of its one fragment, and the draw
    /// counts the samples that pass once. Behind it, in the same pass, a draw a stencil value under
    /// `Equal` counts the samples that hold it.
    #[test]
    fn every_device_runs_a_draw_again_over_the_samples_it_covers() {
        use StencilOperation::{Keep, Replace};
        const SAMPLES: u32 = 4;
        type Change = fn(&mut DepthStencilDescriptor);
        fn front(d: &mut DepthStencilDescriptor, pass: StencilOperation, behind: StencilOperation) {
            d.front_face_stencil.depth_stencil_pass_operation = pass;
            d.front_face_stencil.depth_failure_operation = behind;
            d.depth_compare_function = CompareFunction::Less;
            d.depth_write_enabled = true;
        }
        // Each state, and the draws of runs and stores beside the draw without the extension.
        let states: [(&str, Change, u64); 4] = [
            ("wherever the depth is", |d| front(d, Replace, Replace), 9),
            ("behind the depth", |d| front(d, Keep, Replace), 10),
            (
                "where the stencil test fails",
                |d| {
                    d.front_face_stencil.stencil_compare_function = CompareFunction::Never;
                    d.front_face_stencil.stencil_failure_operation = Replace;
                },
                9,
            ),
            (
                "other bits than the other face's",
                |d| {
                    *d = replacing(*d);
                    d.front_face_stencil.write_mask = 0x0f;
                    d.back_face_stencil.write_mask = 0xf0;
                },
                9,
            ),
        ];
        let (examples, ours) = (examples(), ours());
        let format = PixelFormat::Depth32FloatStencil8;
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let mut d = descriptor(&examples, (&ours, "dropped_stencil"), format);
            d.raster_sample_count = SAMPLES;
            let made = |d: &RenderPipelineDescriptor| {
                (device.new_render_pipeline_state(d, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let writes = made(&d);
            d.fragment = None;
            let counts = made(&d);
            let mut equal = DepthStencilDescriptor::default();
            for face in [&mut equal.front_face_stencil, &mut equal.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::Equal;
            }
            let equal = device.new_depth_stencil_state(&equal);
            let mut buffers = Buffers::new(&device);
            let [positions, colors] = vertices(&device, &mut buffers, &QUAD, &[0.0; 4]);
            let queue = device.new_command_queue(4).expect("a queue");
            for (state, change, beside) in states {
                let what = format!("{name}: {state}");
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut d = DepthStencilDescriptor::default();
                change(&mut d);
                // Metal's: how many samples hold each stencil, and how many pass.
                let mut held = [0u64; 256];
                let mut passed = 0;
                for sample in 0..SAMPLES {
                    for texel in 0..SIDE * SIDE {
                        let (x, y) = (texel % SIDE, texel / SIDE);
                        let mut at = (CLEARED as u8, 4);
                        if x % 4 != 3 && (x % 4 != 2 || sample % 2 == 0) {
                            let fragment = Fragment {
                                front: true,
                                depth: if y < 4 { 1 } else { 7 },
                                output: (sample << 6 | texel) as u8,
                            };
                            let output = fragment.output;
                            passed += u64::from(tested(&Tests::of(&d), &fragment, output, &mut at));
                        }
                        held[usize::from(at.0)] += 1;
                    }
                }
                let tests = device.new_depth_stencil_state(&d);
                let target = attachment(&device, format, SAMPLES, None);
                let visibility = buffers.of(&device, &[0xaa; 8 * 257]);
                let mut into = pass(&target);
                into.visibility_result_buffer = Some(visibility.clone());
                let before = bit_draws(&device);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&into))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                encoder.set_front_facing_winding(Winding::CounterClockwise);
                let mode = VisibilityResultMode::Counting;
                ok(encoder.set_visibility_result_mode(mode, 8 * 256));
                ok(encoder.set_render_pipeline_state(&writes));
                ok(encoder.set_depth_stencil_state(Some(&tests)));
                ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
                ok(encoder.set_render_pipeline_state(&counts));
                ok(encoder.set_depth_stencil_state(Some(&equal)));
                for value in 0..256 {
                    ok(encoder.set_visibility_result_mode(mode, 8 * u64::from(value)));
                    encoder.set_stencil_reference_value(value);
                    ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
                }
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let bytes = bytes_of(&visibility);
                let words = bytes.as_chunks::<8>().0.iter().copied();
                let got: Vec<u64> = words.map(u64::from_le_bytes).collect();
                exact(
                    &what,
                    "the samples that hold each stencil",
                    &got[..256],
                    &held,
                );
                assert_eq!(got[256], passed, "{what}: the samples counted");
                let drawn = bit_draws(&device) - before;
                assert_eq!(drawn, if export { 0 } else { beside }, "{what}: bit draws");
            }
            println!("{name}: discards, sample masks, depths and samples a run its own, exact");
        });
    }
}
