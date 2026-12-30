use super::super::by_lot::{shrunk, Lot};
use super::answers::{sound, Targets};
use super::lot::{drawn, turns, Fragment, Kit, Set, Turn};
use super::{samples, ROWS};
use crate::scene::Parted;
use metal2vulkan::metal::{
    CompareFunction, CullMode, DepthClipMode, PrimitiveType, StencilOperation, Winding,
};
use std::collections::BTreeSet;
use std::convert::Infallible;

/// Every row's kit and draws.
fn rows(patches: bool) -> Vec<(Kit, Vec<Turn>)> {
    let rows = (0..ROWS).map(|row| {
        let mut lot = Lot::of_row(row);
        let kit = Kit::new(&mut lot, samples(row), patches);
        let turns = turns(&mut lot, &kit);
        (kit, turns)
    });
    rows.collect()
}

/// Seven draws in eight change a sample, and some draw stands under each value of each state.
#[test]
fn the_rows_reach_every_value_of_every_state() {
    let (mut draws, mut changing) = (0, 0);
    let mut met: BTreeSet<String> = BTreeSet::new();
    for (kit, turns) in rows(false) {
        for (at, (_, held, drawn)) in drawn(&turns).iter().enumerate() {
            draws += 1;
            let before = Targets::behind(&kit, &turns[..at]);
            if before == Targets::behind(&kit, &turns[..=at]) {
                continue;
            }
            changing += 1;
            let pipeline = &kit.pipelines[held.pipeline.expect("a draw has a pipeline")];
            let samples = kit.samples;
            met.insert(format!("{:?} of {samples}", pipeline.fragment));
            met.insert(format!("{} of {samples}", pipeline.alpha_to_coverage));
            met.insert(format!("{:?} {:?}", drawn.primitive, drawn.indexed));
            met.insert(format!("{:?}", held.cull));
            met.insert(format!("{:?}", held.winding));
            met.insert(format!("{:?}", held.clip));
            met.insert(format!("bias {}", held.bias.signum()));
            met.insert(format!("again {}", drawn.vertices.contains(&None)));
            let Some(tests) = held.tests.map(|at| &kit.tests[at]) else {
                continue;
            };
            met.insert(format!("depth {:?}", tests.depth_compare_function));
            for face in [tests.front_face_stencil, tests.back_face_stencil] {
                met.insert(format!("stencil {:?}", face.stencil_compare_function));
                for operation in [
                    face.stencil_failure_operation,
                    face.depth_failure_operation,
                    face.depth_stencil_pass_operation,
                ] {
                    met.insert(format!("{operation:?}"));
                }
            }
        }
    }
    assert!(
        8 * changing >= 7 * draws,
        "{changing} of {draws} change a sample"
    );
    let mut all: Vec<String> = Vec::new();
    for samples in [1, 4] {
        for fragment in [
            Fragment::Plain,
            Fragment::EveryOther,
            Fragment::Deep,
            Fragment::SomeSamples,
        ] {
            all.push(format!("{fragment:?} of {samples}"));
        }
        all.extend([true, false].map(|covers| format!("{covers} of {samples}")));
    }
    for primitive in [PrimitiveType::Triangle, PrimitiveType::TriangleStrip] {
        all.extend(
            [None, Some(0), Some(1)].map(|wide: Option<usize>| format!("{primitive:?} {wide:?}")),
        );
    }
    all.extend([CullMode::None, CullMode::Front, CullMode::Back].map(|cull| format!("{cull:?}")));
    all.extend(
        [Winding::Clockwise, Winding::CounterClockwise].map(|winding| format!("{winding:?}")),
    );
    all.extend([DepthClipMode::Clip, DepthClipMode::Clamp].map(|clip| format!("{clip:?}")));
    all.extend([-1, 0, 1].map(|bias| format!("bias {bias}")));
    all.push("again true".to_owned());
    for compare in CompareFunction::ALL {
        all.push(format!("depth {compare:?}"));
        all.push(format!("stencil {compare:?}"));
    }
    all.extend(
        StencilOperation::ALL
            .iter()
            .map(|operation| format!("{operation:?}")),
    );
    let missed: Vec<_> = all.iter().filter(|value| !met.contains(*value)).collect();
    assert!(missed.is_empty(), "no changing draw has {missed:?}");
}

/// Draws of patches of either factor, wound either way, with their control points in a row and by
/// either type of index and their counts from the call and from a buffer, change a sample behind a draw
/// of triangles and before one; and so do some that cull a face.
#[test]
fn the_rows_with_patches_draw_each_kind_among_triangles() {
    let mut met: BTreeSet<String> = BTreeSet::new();
    for (kit, turns) in rows(true) {
        let all = drawn(&turns);
        for (at, (_, held, draw)) in all.iter().enumerate() {
            let before = Targets::behind(&kit, &turns[..at]);
            let Some(patches) = draw.patches else {
                continue;
            };
            if before == Targets::behind(&kit, &turns[..=at]) {
                continue;
            }
            met.insert(format!("factor {}", patches.factor));
            met.insert(format!("{:?} {}", patches.indexed, draw.indirect));
            met.insert(format!("{:?} {:?}", patches.winding, held.cull));
            let triangles = |at: Option<usize>| {
                let beside = at.and_then(|at| all.get(at));
                beside.is_some_and(|(_, _, draw)| draw.patches.is_none())
            };
            if triangles(at.checked_sub(1)) {
                met.insert("behind triangles".into());
            }
            if triangles(Some(at + 1)) {
                met.insert("before triangles".into());
            }
        }
    }
    let mut must: Vec<String> = [
        "behind triangles",
        "before triangles",
        "factor 1",
        "factor 2",
    ]
    .map(String::from)
    .into();
    for indexed in [None, Some(0), Some(1)] {
        must.extend([false, true].map(|indirect| format!("{indexed:?} {indirect}")));
    }
    for winding in [Winding::Clockwise, Winding::CounterClockwise] {
        for cull in [CullMode::None, CullMode::Front, CullMode::Back] {
            must.push(format!("{winding:?} {cull:?}"));
        }
    }
    let missed: Vec<_> = must.iter().filter(|value| !met.contains(*value)).collect();
    assert!(missed.is_empty(), "no changing draw has {missed:?}");
}

/// Whether a setter is of a kind.
type Kind = fn(&Set) -> bool;

/// A device that never sees `of`'s setters.
fn blind(turns: &[Turn], of: Kind) -> Vec<Turn> {
    let mut all = turns.to_vec();
    (all.iter_mut()).for_each(|turn| turn.sets.retain(|set| !of(set)));
    all
}

/// Whether each encoder of `turns` sets a buffer before it moves the buffer's offset: Metal refuses the
/// call otherwise, and so ends the row that shrinks.
fn offsets_have_buffers(turns: &[Turn]) -> bool {
    let mut set = BTreeSet::new();
    turns.iter().all(|turn| {
        if turn.begins {
            set.clear();
        }
        turn.sets.iter().all(|setter| match setter {
            Set::Buffer(at) => {
                set.insert(*at);
                true
            }
            Set::Offset(at, _) => set.contains(at),
            _ => true,
        })
    })
}

/// On a device that never sees a kind of setter, each row whose answer parts shrinks to turns of
/// which each is needed: one setter of the kind, and the few draws it takes to show it.
#[test]
fn a_wrong_answer_shrinks_to_the_setter_the_device_never_saw() {
    let kinds: [(&str, Kind); 5] = [
        ("cull", |set| matches!(set, Set::Cull(_))),
        ("winding", |set| matches!(set, Set::FrontFacing(_))),
        ("references", |set| matches!(set, Set::References(_))),
        ("blend colour", |set| matches!(set, Set::BlendColor(_))),
        ("depth bias", |set| matches!(set, Set::DepthBias(..))),
    ];
    let rows = rows(false);
    for (name, kind) in kinds {
        let mut parted = 0;
        for (kit, turns) in &rows {
            let wrong = |turns: &[Turn]| {
                Targets::behind(kit, &blind(turns, kind)) != Targets::behind(kit, turns)
            };
            if !wrong(turns) {
                continue;
            }
            parted += 1;
            let sound = |turns: &[Turn]| sound(kit, turns);
            let smallest = shrunk(Parted::of_a_test(), turns.clone(), sound, |turns| {
                assert!(offsets_have_buffers(turns), "{name}: {turns:?}");
                Ok::<_, Infallible>(wrong(turns))
            });
            let Ok(smallest) = smallest;
            assert!(wrong(&smallest));
            let sets = smallest.iter().flat_map(|turn| &turn.sets);
            let of_the_kind = sets.filter(|set| kind(set)).count();
            let draws = drawn(&smallest).len();
            assert_eq!(of_the_kind, 1, "{name}: {smallest:?}");
            assert!((1..=3).contains(&draws), "{name}: {smallest:?}");
        }
        assert!(
            parted > 0,
            "no row shows a device that never sees the {name}"
        );
    }
}
