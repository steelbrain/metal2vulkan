use super::super::by_lot::{shrunk, Lot};
use super::lot::{answers, turns, Kit, Set, Turn, FUNCTIONS};
use crate::scene::Parted;
use std::collections::BTreeSet;
use std::convert::Infallible;

fn rows() -> Vec<(Kit, Vec<Turn>)> {
    let rows = (0..48).map(|row| {
        let mut lot = Lot::of_row(if row < 32 { row } else { 32 + row });
        let kit = Kit::new(&mut lot, &FUNCTIONS, if row < 32 { 2 } else { 1 });
        let turns = turns(&mut lot, &kit);
        (kit, turns)
    });
    rows.collect()
}

/// The kind of a setter, with the form of its call.
fn kind(set: &Set) -> String {
    match set {
        Set::Pipeline(_) => "pipeline".to_owned(),
        Set::Buffers { stage, ranged, .. } => format!("buffers {stage} {ranged}"),
        Set::Offset { stage, .. } => format!("offset {stage}"),
        Set::Bytes { stage, .. } => format!("bytes {stage}"),
        Set::Textures { stage, ranged, .. } => format!("textures {stage} {ranged}"),
        Set::Samplers {
            stage,
            ranged,
            least,
            ..
        } => format!("samplers {stage} {ranged} {}", least.is_some()),
    }
}

/// The slots a setter names, each with its stage and a word for its table.
fn slots(set: &Set) -> Vec<(usize, &'static str, usize)> {
    let (stage, table, slots) = match set {
        Set::Pipeline(_) => (0, "pipeline", 0..1),
        Set::Buffers {
            stage,
            first,
            buffers,
            ..
        } => (*stage, "buffer", *first..first + buffers.len()),
        Set::Offset { stage, slot, .. } | Set::Bytes { stage, slot, .. } => {
            (*stage, "buffer", *slot..slot + 1)
        }
        Set::Textures {
            stage,
            first,
            textures,
            ..
        } => (*stage, "texture", *first..first + textures.len()),
        Set::Samplers {
            stage,
            first,
            samplers,
            ..
        } => (*stage, "sampler", *first..first + samplers.len()),
    };
    slots.map(|slot| (stage, table, slot)).collect()
}

/// What a device hears of `turns` that keeps what the slots hold when a setter of the kind `stale` sets
/// slots of which none is empty.
fn heard(turns: &[Turn], stale: &str) -> Vec<Turn> {
    let mut filled = BTreeSet::new();
    let mut all = turns.to_vec();
    for turn in &mut all {
        if turn.begins {
            filled.clear();
        }
        turn.sets.retain(|set| {
            let anew = slots(set).into_iter().filter(|&slot| filled.insert(slot));
            anew.count() > 0 || kind(set) != stale
        });
    }
    all
}

/// Every draw of every row is one Metal takes, and for each form of each setter a device that keeps what
/// a slot held answers some row wrong, which shrinks to one draw and the setters before it that say so.
#[test]
fn a_device_that_keeps_a_slot_answers_a_row_wrong() {
    let rows = rows();
    let sets = (rows.iter()).flat_map(|(_, turns)| turns.iter().flat_map(|turn| &turn.sets));
    let kinds: BTreeSet<String> = sets.map(kind).collect();
    // The pipeline's; in each of two stages two forms for buffers and for textures, one for an offset
    // and for bytes, and four for samplers.
    assert_eq!(kinds.len(), 1 + 2 * (2 + 2 + 1 + 1 + 4), "{kinds:?}");
    for stale in &kinds {
        let mut parted = 0;
        for (kit, turns) in &rows {
            assert_eq!(answers(kit, turns).map(|all| all.len()), Some(16));
            let wrong = |turns: &[Turn]| {
                let heard = answers(kit, &heard(turns, stale));
                heard.is_some() && heard != answers(kit, turns)
            };
            if parted == 4 || !wrong(turns) {
                continue;
            }
            parted += 1;
            let sound = |turns: &[Turn]| answers(kit, turns).is_some_and(|all| !all.is_empty());
            let smallest = shrunk(Parted::of_a_test(), turns.clone(), sound, |fewer| {
                Ok::<_, Infallible>(wrong(fewer))
            });
            let Ok(smallest) = smallest;
            let sets = smallest.iter().flat_map(|turn| &turn.sets);
            assert!(
                sets.filter(|set| kind(set) == *stale).count() >= 1,
                "{stale}: {smallest:?}"
            );
            let draws = smallest.iter().filter(|turn| turn.drawn.is_some()).count();
            assert_eq!(draws, 1, "{stale}: {smallest:?}");
        }
        assert!(parted > 0, "no row shows a device that keeps {stale}");
    }
}
