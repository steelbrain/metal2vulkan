use super::super::by_lot::{shrunk, Lot};
use super::lot::{Draw, Form, Kind, Row, Set, Turn, KINDS, TEXEL};
use super::ROWS;
use crate::scene::Parted;
use std::convert::Infallible;

fn rows() -> Vec<Row> {
    (0..ROWS).map(|at| Row::new(&mut Lot::of_row(at))).collect()
}

/// Every draw reads what is set, each kind of pipeline draws in each form, and most rows draw much.
#[test]
fn each_row_draws_what_it_sets() {
    let rows = rows();
    let mut primitives = 0;
    for (at, row) in rows.iter().enumerate() {
        let answers = row.answers(&row.turns);
        let texels = answers.unwrap_or_else(|| panic!("row {at} reads an empty slot"));
        // No two primitives of a draw lie on one texel.
        assert!(texels.iter().all(|texel| texel[TEXEL - 1] <= 1), "row {at}");
        primitives += texels.iter().filter(|texel| texel[TEXEL - 1] == 1).count();
    }
    assert!(primitives > 1000, "{primitives}");
    let draws: Vec<(Kind, Draw)> = (rows.iter())
        .flat_map(|row| {
            let mut kind = Kind::Vertex;
            row.turns.iter().filter_map(move |turn| {
                for set in &turn.sets {
                    if let Set::Pipeline(at) = set {
                        kind = row.pipelines[*at].0;
                    }
                }
                Some((kind, turn.drawn?))
            })
        })
        .collect();
    for of in KINDS.into_iter().filter(|kind| *kind != Kind::Vertex) {
        for named in [Form::Threadgroups, Form::Threads, Form::Held] {
            let drawn = draws.iter().any(|(kind, draw)| {
                *kind == of && matches!(draw, Draw::Meshes { form, .. } if *form == named)
            });
            assert!(drawn, "no {of:?} draws {named:?}");
        }
    }
}

fn listed(set: &Set) -> bool {
    matches!(set, Set::List(..))
}

/// Which setters a device misses.
type Unheard = fn(&Set) -> bool;

/// What a device hears of `turns` that misses the setters `unheard` holds for: those that move an offset
/// or a state, and of those that bind a slot each but the first of an encoder's.
fn heard(turns: &[Turn], unheard: Unheard) -> Vec<Turn> {
    let mut bound = Vec::new();
    let mut all = turns.to_vec();
    for turn in &mut all {
        if turn.begins {
            bound.clear();
        }
        turn.sets.retain(|set| {
            let first = match *set {
                Set::List(stage, _) | Set::Word(stage, _)
                    if !bound.contains(&(listed(set), stage)) =>
                {
                    bound.push((listed(set), stage));
                    true
                }
                _ => false,
            };
            first || !unheard(set)
        });
    }
    all
}

/// A device that misses one kind of setter answers some row wrong, and the row shrinks to one draw.
#[test]
fn a_device_that_keeps_a_slot_answers_a_row_wrong() {
    let changes: [(&str, Unheard); 6] = [
        ("a list", |set| matches!(set, Set::List(..))),
        ("a list's offset", |set| matches!(set, Set::ListOffset(..))),
        ("a word", |set| matches!(set, Set::Word(..))),
        ("a word's offset", |set| matches!(set, Set::WordOffset(..))),
        ("the cull mode", |set| matches!(set, Set::Cull(_))),
        ("the winding", |set| matches!(set, Set::Turned(_))),
    ];
    let rows = rows();
    for (name, unheard) in changes {
        let mut parted = 0;
        for row in &rows {
            let wrong = |turns: &[Turn]| {
                let heard = row.answers(&heard(turns, unheard));
                heard.is_some() && heard != row.answers(turns)
            };
            if parted == 4 || !wrong(&row.turns) {
                continue;
            }
            parted += 1;
            let sound = |turns: &[Turn]| row.answers(turns).is_some();
            let smallest = shrunk(Parted::of_a_test(), row.turns.clone(), sound, |fewer| {
                Ok::<_, Infallible>(wrong(fewer))
            });
            let Ok(smallest) = smallest;
            let draws = smallest.iter().filter(|turn| turn.drawn.is_some());
            assert_eq!(draws.count(), 1, "{name}: {smallest:?}");
        }
        assert!(parted > 0, "no row shows a device that misses {name}");
    }
}
