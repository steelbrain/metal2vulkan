use super::super::by_lot::{shrunk, Lot};
use super::lot::{Edit, Range, Row, Turn};
use super::{KINDS, OWN};
use crate::scene::Parted;
use std::collections::BTreeSet;
use std::convert::Infallible;

fn rows() -> Vec<Row> {
    let row = |at: u32| Row::new(&mut Lot::of_row(at), at < 64, KINDS[at as usize % 4], false);
    let set = |at: u32| Row::new(&mut Lot::of_row(at), at < 192, OWN[at as usize % 2], true);
    let edits = (0..24).chain(64..80).map(row);
    edits.chain((128..144).chain(192..204).map(set)).collect()
}

/// What an edit is, in a word.
fn kind(edit: &Edit) -> &'static str {
    match edit {
        Edit::HostResets { .. } => "host resets",
        Edit::Host { .. } => "host",
        Edit::Kernel(_) => "kernel",
        Edit::Resets { .. } => "resets",
        Edit::Copies { .. } => "copies",
        Edit::Optimizes { .. } => "optimizes",
        Edit::Word { .. } => "word",
        Edit::Indices { .. } => "indices",
    }
}

/// Every command a row executes may run, whichever of its executions runs again.
#[test]
fn each_row_runs_whole_commands() {
    for (at, row) in rows().iter().enumerate() {
        let answers = row.answers(&row.turns);
        assert!(answers.is_some(), "row {at}");
        let ranges = row.turns.iter().filter_map(|turn| turn.drawn);
        let ranges: Vec<_> = ranges
            .map(|execution| (execution.first, execution.count))
            .collect();
        assert_eq!(ranges.len(), row.turns.len(), "row {at}");
    }
    let edits = rows();
    let edits = (edits.iter()).flat_map(|row| row.turns.iter().flat_map(|turn| &turn.sets));
    let kinds: BTreeSet<_> = edits.map(kind).collect();
    assert_eq!(kinds.len(), 8, "{kinds:?}");
}

/// A device that leaves out one kind of edit, a part of a kernel's edits or a barrier's order answers
/// some row wrong, and the row shrinks to one execution or two and an edit of that kind.
#[test]
fn a_device_that_leaves_out_an_edit_answers_a_row_wrong() {
    type Without = fn(&mut Turn);
    let changes: [(&str, Without); 10] = [
        ("host resets", |turn| {
            turn.sets.retain(|edit| kind(edit) != "host resets");
        }),
        ("host", |turn| {
            turn.sets.retain(|edit| kind(edit) != "host");
        }),
        ("kernel", |turn| {
            turn.sets.retain(|edit| kind(edit) != "kernel");
        }),
        ("resets", |turn| {
            turn.sets.retain(|edit| kind(edit) != "resets");
        }),
        ("copies", |turn| {
            turn.sets.retain(|edit| kind(edit) != "copies");
        }),
        ("word", |turn| {
            turn.sets.retain(|edit| kind(edit) != "word");
        }),
        ("indices", |turn| {
            turn.sets.retain(|edit| kind(edit) != "indices");
        }),
        ("kernel", |turn| {
            for edit in &mut turn.sets {
                if let Edit::Kernel(threads) = edit {
                    (threads.iter_mut()).for_each(|thread| thread.copies = None);
                }
            }
        }),
        ("kernel", |turn| {
            for edit in &mut turn.sets {
                if let Edit::Kernel(threads) = edit {
                    (threads.iter_mut()).for_each(|thread| thread.calls.places[1] = None);
                }
            }
        }),
        ("kernel", |turn| {
            for edit in &mut turn.sets {
                if let Edit::Kernel(threads) = edit {
                    (threads.iter_mut()).for_each(|thread| thread.calls.pipeline = None);
                }
            }
        }),
    ];
    let rows = rows();
    for (at, (name, without)) in changes.into_iter().enumerate() {
        let mut parted = 0;
        for row in &rows {
            let wrong = |turns: &[Turn]| {
                let mut heard = turns.to_vec();
                heard.iter_mut().for_each(without);
                let heard = row.answers(&heard);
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
            let sets = smallest.iter().flat_map(|turn| &turn.sets);
            assert!(
                sets.clone().any(|edit| kind(edit) == name),
                "{at} {name}: {smallest:?}"
            );
            let executions = smallest.iter().filter(|turn| turn.drawn.is_some());
            assert!(executions.count() <= 2, "{at} {name}: {smallest:?}");
        }
        assert!(parted > 0, "no row shows a device without {at} {name}");
    }
}

/// The rows take ranges in each way, run commands again, and have command buffers and encoders of
/// several executions.
#[test]
fn the_rows_run_commands_in_each_way() {
    let rows = rows();
    let executions: Vec<_> = (rows.iter().flat_map(|row| &row.turns))
        .filter_map(|turn| turn.drawn)
        .collect();
    for range in [Range::Called, Range::Held, Range::Written] {
        assert!(executions.iter().any(|execution| execution.range == range));
    }
    let again = executions
        .windows(2)
        .filter(|pair| pair[0].first == pair[1].first && pair[0].count == pair[1].count);
    assert!(again.count() > 20);
    let joined = rows
        .iter()
        .flat_map(|row| row.turns.windows(2))
        .filter(|pair| {
            let joins = pair[1]
                .drawn
                .is_some_and(|execution| execution.joins && execution.range != Range::Written);
            joins && pair[1].sets.is_empty() && !pair[1].begins
        });
    assert!(joined.count() > 10);
}
