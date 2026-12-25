//! Draws whose vertex and fragment functions call through visible-function tables, where the tables,
//! their entries or the pipeline change ([`crate::table_draws`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`CHANGED`] | one pass, one pipeline: a table bound to one stage, then to the other, each bound again, and nil bound over one |
//! | [`REWRITTEN`] | entries left unset, set between two passes, set between two draws of one encoder, and unset again: a draw calls what the entry holds when the pass runs |
//! | [`TWO_STATES`] | one pass that takes two pipelines by turns, each with tables of its own, whose stages link the functions in another order |
//! | [`OTHER_FUNCTIONS`] | a pipeline whose vertex stage links one function and its fragment stage two others: a table of one entry, and one of three with its end unset |
//! | [`ADDED_FUNCTIONS`] | a state made of another by adding binary functions, to the vertex stage and then to the fragment stage: tables that hold the first functions and the added ones, in one pass with the first state |
//!
//! [`super::visible_tables`] asks the same tables one stage and one draw at a time. No table is
//! called past its size, and none is bound beside a state that did not make it.

use crate::case::{made, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::table_draws::{
    AddedTo, LinkingState, StageTable, TableDraws, TableStage, TableStep, FRAGMENT, VERTEX,
};
use crate::transcript::{Node, Observed, Sites, Value};
use TableStage::{Fragment, Vertex};
use TableStep::{Bind, Draw, State, Unbind, Write};

/// The cases' names.
pub const CHANGED: &str = "table-draws-changed-between-draws";
pub const REWRITTEN: &str = "table-draws-entries-rewritten";
pub const TWO_STATES: &str = "table-draws-two-pipelines-by-turns";
pub const OTHER_FUNCTIONS: &str = "table-draws-other-functions-by-stage";

pub const ADDED_FUNCTIONS: &str = "table-draws-functions-added-to-a-state";

/// The library of the two functions that draw, and the one of the functions their tables hold.
const CALLER: Fixture = Fixture::new("engine/table_draws");
const FUNCTIONS: Fixture = Fixture::new("engine/visible_table_functions");

const ADD: Option<&str> = Some("table_add");
const MUL: Option<&str> = Some("table_mul");
const SUB: Option<&str> = Some("table_sub");

/// A state whose two stages link the three functions in one order.
const ALL_THREE: LinkingState = LinkingState {
    vertex: &["table_add", "table_mul", "table_sub"],
    fragment: &["table_add", "table_mul", "table_sub"],
};

/// The table of `stage` of state `state` over `entries`.
const fn table(
    state: usize,
    stage: TableStage,
    entries: &'static [Option<&'static str>],
) -> StageTable {
    StageTable {
        state,
        stage,
        entries,
    }
}

/// One case.
pub struct TableDrawsCase {
    name: &'static str,
    spec: TableDraws,
}

/// The family.
const CASES: [TableDrawsCase; 5] = [
    TableDrawsCase {
        name: CHANGED,
        spec: TableDraws {
            states: &[ALL_THREE],
            added: &[],
            tables: &[
                table(0, Vertex, &[ADD, MUL]),
                table(0, Vertex, &[MUL, SUB]),
                table(0, Fragment, &[SUB, ADD]),
                table(0, Fragment, &[ADD, MUL]),
            ],
            passes: &[&[
                State(0),
                Bind(0),
                Bind(2),
                Draw(1),
                Bind(1),
                Draw(2),
                Bind(3),
                Draw(3),
                Bind(0),
                Bind(2),
                Draw(4),
                Unbind(Vertex),
                Draw(5),
                Unbind(Fragment),
                Bind(1),
                Draw(6),
            ]],
        },
    },
    TableDrawsCase {
        name: REWRITTEN,
        spec: TableDraws {
            states: &[ALL_THREE],
            added: &[],
            tables: &[
                table(0, Vertex, &[ADD, None]),
                table(0, Fragment, &[None, MUL]),
            ],
            passes: &[
                &[State(0), Bind(0), Bind(1), Draw(1), Draw(2)],
                &[
                    Write {
                        table: 0,
                        at: 1,
                        function: SUB,
                    },
                    State(0),
                    Bind(0),
                    Bind(1),
                    Draw(1),
                    Write {
                        table: 1,
                        at: 0,
                        function: ADD,
                    },
                    Draw(2),
                ],
                &[
                    State(0),
                    Bind(0),
                    Bind(1),
                    Draw(1),
                    Write {
                        table: 0,
                        at: 0,
                        function: None,
                    },
                    Write {
                        table: 1,
                        at: 1,
                        function: SUB,
                    },
                ],
            ],
        },
    },
    TableDrawsCase {
        name: TWO_STATES,
        spec: TableDraws {
            states: &[
                ALL_THREE,
                LinkingState {
                    vertex: &["table_sub", "table_add"],
                    fragment: &["table_mul", "table_sub", "table_add"],
                },
            ],
            added: &[],
            tables: &[
                table(0, Vertex, &[ADD, SUB]),
                table(0, Fragment, &[MUL, ADD]),
                table(1, Vertex, &[ADD, SUB]),
                table(1, Fragment, &[MUL, ADD]),
            ],
            passes: &[&[
                State(0),
                Bind(0),
                Bind(1),
                Draw(1),
                State(1),
                Bind(2),
                Bind(3),
                Draw(2),
                State(0),
                Bind(0),
                Bind(1),
                Draw(3),
                Bind(2),
                Bind(3),
                State(1),
                Draw(4),
            ]],
        },
    },
    TableDrawsCase {
        name: OTHER_FUNCTIONS,
        spec: TableDraws {
            states: &[LinkingState {
                vertex: &["table_mul"],
                fragment: &["table_sub", "table_add"],
            }],
            added: &[],
            tables: &[
                table(0, Vertex, &[MUL]),
                table(0, Fragment, &[ADD, SUB, None]),
            ],
            passes: &[&[State(0), Bind(0), Bind(1), Draw(0), Draw(7)]],
        },
    },
    TableDrawsCase {
        name: ADDED_FUNCTIONS,
        spec: TableDraws {
            states: &[LinkingState {
                vertex: &["table_add"],
                fragment: &["table_mul"],
            }],
            added: &[
                AddedTo {
                    state: 0,
                    vertex: &["table_mul"],
                    fragment: &[],
                },
                AddedTo {
                    state: 1,
                    vertex: &["table_sub"],
                    fragment: &["table_add"],
                },
            ],
            tables: &[
                table(0, Vertex, &[ADD, None]),
                table(0, Fragment, &[MUL, None]),
                table(1, Vertex, &[MUL, ADD]),
                table(1, Fragment, &[None, MUL]),
                table(2, Vertex, &[SUB, MUL]),
                table(2, Fragment, &[ADD, MUL]),
            ],
            passes: &[&[
                State(0),
                Bind(0),
                Bind(1),
                Draw(1),
                State(1),
                Bind(2),
                Bind(3),
                Draw(2),
                State(2),
                Bind(4),
                Bind(5),
                Draw(3),
                State(0),
                Bind(0),
                Bind(1),
                Draw(4),
            ]],
        },
    },
];

pub fn all() -> [TableDrawsCase; 5] {
    CASES
}

impl Case for TableDrawsCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = CALLER.shaders(&[VERTEX, FRAGMENT])?;
        shaders.extend(FUNCTIONS.shaders(&["visible_table_functions"])?);
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = CALLER.inputs()?;
        for mut input in FUNCTIONS.inputs()? {
            input.name = format!("functions:{}", input.name);
            inputs.push(input);
        }
        inputs.push(Input::bytes("table-draws", &self.spec.words()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let caller = CALLER.library(side, sites, "caller")?;
        let functions = FUNCTIONS.library(side, sites, "functions")?;
        let passes = made(
            sites,
            "passes",
            side.table_draws(caller, functions, &self.spec),
        )?;
        for (at, pass) in passes.iter().enumerate() {
            let mut node = Node::branch(format!("pass/{at}"), Vec::new())
                .with(Node::leaf("status", Observed::value(pass.status.clone())));
            for (column, words) in pass.columns.iter().enumerate() {
                let words = words.iter().map(|word| Value::Uint(u64::from(*word)));
                node = node.with(Node::leaf(
                    format!("column/{column}"),
                    Observed::value(Value::List(words.collect())),
                ));
            }
            sites.push(node);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table_draws::COLUMNS;

    /// What a call of entry `at` of `table` with `(column, 3)` answers.
    fn called(table: Option<&[Option<&str>]>, at: usize, column: u32) -> u32 {
        match table.map(|entries| entries.get(at)) {
            None => 0xffff_ffff,
            Some(None) => 0xffff_fffe,
            Some(Some(None)) => 0xffff_fffd,
            Some(Some(Some("table_add"))) => column + 3,
            Some(Some(Some("table_mul"))) => column * 3,
            Some(Some(Some(_))) => column.wrapping_sub(3),
        }
    }

    /// The words each pass of `spec` leaves: a draw calls through the tables bound to its stages,
    /// whose entries are the ones the host left when the pass's command buffer was committed.
    ///
    /// Panics where a draw's table is not of the state it uses, or a write is past its table.
    fn expected(name: &str, spec: &TableDraws) -> Vec<Vec<[u32; 4]>> {
        let mut entries: Vec<Vec<Option<&str>>> = spec
            .tables
            .iter()
            .map(|table| table.entries.to_vec())
            .collect();
        let mut passes = Vec::new();
        for steps in spec.passes {
            let mut state = None;
            let mut bound = [None; 2];
            let mut draws = Vec::new();
            for step in *steps {
                match *step {
                    State(at) => state = Some(at),
                    Bind(at) => bound[spec.tables[at].stage as usize] = Some(at),
                    Unbind(stage) => bound[stage as usize] = None,
                    Write {
                        table,
                        at,
                        function,
                    } => entries[table][at as usize] = function,
                    Draw(column) => {
                        for table in bound.into_iter().flatten() {
                            let of = Some(spec.tables[table].state);
                            assert_eq!(of, state, "{name}: table {table} at column {column}");
                        }
                        draws.push((column, bound));
                    }
                }
            }
            let mut columns = vec![[0; 4]; COLUMNS as usize];
            for (column, bound) in draws {
                let [vertex, fragment] =
                    bound.map(|table| table.map(|table| entries[table].as_slice()));
                columns[column as usize] = [
                    called(vertex, 0, column),
                    called(vertex, 1, column),
                    called(fragment, 0, column),
                    called(fragment, 1, column),
                ];
            }
            passes.push(columns);
        }
        passes
    }

    /// Metal's words are the ones the tables' functions give.
    #[test]
    fn metals_words_are_the_tables_functions() {
        for case in all() {
            let want = expected(case.name, &case.spec);
            let recording = crate::recording::read(case.name).unwrap_or_else(|why| panic!("{why}"));
            let root = &recording.answers[0].outcomes[0].transcript.root;
            for (at, columns) in want.iter().enumerate() {
                let pass = (root.child(&format!("pass/{at}"))).expect("the pass");
                for (column, words) in columns.iter().enumerate() {
                    let words = words.map(|word| Value::Uint(u64::from(word)));
                    let held = (pass.child(&format!("column/{column}"))).expect("the column");
                    let label = format!("{}: pass {at}, column {column}", case.name);
                    assert_eq!(held.observed.value, Value::List(words.to_vec()), "{label}");
                }
            }
        }
    }
}
