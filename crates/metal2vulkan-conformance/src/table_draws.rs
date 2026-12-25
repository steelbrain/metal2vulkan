//! Render passes whose draws call visible functions through a table of each stage, and what they
//! leave in a target: the tables change between the draws of one pass, their entries between and
//! under the passes, and the pipeline with its own tables.
//!
//! A case states a [`TableDraws`]: the pipeline states, each the functions its two stages link; the
//! tables, each of one stage of one state with its first entries; and the passes. A pass is one
//! command buffer, waited for before the next begins, over a cleared target of [`COLUMNS`] pixels.
//! Each [`TableStep::Draw`] fills one of them with the four words its functions' calls answered.
//!
//! Every table a pass binds is of the state its draw uses: a handle of another state is Metal's
//! validation failure, and what plain Metal answers was never measured.

use crate::case::{Answer, Failure};
use crate::transcript::Value;

/// The functions of the fixture that draws: the vertex and the fragment function.
pub const VERTEX: &str = "table_draw_vertex";
pub const FRAGMENT: &str = "table_draw_fragment";

/// The buffer index both take their table at.
pub const TABLE_INDEX: u32 = 1;

/// The target's width, a pixel for each draw of a pass; its height is 1.
pub const COLUMNS: u32 = 8;

/// The stage a table is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableStage {
    Vertex,
    Fragment,
}

/// One pipeline state: `vertexLinkedFunctions.functions` and `fragmentLinkedFunctions.functions`,
/// each in its order.
#[derive(Clone, Copy, Debug)]
pub struct LinkingState {
    pub vertex: &'static [&'static str],
    pub fragment: &'static [&'static str],
}

/// One state made of another by `newRenderPipelineStateWithAdditionalBinaryFunctions:error:`: the
/// state's number, and `vertexAdditionalBinaryFunctions` and `fragmentAdditionalBinaryFunctions`,
/// each function compiled to a binary.
#[derive(Clone, Copy, Debug)]
pub struct AddedTo {
    pub state: usize,
    pub vertex: &'static [&'static str],
    pub fragment: &'static [&'static str],
}

/// One table: its state by number, its stage, and a function's name or nil for each entry.
#[derive(Clone, Copy, Debug)]
pub struct StageTable {
    pub state: usize,
    pub stage: TableStage,
    pub entries: &'static [Option<&'static str>],
}

/// One step of a pass, in order. Tables and states are named by number.
#[derive(Clone, Copy, Debug)]
pub enum TableStep {
    /// `setRenderPipelineState:`.
    State(usize),
    /// `setVertexVisibleFunctionTable:atBufferIndex:` or `setFragmentVisibleFunctionTable:`, by the
    /// table's stage.
    Bind(usize),
    /// The same call of `stage` with nil.
    Unbind(TableStage),
    /// `setFunction:atIndex:`, by the host, where the step stands in the encoding.
    Write {
        table: usize,
        at: u32,
        function: Option<&'static str>,
    },
    /// Four vertices of a triangle strip, one instance: the pixel of this column.
    Draw(u32),
}

/// A case's states, tables and passes.
#[derive(Clone, Copy, Debug)]
pub struct TableDraws {
    pub states: &'static [LinkingState],
    /// The states made of others, numbered after `states`, each made of an earlier one.
    pub added: &'static [AddedTo],
    pub tables: &'static [StageTable],
    pub passes: &'static [&'static [TableStep]],
}

impl TableDraws {
    /// The words a case's input fingerprint covers: every field, as the source writes it.
    pub fn words(&self) -> Vec<u8> {
        let Self {
            states,
            tables,
            passes,
            added,
        } = self;
        let mut words =
            format!("TableDraws {{ states: {states:?}, tables: {tables:?}, passes: {passes:?} }}");
        if !added.is_empty() {
            words.push_str(&format!("added: {added:?}"));
        }
        words.into_bytes()
    }

    /// The functions added to `stage` in the state that `added` makes.
    pub(crate) fn given(added: &AddedTo, stage: TableStage) -> &'static [&'static str] {
        match stage {
            TableStage::Vertex => added.vertex,
            TableStage::Fragment => added.fragment,
        }
    }

    /// The `stage`'s linked functions of `state`.
    pub(crate) fn linked(&self, state: usize, stage: TableStage) -> &'static [&'static str] {
        self.states.get(state).map_or(&[], |state| match stage {
            TableStage::Vertex => state.vertex,
            TableStage::Fragment => state.fragment,
        })
    }
}

/// What one pass left: its command buffer's status, and the four words of each column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TablePass {
    pub status: Value,
    pub columns: Vec<[u32; 4]>,
}

impl TablePass {
    /// The pass whose target's texels are `bytes`.
    pub(crate) fn of(status: Value, bytes: &[u8]) -> Self {
        let words = |texel: &[u8; 16]| {
            let (words, _) = texel.as_chunks::<4>();
            std::array::from_fn(|at| words.get(at).map_or(0, |word| u32::from_le_bytes(*word)))
        };
        Self {
            status,
            columns: bytes.as_chunks::<16>().0.iter().map(words).collect(),
        }
    }
}

/// `of` numbered `at`, which a case states.
pub(crate) fn numbered<'a, T>(of: &'a [T], at: usize, what: &str) -> Answer<&'a T> {
    of.get(at)
        .ok_or_else(|| Failure::named("NoSuchNumber", format!("{what} {at}")))
}
