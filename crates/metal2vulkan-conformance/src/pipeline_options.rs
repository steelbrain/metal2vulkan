//! What a pipeline state's creation answers under each `MTLPipelineOption`: whether a reflection
//! comes back at all, and what it holds when it does.
//!
//! `MTLPipelineOption` is the one argument of
//! `newComputePipelineStateWithFunction:options:reflection:error:` and
//! `newRenderPipelineStateWithDescriptor:options:reflection:error:` that decides whether the
//! creation answers a reflection. This vocabulary is what a case states one value of it in, and the
//! family [`crate::cases::pipeline_options`] is the sweep and says what Metal answers.
//!
//! # What one outcome holds
//!
//! One bool and one binding list a stage. The bool is whether Metal's `reflection:` out-parameter
//! came back with an object or stayed nil: a side that answered the other way is a difference of
//! one leaf rather than a shape mismatch, and a side that takes no options refuses that leaf alone.
//! The binding lists are [`crate::function_bindings`]' own [`BindingFacts`], so a reflection's
//! content reads here exactly as it reads in that family and the two are directly comparable.
//!
//! The list is an `Option`: `None` where the creation answered no reflection, which keeps **one**
//! shape across the whole sweep. A side that answered a reflection where the other answered none
//! then differs at the `reflected` leaf and at each stage's, rather than emitting a tree the other
//! side has no counterpart for.

use crate::case::{field, Field};
use crate::function_bindings::{bindings_node, BindingFacts};
use crate::transcript::{Node, NodeName, Observed, Value};

/// The site a compute pipeline's one binding list sits at: `MTLComputePipelineReflection.bindings`.
pub const KERNEL_STAGE: &str = "kernel_bindings";

/// The site a render pipeline's `vertexBindings` sits at.
pub const VERTEX_STAGE: &str = "vertex_bindings";

/// The site a render pipeline's `fragmentBindings` sits at.
pub const FRAGMENT_STAGE: &str = "fragment_bindings";

/// The raw `MTLPipelineOption` value a case passes, with the name its site takes.
///
/// A raw `u64` rather than a typed set: the point of the sweep is the bits Metal does **not**
/// define as much as the three it does, and a type that only spells the three could not state
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionValue {
    /// Metal's raw value.
    pub raw: u64,
    /// What the value is, as the case's name and its prose call it.
    pub spelling: &'static str,
}

impl OptionValue {
    /// The option of raw value `raw`, called `spelling`.
    pub const fn new(raw: u64, spelling: &'static str) -> Self {
        Self { raw, spelling }
    }

    /// The words a case's input fingerprint covers.
    pub fn words(&self) -> Vec<u8> {
        let mut out = self.raw.to_le_bytes().to_vec();
        out.extend(self.spelling.as_bytes());
        out
    }
}

/// What one creation under one option value answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptionOutcome {
    /// Whether the creation's `reflection:` out-parameter came back with an object: the option
    /// word's doing, a field a side that takes no options refuses.
    pub reflected: Field<bool>,
    /// One entry a stage the case asks about, in the order it asks; `None` where the creation
    /// answered no reflection at all.
    pub stages: Vec<(&'static str, Option<Vec<BindingFacts>>)>,
}

impl OptionOutcome {
    /// The outcome of a creation that answered no reflection, for the stages `stages`.
    pub fn without_reflection(stages: &[&'static str]) -> Self {
        Self {
            reflected: Ok(false),
            stages: stages.iter().map(|stage| (*stage, None)).collect(),
        }
    }

    /// The facts as the sites a case emits under one node, so both sides emit one shape.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let mut node = Node::branch(name, Vec::new()).with(Node::leaf(
            "reflected",
            field(&self.reflected, |held| Value::Bool(*held)),
        ));
        for (stage, bindings) in &self.stages {
            node = node.with(match bindings {
                Some(bindings) => bindings_node(*stage, bindings),
                None => Node::leaf(*stage, Observed::value(Value::unit_variant("None"))),
            });
        }
        node
    }
}
